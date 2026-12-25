"""
Fast Ceiling Diagnostic:
  Part A: Direct per-relation readout ceiling from DeepSeek-V4.1 static Engram (0 LLM layers!)
          comparing Majority-Class, Shuffled-Engram Control, DS4 Engram Linear, DS4 Engram MLP,
          Qwen3-0.6B-Base Zero-Shot, and Oracle Union (Qwen3 OR Engram).
  Part B: KL-anchored dual-depth Engram graft + r=16 readout LoRA (layers 8..27) on Qwen3-0.6B-Base
          vs exact Shuffled-Engram + LoRA control, with full per-relation breakdown.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ple.ds4_engram import DeepSeekV41EngramExtractor
from ple.platos_engram_exp2b import CompactGatedAdapter
from ple.platos_engram_graft import (
    _attach_lora,
    _detach_lora,
    _extract_aligned_engram_bank,
    _setup_platos_key,
)


def _train_direct_probe(
    X_tr: torch.Tensor,
    rel_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    rel_te: torch.Tensor,
    n_rels: int,
    n_classes: int,
    device: torch.device,
    *,
    mlp: bool = False,
    epochs: int = 25,
    lr: float = 1e-3,
    wd: float = 0.05,
) -> torch.Tensor:
    """Train a direct probe from Engram (+ relation emb) -> target class, return test pred IDs."""
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True).clamp_min(1e-5)
    Xn_tr = ((X_tr - mu) / sd).to(device)
    Xn_te = ((X_te - mu) / sd).to(device)
    r_tr = rel_tr.to(device)
    r_te = rel_te.to(device)
    yt = y_tr.to(device)

    d_in = X_tr.shape[-1]
    rel_emb = nn.Embedding(n_rels, 64).to(device)
    if mlp:
        head = nn.Sequential(
            nn.Linear(d_in + 64, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, n_classes),
        ).to(device)
    else:
        head = nn.Linear(d_in + 64, n_classes).to(device)

    params = list(rel_emb.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    N = Xn_tr.shape[0]
    bs = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((N + bs - 1) // bs))

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        head.train()
        rel_emb.train()
        for s0 in range(0, N, bs):
            idx = perm[s0 : s0 + bs]
            inp = torch.cat([Xn_tr[idx], rel_emb(r_tr[idx])], dim=-1)
            loss = F.cross_entropy(head(inp), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

    head.eval()
    rel_emb.eval()
    with torch.no_grad():
        logits = head(torch.cat([Xn_te, rel_emb(r_te)], dim=-1))
        preds = logits.argmax(dim=-1).cpu()
    del Xn_tr, Xn_te, head, rel_emb, opt
    torch.cuda.empty_cache()
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds4-dir", default="/home/hxyulin/models/deepseek-v41-flash-nvfp4")
    ap.add_argument("--platos-key-repo", default="/tmp/platos-key")
    ap.add_argument("--recipient-hf", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="/tmp/platos_engram_ceiling.json")
    args = ap.parse_args()

    _setup_platos_key(args.platos_key_repo)
    from platos_key import ModelSpec, grade, load_facts, make_splits, render
    from platos_key.data import fact_splits
    from platos_key.extract import load_model

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    facts_path = str(Path(args.platos_key_repo) / "data" / "facts.jsonl")
    facts = load_facts(facts_path)
    splits = fact_splits(facts_path) or make_splits(facts)
    train_idx, test_idx = splits["train"], splits["test"]
    all_idx = train_idx + test_idx
    all_facts = [facts[i] for i in all_idx]
    all_prompts = [render(f).text for f in all_facts]
    n_tr, n_te = len(train_idx), len(test_idx)

    r_spec = ModelSpec("qwen3-0.6b", args.recipient_hf, "qwen", "Qwen3-0.6B-Base", 28, dtype="bfloat16")
    model, rec_tok = load_model(r_spec, device=device, dtype="bfloat16")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pad_id = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else rec_tok.eos_token_id
    bos_id = rec_tok.bos_token_id if rec_tok.bos_token_id is not None else rec_tok.eos_token_id
    d_rec = model.config.hidden_size

    ext = DeepSeekV41EngramExtractor(args.ds4_dir, device=device)
    # Extract aligned sequence bank (for Part B) AND subject-mean/last vectors (for Part A)
    l1_bank, l14_bank, prompt_rec_ids = _extract_aligned_engram_bank(ext, rec_tok, all_prompts, device)
    subj_only = [" " + f.subject for f in all_facts]
    eng_subj = ext.extract_batch_features(subj_only, add_bos=False, pool="mean")
    ext.close()
    del ext
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART A: Direct Per-Relation Factual Ceiling inside DeepSeek-V4.1 Engram
    # =========================================================================
    print("\n=== PART A: Direct Readout Ceiling from DeepSeek-V4.1 Static Engram (0 LLM layers) ===", flush=True)
    rels = sorted({f.relation for f in all_facts})
    rel_to_id = {r: i for i, r in enumerate(rels)}
    rel_ids = torch.tensor([rel_to_id[f.relation] for f in all_facts], dtype=torch.long)

    # First answer token (using Qwen3 tokenizer so apples-to-apples with Qwen3-0.6B's next-token prediction!)
    first_ans_tok = []
    for f in all_facts:
        a_ids = rec_tok(" " + f.object, add_special_tokens=False)["input_ids"]
        first_ans_tok.append(int(a_ids[0]) if a_ids else int(rec_tok.eos_token_id))
    # Map observed train answer tokens to compact class IDs [0..C-1] (+1 UNK class for unseen test answers)
    tr_tok_vocab = sorted(set(first_ans_tok[:n_tr]))
    tok2cls = {t: i for i, t in enumerate(tr_tok_vocab)}
    cls2tok = {i: t for t, i in tok2cls.items()}
    n_cls = len(tr_tok_vocab)
    y_tr_cls = torch.tensor([tok2cls[t] for t in first_ans_tok[:n_tr]], dtype=torch.long)
    y_te_tok = first_ans_tok[n_tr:]
    te_seen_cls = sum(1 for t in y_te_tok if t in tok2cls)
    print(f"Unique train 1st-answer tokens: {n_cls} | Test facts whose 1st token is in train answer vocab: {te_seen_cls}/{n_te} ({te_seen_cls/n_te:.1%})", flush=True)

    # Also build exact canonical object string classifier (for exact-object match!)
    tr_objs = sorted({f.object.strip().lower() for f in all_facts[:n_tr]})
    obj2cls = {o: i for i, o in enumerate(tr_objs)}
    cls2obj = {i: o for o, i in obj2cls.items()}
    y_tr_obj = torch.tensor([obj2cls[f.object.strip().lower()] for f in all_facts[:n_tr]], dtype=torch.long)

    # Majority-class baseline per relation (on 1st token AND exact object)
    maj_tok_by_rel = {}
    maj_obj_by_rel = {}
    for r in rels:
        c_t = Counter(first_ans_tok[i] for i in range(n_tr) if all_facts[i].relation == r)
        c_o = Counter(all_facts[i].object.strip().lower() for i in range(n_tr) if all_facts[i].relation == r)
        maj_tok_by_rel[r] = c_t.most_common(1)[0][0]
        maj_obj_by_rel[r] = c_o.most_common(1)[0][0]

    X_l1 = eng_subj["L1_value"]
    X_l14 = eng_subj["L14_value"]
    X_both = torch.cat([X_l1, X_l14], dim=-1)
    shuf_perm = torch.randperm(n_tr)

    # Fit direct probes on 1st answer token
    pred_shuf_tok = _train_direct_probe(X_both[:n_tr][shuf_perm], rel_ids[:n_tr], y_tr_cls, X_both[n_tr:], rel_ids[n_tr:], len(rels), n_cls, device, mlp=False, epochs=20, lr=1e-3, wd=0.1)
    pred_l1_tok = _train_direct_probe(X_l1[:n_tr], rel_ids[:n_tr], y_tr_cls, X_l1[n_tr:], rel_ids[n_tr:], len(rels), n_cls, device, mlp=False, epochs=20, lr=1e-3, wd=0.1)
    pred_l14_tok = _train_direct_probe(X_l14[:n_tr], rel_ids[:n_tr], y_tr_cls, X_l14[n_tr:], rel_ids[n_tr:], len(rels), n_cls, device, mlp=False, epochs=20, lr=1e-3, wd=0.1)
    pred_both_lin_tok = _train_direct_probe(X_both[:n_tr], rel_ids[:n_tr], y_tr_cls, X_both[n_tr:], rel_ids[n_tr:], len(rels), n_cls, device, mlp=False, epochs=20, lr=1e-3, wd=0.1)
    pred_both_mlp_tok = _train_direct_probe(X_both[:n_tr], rel_ids[:n_tr], y_tr_cls, X_both[n_tr:], rel_ids[n_tr:], len(rels), n_cls, device, mlp=True, epochs=25, lr=1e-3, wd=0.1)

    # Fit direct probe on exact object string (graded via official platos_key.grade!)
    pred_both_obj = _train_direct_probe(X_both[:n_tr], rel_ids[:n_tr], y_tr_obj, X_both[n_tr:], rel_ids[n_tr:], len(rels), len(tr_objs), device, mlp=True, epochs=25, lr=1e-3, wd=0.1)
    del eng_subj, X_l1, X_l14, X_both

    # Prepare Part B sequences & evaluate Qwen3-0.6B-Base zero-shot (both 1st-tok AND exact grade!)
    full_ids, prompt_lens, l1_full, l14_full = [], [], [], []
    zero_5120 = torch.zeros(1, 5120, dtype=torch.bfloat16)
    for i, f in enumerate(all_facts):
        p_ids = [bos_id] + prompt_rec_ids[i]
        a_ids = rec_tok(" " + f.object, add_special_tokens=False)["input_ids"] or [rec_tok.eos_token_id]
        full_ids.append(p_ids + a_ids)
        prompt_lens.append(len(p_ids))
        l1_full.append(torch.cat([zero_5120, l1_bank[i], torch.zeros(len(a_ids), 5120, dtype=torch.bfloat16)], dim=0))
        l14_full.append(torch.cat([zero_5120, l14_bank[i], torch.zeros(len(a_ids), 5120, dtype=torch.bfloat16)], dim=0))
    del l1_bank, l14_bank

    rng_shuf = random.Random(args.seed + 999)
    shuf_map = list(range(len(all_facts)))
    rng_shuf.shuffle(shuf_map)

    def _collate(indices: list[int], shuffled: bool = False):
        bs = len(indices)
        ml = max(len(full_ids[i]) for i in indices)
        x = torch.full((bs, ml), pad_id, dtype=torch.long)
        y = torch.full((bs, ml), -100, dtype=torch.long)
        am = torch.zeros((bs, ml), dtype=torch.long)
        em = torch.zeros((bs, ml), dtype=torch.float32)
        e = torch.zeros((bs, ml, 10240), dtype=torch.bfloat16)
        for b, idx in enumerate(indices):
            seq = full_ids[idx]
            L, pl = len(seq), prompt_lens[idx]
            x[b, :L] = torch.tensor(seq, dtype=torch.long)
            y[b, pl:L] = torch.tensor(seq[pl:L], dtype=torch.long)
            am[b, :L] = 1
            em[b, 1:pl] = 1.0
            src = shuf_map[idx] if shuffled else idx
            cl = min(pl, prompt_lens[src])
            e[b, :cl, :5120] = l1_full[src][:cl]
            e[b, :cl, 5120:] = l14_full[src][:cl]
        return x.to(device), y.to(device), am.to(device), em.to(device), e.to(device)

    @torch.no_grad()
    def _eval(adapters: dict[int, nn.Module], shuffled: bool = False):
        for ad in adapters.values():
            ad.eval()
        test_local = list(range(n_tr, n_tr + n_te))
        tot_nll, tot_tok = 0.0, 0
        for s0 in range(0, n_te, args.batch_size):
            bi = test_local[s0 : s0 + args.batch_size]
            x, y, am, em, e = _collate(bi, shuffled=shuffled)
            hks = []
            for lid, ad in adapters.items():
                def _mk(a, ein, mask):
                    def _h(_m, _i, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = a(h, ein, mask)
                        return (h2, *out[1:]) if isinstance(out, tuple) else h2
                    return _h
                hks.append(model.model.layers[lid].register_forward_hook(_mk(ad, e, em)))
            try:
                logits = model(input_ids=x, attention_mask=am).logits
                sl, sy = logits[:, :-1, :].contiguous(), y[:, 1:].contiguous()
                tot_nll += float(F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100, reduction="sum").item())
                tot_tok += int((sy != -100).sum().item())
            finally:
                for hk in hks:
                    hk.remove()

        gen_texts, first_preds = [], []
        for s0 in range(0, n_te, args.batch_size):
            bi = test_local[s0 : s0 + args.batch_size]
            bs = len(bi)
            p_seqs = [full_ids[i][: prompt_lens[i]] for i in bi]
            mp = max(len(s) for s in p_seqs)
            x = torch.full((bs, mp), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((bs, mp), dtype=torch.long, device=device)
            em = torch.zeros((bs, mp), dtype=torch.float32, device=device)
            e = torch.zeros((bs, mp, 10240), dtype=torch.bfloat16, device=device)
            for b, idx in enumerate(bi):
                seq = p_seqs[b]
                L = len(seq)
                off = mp - L
                x[b, off:] = torch.tensor(seq, dtype=torch.long, device=device)
                am[b, off:] = 1
                em[b, off + 1 :] = 1.0
                src = shuf_map[idx] if shuffled else idx
                cl = min(L, prompt_lens[src])
                e[b, off : off + cl, :5120] = l1_full[src][:cl].to(device)
                e[b, off : off + cl, 5120:] = l14_full[src][:cl].to(device)
            done = [False]
            hks = []
            for lid, ad in adapters.items():
                def _mk(a, ein, mask):
                    def _h(_m, _i, out):
                        if done[0]:
                            return out
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = a(h, ein, mask)
                        return (h2, *out[1:]) if isinstance(out, tuple) else h2
                    return _h
                hks.append(model.model.layers[lid].register_forward_hook(_mk(ad, e, em)))
            try:
                out = model(input_ids=x, attention_mask=am, use_cache=True)
                done[0] = True
                past = out.past_key_values
                nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                first_preds.extend(nt.squeeze(-1).cpu().tolist())
                gen = [nt]
                cm = torch.cat([am, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
                for _ in range(15):
                    out = model(input_ids=nt, attention_mask=cm, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen.append(nt)
                    cm = torch.cat([cm, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
                for row in torch.cat(gen, dim=1).cpu().tolist():
                    gen_texts.append(rec_tok.decode(row, skip_special_tokens=True))
            finally:
                for hk in hks:
                    hk.remove()
        hits = [grade(t, f).correct for t, f in zip(gen_texts, all_facts[n_tr:])]
        tok_hits = [int(p == g) for p, g in zip(first_preds, y_te_tok)]
        return {
            "acc": sum(hits) / len(hits),
            "hits_n": sum(hits),
            "tok_acc": sum(tok_hits) / len(tok_hits),
            "nll": tot_nll / max(1, tot_tok),
            "hits": hits,
            "tok_hits": tok_hits,
        }

    base = _eval({})

    # Print Part A per-relation ceiling table!
    test_facts = all_facts[n_tr:]
    eng_obj_hits = [grade(cls2obj[int(p)], f).correct for p, f in zip(pred_both_obj, test_facts)]
    maj_obj_hits = [grade(maj_obj_by_rel[f.relation], f).correct for f in test_facts]

    eng_shuf_tok_hits = [int(cls2tok[int(p)] == g) for p, g in zip(pred_shuf_tok, y_te_tok)]
    eng_l1_tok_hits = [int(cls2tok[int(p)] == g) for p, g in zip(pred_l1_tok, y_te_tok)]
    eng_l14_tok_hits = [int(cls2tok[int(p)] == g) for p, g in zip(pred_l14_tok, y_te_tok)]
    eng_lin_tok_hits = [int(cls2tok[int(p)] == g) for p, g in zip(pred_both_lin_tok, y_te_tok)]
    eng_mlp_tok_hits = [int(cls2tok[int(p)] == g) for p, g in zip(pred_both_mlp_tok, y_te_tok)]
    maj_tok_hits = [int(maj_tok_by_rel[f.relation] == g) for f, g in zip(test_facts, y_te_tok)]
    union_exact = [b or e for b, e in zip(base["hits"], eng_obj_hits)]
    union_tok = [bool(b) or bool(e) for b, e in zip(base["tok_hits"], eng_mlp_tok_hits)]

    print(
        f"\nOVERALL (n={n_te} UNSEEN test entities):\n"
        f"  [1st-Tok] Majority={np.mean(maj_tok_hits):5.1%} | ShufEng={np.mean(eng_shuf_tok_hits):5.1%} | "
        f"DS4_L1={np.mean(eng_l1_tok_hits):5.1%} | DS4_L14={np.mean(eng_l14_tok_hits):5.1%} | "
        f"DS4_L1+14_Lin={np.mean(eng_lin_tok_hits):5.1%} | DS4_L1+14_MLP={np.mean(eng_mlp_tok_hits):5.1%} | "
        f"Qwen3-0.6B={base['tok_acc']:5.1%} | Union={np.mean(union_tok):5.1%}\n"
        f"  [Exact  ] Majority={np.mean(maj_obj_hits):5.1%} | DS4_L1+14_MLP={np.mean(eng_obj_hits):5.1%} | "
        f"Qwen3-0.6B={base['acc']:5.1%} | Oracle_Union(Qwen3|Engram)={np.mean(union_exact):5.1%} "
        f"(+{sum(union_exact) - base['hits_n']} unseen facts!)",
        flush=True,
    )

    print(f"\n{'Relation':22s} {'N':>4s} | {'Maj':>5s} {'EngMLP':>6s} {'Qwen3':>6s} {'Union':>6s} | {'Eng>Q':>5s} | {'1t-Maj':>6s} {'1t-Lin':>6s} {'1t-MLP':>6s} {'1t-Q3':>6s}", flush=True)
    print("-" * 96, flush=True)
    per_rel_part_a = {}
    for r in rels:
        idx = [i for i, f in enumerate(test_facts) if f.relation == r]
        if not idx:
            continue
        m_o = np.mean([maj_obj_hits[i] for i in idx])
        e_o = np.mean([eng_obj_hits[i] for i in idx])
        q_o = np.mean([base["hits"][i] for i in idx])
        u_o = np.mean([union_exact[i] for i in idx])
        new_n = sum(1 for i in idx if (not base["hits"][i]) and eng_obj_hits[i])
        m_t = np.mean([maj_tok_hits[i] for i in idx])
        l_t = np.mean([eng_lin_tok_hits[i] for i in idx])
        mp_t = np.mean([eng_mlp_tok_hits[i] for i in idx])
        q_t = np.mean([base["tok_hits"][i] for i in idx])
        per_rel_part_a[r] = {
            "n": len(idx), "maj_exact": m_o, "engram_mlp_exact": e_o, "qwen3_exact": q_o,
            "union_exact": u_o, "engram_only_hits": new_n, "engram_lin_tok": l_t, "engram_mlp_tok": mp_t, "qwen3_tok": q_t,
        }
        print(
            f"{r:22s} {len(idx):4d} | {m_o:5.1%} {e_o:6.1%} {q_o:6.1%} {u_o:6.1%} | +{new_n:4d} | {m_t:6.1%} {l_t:6.1%} {mp_t:6.1%} {q_t:6.1%}",
            flush=True,
        )

    # =========================================================================
    # PART B: KL-Anchored Dual-Depth Graft + Readout LoRA (Layers 8..27)
    # =========================================================================
    print("\n=== PART B: KL-Anchored Dual-Depth Engram Graft + Readout LoRA (Layers 8..27) ===", flush=True)
    part_b = {}

    def _run_lora_cond(name: str, shuffled: bool, epochs: int = 2, lr_ad: float = 3e-4, lr_lora: float = 1e-4, kl_w: float = 0.5):
        t0 = time.time()
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        adapters = {
            1: CompactGatedAdapter(10240, d_rec, rank=128).to(device),
            8: CompactGatedAdapter(10240, d_rec, rank=128).to(device),
        }
        ad_params = [p for ad in adapters.values() for p in ad.parameters()]
        lora_params, lora_orig = _attach_lora(model, start_layer=8, r=16)
        pg = [
            {"params": ad_params, "lr": lr_ad, "weight_decay": 0.1},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.05},
        ]
        opt = torch.optim.AdamW(pg)
        train_local = list(range(n_tr))
        steps = epochs * ((n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        for _ in range(epochs):
            random.shuffle(train_local)
            for ad in adapters.values():
                ad.train()
            for s0 in range(0, n_tr, args.batch_size):
                bi = train_local[s0 : s0 + args.batch_size]
                x, y, am, em, e = _collate(bi, shuffled=shuffled)
                # Reference logits from unmodified base (temporarily zero LoRA B? Wait: compute ref BEFORE attaching LoRA? No, cache or run with base!)
                # Fast exact base logits: temporarily disable LoRA scale
                ref_logp = None
                if kl_w > 0:
                    with torch.no_grad():
                        for parent, attr, orig in lora_orig:
                            getattr(parent, attr).scale_bak = getattr(parent, attr).scale
                            getattr(parent, attr).scale = 0.0
                        rl = model(input_ids=x, attention_mask=am).logits[:, :-1, :]
                        ref_logp = F.log_softmax(rl.float(), dim=-1)
                        for parent, attr, orig in lora_orig:
                            getattr(parent, attr).scale = getattr(parent, attr).scale_bak

                hks = []
                for lid, ad in adapters.items():
                    def _mk(a, ein, mask):
                        def _h(_m, _i, out):
                            h = out[0] if isinstance(out, tuple) else out
                            h2 = a(h, ein, mask)
                            return (h2, *out[1:]) if isinstance(out, tuple) else h2
                        return _h
                    hks.append(model.model.layers[lid].register_forward_hook(_mk(ad, e, em)))
                try:
                    logits = model(input_ids=x, attention_mask=am).logits
                    sl, sy = logits[:, :-1, :].contiguous(), y[:, 1:].contiguous()
                    ce = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100)
                    loss = ce
                    if kl_w > 0 and ref_logp is not None:
                        valid = (sy != -100)
                        if valid.any():
                            kl = F.kl_div(F.log_softmax(sl[valid].float(), dim=-1), ref_logp[valid].exp(), reduction="batchmean")
                            loss = ce + kl_w * kl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ad_params + lora_params, 1.0)
                    opt.step()
                    sched.step()
                finally:
                    for hk in hks:
                        hk.remove()

        ev = _eval(adapters, shuffled=shuffled)
        gained = sum(1 for b, n in zip(base["hits"], ev["hits"]) if (not b) and n)
        lost = sum(1 for b, n in zip(base["hits"], ev["hits"]) if b and (not n))
        rel_acc = {}
        for r in rels:
            idx = [i for i, f in enumerate(test_facts) if f.relation == r]
            if idx:
                rel_acc[r] = round(float(np.mean([ev["hits"][i] for i in idx])), 4)
        print(
            f"[+] {name:26s} | acc={ev['acc']:6.2%} ({ev['hits_n']:4d}/{n_te}) | net={gained-lost:+4d} (+{gained}/-{lost}) "
            f"| nll={ev['nll']:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        _detach_lora(lora_orig)
        del opt, sched, adapters
        gc.collect()
        torch.cuda.empty_cache()
        part_b[name] = {
            "acc": ev["acc"], "hits": ev["hits_n"], "gained": gained, "lost": lost,
            "net": gained - lost, "nll": ev["nll"], "per_rel": rel_acc,
        }

    _run_lora_cond("ctrl_shuf_dual_lora_ep2", shuffled=True, epochs=2)
    _run_lora_cond("graft_dual_lora_ep2", shuffled=False, epochs=2)
    _run_lora_cond("ctrl_shuf_dual_lora_ep4", shuffled=True, epochs=4)
    _run_lora_cond("graft_dual_lora_ep4", shuffled=False, epochs=4)

    print(f"\nPer-Relation Part B Comparison (ep4: Shuffled+LoRA vs Real-Engram+LoRA vs Base):", flush=True)
    print(f"{'Relation':22s} {'Base':>6s} {'Shuf+LoRA':>10s} {'Eng+LoRA':>10s} {'Delta(Eng-Shuf)':>16s}", flush=True)
    for r in rels:
        idx = [i for i, f in enumerate(test_facts) if f.relation == r]
        if not idx:
            continue
        b = np.mean([base["hits"][i] for i in idx])
        s = part_b["ctrl_shuf_dual_lora_ep4"]["per_rel"][r]
        e = part_b["graft_dual_lora_ep4"]["per_rel"][r]
        print(f"{r:22s} {b:6.1%} {s:10.1%} {e:10.1%} {e-s:+15.1%}", flush=True)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"part_a": per_rel_part_a, "part_b": part_b}, f, indent=2)
    print(f"\nSaved ceiling diagnostic to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
