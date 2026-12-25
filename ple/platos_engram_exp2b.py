"""
Experiment 2B: Anti-Overfitting Frozen-Plato-Key Gate + Low-Rank KL-Regularized Engram Graft
onto Frozen Qwen3-0.6B-Base (Strict Unseen-Entity Test Split, 1,325 held-out facts).

Fixes the 10.5M-param / 6-epoch overfitting seen in Exp 2A by:
  1. Freezing the closed-form Plato's Key Ridge map `W_pk` (`0` free projection params!) and
     training ONLY a tiny rank-64 context gate + scalar `alpha` (at L1, L8, and dual L1+L8),
  2. Testing a compact rank-128 trainable adapter + KL-to-base preservation loss (`kl_w=0.5`,
     `epochs=2`, `wd=0.1`),
  3. Always comparing side-by-side against the exact SHUFFLED-Engram control!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ple.ds4_engram import DeepSeekV41EngramExtractor
from ple.platos_engram_graft import (
    _extract_aligned_engram_bank,
    _fit_ridge_cpu,
    _setup_platos_key,
)


class FrozenPlatoGatedAdapter(nn.Module):
    """Frozen closed-form Plato's Key map W_pk + tiny trainable rank-r context gate & scalar alpha."""

    def __init__(self, W_pk: torch.Tensor, mu_x: torch.Tensor, mu_y: torch.Tensor, gate_rank: int = 64, init_alpha: float = 0.02):
        super().__init__()
        d_in, d_out = W_pk.shape
        self.register_buffer("W_pk", W_pk.float().clone())
        self.register_buffer("mu_x", mu_x.float().clone())
        self.register_buffer("mu_y", mu_y.float().clone())
        # Tiny rank-r gate: ~0.7M params (cannot memorize 6,149 facts!)
        self.k_down = nn.Linear(d_in, gate_rank, bias=False)
        self.k_up = nn.Linear(gate_rank, d_out, bias=False)
        nn.init.normal_(self.k_down.weight, std=0.02)
        nn.init.normal_(self.k_up.weight, std=0.02)
        self.gate_bias = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        # Optional per-channel diagonal rescaling (only 1024 params!)
        self.channel_scale = nn.Parameter(torch.ones(d_out))
        self.inv_sqrt_d = 1.0 / math.sqrt(d_out)

    def forward(self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        orig_dtype = h.dtype
        hf = h.float()
        ef = e.float() - self.mu_x
        v = ef @ self.W_pk + self.mu_y  # frozen Plato's Key target state
        k = self.k_up(F.gelu(self.k_down(ef)))
        h_n = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_n = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        dot = (h_n * k_n).sum(dim=-1, keepdim=True) * self.inv_sqrt_d
        gate = torch.sigmoid(dot + self.gate_bias)
        delta = self.alpha * gate * ((v - hf) * self.channel_scale)
        if mask is not None:
            delta = delta * mask.unsqueeze(-1).float()
        return (hf + delta).to(orig_dtype)


class CompactGatedAdapter(nn.Module):
    """Low-rank bottleneck trainable Engram adapter (rank=128, zero-init out) for KL-regularized grafting."""

    def __init__(self, d_in: int, d_out: int, rank: int = 128, init_alpha: float = 0.05):
        super().__init__()
        self.v_net = nn.Sequential(
            nn.Linear(d_in, rank, bias=False),
            nn.LayerNorm(rank),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(rank, d_out, bias=False),
        )
        nn.init.zeros_(self.v_net[-1].weight)
        self.k_net = nn.Sequential(
            nn.Linear(d_in, 64, bias=False),
            nn.GELU(),
            nn.Linear(64, d_out, bias=False),
        )
        self.gate_bias = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        self.inv_sqrt_d = 1.0 / math.sqrt(d_out)

    def forward(self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        orig_dtype = h.dtype
        hf = h.float()
        ef = e.float()
        v = self.v_net(ef)
        k = self.k_net(ef)
        h_n = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_n = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        gate = torch.sigmoid((h_n * k_n).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias)
        delta = self.alpha * gate * v
        if mask is not None:
            delta = delta * mask.unsqueeze(-1).float()
        return (hf + delta).to(orig_dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds4-dir", default="/home/hxyulin/models/deepseek-v41-flash-nvfp4")
    ap.add_argument("--platos-key-repo", default="/tmp/platos-key")
    ap.add_argument("--recipient-hf", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="/tmp/platos_engram_exp2b_qwen3_0.6b.json")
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
    train_idx = splits["train"]
    test_idx = splits["test"]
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
    l1_bank, l14_bank, prompt_rec_ids = _extract_aligned_engram_bank(ext, rec_tok, all_prompts, device)
    ext.close()
    del ext
    gc.collect()
    torch.cuda.empty_cache()

    full_ids, prompt_lens, subj_pos, l1_full, l14_full = [], [], [], [], []
    zero_5120 = torch.zeros(1, 5120, dtype=torch.bfloat16)
    for i, f in enumerate(all_facts):
        p_ids = [bos_id] + prompt_rec_ids[i]
        a_ids = rec_tok(" " + f.object, add_special_tokens=False)["input_ids"] or [rec_tok.eos_token_id]
        pref_len = len(rec_tok(render(f).prefix, add_special_tokens=False)["input_ids"])
        subj_pos.append(min(len(p_ids) - 1, max(1, pref_len)))
        full_ids.append(p_ids + a_ids)
        prompt_lens.append(len(p_ids))
        l1_full.append(torch.cat([zero_5120, l1_bank[i], torch.zeros(len(a_ids), 5120, dtype=torch.bfloat16)], dim=0))
        l14_full.append(torch.cat([zero_5120, l14_bank[i], torch.zeros(len(a_ids), 5120, dtype=torch.bfloat16)], dim=0))
    del l1_bank, l14_bank

    rng_shuf = random.Random(args.seed + 999)
    shuf_map = list(range(len(all_facts)))
    rng_shuf.shuffle(shuf_map)

    # Fit closed-form Plato's Key Ridge maps on TRAIN set for BOTH L1 and L8 (using ALL prompt tokens? No, subject-last token!)
    print("[Init] Extracting train L1 & L8 subject states for closed-form Plato's Key maps...", flush=True)
    zb_l1, zb_l8, za_all = [], [], []
    with torch.no_grad():
        for s0 in range(0, n_tr, args.batch_size):
            bi = list(range(s0, min(n_tr, s0 + args.batch_size)))
            bs = len(bi)
            p_seqs = [full_ids[i][: prompt_lens[i]] for i in bi]
            mp = max(len(s) for s in p_seqs)
            x = torch.full((bs, mp), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((bs, mp), dtype=torch.long, device=device)
            for b, idx in enumerate(bi):
                L = len(p_seqs[b])
                x[b, :L] = torch.tensor(p_seqs[b], dtype=torch.long, device=device)
                am[b, :L] = 1
            cap = {}
            hks = [
                model.model.layers[1].register_forward_hook(lambda _m, _i, o: cap.__setitem__(1, (o[0] if isinstance(o, tuple) else o).detach().cpu().float())),
                model.model.layers[8].register_forward_hook(lambda _m, _i, o: cap.__setitem__(8, (o[0] if isinstance(o, tuple) else o).detach().cpu().float())),
            ]
            try:
                model(input_ids=x, attention_mask=am)
            finally:
                for hk in hks:
                    hk.remove()
            for b, idx in enumerate(bi):
                sp = subj_pos[idx]
                zb_l1.append(cap[1][b, sp])
                zb_l8.append(cap[8][b, sp])
                za_all.append(torch.cat([l1_full[idx][sp].float(), l14_full[idx][sp].float()], dim=-1))

    Z_a = torch.stack(za_all, dim=0)
    mu_x1, mu_y1, W_pk1 = _fit_ridge_cpu(Z_a, torch.stack(zb_l1, dim=0), lam=1000.0)
    mu_x8, mu_y8, W_pk8 = _fit_ridge_cpu(Z_a, torch.stack(zb_l8, dim=0), lam=1000.0)
    # Also fit on shuffled for exact control
    Z_a_shuf = Z_a[torch.randperm(len(Z_a))]
    mu_xs, mu_ys, W_pks = _fit_ridge_cpu(Z_a_shuf, torch.stack(zb_l8, dim=0), lam=1000.0)
    del zb_l1, zb_l8, za_all, Z_a, Z_a_shuf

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

        gen_texts = []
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
        return {"test_acc": sum(hits) / len(hits), "test_hits": sum(hits), "test_total": len(hits), "test_nll": tot_nll / max(1, tot_tok), "hits": hits, "gen": gen_texts}

    base = _eval({})
    base_hits = base.pop("hits")
    base.pop("gen")
    print(f"[0] zero_shot_base            | acc={base['test_acc']:6.2%} ({base['test_hits']}/{base['test_total']}) | nll={base['test_nll']:.4f}", flush=True)
    report: dict[str, Any] = {"zero_shot_base": base}

    def _run(name: str, adapters: dict[int, nn.Module], shuffled: bool = False, epochs: int = 2, lr: float = 3e-4, kl_w: float = 0.5):
        t0 = time.time()
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        params = []
        for ad in adapters.values():
            ad.to(device)
            params.extend(ad.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.1)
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
                # Reference logits for KL preservation on answer tokens (prevents base forgetting!)
                ref_logp = None
                if kl_w > 0:
                    with torch.no_grad():
                        rl = model(input_ids=x, attention_mask=am).logits[:, :-1, :]
                        ref_logp = F.log_softmax(rl.float(), dim=-1)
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
                    sl = logits[:, :-1, :].contiguous()
                    sy = y[:, 1:].contiguous()
                    ce = F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), ignore_index=-100)
                    loss = ce
                    if kl_w > 0 and ref_logp is not None:
                        # KL(ref || cur) on valid answer positions to anchor base calibration
                        valid = (sy != -100)
                        if valid.any():
                            cur_lp = F.log_softmax(sl[valid].float(), dim=-1)
                            ref_p = ref_logp[valid].exp()
                            kl = F.kl_div(cur_lp, ref_p, reduction="batchmean")
                            loss = ce + kl_w * kl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                finally:
                    for hk in hks:
                        hk.remove()

        ev = _eval(adapters, shuffled=shuffled)
        hv = ev.pop("hits")
        gens = ev.pop("gen")
        gained = sum(1 for b, n in zip(base_hits, hv) if (not b) and n)
        lost = sum(1 for b, n in zip(base_hits, hv) if b and (not n))
        ev["gained"] = gained
        ev["lost"] = lost
        ev["net"] = gained - lost
        ev["alphas"] = {str(lid): round(float(ad.alpha.item()), 4) for lid, ad in adapters.items()}
        ev["elapsed_s"] = round(time.time() - t0, 1)
        new_examples = [
            f"{all_facts[n_tr + i].subject} ({all_facts[n_tr + i].relation}) -> '{gens[i].strip()[:30]}' [gold={all_facts[n_tr + i].object}]"
            for i, (b, n) in enumerate(zip(base_hits, hv)) if (not b) and n
        ][:8]
        ev["new_examples"] = new_examples
        print(
            f"[+] {name:26s} | acc={ev['test_acc']:6.2%} ({ev['test_hits']:4d}/{ev['test_total']}) "
            f"| net={ev['net']:+4d} (+{gained}/-{lost}) | nll={ev['test_nll']:.4f} | alpha={ev['alphas']} | {ev['elapsed_s']}s",
            flush=True,
        )
        for ex in new_examples[:5]:
            print(f"      + {ex}", flush=True)
        for ad in adapters.values():
            ad.cpu()
        del opt, sched
        gc.collect()
        torch.cuda.empty_cache()
        report[name] = ev

    _run("ctrl_shuf_frozen_plato_L8", {8: FrozenPlatoGatedAdapter(W_pks, mu_xs, mu_ys)}, shuffled=True, epochs=2, lr=5e-4, kl_w=0.5)
    _run("frozen_plato_L8_gate", {8: FrozenPlatoGatedAdapter(W_pk8, mu_x8, mu_y8)}, shuffled=False, epochs=2, lr=5e-4, kl_w=0.5)
    _run("frozen_plato_L1_gate", {1: FrozenPlatoGatedAdapter(W_pk1, mu_x1, mu_y1)}, shuffled=False, epochs=2, lr=5e-4, kl_w=0.5)
    _run("frozen_plato_L1+L8_gate", {1: FrozenPlatoGatedAdapter(W_pk1, mu_x1, mu_y1), 8: FrozenPlatoGatedAdapter(W_pk8, mu_x8, mu_y8)}, shuffled=False, epochs=2, lr=5e-4, kl_w=0.5)
    _run("ctrl_shuf_compact_L1_kl", {1: CompactGatedAdapter(10240, d_rec, rank=128)}, shuffled=True, epochs=2, lr=3e-4, kl_w=0.5)
    _run("compact_L1_kl", {1: CompactGatedAdapter(10240, d_rec, rank=128)}, shuffled=False, epochs=2, lr=3e-4, kl_w=0.5)
    _run("compact_L8_kl", {8: CompactGatedAdapter(10240, d_rec, rank=128)}, shuffled=False, epochs=2, lr=3e-4, kl_w=0.5)
    _run("compact_L1_L8_dual_kl", {1: CompactGatedAdapter(10240, d_rec, rank=128), 8: CompactGatedAdapter(10240, d_rec, rank=128)}, shuffled=False, epochs=2, lr=3e-4, kl_w=0.5)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Experiment 2B report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
