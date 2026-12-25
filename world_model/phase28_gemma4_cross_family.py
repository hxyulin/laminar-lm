"""
Phase 28: Cross-Family Generalization of DZ-Mem on Google Gemma-4-E2B (Hybrid 512-SWA + Global, 35L, 128k).

Tests whether the exact same DZ-Mem recipe transfers zero-modification to a completely different
model family, hybrid sliding-window attention topology, 262k vocabulary, and base pretrained decoder:
  1. Stage-1 Write Dead-Zone (tau_w=0.05) vs Continuous Sigmoid (tau_w=0.00) across 4C -> 512C (3 seeds)
  2. Stage-2 Zero-LoRA Mid-Layer Cross-Attn (L17/25/30) + Read-Gate Margin + KL across 4C/16C/512C (3 seeds)
  3. Out-of-Domain Parity on MMLU (n=500) + ARC-Challenge (n=497) comparing Base vs Static XAttn vs DZ-Mem!

Usage:
    python -m world_model.phase28_gemma4_cross_family --out logs/phase28_gemma4_cross_family.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.qwen3_256k_gru_eval import _norm_match
from world_model.phase25_qwen25_7b_1m_thorough import (
    GatedMemoryCrossAttn,
    Q_PROMPTS_TRAIN,
    ThoroughEpisode,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase25b_read_gate_gsm8k_fix import GENERAL_PRESERVATION_PROMPTS
from world_model.phase26_tmlr_rigor_suite import _load_mmlu_subset, _mean_std, _precompute_mems, _save
from world_model.phase27_margin_and_ablations import MarginQueryGatedCrossAttn, _load_arc_challenge


class Gemma4DualTapBank:
    """Training-only centered Dual-Tap token feature bank for Gemma-4 (35L hybrid SWA+Global)."""
    def __init__(self, d_model: int, device: torch.device):
        self.d_model = d_model
        self.device = device
        self.str_to_id: Dict[str, int] = {}
        self.tok_bank: Optional[torch.Tensor] = None
        self.tok_mask: Optional[torch.Tensor] = None

    @torch.no_grad()
    def build(self, llm, tok, all_texts: List[str], train_texts: List[str], batch_size: int = 64) -> None:
        uniq = sorted(set(all_texts))
        self.str_to_id = {s: i for i, s in enumerate(uniq)}
        N = len(uniq)
        tc = getattr(llm.config, "text_config", llm.config)
        n_layers = tc.num_hidden_layers
        l_early = max(1, round(n_layers * 0.25))  # L9 on 35L Gemma-4-E2B
        l_late = max(2, round(n_layers * 0.72))   # L25 on 35L Gemma-4-E2B
        print(f"  Dual-Tap layers on {n_layers}L Gemma-4: wte (0.20) + L{l_early} (0.35) + L{l_late} (0.45)", flush=True)

        max_toks = 64
        raw = torch.zeros(N, max_toks, self.d_model, dtype=torch.float16)
        mask_cpu = torch.zeros(N, max_toks, dtype=torch.bool)
        for i in range(0, N, batch_size):
            batch = uniq[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_toks).to(self.device)
            out = llm(**enc, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            e0 = F.layer_norm(hs[0].float(), (self.d_model,))
            he = F.layer_norm(hs[l_early].float(), (self.d_model,))
            hl = F.layer_norm(hs[l_late].float(), (self.d_model,))
            mix = 0.45 * hl + 0.35 * he + 0.20 * e0
            am = enc["attention_mask"]
            L = am.size(1)
            raw[i : i + len(batch), :L] = mix.to(torch.float16).cpu()
            mask_cpu[i : i + len(batch), :L] = am.bool().cpu()

        tr_ids = torch.tensor(sorted({self.str_to_id[t] for t in train_texts}), dtype=torch.long)
        valid_tr = raw[tr_ids][mask_cpu[tr_ids]].float()
        mu = valid_tr.mean(0)
        sd = valid_tr.std(0).clamp_min(1e-4)
        normed = ((raw.float() - mu) / sd).clamp(-6.0, 6.0) * mask_cpu.unsqueeze(-1).float()
        self.tok_bank = normed.to(self.device, dtype=torch.float16)
        self.tok_mask = mask_cpu.to(self.device)


def _train_stage2_gemma4(
    llm, lm_layers, tok, gru, train_eps: List[ThoroughEpisode], bank: Gemma4DualTapBank,
    d_llm: int, eos_id: int, pad_id: int, device: torch.device,
    seed: int = 142, steps: int = 1500, use_read_gate: bool = True, use_kl: bool = True,
    read_dead_zone: float = 0.10,
):
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()
    n_layers = len(lm_layers)
    tap_layers = [round(n_layers * 0.50), round(n_layers * 0.72), round(n_layers * 0.86)]  # [18, 25, 30]
    torch.manual_seed(seed)
    rng = random.Random(seed)

    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
    if use_read_gate:
        xattns = nn.ModuleList([MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=read_dead_zone) for _ in tap_layers]).to(device)
    else:
        xattns = nn.ModuleList([GatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8) for _ in tap_layers]).to(device)

    ctx_state: dict = {"mem_toks": None}
    hooks = []
    for idx, lyr_i in enumerate(tap_layers):
        def _mk_hook(j):
            def _hook(_mod, _inp, out):
                if ctx_state["mem_toks"] is None:
                    return out
                if isinstance(out, tuple):
                    return (xattns[j](out[0], ctx_state["mem_toks"]),) + out[1:]
                return xattns[j](out, ctx_state["mem_toks"])
            return _hook
        hooks.append(lm_layers[lyr_i].register_forward_hook(_mk_hook(idx)))

    # Plain-text non-memory prompts using the EXACT same wrapper as memory queries
    # (prevents any surface-template shortcut; forces semantic read-gating).
    gen_encoded = []
    for q_txt, a_txt in GENERAL_PRESERVATION_PROMPTS:
        p_str = f"Question: {q_txt}\nAnswer:"
        q_ids = tok.encode(p_str, add_special_tokens=True)
        a_ids = tok.encode(" " + a_txt, add_special_tokens=False) + [eos_id]
        gen_encoded.append((q_ids + a_ids, len(q_ids)))

    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }

    train_params = list(mem_proj.parameters()) + list(xattns.parameters())
    n_params = sum(p.numel() for p in train_params)
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        if use_read_gate:
            cur_dz = read_dead_zone * min(1.0, max(0.0, (step - 150) / 300.0))
            for x in xattns:
                x.cur_dead_zone = cur_dz

        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]

        input_seqs, label_seqs = [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            q_str = f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:"
            q_ids = tok.encode(q_str, add_special_tokens=True)
            a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
            input_seqs.append(q_ids + a_ids)
            label_seqs.append([-100] * len(q_ids) + a_ids)

        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((8, max_l), pad_id, dtype=torch.long, device=device)
        lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        am = torch.zeros((8, max_l), dtype=torch.long, device=device)
        for bi, (x, y) in enumerate(zip(input_seqs, label_seqs)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am[bi, : len(x)] = 1

        ctx_state["mem_toks"] = mem_proj(m_batch).view(8, 8, d_llm)
        out = llm(input_ids=inp, attention_mask=am, use_cache=False)
        loss_mem = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
        total_loss = loss_mem
        if use_read_gate:
            g_mem_t = sum(x.last_gate_tensor.mean() for x in xattns) / len(xattns)
            total_loss = total_loss + 0.25 * F.relu(0.60 - g_mem_t)
        ctx_state["mem_toks"] = None

        if (use_kl or use_read_gate) and (step % 3 == 0):
            g_batch = [rng.choice(gen_encoded) for _ in range(4)]
            max_gl = max(len(x[0]) for x in g_batch)
            g_inp = torch.full((4, max_gl), pad_id, dtype=torch.long, device=device)
            g_am = torch.zeros((4, max_gl), dtype=torch.long, device=device)
            ans_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            for bi, (seq, qlen) in enumerate(g_batch):
                g_inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                g_am[bi, : len(seq)] = 1
                ans_mask[bi, qlen - 1 : len(seq) - 1] = True

            if use_kl:
                with torch.no_grad():
                    ctx_state["mem_toks"] = None
                    base_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
                    base_probs = F.softmax(base_logits, dim=-1)

            ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, 8, d_llm)
            mem_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
            if use_kl:
                kl_loss = F.kl_div(F.log_softmax(mem_logits, dim=-1), base_probs, reduction="batchmean")
                total_loss = total_loss + 1.0 * kl_loss
            if use_read_gate:
                g_mask = g_am.float()
                denom = g_mask.sum().clamp_min(1.0)
                gate_pen = sum((x.last_gate_tensor.squeeze(-1) * g_mask).sum() / denom for x in xattns) / len(xattns)
                total_loss = total_loss + 0.30 * gate_pen
            ctx_state["mem_toks"] = None

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

    mem_proj.eval(); xattns.eval()
    return mem_proj, xattns, ctx_state, hooks, round(time.perf_counter() - t0, 1), n_params, tap_layers


@torch.no_grad()
def _eval_freegen_gemma4(llm, tok, gru, mem_proj, xattns, ctx_state, eps, bank, d_llm: int, eos_id: int, device, max_eps: int = 25) -> dict:
    tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
    cors = {k: 0 for k in tots}
    g_reads, ttfts = [], []
    for ep in eps[:max_eps]:
        seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
        seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
        is_cmp = torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device)
        m_vec, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
        ctx_state["mem_toks"] = mem_proj(m_vec).view(1, 8, d_llm)
        for q in ep.queries:
            q_ids = tok.encode(f"Question: {q.prompt}\nAnswer:", add_special_tokens=True)
            cur = torch.tensor([q_ids], dtype=torch.long, device=device)
            gen_ids = []
            torch.cuda.synchronize(); tq = time.perf_counter()
            # Use simple iterative forward without KV cache for 100% Gemma4 hybrid-SWA compatibility
            for ti in range(14):
                out_g = llm(input_ids=cur, use_cache=False)
                if ti == 0:
                    torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
                    if hasattr(xattns[0], "last_gate_mean"):
                        g_reads.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
                nxt = int(out_g.logits[0, -1].argmax().item())
                if nxt == eos_id:
                    break
                gen_ids.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
            ok = _norm_match(pred, q.answer)
            tots["all"] += 1; cors["all"] += int(ok)
            tots[q.qtype] += 1; cors[q.qtype] += int(ok)
        ctx_state["mem_toks"] = None
    row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
    row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
    row["g_read_mem"] = round(sum(g_reads) / max(len(g_reads), 1), 4) if g_reads else 1.0
    return row


@torch.no_grad()
def _eval_mc_plain(llm, tok, xattns, ctx_state, m_toks, rows: List[dict], device, is_mmlu: bool, bsz: int = 16) -> Tuple[dict, List[int]]:
    orig_side = tok.padding_side
    tok.padding_side = "left"
    choice_ids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    prompts, golds = [], []
    for row in rows:
        ch = row["choices"]
        if is_mmlu:
            p = f"The following is a multiple choice question about {row.get('subject', 'general knowledge')}.\nQuestion: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        else:
            p = f"Science Question: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        prompts.append(p)
        golds.append(int(row["answer"]))

    correct = 0
    preds: List[int] = []
    g_vals: List[float] = []
    g_last_vals: List[float] = []
    for s in range(0, len(prompts), bsz):
        p_chunk = prompts[s : s + bsz]
        g_chunk = golds[s : s + bsz]
        enc = tok(p_chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        ctx_state["mem_toks"] = None if m_toks is None else m_toks.expand(len(p_chunk), -1, -1)
        out = llm(**enc, use_cache=False)
        if m_toks is not None and xattns is not None and hasattr(xattns[0], "last_gate_mean"):
            g_vals.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
            g_last_vals.append(sum(float(x.last_gate_tensor[:, -1, :].detach().mean().item()) for x in xattns) / len(xattns))
        p_idx = out.logits[:, -1, choice_ids].argmax(dim=-1).tolist()
        for pi, gi in zip(p_idx, g_chunk):
            preds.append(pi)
            if pi == gi:
                correct += 1
    ctx_state["mem_toks"] = None
    tok.padding_side = orig_side
    return {
        "correct": correct,
        "total": len(rows),
        "acc": round(100.0 * correct / max(len(rows), 1), 2),
        "g_read_mean": round(sum(g_vals) / max(len(g_vals), 1), 6) if g_vals else 0.0,
        "g_read_last": round(sum(g_last_vals) / max(len(g_last_vals), 1), 6) if g_last_vals else 0.0,
    }, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B")
    ap.add_argument("--out", default="logs/phase28_gemma4_cross_family.json")
    ap.add_argument("--reuse-sigmoid", default="", help="Optional prior Phase 28 JSON to reuse unchanged tau_w=0.00 Stage-1 results.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 28: Cross-Family DZ-Mem Validation ({args.model}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    tc = getattr(llm.config, "text_config", llm.config)
    d_llm = tc.hidden_size
    lm = getattr(llm.model, "language_model", llm.model)
    lm_layers = lm.layers
    eos_id = tc.eos_token_id if isinstance(tc.eos_token_id, int) else (tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tok.encode("\n", add_special_tokens=False)[-1])
    pad_id = tc.pad_token_id if tc.pad_token_id is not None else eos_id
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id
    print(f"Loaded {type(llm).__name__}: layers={len(lm_layers)}, d={d_llm}, vocab={tc.vocab_size}, eos={eos_id}, pad={pad_id}", flush=True)

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":     generate_thorough_episodes(40, (4, 4),     "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":   generate_thorough_episodes(40, (16, 16),   "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "64C_480t":   generate_thorough_episodes(32, (64, 64),   "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C_1.9k":  generate_thorough_episodes(32, (256, 256), "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
        "512C_4k_1M": generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
    }

    all_texts, train_texts = [], []
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts.extend(all_answers); train_texts.extend(all_answers)
    for ep in train_eps:
        for t in ep.turns:
            all_texts.append(t.text); train_texts.append(t.text)
    for eps in eval_splits.values():
        for ep in eps:
            for t in ep.turns:
                all_texts.append(t.text)

    bank = Gemma4DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    results = {
        "model": args.model,
        "arch": {"layers": len(lm_layers), "d_llm": d_llm, "vocab": tc.vocab_size, "max_pos": tc.max_position_embeddings, "swa": getattr(tc, "sliding_window", None)},
        "stage1_3seed": {"tau_w_0.00": [], "tau_w_0.05": []},
        "stage1_summary": {},
        "stage2_3seed": [],
        "stage2_summary": {},
        "ood": {},
    }

    # 1. Stage-1 3-Seed Write Dead-Zone vs Continuous Sigmoid
    print("\n--- Stage 1: Gemma-4-E2B Write Dead-Zone (tau_w=0.05) vs Continuous Sigmoid (3 Seeds) ---", flush=True)
    reuse_sig = None
    if args.reuse_sigmoid and os.path.exists(args.reuse_sigmoid):
        with open(args.reuse_sigmoid) as f:
            prev = json.load(f)
        if len(prev.get("stage1_3seed", {}).get("tau_w_0.00", [])) == 3:
            reuse_sig = prev["stage1_3seed"]["tau_w_0.00"]
            results["stage1_3seed"]["tau_w_0.00"] = reuse_sig
            print("  [Reusing verified 3-seed tau_w=0.00 Stage-1 results from prior log]", flush=True)

    dz_grus = {}
    for sd in (42, 137, 2026):
        tw_list = ((0.05, "tau_w_0.05"),) if reuse_sig is not None else ((0.00, "tau_w_0.00"), (0.05, "tau_w_0.05"))
        for tw, key in tw_list:
            gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=tw, device=device, steps=2000, seed=sd)
            ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=tw)
            results["stage1_3seed"][key].append({"seed": sd, "splits": ev})
            if tw == 0.05:
                dz_grus[sd] = gru
                results["stage1_gru_params"] = sum(p.numel() for p in gru.parameters())
            else:
                del gru
            _save(args.out, results)

    for key in ("tau_w_0.00", "tau_w_0.05"):
        results["stage1_summary"][key] = {
            sp: {
                "all": _mean_std([r["splits"][sp]["all"] for r in results["stage1_3seed"][key]]),
                "triple_override": _mean_std([r["splits"][sp]["triple_override"] for r in results["stage1_3seed"][key]]),
            }
            for sp in ("4C_30t", "16C_110t", "64C_480t", "256C_1.9k", "512C_4k_1M")
        }
    s1_0 = results["stage1_summary"]["tau_w_0.00"]["512C_4k_1M"]["all"]
    s1_5 = results["stage1_summary"]["tau_w_0.05"]["512C_4k_1M"]["all"]
    print(f"\n  >> [Gemma-4-E2B Stage-1 @ 512C] Sigmoid={s1_0['mean']}±{s1_0['std']}% | DZ-Mem={s1_5['mean']}±{s1_5['std']}%", flush=True)

    # 2. Stage-2 3-Seed Zero-LoRA Mid-Layer Cross-Attn + Margin + KL
    print("\n--- Stage 2: Gemma-4-E2B 0-LoRA Mid-Layer Cross-Attn + Margin + KL (3 Seeds) ---", flush=True)
    keep_s2 = None
    for sd in (42, 137, 2026):
        mp, xa, cs, hks, trs, n_p, tap_lyrs = _train_stage2_gemma4(
            llm, lm_layers, tok, dz_grus[sd], train_eps, bank, d_llm, eos_id, pad_id, device,
            seed=sd + 100, steps=1500, use_read_gate=True, use_kl=True, read_dead_zone=0.10,
        )
        results["stage2_params"] = n_p
        results["stage2_tap_layers"] = tap_lyrs
        sd_row = {"seed": sd, "train_s": trs, "splits": {}}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M"):
            row = _eval_freegen_gemma4(llm, tok, dz_grus[sd], mp, xa, cs, eval_splits[sp], bank, d_llm, eos_id, device, max_eps=25)
            sd_row["splits"][sp] = row
            print(f"  [Gemma-4 S2 seed={sd} {sp:10s}] ALL={row['all']:5.1f}% (ret={row['retention']:.1f} ovr3={row['triple_override']:.1f} trapR={row['trap_resist']:.1f} ftrap={row['fail_trap']:.1f}) | g_mem={row['g_read_mem']:.3f} | ttft={row['ttft_ms']:.1f}ms", flush=True)
        results["stage2_3seed"].append(sd_row)
        if sd == 42:
            keep_s2 = (mp, xa, cs, hks)
        else:
            for h in hks:
                h.remove()
            del mp, xa
        _save(args.out, results)

    results["stage2_summary"] = {
        sp: {m: _mean_std([r["splits"][sp][m] for r in results["stage2_3seed"]]) for m in ("all", "triple_override", "trap_resist", "fail_trap", "ttft_ms")}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M")
    }
    s2_512 = results["stage2_summary"]["512C_4k_1M"]["all"]
    print(f"\n  >> [Gemma-4-E2B Stage-2 @ 512C] ALL={s2_512['mean']}±{s2_512['std']}% | TTFT={results['stage2_summary']['512C_4k_1M']['ttft_ms']['mean']:.1f}ms", flush=True)

    # 3. OOD Non-Regression on Gemma-4-E2B (MMLU-500 + ARC-Challenge-497)
    print("\n--- Stage 3: Gemma-4-E2B OOD Non-Regression (MMLU 500 + ARC-Challenge 497) ---", flush=True)
    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    mp, xa, cs, hks = keep_s2
    sample_ep = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
        s_msk = torch.ones_like(s_ids, dtype=torch.bool)
        s_cmp = torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device)
        m_act, _ = dz_grus[42].run_sequence(s_ids, s_msk, s_cmp, bank.tok_bank, bank.tok_mask)
        act_toks = mp(m_act).view(1, 8, d_llm)

    m_base, m_bp = _eval_mc_plain(llm, tok, None, cs, None, mmlu_rows, device, is_mmlu=True)
    a_base, a_bp = _eval_mc_plain(llm, tok, None, cs, None, arc_rows, device, is_mmlu=False)
    m_dz, m_dp = _eval_mc_plain(llm, tok, xa, cs, act_toks, mmlu_rows, device, is_mmlu=True)
    a_dz, a_dp = _eval_mc_plain(llm, tok, xa, cs, act_toks, arc_rows, device, is_mmlu=False)
    for h in hks:
        h.remove()
    del mp, xa

    # Static XAttn baseline (no read gate, no KL) on Gemma-4-E2B
    st_mp, st_xa, st_cs, st_hks, *_ = _train_stage2_gemma4(
        llm, lm_layers, tok, dz_grus[42], train_eps, bank, d_llm, eos_id, pad_id, device,
        seed=142, steps=850, use_read_gate=False, use_kl=False,
    )
    with torch.no_grad():
        st_toks = st_mp(m_act).view(1, 8, d_llm)
    m_st, _ = _eval_mc_plain(llm, tok, st_xa, st_cs, st_toks, mmlu_rows, device, is_mmlu=True)
    a_st, _ = _eval_mc_plain(llm, tok, st_xa, st_cs, st_toks, arc_rows, device, is_mmlu=False)
    for h in st_hks:
        h.remove()

    results["ood"] = {
        "mmlu_500": {
            "base": m_base,
            "static_xattn": m_st,
            "dzmem": {**m_dz, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(m_bp, m_dp)) / len(m_bp), 2)},
        },
        "arc_497": {
            "base": a_base,
            "static_xattn": a_st,
            "dzmem": {**a_dz, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(a_bp, a_dp)) / len(a_bp), 2)},
        },
    }
    print(
        f"  [Gemma-4-E2B OOD] MMLU: Base={m_base['acc']:.2f}% | Static={m_st['acc']:.2f}% | DZ-Mem={m_dz['acc']:.2f}% (agr={results['ood']['mmlu_500']['dzmem']['exact_agree_base']}%, g={m_dz['g_read_mean']:.5f}, g_last={m_dz['g_read_last']:.5f})\n"
        f"                    ARC-C: Base={a_base['acc']:.2f}% | Static={a_st['acc']:.2f}% | DZ-Mem={a_dz['acc']:.2f}% (agr={results['ood']['arc_497']['dzmem']['exact_agree_base']}%, g={a_dz['g_read_mean']:.5f}, g_last={a_dz['g_read_last']:.5f})",
        flush=True,
    )
    _save(args.out, results)
    print(f"\n=== Phase 28 Gemma-4-E2B COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
