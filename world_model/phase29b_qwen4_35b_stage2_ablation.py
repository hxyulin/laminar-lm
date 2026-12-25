"""
Phase 29B: Closing the Qwen4-35B-A3B Stage-2 Readout Gap — Stream-Aware Zero-LoRA vs. Low-Rank (r=8) Upper-Layer LoRA.

Diagnoses why initial 3-tap (L31/34/37, 1,500-step, mean-stream) Zero-LoRA on Qwen4-35B-A3B
achieved 63.6% (16C) / 48.9% (512C) despite 99.3% / 81.3% Stage-1 probe accuracy, and directly
compares two lightweight upper-layer adapters over 100% frozen 35B weights & 256 MoE experts:
  1. Stream-Aware Zero-LoRA (`L30/33/36/38`, learned per-mHC-stream weights w_in/w_out in R^4,
     n_mem_tokens=16, 3,000 steps, symmetric read-gating tau_r=0.15) — 0 base weights modified.
  2. Low-Rank r=8 Upper-Layer LoRA (`r=8` on L30..39 attention/GDN q/k/v/o projections, ~4M
     LoRA params, + Stream-Aware Cross-Attn at L30/33/36/38, 3,000 steps, forward KL + read-gate)
     — directly tests whether a small rank-8 LoRA boosts free-gen recall or risks OOD drift.

Evaluates both on exact 40-layer greedy generation (4C / 16C / 512C / 1,024C) AND full 997-item
OOD non-regression (MMLU-500 + ARC-Challenge-497, exact base agreement).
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
from transformers import AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    Q_PROMPTS_TRAIN,
    ThoroughEpisode,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase26_tmlr_rigor_suite import _load_mmlu_subset, _precompute_mems
from world_model.phase27_margin_and_ablations import MarginQueryGatedCrossAttn, _load_arc_challenge
from world_model.phase28b_symmetric_readgate_probe import ALL_GENERAL_PROMPTS
from world_model.phase29_qwen4_35b_moe_dzmem import (
    MODEL_DIR,
    Qwen4DualTapBank,
    Qwen4Streamer,
    _eval_mc_cached_h29,
    _eval_stage2_qwen4_exact_40L,
    _mean_std,
    _run_top_layers,
    _save,
)


class StreamAwareMHCCrossAttn(nn.Module):
    """
    mHC-stream-aware cross-attention for Qwen4-35B-A3B (hc_count=4):
    - Reads a learned convex combination across the 4 mHC streams (`softmax(w_in)`),
    - Computes gated cross-attention over memory tokens,
    - Injects back into all 4 streams with learned per-stream scales `w_out` (initialized to 1.0).
    """
    def __init__(self, inner_xattn: nn.Module, d_model: int = 2048, hc_count: int = 4):
        super().__init__()
        self.inner = inner_xattn
        self.d_model = d_model
        self.hc_count = hc_count
        self.w_in = nn.Parameter(torch.zeros(hc_count))
        self.w_out = nn.Parameter(torch.ones(hc_count))

    @property
    def last_gate_tensor(self):
        return getattr(self.inner, "last_gate_tensor", None)

    @property
    def last_gate_mean(self) -> float:
        return getattr(self.inner, "last_gate_mean", 0.0)

    def forward(self, h_mhc: torch.Tensor, mem_toks: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = h_mhc.shape
        hs = h_mhc.view(bsz, seqlen, self.hc_count, self.d_model)
        win = torch.softmax(self.w_in, dim=0).to(hs.dtype).view(1, 1, self.hc_count, 1)
        h_in = (hs * win).sum(dim=2)
        h_upd = self.inner(h_in, mem_toks)
        delta = (h_upd - h_in).to(h_mhc.dtype)
        wout = self.w_out.to(h_mhc.dtype).view(1, 1, self.hc_count, 1)
        return h_mhc + (delta.unsqueeze(2) * wout).reshape(bsz, seqlen, self.hc_count * self.d_model)


class LowRankLinearAdapter(nn.Module):
    """Wraps a frozen nn.Linear with a low-rank residual adapter (rank r, zero-init B)."""
    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.randn(rank, base_linear.in_features, dtype=torch.float32) * (1.0 / math.sqrt(base_linear.in_features)))
        self.lora_b = nn.Parameter(torch.zeros(base_linear.out_features, rank, dtype=torch.float32))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        # Compute LoRA in fp32 for stability, cast back to out.dtype
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def attach_upper_lora(top_layers: nn.ModuleList, rank: int = 8) -> Tuple[List[LowRankLinearAdapter], List[Tuple[nn.Module, str, nn.Linear]]]:
    """Attach rank-r LoRA to attention/GDN linear projections in L30..39 (NEVER MoE experts/routers!)."""
    target_names = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj_qkv", "in_proj_z"}
    adapters: List[LowRankLinearAdapter] = []
    originals: List[Tuple[nn.Module, str, nn.Linear]] = []
    for layer in top_layers:
        for mod_name, mod in layer.named_modules():
            if "mlp" in mod_name or "expert" in mod_name or "gate" in mod_name:
                continue
            for child_name, child in list(mod.named_children()):
                if child_name in target_names and isinstance(child, nn.Linear):
                    originals.append((mod, child_name, child))
                    ad = LowRankLinearAdapter(child, rank=rank, alpha=2.0 * rank).to(child.weight.device)
                    setattr(mod, child_name, ad)
                    adapters.append(ad)
    return adapters, originals


def detach_upper_lora(originals: List[Tuple[nn.Module, str, nn.Linear]]) -> None:
    for parent, attr, orig_lin in originals:
        setattr(parent, attr, orig_lin)


def train_stage2_variant(
    streamer: Qwen4Streamer,
    top_layers: nn.ModuleList,
    gru,
    train_eps: List[ThoroughEpisode],
    bank: Qwen4DualTapBank,
    mem_cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    gen_cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    gen_base_probs: List[torch.Tensor],
    device: torch.device,
    tap_offsets: Dict[int, int],
    n_mem_tokens: int = 16,
    use_lora: bool = False,
    lora_rank: int = 8,
    read_dead_zone: float = 0.15,
    steps: int = 3000,
    seed: int = 142,
):
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()
    d_llm = streamer.d_model
    torch.manual_seed(seed)
    rng = random.Random(seed)

    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_mem_tokens * d_llm)).to(device)
    xattns = nn.ModuleList([
        StreamAwareMHCCrossAttn(MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=read_dead_zone), d_llm, streamer.hc_count)
        for _ in tap_offsets
    ]).to(device)

    lora_adapters, lora_originals = ([], [])
    if use_lora:
        lora_adapters, lora_originals = attach_upper_lora(top_layers, rank=lora_rank)

    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }

    xattn_params = list(mem_proj.parameters()) + list(xattns.parameters())
    lora_params = [p for ad in lora_adapters for p in (ad.lora_a, ad.lora_b)]
    n_xattn_params = sum(p.numel() for p in xattn_params)
    n_lora_params = sum(p.numel() for p in lora_params)

    param_groups = [{"params": xattn_params, "lr": 1.5e-3}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": 3e-4})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    t0 = time.perf_counter()

    # Up-weight multi-token `trap` queries slightly (2x sampling weight) so multi-token commands converge cleanly!
    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        cur_dz = read_dead_zone * min(1.0, max(0.0, (step - 200) / 400.0))
        for x in xattns:
            x.inner.cur_dead_zone = cur_dz

        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]

        hs_b, ams_b, lbls_b, qls_b = [], [], [], []
        for ei in idxs:
            qs = train_eps[ei].queries
            # Slight extra coverage for multi-token trap slot
            weights = [1.8 if q.slot_key == "trap" else 1.0 for q in qs]
            q = rng.choices(qs, weights=weights, k=1)[0]
            p_txt = rng.choice(paraphrases[q.slot_key])
            h_s, am_s, ids_s, ql = mem_cache[(p_txt, q.answer)]
            hs_b.append(h_s); ams_b.append(am_s); lbls_b.append(ids_s); qls_b.append(ql)

        max_l = max(x.size(0) for x in hs_b)
        h_pad = torch.zeros(8, max_l, streamer.hc_count * d_llm, dtype=torch.bfloat16, device=device)
        am_pad = torch.zeros(8, max_l, dtype=torch.long, device=device)
        lbl_pad = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        m_ans = torch.zeros(8, max_l, dtype=torch.bool, device=device)
        for bi, (h_s, am_s, ids_s, ql) in enumerate(zip(hs_b, ams_b, lbls_b, qls_b)):
            L = h_s.size(0)
            h_pad[bi, :L] = h_s.to(device)
            am_pad[bi, :L] = am_s.to(device)
            lbl_pad[bi, ql:L] = ids_s[ql:L].to(device)
            m_ans[bi, ql - 1 : L - 1] = True

        mem_toks = mem_proj(m_batch).view(8, n_mem_tokens, d_llm)
        logits = _run_top_layers(h_pad, am_pad, top_layers, streamer, xattns, tap_offsets, mem_toks)
        loss_mem = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), lbl_pad[:, 1:].reshape(-1), ignore_index=-100)
        g_mem_ans = sum(x.last_gate_tensor.squeeze(-1)[m_ans].mean() for x in xattns) / len(xattns)
        total_loss = loss_mem + 0.25 * F.relu(0.65 - g_mem_ans)

        if step % 2 == 0:
            g_idxs = rng.sample(range(len(gen_cache)), k=4)
            g_hs = [gen_cache[gi][0] for gi in g_idxs]
            g_ams = [gen_cache[gi][1] for gi in g_idxs]
            g_qls = [gen_cache[gi][3] for gi in g_idxs]
            max_gl = max(x.size(0) for x in g_hs)
            gh_pad = torch.zeros(4, max_gl, streamer.hc_count * d_llm, dtype=torch.bfloat16, device=device)
            gam_pad = torch.zeros(4, max_gl, dtype=torch.long, device=device)
            ans_mask = torch.zeros(4, max_gl, dtype=torch.bool, device=device)
            dec_mask = torch.zeros(4, max_gl, dtype=torch.bool, device=device)
            for bi, (h_s, am_s, ql) in enumerate(zip(g_hs, g_ams, g_qls)):
                L = h_s.size(0)
                gh_pad[bi, :L] = h_s.to(device)
                gam_pad[bi, :L] = am_s.to(device)
                ans_mask[bi, ql - 1 : L - 1] = True
                dec_mask[bi, ql - 1] = True

            g_logits = _run_top_layers(gh_pad, gam_pad, top_layers, streamer, xattns, tap_offsets, mem_toks[:4])
            bp_cat = torch.cat([gen_base_probs[gi] for gi in g_idxs], dim=0).to(device)
            kl_loss = F.kl_div(F.log_softmax(g_logits[ans_mask].float(), dim=-1), bp_cat, reduction="batchmean")
            g_mask = gam_pad.float()
            g_all = sum((x.last_gate_tensor.squeeze(-1) * g_mask).sum() / g_mask.sum().clamp_min(1.0) for x in xattns) / len(xattns)
            g_dec = sum(x.last_gate_tensor.squeeze(-1)[dec_mask].mean() for x in xattns) / len(xattns)
            g_ans = sum(x.last_gate_tensor.squeeze(-1)[ans_mask].mean() for x in xattns) / len(xattns)
            total_loss = total_loss + (2.0 if use_lora else 1.0) * kl_loss + 0.30 * g_all + 0.60 * g_ans + 0.80 * g_dec

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(xattn_params + lora_params, 1.0)
        frac = step / float(steps)
        decay = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = 1.5e-3 * decay
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = 3e-4 * decay
        opt.step()

    mem_proj.eval(); xattns.eval()
    return mem_proj, xattns, lora_originals, round(time.perf_counter() - t0, 1), n_xattn_params, n_lora_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--out", default="logs/phase29b_qwen4_35b_stage2_ablation.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Phase 29B: Qwen4-35B-A3B Stage-2 Stream-Aware Zero-LoRA vs. r=8 Upper-Layer LoRA ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    streamer = Qwen4Streamer(args.model_dir, device)

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":      generate_thorough_episodes(40, (4, 4),       "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":    generate_thorough_episodes(40, (16, 16),     "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "512C_4k_1M":  generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C_8k_2M": generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    bank = Qwen4DualTapBank(streamer.d_model, device, max_tokens=56)
    bank.build(streamer, tok, all_texts, train_texts, batch_size=64)

    # Train 3-seed Stage-1 GRUs (tau_w=0.05) — takes ~3.5 min total
    dz_grus = {}
    for sd in (42, 137, 2026):
        gru, *_ = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=sd)
        dz_grus[sd] = gru

    # Precompute frozen h_29 once
    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }
    mem_pairs = [(p_txt, ans) for sk, ps in paraphrases.items() for p_txt in ps for ans in (SLOTS_SPEC[sk] if sk in SLOTS_SPEC else [t[0] for t in FAILURE_TRAPS])]
    mem_seqs_raw, mem_qls = [], []
    for p_txt, ans in mem_pairs:
        q_ids = tok.encode(f"Question: {p_txt}\nAnswer:", add_special_tokens=True)
        a_ids = tok.encode(" " + ans, add_special_tokens=False) + [eos_id]
        mem_seqs_raw.append(q_ids + a_ids); mem_qls.append(len(q_ids))
    gen_seqs_raw, gen_qls = [], []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        q_ids = tok.encode(f"Question: {q_txt}\nAnswer:", add_special_tokens=True)
        a_ids = tok.encode(" " + a_txt, add_special_tokens=False) + [eos_id]
        gen_seqs_raw.append(q_ids + a_ids); gen_qls.append(len(q_ids))

    def _pack_right(seqs, bsz=32):
        ib, ab = [], []
        for s in range(0, len(seqs), bsz):
            ch = seqs[s : s + bsz]
            ml = max(len(x) for x in ch)
            ids = torch.full((len(ch), ml), pad_id, dtype=torch.long)
            am = torch.zeros((len(ch), ml), dtype=torch.long)
            for bi, x in enumerate(ch):
                ids[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
                am[bi, : len(x)] = 1
            ib.append(ids); ab.append(am)
        return ib, ab

    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    orig_side = tok.padding_side
    tok.padding_side = "left"

    def _pack_mc(rows, is_mmlu, bsz=16):
        prompts, golds = [], []
        for row in rows:
            ch = row["choices"]
            p = (
                f"The following is a multiple choice question about {row.get('subject', 'general knowledge')}.\nQuestion: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
                if is_mmlu
                else f"Science Question: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            )
            prompts.append(p); golds.append(int(row["answer"]))
        ib, ab = [], []
        for s in range(0, len(prompts), bsz):
            enc = tok(prompts[s : s + bsz], return_tensors="pt", padding=True, truncation=True, max_length=384)
            ib.append(enc["input_ids"]); ab.append(enc["attention_mask"])
        return ib, ab, golds

    mem_ib, mem_ab = _pack_right(mem_seqs_raw, 32)
    gen_ib, gen_ab = _pack_right(gen_seqs_raw, 16)
    mmlu_ib, mmlu_ab, mmlu_golds = _pack_mc(mmlu_rows, True, 16)
    arc_ib, arc_ab, arc_golds = _pack_mc(arc_rows, False, 16)
    tok.padding_side = orig_side

    all_h29, _ = streamer.stream_prefix_layers(mem_ib + gen_ib + mmlu_ib + arc_ib, mem_ab + gen_ab + mmlu_ab + arc_ab, stop_after_layer=29)
    c0, c1, c2 = len(mem_ib), len(mem_ib) + len(gen_ib), len(mem_ib) + len(gen_ib) + len(mmlu_ib)
    mem_h29_bs, gen_h29_bs, mmlu_h29_bs, arc_h29_bs = all_h29[:c0], all_h29[c0:c1], all_h29[c1:c2], all_h29[c2:]

    mem_cache = {}
    ptr = 0
    for h_c, am_c, ids_c in zip(mem_h29_bs, mem_ab, mem_ib):
        for bi in range(h_c.size(0)):
            L = int(am_c[bi].sum().item())
            mem_cache[mem_pairs[ptr]] = (h_c[bi, :L].clone(), am_c[bi, :L].clone(), ids_c[bi, :L].clone(), mem_qls[ptr])
            ptr += 1
    gen_cache = []
    ptr = 0
    for h_c, am_c, ids_c in zip(gen_h29_bs, gen_ab, gen_ib):
        for bi in range(h_c.size(0)):
            L = int(am_c[bi].sum().item())
            gen_cache.append((h_c[bi, :L].clone(), am_c[bi, :L].clone(), ids_c[bi, :L].clone(), gen_qls[ptr]))
            ptr += 1

    top_layers = nn.ModuleList([streamer.load_layer(li) for li in range(30, 40)])
    tap_offsets = {0: 0, 3: 1, 6: 2, 8: 3}  # L30, L33, L36, L38 (4 stream-aware taps!)
    choice_ids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]

    gen_base_probs = []
    with torch.no_grad():
        for h_g, am_g, ids_g, ql in gen_cache:
            lg = _run_top_layers(h_g.unsqueeze(0).to(device), am_g.unsqueeze(0).to(device), top_layers, streamer, None, tap_offsets, None)
            gen_base_probs.append(F.softmax(lg[0, ql - 1 : len(ids_g) - 1].float(), dim=-1).cpu())

    m_base, m_bp = _eval_mc_cached_h29(streamer, top_layers, None, tap_offsets, None, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_base, a_bp = _eval_mc_cached_h29(streamer, top_layers, None, tap_offsets, None, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)

    sample_ep = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
        m_act42, _ = dz_grus[42].run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)

    results = {"model": "Qwen/Qwen4-35B-A3B", "tap_layers": [30, 33, 36, 38], "ood_base": {"mmlu_500": m_base, "arc_497": a_base}, "variants": {}}

    for vname, use_lora, seeds in [
        ("stream_aware_zero_lora_4tap_3k", False, (42, 137, 2026)),
        ("stream_aware_plus_lora_r8_3k",   True,  (42, 137, 2026)),
    ]:
        print(f"\n--- Variant: {vname} (use_lora={use_lora}) ---", flush=True)
        seed_rows = []
        ood_row = None
        for sd in seeds:
            mp, xa, lora_orig, trs, nx, nl = train_stage2_variant(
                streamer, top_layers, dz_grus[sd], train_eps, bank, mem_cache, gen_cache, gen_base_probs, device,
                tap_offsets=tap_offsets, n_mem_tokens=16, use_lora=use_lora, lora_rank=8,
                read_dead_zone=0.15, steps=3000, seed=sd + 200,
            )
            row_s = {"seed": sd, "train_s": trs, "xattn_params": nx, "lora_params": nl, "splits": {}}
            for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M"):
                ev = _eval_stage2_qwen4_exact_40L(
                    streamer, top_layers, tok, dz_grus[sd], mp, xa, tap_offsets, eval_splits[sp], bank, eos_id, pad_id, device,
                    n_mem_tokens=16, max_eps=20, max_new_tokens=12,
                )
                row_s["splits"][sp] = ev
                print(f"  [{vname} sd={sd} {sp:11s}] ALL={ev['all']:5.1f}% (ret={ev['retention']:.1f} ovr3={ev['triple_override']:.1f} trapR={ev['trap_resist']:.1f} ftrap={ev['fail_trap']:.1f}) | g_last={ev['g_read_last']:.3f}", flush=True)
            if sd == 42:
                with torch.no_grad():
                    act_toks = mp(m_act42).view(1, 16, streamer.d_model)
                m_dz, m_dp = _eval_mc_cached_h29(streamer, top_layers, xa, tap_offsets, act_toks, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
                a_dz, a_dp = _eval_mc_cached_h29(streamer, top_layers, xa, tap_offsets, act_toks, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)
                ood_row = {
                    "mmlu_500": {**m_dz, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(m_bp, m_dp)) / len(m_bp), 2)},
                    "arc_497":  {**a_dz, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(a_bp, a_dp)) / len(a_bp), 2)},
                }
                print(
                    f"  [{vname} OOD] MMLU={m_dz['acc']:.2f}% (agr={ood_row['mmlu_500']['exact_agree_base']}%, g={m_dz['g_read_last']:.5f}) | "
                    f"ARC-C={a_dz['acc']:.2f}% (agr={ood_row['arc_497']['exact_agree_base']}%, g={a_dz['g_read_last']:.5f})",
                    flush=True,
                )
            if use_lora:
                detach_upper_lora(lora_orig)
            del mp, xa
            seed_rows.append(row_s)

        results["variants"][vname] = {
            "xattn_params": seed_rows[0]["xattn_params"],
            "lora_params": seed_rows[0]["lora_params"],
            "seeds": seed_rows,
            "summary": {
                sp: {m: _mean_std([r["splits"][sp][m] for r in seed_rows]) for m in ("all", "triple_override", "trap_resist", "fail_trap")}
                for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M")
            },
            "ood": ood_row,
        }
        _save(args.out, results)

    print(f"\n=== Phase 29B COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
