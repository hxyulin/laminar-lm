"""
Phase 40: Qwen4-35B-A3B Missing OOD Bars (Static XAttn + Active-Seed Sim. LoRA).

Fills the two missing OOD evaluations on Qwen4-35B-A3B:
  1. Static 4-tap Stream-Aware Cross-Attention (NO query read gate, NO KL preservation) ->
     evaluates MMLU-500 & ARC-C-497 with active 512C memory attached (completes Fig. 2b!).
  2. Active-gate seed (`seed=137`, non-collapsed) for Simultaneous r=8 LoRA ->
     evaluates MMLU-500 & ARC-C-497 so Table 7 reports active-gate OOD for Sim. LoRA.
"""

from __future__ import annotations

import argparse
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    Q_PROMPTS_TRAIN,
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
    _run_top_layers,
    _save,
)
from world_model.phase29b_qwen4_35b_stage2_ablation import (
    StreamAwareMHCCrossAttn,
    detach_upper_lora,
    train_stage2_variant,
)


class StaticStreamCrossAttn(nn.Module):
    """Static-gate (no query read gate) mHC-stream-aware cross-attention for OOD collapse baseline."""
    def __init__(self, d_model: int = 2048, d_bottleneck: int = 512, n_heads: int = 8, hc_count: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_b = d_bottleneck
        self.n_heads = n_heads
        self.hd = d_bottleneck // n_heads
        self.hc_count = hc_count
        self.w_in = nn.Parameter(torch.zeros(hc_count))
        self.w_out = nn.Parameter(torch.ones(hc_count))
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_bottleneck, bias=False)
        self.k_proj = nn.Linear(d_model, d_bottleneck, bias=False)
        self.v_proj = nn.Linear(d_model, d_bottleneck, bias=False)
        self.o_proj = nn.Linear(d_bottleneck, d_model, bias=False)
        nn.init.zeros_(self.o_proj.weight)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        self.last_gate_mean = 1.0
        self.last_gate_tensor = None

    def forward(self, h_mhc: torch.Tensor, mem_toks: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = h_mhc.shape
        hs = h_mhc.view(bsz, seqlen, self.hc_count, self.d_model)
        win = torch.softmax(self.w_in, dim=0).to(hs.dtype).view(1, 1, self.hc_count, 1)
        h_in = (hs * win).sum(dim=2)

        q = self.q_proj(self.ln_q(h_in.float())).view(bsz, seqlen, self.n_heads, self.hd).transpose(1, 2)
        m = self.ln_kv(mem_toks.float())
        if m.size(0) == 1 and bsz > 1:
            m = m.expand(bsz, -1, -1)
        k = self.k_proj(m).view(bsz, -1, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(m).view(bsz, -1, self.n_heads, self.hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(bsz, seqlen, self.d_b)
        delta = (torch.tanh(self.alpha) * self.o_proj(attn)).to(h_mhc.dtype)
        wout = self.w_out.to(h_mhc.dtype).view(1, 1, self.hc_count, 1)
        return h_mhc + (delta.unsqueeze(2) * wout).reshape(bsz, seqlen, self.hc_count * self.d_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--out", default="logs/phase40_qwen4_35b_missing_ood.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Phase 40: Qwen4-35B-A3B Static XAttn & Active-Seed Sim. LoRA OOD ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    streamer = Qwen4Streamer(args.model_dir, device)

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    e512 = generate_thorough_episodes(4, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True)
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for ep in e512 for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    bank = Qwen4DualTapBank(streamer.d_model, device, max_tokens=56)
    bank.build(streamer, tok, all_texts, train_texts, batch_size=64)

    gru42, *_ = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=42)
    gru137, *_ = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=137)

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
    tap_offsets = {0: 0, 3: 1, 6: 2, 8: 3}
    choice_ids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]

    gen_base_probs = []
    with torch.no_grad():
        for h_g, am_g, ids_g, ql in gen_cache:
            lg = _run_top_layers(h_g.unsqueeze(0).to(device), am_g.unsqueeze(0).to(device), top_layers, streamer, None, tap_offsets, None)
            gen_base_probs.append(F.softmax(lg[0, ql - 1 : len(ids_g) - 1].float(), dim=-1).cpu())

    m_base, m_bp = _eval_mc_cached_h29(streamer, top_layers, None, tap_offsets, None, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_base, a_bp = _eval_mc_cached_h29(streamer, top_layers, None, tap_offsets, None, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)

    ep0 = e512[0]
    s_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep0.turns]], dtype=torch.long, device=device)
    with torch.no_grad():
        m_act42, _ = gru42.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
        m_act137, _ = gru137.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)

    # 1. Static XAttn (no read gate, no KL; 1,500 steps)
    print("\n--- 1. Static XAttn (no read gate, no KL) on Qwen4-35B-A3B ---", flush=True)
    d_llm = streamer.d_model
    torch.manual_seed(242)
    rng = random.Random(242)
    train_mems42 = _precompute_mems(gru42, train_eps, bank, device)
    mp_st = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 16 * d_llm)).to(device)
    xa_st = nn.ModuleList([StaticStreamCrossAttn(d_llm, 512, 8, streamer.hc_count) for _ in tap_offsets]).to(device)
    opt = torch.optim.AdamW(list(mp_st.parameters()) + list(xa_st.parameters()), lr=1.5e-3, weight_decay=0.01)
    for step in range(1, 1501):
        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems42[idxs]
        hs_b, ams_b, lbls_b = [], [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            h_s, am_s, ids_s, ql = mem_cache[(rng.choice(paraphrases[q.slot_key]), q.answer)]
            hs_b.append(h_s); ams_b.append(am_s); lbls_b.append((ids_s, ql))
        max_l = max(x.size(0) for x in hs_b)
        h_pad = torch.zeros(8, max_l, streamer.hc_count * d_llm, dtype=torch.bfloat16, device=device)
        am_pad = torch.zeros(8, max_l, dtype=torch.long, device=device)
        lbl_pad = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        for bi, (h_s, am_s, (ids_s, ql)) in enumerate(zip(hs_b, ams_b, lbls_b)):
            L = h_s.size(0)
            h_pad[bi, :L] = h_s.to(device); am_pad[bi, :L] = am_s.to(device); lbl_pad[bi, ql:L] = ids_s[ql:L].to(device)
        logits = _run_top_layers(h_pad, am_pad, top_layers, streamer, xa_st, tap_offsets, mp_st(m_batch).view(8, 16, d_llm))
        loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), lbl_pad[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(mp_st.parameters()) + list(xa_st.parameters()), 1.0)
        opt.step()

    mp_st.eval(); xa_st.eval()
    with torch.no_grad():
        act_st = mp_st(m_act42).view(1, 16, d_llm)
    m_st, m_stp = _eval_mc_cached_h29(streamer, top_layers, xa_st, tap_offsets, act_st, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_st, a_stp = _eval_mc_cached_h29(streamer, top_layers, xa_st, tap_offsets, act_st, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)
    static_ood = {
        "mmlu_500": {**m_st, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(m_bp, m_stp)) / len(m_bp), 2)},
        "arc_497":  {**a_st, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(a_bp, a_stp)) / len(a_bp), 2)},
    }
    print(
        f"  [35B Static XAttn OOD] MMLU={m_st['acc']:.2f}% (agr={static_ood['mmlu_500']['exact_agree_base']}%) | "
        f"ARC-C={a_st['acc']:.2f}% (agr={static_ood['arc_497']['exact_agree_base']}%)",
        flush=True,
    )
    del mp_st, xa_st

    # 2. Active-gate seed (seed=137) for Sim. r=8 LoRA
    print("\n--- 2. Active-Gate Seed (seed=137) Sim. r=8 LoRA OOD on Qwen4-35B-A3B ---", flush=True)
    mp_l, xa_l, lora_orig, trs, _, _ = train_stage2_variant(
        streamer, top_layers, gru137, train_eps, bank, mem_cache, gen_cache, gen_base_probs, device,
        tap_offsets=tap_offsets, n_mem_tokens=16, use_lora=True, lora_rank=8,
        read_dead_zone=0.15, steps=3000, seed=137 + 200,
    )
    with torch.no_grad():
        act_l = mp_l(m_act137).view(1, 16, d_llm)
    m_l, m_lp = _eval_mc_cached_h29(streamer, top_layers, xa_l, tap_offsets, act_l, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_l, a_lp = _eval_mc_cached_h29(streamer, top_layers, xa_l, tap_offsets, act_l, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)
    sim_lora_ood = {
        "seed": 137,
        "mmlu_500": {**m_l, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(m_bp, m_lp)) / len(m_bp), 2)},
        "arc_497":  {**a_l, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(a_bp, a_lp)) / len(a_bp), 2)},
    }
    print(
        f"  [35B Sim LoRA sd=137 OOD] MMLU={m_l['acc']:.2f}% (agr={sim_lora_ood['mmlu_500']['exact_agree_base']}%, g={m_l['g_read_last']:.5f}) | "
        f"ARC-C={a_l['acc']:.2f}% (agr={sim_lora_ood['arc_497']['exact_agree_base']}%, g={a_l['g_read_last']:.5f})",
        flush=True,
    )
    detach_upper_lora(lora_orig)

    out = {
        "model": "Qwen/Qwen4-35B-A3B",
        "ood_base": {"mmlu_500": m_base, "arc_497": a_base},
        "static_xattn_ood_seed42": static_ood,
        "sim_lora_active_ood_seed137": sim_lora_ood,
    }
    _save(args.out, out)
    print(f"\n=== Phase 40 COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
