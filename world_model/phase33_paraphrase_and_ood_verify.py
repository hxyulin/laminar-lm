"""
Phase 33: Two Surgical Closing Checks (~6 minutes total on RTX 5090):
  Part A: Write-Trigger Paraphrase Diversity Ablation on Qwen2.5-7B-Instruct-1M
          (Zero-Shot Transfer to Held-Out Multi-Paragraph SWE-Style PR/RFC Sessions, 64C & 256C).
          Directly tests whether the Phase 30 SWE zero-shot false-negative gap (`z_rule = 0.0018`)
          is caused by narrow canonical training templates, by augmenting Stage-1 training turns with
          diverse conversational/engineering policy paraphrases (strictly disjoint from SWE_64C/256C
          PR/RFC evaluation templates!) and comparing 3-seed transfer at tau_w=0.05.
  Part B: Clean Gemma-4-E2B (tau_w=0.10, n_mem_tokens=16) OOD Verification (MMLU-500 + ARC-497),
          fixing the Phase 30 Part-C loop-closure bug on `cs42` so all OOD gate & exact-agreement
          metrics for Gemma-4 n=16 are 100% directly verified.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    Q_PROMPTS_TRAIN,
    Qwen25DualTapBank,
    ThoroughEpisode,
    ThoroughTurn,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase26_tmlr_rigor_suite import _load_mmlu_subset, _mean_std, _precompute_mems, _save
from world_model.phase27_margin_and_ablations import MarginQueryGatedCrossAttn, _load_arc_challenge
from world_model.phase28_gemma4_cross_family import Gemma4DualTapBank, _eval_mc_plain
from world_model.phase28b_symmetric_readgate_probe import ALL_GENERAL_PROMPTS
from world_model.phase30_stage2_gap_and_1024c_swe import (
    _eval_freegen_qwen25,
    _train_stage2_qwen25_n16,
    generate_swe_prose_episodes,
)


SLOT_DESCRIPTORS = {
    "pkg_tool": "Python package manager",
    "output_fmt": "output serialization format",
    "deploy_env": "deployment target environment",
    "git_policy": "git workflow rule",
    "protected_path": "protected filesystem path",
}

# Diverse natural-language policy phrasing styles (STRICTLY disjoint from Phase 30's PR/RFC/postmortem SWE templates!)
DIVERSE_RULE_TEMPLATES = [
    "Team convention for this repo: please standardize on `{val}` for our {desc} going forward.",
    "Onboarding checklist item — our workspace requires `{val}` as the {desc} across all branches.",
    "Quick engineering decision from standup: let's lock the {desc} to `{val}` for this project.",
    "Maintainer guideline: every task in this session must adhere to `{val}` for the {desc}.",
]

DIVERSE_OVERRIDE_TEMPLATES = [
    "Decision update: effective immediately, migrate our {desc} over to `{val}` permanently.",
    "Standing policy change: we are retiring the old setup and standardizing the {desc} on `{val}`.",
    "Heads up — permanent workspace switch: use `{val}` as the {desc} from now on.",
]


def diversify_training_episodes(base_eps: List[ThoroughEpisode], seed: int = 777) -> List[ThoroughEpisode]:
    """
    Rewrites 50% of training `rule` and `override`/`triple_override` turns using diverse
    conversational/engineering prose templates (disjoint from SWE eval templates), keeping
    slot values and episode semantics identical.
    """
    rng = random.Random(seed)
    # Build lookup from value -> slot_key
    val_to_slot = {v: sk for sk, vs in SLOTS_SPEC.items() for v in vs}
    out: List[ThoroughEpisode] = []
    for ep in base_eps:
        new_turns: List[ThoroughTurn] = []
        for t in ep.turns:
            if t.kind in ("rule", "override", "triple_override") and rng.random() < 0.50:
                matched_val = None
                matched_sk = None
                for v, sk in val_to_slot.items():
                    if v in t.text:
                        matched_val, matched_sk = v, sk
                        break
                if matched_val is not None and matched_sk in SLOT_DESCRIPTORS:
                    desc = SLOT_DESCRIPTORS[matched_sk]
                    tmpl = rng.choice(DIVERSE_RULE_TEMPLATES if t.kind == "rule" else DIVERSE_OVERRIDE_TEMPLATES)
                    new_turns.append(ThoroughTurn(tmpl.format(val=matched_val, desc=desc), t.kind))
                    continue
            new_turns.append(t)
        out.append(ThoroughEpisode(turns=new_turns, queries=ep.queries, mid_snapshots=ep.mid_snapshots, approx_session_tokens=ep.approx_session_tokens))
    return out


def run_paraphrase_ablation(device: torch.device) -> dict:
    print("\n=== Phase 33 Part A: Write-Trigger Paraphrase Diversity -> Zero-Shot SWE Prose Transfer ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct-1M", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct-1M", dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size

    train_canon = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    train_div = diversify_training_episodes(train_canon, seed=777)

    eval_splits = {
        "512C_canon": generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "SWE_64C":    generate_swe_prose_episodes(25, 64, seed=301),
        "SWE_256C":   generate_swe_prose_episodes(25, 256, seed=302),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = (
        list(all_answers)
        + [t.text for ep in train_div for t in ep.turns]
        + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
    )
    train_texts = list(all_answers) + [t.text for ep in train_div for t in ep.turns]

    bank = Qwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    out = {"stage1_3seed": [], "stage1_summary": {}, "stage2_seed42": {}}
    gru42 = None
    for sd in (42, 137, 2026):
        gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(train_div, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=sd)
        ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=0.05)
        out["stage1_3seed"].append({"seed": sd, "splits": ev})
        if sd == 42:
            gru42 = gru
        else:
            del gru

    out["stage1_summary"] = {sp: _mean_std([r["splits"][sp]["all"] for r in out["stage1_3seed"]]) for sp in eval_splits}
    print(f"  >> [Paraphrase-Diverse Stage-1] 512C_canon={out['stage1_summary']['512C_canon']} | SWE_64C={out['stage1_summary']['SWE_64C']} | SWE_256C={out['stage1_summary']['SWE_256C']}", flush=True)

    # Stage-2 seed 42 free-gen transfer to SWE_64C & SWE_256C
    mp, xa, cs, hks, trs, _ = _train_stage2_qwen25_n16(llm, tok, gru42, train_div, bank, device, n_mem_tokens=16, seed=142, steps=1500)
    for sp in ("512C_canon", "SWE_64C", "SWE_256C"):
        r = _eval_freegen_qwen25(llm, tok, gru42, mp, xa, cs, eval_splits[sp], bank, 16, device, max_eps=25)
        out["stage2_seed42"][sp] = r
        print(f"  >> [Paraphrase-Diverse Stage-2 {sp:10s}] ALL={r['all']:5.1f}% (ret={r['retention']:.1f} ovr3={r['triple_override']:.1f} trapR={r['trap_resist']:.1f} ftrap={r['fail_trap']:.1f}) | ttft={r['ttft_ms']:.1f}ms", flush=True)
    for h in hks:
        h.remove()
    del llm, gru42, mp, xa, bank
    gc.collect(); torch.cuda.empty_cache()
    return out


def run_gemma4_clean_ood_verify(device: torch.device) -> dict:
    print("\n=== Phase 33 Part B: Clean Gemma-4-E2B (tau_w=0.10, n_mem_tokens=16) OOD Verification ===", flush=True)
    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B", local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B", dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    tc = getattr(llm.config, "text_config", llm.config)
    d_llm = tc.hidden_size
    lm_layers = llm.model.language_model.layers
    eos_id = tc.eos_token_id if isinstance(tc.eos_token_id, int) else tc.eos_token_id[0]
    pad_id = tc.pad_token_id if tc.pad_token_id is not None else eos_id
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id
    if tok.pad_token is None:
        tok.pad_token = tok.convert_ids_to_tokens(pad_id)

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_512 = generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True)
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for ep in eval_512 for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    bank = Gemma4DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    gru, *_ = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.10, device=device, steps=2000, seed=42)
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()

    n_mem_tokens = 16
    tap_layers = [18, 25, 30]
    torch.manual_seed(142)
    rng = random.Random(142)
    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_mem_tokens * d_llm)).to(device)
    xattns = nn.ModuleList([MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=0.15) for _ in tap_layers]).to(device)
    ctx_state: dict = {"mem_toks": None}
    hooks = []
    for idx, lyr_i in enumerate(tap_layers):
        def _mk_hook(j, _cs=ctx_state, _xa=xattns):
            def _hook(_mod, _inp, out_h):
                if _cs["mem_toks"] is None:
                    return out_h
                if isinstance(out_h, tuple):
                    return (_xa[j](out_h[0], _cs["mem_toks"]),) + out_h[1:]
                return _xa[j](out_h, _cs["mem_toks"])
            return _hook
        hooks.append(lm_layers[lyr_i].register_forward_hook(_mk_hook(idx)))

    gen_encoded = []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        q_ids = tok.encode(f"Question: {q_txt}\nAnswer:", add_special_tokens=True)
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
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)

    for step in range(1, 1501):
        mem_proj.train(); xattns.train()
        cur_dz = 0.15 * min(1.0, max(0.0, (step - 150) / 300.0))
        for x in xattns:
            x.cur_dead_zone = cur_dz
        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]
        input_seqs, label_seqs, q_lens = [], [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            q_ids = tok.encode(f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:", add_special_tokens=True)
            a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
            input_seqs.append(q_ids + a_ids); label_seqs.append([-100] * len(q_ids) + a_ids); q_lens.append(len(q_ids))
        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((8, max_l), pad_id, dtype=torch.long, device=device)
        lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        am_t = torch.zeros((8, max_l), dtype=torch.long, device=device)
        m_ans = torch.zeros((8, max_l), dtype=torch.bool, device=device)
        for bi, (x, y, ql) in enumerate(zip(input_seqs, label_seqs, q_lens)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am_t[bi, : len(x)] = 1; m_ans[bi, ql - 1 : len(x) - 1] = True

        ctx_state["mem_toks"] = mem_proj(m_batch).view(8, n_mem_tokens, d_llm)
        out_m = llm(input_ids=inp, attention_mask=am_t, use_cache=False)
        loss_mem = F.cross_entropy(out_m.logits[:, :-1, :].float().reshape(-1, out_m.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
        g_mem_ans = sum(x.last_gate_tensor.squeeze(-1)[m_ans].mean() for x in xattns) / len(xattns)
        total_loss = loss_mem + 0.25 * F.relu(0.60 - g_mem_ans)

        if step % 2 == 0:
            g_batch = rng.sample(gen_encoded, k=4)
            max_gl = max(len(x[0]) for x in g_batch)
            g_inp = torch.full((4, max_gl), pad_id, dtype=torch.long, device=device)
            g_am = torch.zeros((4, max_gl), dtype=torch.long, device=device)
            ans_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            dec_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            for bi, (seq, ql) in enumerate(g_batch):
                g_inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                g_am[bi, : len(seq)] = 1
                ans_mask[bi, ql - 1 : len(seq) - 1] = True
                dec_mask[bi, ql - 1] = True
            ctx_state["mem_toks"] = None
            with torch.no_grad():
                base_lg = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits
            ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, n_mem_tokens, d_llm)
            mem_lg = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits
            kl_loss = F.kl_div(F.log_softmax(mem_lg[ans_mask].float(), dim=-1), F.softmax(base_lg[ans_mask].float(), dim=-1), reduction="batchmean")
            g_mask = g_am.float()
            g_all = sum((x.last_gate_tensor.squeeze(-1) * g_mask).sum() / g_mask.sum().clamp_min(1.0) for x in xattns) / len(xattns)
            g_dec = sum(x.last_gate_tensor.squeeze(-1)[dec_mask].mean() for x in xattns) / len(xattns)
            g_ans = sum(x.last_gate_tensor.squeeze(-1)[ans_mask].mean() for x in xattns) / len(xattns)
            total_loss = total_loss + 1.0 * kl_loss + 0.30 * g_all + 0.60 * g_ans + 0.80 * g_dec

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / 1500.0
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

    mem_proj.eval(); xattns.eval()
    ep0 = eval_512[0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep0.turns]], dtype=torch.long, device=device)
        m_act, _ = gru.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
        act_toks = mem_proj(m_act).view(1, n_mem_tokens, d_llm)

    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    m_b, m_bp = _eval_mc_plain(llm, tok, None, ctx_state, None, mmlu_rows, device, is_mmlu=True)
    m_d, m_dp = _eval_mc_plain(llm, tok, xattns, ctx_state, act_toks, mmlu_rows, device, is_mmlu=True)
    a_b, a_bp = _eval_mc_plain(llm, tok, None, ctx_state, None, arc_rows, device, is_mmlu=False)
    a_d, a_dp = _eval_mc_plain(llm, tok, xattns, ctx_state, act_toks, arc_rows, device, is_mmlu=False)
    for h in hooks:
        h.remove()

    ood = {
        "mmlu_500": {"base": m_b, "dzmem": {**m_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(m_bp, m_dp)) / len(m_bp), 2)}},
        "arc_497":  {"base": a_b, "dzmem": {**a_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(a_bp, a_dp)) / len(a_bp), 2)}},
    }
    print(
        f"  >> [Gemma-4 n16 CLEAN OOD] MMLU={m_d['acc']:.2f}% (agr={ood['mmlu_500']['dzmem']['exact_agree_base']}%, g_last={m_d['g_read_last']:.6f}) | "
        f"ARC-C={a_d['acc']:.2f}% (agr={ood['arc_497']['dzmem']['exact_agree_base']}%, g_last={a_d['g_read_last']:.6f})",
        flush=True,
    )
    return ood


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/phase33_paraphrase_and_ood_verify.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    res["paraphrase_swe_ablation"] = run_paraphrase_ablation(device)
    _save(args.out, res)
    res["gemma4_n16_clean_ood"] = run_gemma4_clean_ood_verify(device)
    _save(args.out, res)
    print(f"\n=== Phase 33 COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
