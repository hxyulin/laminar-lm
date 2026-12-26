"""
Phase 35: 3-Seed Joint Paraphrase Diversity + Session-Disjoint Real-Log Calibration
(Stage 1 + Stage 2 Zero-LoRA N_tok=16 on Qwen2.5-7B-Instruct-1M).

Closes the single-seed (seed=42) Stage-2 limitation of Phases 32 & 33 and tests whether
combining BOTH:
  (a) 35% organic non-binding turns from 14 disjoint real coding-agent sessions, AND
  (b) 40% paraphrase-diverse rule/override templates (strictly disjoint from SWE PR/RFC eval)
works synergistically across ALL 3 seeds (42, 137, 2026) on all four regimes simultaneously:
  - Canonical 512C (`512C_canon`)
  - Unseen Real Coding-Agent Transcripts (`64C_real`, `512C_real`, 15 held-out sessions)
  - Unseen Multi-Paragraph SWE Prose (`SWE_64C`, `SWE_256C`)
  - Full OOD Preservation Check (MMLU-500 + ARC-497 exact base agreement)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    Qwen25DualTapBank,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase26_tmlr_rigor_suite import _eval_mmlu, _load_mmlu_subset, _mean_std, _save
from world_model.phase27_margin_and_ablations import _eval_arc, _load_arc_challenge
from world_model.phase30_stage2_gap_and_1024c_swe import (
    _eval_freegen_qwen25,
    _train_stage2_qwen25_n16,
    generate_swe_prose_episodes,
)
from world_model.phase32_real_agent_logs_eval import (
    inject_real_turns_into_episodes,
    measure_real_role_write_gates,
)
from world_model.phase33_paraphrase_and_ood_verify import diversify_training_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-corpus", default="/tmp/real_agent_turns.json")
    ap.add_argument("--out", default="logs/phase35_joint_paraphrase_reallog_3seed.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = json.load(open(args.real_corpus))
    model_id = "Qwen/Qwen2.5-7B-Instruct-1M"
    print(f"=== Phase 35: 3-Seed Joint Paraphrase + Real-Log Calibration ({model_id}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size

    # Joint training set: 2-3C short episodes with 40% paraphrase diversity + 35% real non-binding turns (14 train sessions)
    train_base = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    train_div = diversify_training_episodes(train_base, seed=777)
    train_joint, _ = inject_real_turns_into_episodes(train_div, corpus["train_buckets"], seed=505, replace_prob=0.35)

    # All 5 held-out evaluation splits across Canonical, Real Agent Logs (15 unseen sessions), and SWE Prose!
    e64_base = generate_thorough_episodes(32, (64, 64), "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True)
    e512_base = generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True)
    e64_real, _ = inject_real_turns_into_episodes(e64_base, corpus["eval_buckets"], seed=811, replace_prob=1.0)
    e512_real, _ = inject_real_turns_into_episodes(e512_base, corpus["eval_buckets"], seed=812, replace_prob=1.0)

    eval_splits = {
        "512C_canon": e512_base,
        "64C_real":   e64_real,
        "512C_real":  e512_real,
        "SWE_64C":    generate_swe_prose_episodes(25, 64, seed=301),
        "SWE_256C":   generate_swe_prose_episodes(25, 256, seed=302),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = (
        list(all_answers)
        + [t.text for ep in train_joint for t in ep.turns]
        + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
        + corpus["eval_buckets"]["real_user"]
        + corpus["eval_buckets"]["real_assistant"]
        + corpus["eval_buckets"]["real_tool"]
    )
    train_texts = list(all_answers) + [t.text for ep in train_base for t in ep.turns]
    bank = Qwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    out = {
        "model": model_id,
        "tau_w": 0.05,
        "n_mem_tokens": 16,
        "stage1_3seed": [],
        "stage1_summary": {},
        "stage2_3seed": [],
        "stage2_summary": {},
        "ood_seed42": {},
    }

    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)

    for sd in (42, 137, 2026):
        t0 = time.perf_counter()
        gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(
            train_joint, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=sd
        )
        ev1 = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=0.05)
        role_z = measure_real_role_write_gates(gru, corpus["eval_buckets"], bank, device, eval_dead_zone=0.05)
        out["stage1_3seed"].append({"seed": sd, "splits": ev1, "role_gates": role_z})
        print(
            f"  [Joint Stage-1 sd={sd}] canon512={ev1['512C_canon']['all']:.1f}% | real64={ev1['64C_real']['all']:.1f}% | "
            f"real512={ev1['512C_real']['all']:.1f}% | swe64={ev1['SWE_64C']['all']:.1f}% | swe256={ev1['SWE_256C']['all']:.1f}% | "
            f"z==0(u/a/t)={role_z['real_user']['exact_zero_pct']}/{role_z['real_assistant']['exact_zero_pct']}/{role_z['real_tool']['exact_zero_pct']}%",
            flush=True,
        )

        # Stage-2 Zero-LoRA (N_tok=16) for ALL 3 SEEDS!
        mp, xa, cs, hks, trs, n_s2 = _train_stage2_qwen25_n16(
            llm, tok, gru, train_joint, bank, device, n_mem_tokens=16, seed=sd + 100, steps=1500, read_dead_zone=0.10
        )
        ev2 = {}
        for sp in ("512C_canon", "64C_real", "512C_real", "SWE_64C", "SWE_256C"):
            ev2[sp] = _eval_freegen_qwen25(llm, tok, gru, mp, xa, cs, eval_splits[sp], bank, 16, device, max_eps=25)
        out["stage2_3seed"].append({"seed": sd, "train_s": trs, "n_params": n_s2, "splits": ev2})
        print(
            f"  [Joint Stage-2 sd={sd}] canon512={ev2['512C_canon']['all']:.1f}% | real64={ev2['64C_real']['all']:.1f}% | "
            f"real512={ev2['512C_real']['all']:.1f}% | swe64={ev2['SWE_64C']['all']:.1f}% | swe256={ev2['SWE_256C']['all']:.1f}% | "
            f"elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        if sd == 42:
            ep0 = eval_splits["512C_real"][0]
            with torch.no_grad():
                s_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep0.turns]], dtype=torch.long, device=device)
                m_act, _ = gru.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
                act_toks = mp(m_act).view(1, 16, d_llm)
            m_b, m_bp = _eval_mmlu(llm, tok, None, cs, None, mmlu_rows, device)
            m_d, m_dp = _eval_mmlu(llm, tok, xa, cs, act_toks, mmlu_rows, device)
            a_b, a_bp = _eval_arc(llm, tok, None, cs, None, arc_rows, device)
            a_d, a_dp = _eval_arc(llm, tok, xa, cs, act_toks, arc_rows, device)
            out["ood_seed42"] = {
                "mmlu_500": {"base": m_b, "dzmem": {**m_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(m_bp, m_dp)) / len(m_bp), 2)}},
                "arc_497":  {"base": a_b, "dzmem": {**a_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(a_bp, a_dp)) / len(a_bp), 2)}},
            }
            print(
                f"  [Joint OOD sd=42] MMLU={m_d['acc']:.2f}% (agr={out['ood_seed42']['mmlu_500']['dzmem']['exact_agree_base']}%) | "
                f"ARC-C={a_d['acc']:.2f}% (agr={out['ood_seed42']['arc_497']['dzmem']['exact_agree_base']}%)",
                flush=True,
            )

        for h in hks:
            h.remove()
        del gru, mp, xa
        gc.collect()
        torch.cuda.empty_cache()

    out["stage1_summary"] = {
        "splits": {sp: _mean_std([r["splits"][sp]["all"] for r in out["stage1_3seed"]]) for sp in eval_splits},
        "role_exact_zero_pct": {
            role: _mean_std([r["role_gates"][role]["exact_zero_pct"] for r in out["stage1_3seed"]])
            for role in ("real_user", "real_assistant", "real_tool")
        },
        "role_mean_z": {
            role: round(sum(r["role_gates"][role]["mean_z"] for r in out["stage1_3seed"]) / 3.0, 5)
            for role in ("real_user", "real_assistant", "real_tool")
        },
    }
    out["stage2_summary"] = {
        sp: {
            m: _mean_std([r["splits"][sp][m] for r in out["stage2_3seed"]])
            for m in ("all", "retention", "override", "triple_override", "trap_resist", "fail_trap")
        }
        for sp in eval_splits
    }
    _save(args.out, out)
    print(f"\n=== Phase 35 COMPLETE -> {args.out} ===", flush=True)
    for sp in ("512C_canon", "64C_real", "512C_real", "SWE_64C", "SWE_256C"):
        s1 = out["stage1_summary"]["splits"][sp]
        s2 = out["stage2_summary"][sp]["all"]
        print(f"  {sp:10s}: Stage-1={s1['mean']:5.2f}±{s1['std']:4.2f}% | Stage-2={s2['mean']:5.2f}±{s2['std']:4.2f}%", flush=True)


if __name__ == "__main__":
    main()
