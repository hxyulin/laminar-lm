"""Phase 38B: Gemma-4-E2B complete 6-point 3-seed curves (4C..1,024C) merged into phase38 JSON."""

from __future__ import annotations

import argparse
import gc
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase26_tmlr_rigor_suite import _mean_std, _save
from world_model.phase28_gemma4_cross_family import Gemma4DualTapBank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/phase38_complete_curves_and_ablations.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_6pt = {
        "4C":     generate_thorough_episodes(40, (4, 4),       "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C":    generate_thorough_episodes(40, (16, 16),     "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "64C":    generate_thorough_episodes(32, (64, 64),     "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C":   generate_thorough_episodes(32, (256, 256),   "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
        "512C":   generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C":  generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
    }
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for eps in eval_6pt.values() for ep in eps for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    print("=== Phase 38B: Gemma-4-E2B Complete 6-Point Curves ===", flush=True)
    m_g4 = "google/gemma-4-E2B"
    gtok = AutoTokenizer.from_pretrained(m_g4, local_files_only=True)
    gllm = AutoModelForCausalLM.from_pretrained(m_g4, dtype=torch.bfloat16, local_files_only=True).to(device)
    gllm.eval()
    for p in gllm.parameters():
        p.requires_grad_(False)
    tc = getattr(gllm.config, "text_config", gllm.config)
    eos_id = tc.eos_token_id if isinstance(tc.eos_token_id, int) else (tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else gtok.encode("\n", add_special_tokens=False)[-1])
    pad_id = tc.pad_token_id if tc.pad_token_id is not None else eos_id
    if gtok.pad_token_id is None:
        gtok.pad_token_id = pad_id
    if gtok.pad_token is None:
        gtok.pad_token = gtok.convert_ids_to_tokens(pad_id)

    gbank = Gemma4DualTapBank(tc.hidden_size, device)
    gbank.build(gllm, gtok, all_texts, train_texts)
    del gllm
    gc.collect()
    torch.cuda.empty_cache()

    g_sig, g_dz = [], []
    for sd in (42, 137, 2026):
        g0, qe0, am0, as0, ai0, qv0, q20, a20 = train_stage1_thorough(train_eps, gbank, d_mem=256, dead_zone=0.0, device=device, steps=2000, seed=sd)
        ev0 = eval_probe_horizons(g0, qe0, am0, as0, ai0, qv0, q20, a20, eval_6pt, gbank, device, eval_dead_zone=0.0)
        g_sig.append({"seed": sd, "splits": ev0})
        print(f"  [Gemma4 Sigmoid sd={sd}] " + " | ".join(f"{h}={ev0[h]['all']:.1f}" for h in eval_6pt), flush=True)
        del g0

        g1, qe1, am1, as1, ai1, qv1, q21, a21 = train_stage1_thorough(train_eps, gbank, d_mem=256, dead_zone=0.10, device=device, steps=2000, seed=sd)
        ev1 = eval_probe_horizons(g1, qe1, am1, as1, ai1, qv1, q21, a21, eval_6pt, gbank, device, eval_dead_zone=0.10)
        g_dz.append({"seed": sd, "splits": ev1})
        print(f"  [Gemma4 DZ-0.10 sd={sd}] " + " | ".join(f"{h}={ev1[h]['all']:.1f}" for h in eval_6pt), flush=True)
        del g1

    out["gemma4_6pt"] = {
        "sigmoid_summary": {h: {m: _mean_std([r["splits"][h][m] for r in g_sig]) for m in ("all", "triple_override")} for h in eval_6pt},
        "dz_tau010_summary": {h: {m: _mean_std([r["splits"][h][m] for r in g_dz]) for m in ("all", "triple_override")} for h in eval_6pt},
    }
    _save(args.out, out)
    print(f"=== Phase 38B COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
