"""
Phase 39: 3-Seed Qwen3-4B State-Bandwidth Capacity Sweep (256 B to 4 KB across N = 4, 8, 12).

Replaces the noisy single-seed sweep in Figure 3b with 3-seed mean +/- sample SD across
seeds (42, 137, 2026) so the state-bandwidth trade-off is statistically smooth and rigorous.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.phase24a_multirule_and_gate_ablation import (
    MultiStreamBank,
    PragEpisode,
    generate_pragmatic_episodes,
    train_and_eval_pragmatic,
)
from world_model.phase26_tmlr_rigor_suite import _mean_std, _save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="logs/phase39_qwen3_capacity_3seed.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 39: 3-Seed Qwen3-4B State-Bandwidth Sweep ({args.model}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    datasets: Dict[int, Tuple[List[PragEpisode], Dict[str, List[PragEpisode]]]] = {}
    all_texts: List[str] = []
    train_texts: List[str] = []
    for n_rules in (4, 8, 12):
        tr = generate_pragmatic_episodes(900, n_rules, (2, 3), "train", seed=100 + n_rules)
        ev4 = generate_pragmatic_episodes(200, n_rules, (4, 4), "test", seed=200 + n_rules)
        ev8 = generate_pragmatic_episodes(200, n_rules, (8, 8), "test", seed=300 + n_rules)
        ev16 = generate_pragmatic_episodes(160, n_rules, (16, 16), "test", seed=400 + n_rules)
        datasets[n_rules] = (tr, {"4C": ev4, "8C": ev8, "16C": ev16})
        for ep in tr:
            for t in ep.turns:
                all_texts.append(t.text); train_texts.append(t.text)
            for q in ep.queries:
                all_texts.append(q.prompt); train_texts.append(q.prompt)
                all_texts.extend(q.candidates); train_texts.extend(q.candidates)
        for ev in (ev4, ev8, ev16):
            for ep in ev:
                for t in ep.turns:
                    all_texts.append(t.text)
                for q in ep.queries:
                    all_texts.append(q.prompt); all_texts.extend(q.candidates)

    t0 = time.perf_counter()
    bank = MultiStreamBank(llm.config.hidden_size, device)
    bank.build(llm, tok, all_texts, train_texts)
    print(f"Built MultiStreamBank ({len(bank.str_to_id)} strings) in {time.perf_counter() - t0:.1f}s", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    out = {"model": args.model, "stream_mode": "naive_dual", "seeds": [42, 137, 2026], "grid": {}}
    for n_rules in (4, 8, 12):
        tr_n, evs_n = datasets[n_rules]
        out["grid"][str(n_rules)] = {}
        for d_mem in (128, 256, 512, 1024, 2048):
            seed_rows = []
            for sd in (42, 137, 2026):
                res = train_and_eval_pragmatic(
                    bank, tr_n, evs_n, stream_mode="naive_dual", d_mem=d_mem,
                    device=device, steps=1100 if n_rules >= 8 else 900, seed=sd + n_rules,
                )
                seed_rows.append({"seed": sd, "splits": res["splits"]})
            summ = {
                h: {
                    m: _mean_std([r["splits"][h][m] for r in seed_rows])
                    for m in ("all", "retention", "perm_override", "trap_resist")
                }
                for h in ("4C", "8C", "16C")
            }
            out["grid"][str(n_rules)][str(d_mem)] = {
                "bytes": d_mem * 2,
                "bytes_per_rule": round((d_mem * 2) / n_rules, 1),
                "summary": summ,
                "seeds": seed_rows,
            }
            s4 = summ["4C"]["all"]
            s16 = summ["16C"]["all"]
            print(
                f"  N={n_rules:2d} | {d_mem*2:4d} B ({d_mem*2/n_rules:5.1f} B/rule) | "
                f"4C={s4['mean']:5.2f}±{s4['std']:4.2f}% | 16C={s16['mean']:5.2f}±{s16['std']:4.2f}% | "
                f"decoy={summ['4C']['trap_resist']['mean']:5.1f}%",
                flush=True,
            )
            _save(args.out, out)

    print(f"\n=== Phase 39 COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
