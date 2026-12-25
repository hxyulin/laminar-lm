"""
Phase 26B: 3-Seed Variance on Qwen3-4B-Instruct-2507 (Conditionals + Decoy Resistance).
Runs 3 seeds (42, 137, 2026) for:
  - FlatGRU_1KB (no event QA)
  - DZ-Mem Workspace 1KB (4x128d + event QA)
  - DZ-Mem Workspace 2KB (8x128d + event QA)
Saves mean +- std across 4C, 8C, and 16C to logs/phase26b_qwen3_3seed.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.phase24a_multirule_and_gate_ablation import (
    DecoupledResidualGRU,
    MultiStreamBank,
    generate_pragmatic_episodes,
)
from world_model.phase24c_conditional_latent_attn import (
    SharedSpaceLatentAttentionMemory,
    attach_fact_qa,
    train_and_eval_v2,
)


def _ms(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2), "values": [round(v, 2) for v in vals]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="logs/phase26b_qwen3_3seed.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 26B: Qwen3-4B 3-Seed Variance ({args.model}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    tr_eps = generate_pragmatic_episodes(1200, 8, (2, 3), "train", seed=108)
    tr_data = attach_fact_qa(tr_eps)
    eval_splits = {
        "4C": generate_pragmatic_episodes(240, 8, (4, 4), "test", seed=208),
        "8C": generate_pragmatic_episodes(240, 8, (8, 8), "test", seed=308),
        "16C": generate_pragmatic_episodes(200, 8, (16, 16), "test", seed=408),
    }

    all_texts, train_texts = [], []
    for ep, fqs in tr_data:
        for t in ep.turns:
            all_texts.append(t.text); train_texts.append(t.text)
        for q in ep.queries + fqs:
            all_texts.append(q.prompt); train_texts.append(q.prompt)
            all_texts.extend(q.candidates); train_texts.extend(q.candidates)
    for ev in eval_splits.values():
        for ep in ev:
            for t in ep.turns:
                all_texts.append(t.text)
            for q in ep.queries:
                all_texts.append(q.prompt); all_texts.extend(q.candidates)

    bank = MultiStreamBank(llm.config.hidden_size, device)
    bank.build(llm, tok, all_texts, train_texts)
    d_in = llm.config.hidden_size
    del llm; gc.collect(); torch.cuda.empty_cache()

    specs = [
        ("FlatGRU_1KB_no_eventQA", lambda: DecoupledResidualGRU(d_in, d_mem=512, shared_streams=True), 1024, False, 9e-4, 1400),
        ("DZMem_Workspace_1KB_4x128d", lambda: SharedSpaceLatentAttentionMemory(d_in, n_lat=4, d_lat=128, n_heads=4), 1024, True, 9e-4, 1500),
        ("DZMem_Workspace_2KB_8x128d", lambda: SharedSpaceLatentAttentionMemory(d_in, n_lat=8, d_lat=128, n_heads=4), 2048, True, 8e-4, 1600),
    ]
    seeds = (42, 137, 2026)
    results = {"model": args.model, "seeds": list(seeds), "runs": {}, "summary": {}}

    for name, fn, sbytes, ufq, lr, steps in specs:
        runs = []
        for sd in seeds:
            mod = fn()
            res = train_and_eval_v2(f"{name}_s{sd}", mod, bank, tr_data, eval_splits, device, state_bytes=sbytes, use_fact_qa=ufq, steps=steps, lr=lr, seed=sd)
            runs.append(res)
            s4, s8, s16 = res["splits"]["4C"], res["splits"]["8C"], res["splits"]["16C"]
            print(f"  [{name} seed={sd}] 4C={s4['all']:.1f}% (trapR={s4['trap_resist']:.1f} COND={s4['conditional']:.1f}) | 8C COND={s8['conditional']:.1f}% | 16C COND={s16['conditional']:.1f}%", flush=True)
        results["runs"][name] = runs
        results["summary"][name] = {
            sp: {
                metric: _ms([r["splits"][sp][metric] for r in runs])
                for metric in ("all", "retention", "perm_override", "trap_resist", "conditional")
            }
            for sp in ("4C", "8C", "16C")
        }
        sm = results["summary"][name]
        print(
            f"  >> SUMMARY {name}: 4C ALL={sm['4C']['all']['mean']}±{sm['4C']['all']['std']} trapR={sm['4C']['trap_resist']['mean']}±{sm['4C']['trap_resist']['std']} | "
            f"COND 4C={sm['4C']['conditional']['mean']}±{sm['4C']['conditional']['std']} / "
            f"8C={sm['8C']['conditional']['mean']}±{sm['8C']['conditional']['std']} / "
            f"16C={sm['16C']['conditional']['mean']}±{sm['16C']['conditional']['std']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 26B results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
