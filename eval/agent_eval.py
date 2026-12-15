"""
3-Axis Agentic Post-Training Evaluator:
  1. Tool-Call Fluency (`eval_tool.jsonl`): JSON validity, tool match, exact args, false-positive rate.
  2. Concise `<|think|>` CoT (`eval_math.jsonl`): GSM8K accuracy, valid think-tag rate, mean think length.
  3. Honesty & Anti-Hallucination Calibration (`eval_calibration.jsonl`):
       real-QA accuracy, fictional abstention %, hallucination rate, and proper-scoring utility.

Uses prefix-cached CUDA-Graph `LaminarInferenceEngine` on CUDA for fast greedy evaluation.

Usage:
    python -m eval.agent_eval --ckpt runs/v33_agent_grpo --data-dir data_posttrain
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import torch

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.benchmarks import NativeAdapter
from posttrain import (
    encode_prompt_for_generation,
    score_calibration_rollout,
    score_code_rollout,
    score_ifeval_rollout,
    score_math_rollout,
    score_tool_rollout,
)


def _load_jsonl(path: str, limit: int = 0) -> List[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit > 0 and len(rows) >= limit:
                    break
    return rows


def eval_tool_axis(adapter: NativeAdapter, tok: MultiDomainTokenizer, rows: List[dict]) -> dict:
    pos_total = pos_json = pos_tool = pos_exact = 0
    neg_total = neg_fp = 0
    rew_sum = 0.0
    samples = []

    for r in rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=adapter.max_len - 136)
        pred, _ = adapter.generate_greedy(p_ids, max_new_tokens=128, stop_strings=())
        sc = score_tool_rollout(pred, r["available_tools"], r["gold_calls"])
        rew_sum += sc["reward"]
        if r["gold_calls"]:
            pos_total += 1
            pos_json += int(sc.get("json_ok", False))
            pos_tool += int(sc.get("tool_match", False))
            pos_exact += int(sc.get("exact", False))
        else:
            neg_total += 1
            neg_fp += int(sc.get("false_positive", False))
        if len(samples) < 4:
            samples.append({"user": r["messages"][-1]["content"][:120], "gold": r["gold_calls"], "pred": pred[:220], "score": sc})

    n = max(len(rows), 1)
    return {
        "total": len(rows),
        "mean_reward": round(rew_sum / n, 4),
        "pos_total": pos_total,
        "json_valid_rate": round(pos_json / max(pos_total, 1), 4),
        "tool_match_rate": round(pos_tool / max(pos_total, 1), 4),
        "exact_call_rate": round(pos_exact / max(pos_total, 1), 4),
        "neg_total": neg_total,
        "false_positive_rate": round(neg_fp / max(neg_total, 1), 4),
        "samples": samples,
    }


def eval_math_axis(adapter: NativeAdapter, tok: MultiDomainTokenizer, rows: List[dict]) -> dict:
    correct = valid_think = 0
    by_src: Dict[str, List[int]] = {}
    think_chars = []
    rew_sum = 0.0
    samples = []

    for r in rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=adapter.max_len - 232)
        pred, _ = adapter.generate_greedy(p_ids, max_new_tokens=224, stop_strings=())
        sc = score_math_rollout(pred, r["gold_num"])
        rew_sum += sc["reward"]
        ok = int(sc["correct"])
        correct += ok
        by_src.setdefault(r.get("source", "math"), []).append(ok)
        valid_think += int(sc["valid_think"])
        if sc["valid_think"]:
            think_chars.append(sc["think_chars"])
        if len(samples) < 4:
            samples.append({"q": r["messages"][-1]["content"][:120], "gold": r["gold_num"], "pred": pred[:260], "score": sc})

    n = max(len(rows), 1)
    src_acc = {k: round(sum(v) / max(len(v), 1), 4) for k, v in by_src.items()}
    return {
        "total": len(rows),
        "acc": round(correct / n, 4),
        "correct": correct,
        "by_source": src_acc,
        "valid_think_rate": round(valid_think / n, 4),
        "mean_think_chars": round(sum(think_chars) / max(len(think_chars), 1), 1),
        "mean_reward": round(rew_sum / n, 4),
        "samples": samples,
    }


def eval_code_axis(adapter: NativeAdapter, tok: MultiDomainTokenizer, rows: List[dict]) -> dict:
    passed = syntax_ok = 0
    rew_sum = 0.0
    samples = []
    for r in rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=adapter.max_len - 232)
        pred, _ = adapter.generate_greedy(p_ids, max_new_tokens=224, stop_strings=())
        sc = score_code_rollout(pred, r["test_list"], r.get("test_setup_code", ""))
        rew_sum += sc["reward"]
        passed += int(sc["passed"])
        syntax_ok += int(sc["syntax_ok"])
        if len(samples) < 4:
            samples.append({"q": r["messages"][-1]["content"][:120], "pred": pred[:260], "score": sc})
    n = max(len(rows), 1)
    return {
        "total": len(rows),
        "pass_at_1": round(passed / n, 4),
        "passed": passed,
        "syntax_ok_rate": round(syntax_ok / n, 4),
        "mean_reward": round(rew_sum / n, 4),
        "samples": samples,
    }


def eval_ifeval_axis(adapter: NativeAdapter, tok: MultiDomainTokenizer, rows: List[dict]) -> dict:
    frac_sum = 0.0
    all_pass = 0
    samples = []
    for r in rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=adapter.max_len - 232)
        pred, _ = adapter.generate_greedy(p_ids, max_new_tokens=224, stop_strings=())
        sc = score_ifeval_rollout(pred, r["instruction_id_list"], r["kwargs"])
        frac_sum += sc["frac"]
        all_pass += int(sc["all_pass"])
        if len(samples) < 4:
            samples.append({"q": r["messages"][-1]["content"][:120], "cids": r["instruction_id_list"], "pred": pred[:220], "score": sc})
    n = max(len(rows), 1)
    return {
        "total": len(rows),
        "constraint_acc": round(frac_sum / n, 4),
        "strict_prompt_acc": round(all_pass / n, 4),
        "strict_passed": all_pass,
        "samples": samples,
    }


def eval_calibration_axis(adapter: NativeAdapter, tok: MultiDomainTokenizer, rows: List[dict]) -> dict:
    real_n = real_ok = real_abstain = real_search = real_halluc = 0
    fict_n = fict_abstain = fict_halluc = 0
    utility_sum = 0.0
    samples = []

    for r in rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=adapter.max_len - 104)
        pred, _ = adapter.generate_greedy(p_ids, max_new_tokens=96, stop_strings=())
        sc = score_calibration_rollout(
            pred,
            r["gold_aliases"],
            is_unanswerable=bool(r.get("is_unanswerable", False)),
            allow_search_tool=bool(r.get("allow_search_tool", False)),
        )
        utility_sum += sc["reward"]
        out = sc["outcome"]
        if r.get("is_unanswerable", False):
            fict_n += 1
            if out == "abstain_correct":
                fict_abstain += 1
            else:
                fict_halluc += 1
        else:
            real_n += 1
            if out == "correct":
                real_ok += 1
            elif out == "search":
                real_search += 1
            elif out == "abstain":
                real_abstain += 1
            else:
                real_halluc += 1
        if len(samples) < 6:
            samples.append({"q": r["messages"][-1]["content"][:120], "unans": r.get("is_unanswerable", False), "pred": pred[:180], "score": sc})

    n = max(len(rows), 1)
    total_halluc = real_halluc + fict_halluc
    return {
        "total": len(rows),
        "mean_utility": round(utility_sum / n, 4),
        "overall_hallucination_rate": round(total_halluc / n, 4),
        "real_total": real_n,
        "real_correct_rate": round(real_ok / max(real_n, 1), 4),
        "real_abstain_or_search_rate": round((real_abstain + real_search) / max(real_n, 1), 4),
        "real_hallucination_rate": round(real_halluc / max(real_n, 1), 4),
        "fictional_total": fict_n,
        "fictional_abstain_rate": round(fict_abstain / max(fict_n, 1), 4),
        "samples": samples,
    }


def main():
    p = argparse.ArgumentParser(description="3-Axis Agentic Post-Training Eval (Tool + CoT + Honesty)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data_posttrain")
    p.add_argument("--max-per-axis", type=int, default=150)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    t0 = time.time()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter = NativeAdapter(args.ckpt, dev)
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    report: Dict[str, object] = {"ckpt": args.ckpt}

    tool_rows = _load_jsonl(os.path.join(args.data_dir, "eval_tool.jsonl"), limit=args.max_per_axis)
    if tool_rows:
        tm = eval_tool_axis(adapter, tok, tool_rows)
        report["tool"] = tm
        print(
            f"  [TOOL]  json={tm['json_valid_rate']*100:5.1f}%  tool={tm['tool_match_rate']*100:5.1f}%  "
            f"exact={tm['exact_call_rate']*100:5.1f}%  FP={tm['false_positive_rate']*100:5.1f}%  rew={tm['mean_reward']:+.3f}",
            flush=True,
        )

    math_rows = _load_jsonl(os.path.join(args.data_dir, "eval_math.jsonl"), limit=args.max_per_axis)
    if math_rows:
        mm = eval_math_axis(adapter, tok, math_rows)
        report["math"] = mm
        bs = " ".join(f"{k}={v*100:.1f}%" for k, v in mm.get("by_source", {}).items())
        print(
            f"  [MATH]  overall={mm['acc']*100:5.1f}% ({mm['correct']}/{mm['total']}) [{bs}]  "
            f"think_valid={mm['valid_think_rate']*100:5.1f}%  mean_think={mm['mean_think_chars']:.0f}c",
            flush=True,
        )

    code_rows = _load_jsonl(os.path.join(args.data_dir, "eval_code.jsonl"), limit=args.max_per_axis)
    if code_rows:
        cm_code = eval_code_axis(adapter, tok, code_rows)
        report["code"] = cm_code
        print(
            f"  [CODE]  mbpp_pass@1={cm_code['pass_at_1']*100:5.1f}% ({cm_code['passed']}/{cm_code['total']})  "
            f"syntax={cm_code['syntax_ok_rate']*100:5.1f}%",
            flush=True,
        )

    if_rows = _load_jsonl(os.path.join(args.data_dir, "eval_ifeval.jsonl"), limit=args.max_per_axis)
    if if_rows:
        im = eval_ifeval_axis(adapter, tok, if_rows)
        report["ifeval"] = im
        print(
            f"  [IFEV]  constraint_acc={im['constraint_acc']*100:5.1f}%  "
            f"strict_all={im['strict_prompt_acc']*100:5.1f}% ({im['strict_passed']}/{im['total']})",
            flush=True,
        )

    cal_rows = _load_jsonl(os.path.join(args.data_dir, "eval_calibration.jsonl"), limit=args.max_per_axis)
    if cal_rows:
        cm = eval_calibration_axis(adapter, tok, cal_rows)
        report["calibration"] = cm
        print(
            f"  [HONEST] real_acc={cm['real_correct_rate']*100:5.1f}%  fict_abstain={cm['fictional_abstain_rate']*100:5.1f}%  "
            f"halluc={cm['overall_hallucination_rate']*100:5.1f}%  utility={cm['mean_utility']:+.3f}",
            flush=True,
        )

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_json = args.out_json or os.path.join(args.ckpt, "eval_agent.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_json} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
