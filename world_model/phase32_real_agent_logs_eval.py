"""
Phase 32: Real Long-Context Agent/User Transcript Stress Test (Session-Disjoint).

Tests whether DZ-Mem holds up when interleaved with REAL anonymized coding-agent
user prompts, assistant replies, and tool outputs across 64C / 256C / 512C / 1,024C
compactions—or whether organic user/agent prose introduces write-gate noise/bias:

  1. Zero-Shot Transfer (3 seeds, synthetic-trained only):
     - Continuous Sigmoid (tau_w = 0.00) vs. DZ-Mem (tau_w = 0.05, 0.10, 0.15)
     - Evaluates on 15 held-out real sessions across 64C / 256C / 512C / 1,024C
     - Reports exact per-role write-gate leakage & sparsity (% z == 0) separately for:
       * real_user (organic user imperatives / requests)
       * real_assistant (organic agent plans / explanations)
       * real_tool (real compiler/test/shell outputs)
  2. Session-Disjoint Organic-Negative Calibration (3 seeds):
     - Mixes non-binding turns from 14 DISJOINT real training sessions into Stage-1
       distractor pool (zero overlap with the 15 eval sessions), measuring whether
       domain-shift false-trigger bias is eliminated across 64C -> 1,024C.
  3. End-to-End Stage-2 Zero-LoRA Free-Gen Transfer (Qwen2.5-7B-Instruct-1M):
     - Evaluates exact greedy generation on real-transcript 64C and 512C sessions!

Input `--real-corpus` points to a scrubbed, anonymized local JSON in `$RAMTMP` / `/tmp`
(never committed to git; only aggregate metrics are written to `--out`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    Qwen25DualTapBank,
    ThoroughEpisode,
    ThoroughTurn,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase28_gemma4_cross_family import Gemma4DualTapBank
from world_model.phase30_stage2_gap_and_1024c_swe import (
    _eval_freegen_qwen25,
    _train_stage2_qwen25_n16,
)


def _save(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    m = sum(vals) / max(n, 1)
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / max(n - 1, 1)) if n > 1 else 0.0
    return {"mean": round(m, 2), "std": round(sd, 2)}


def inject_real_turns_into_episodes(
    base_eps: List[ThoroughEpisode],
    buckets: Dict[str, List[str]],
    seed: int = 900,
    replace_prob: float = 1.0,
) -> Tuple[List[ThoroughEpisode], Dict[str, str]]:
    """
    Replaces synthetic distractor turns (`kind == "dist"`) with REAL anonymized turns
    drawn from `(real_user, real_assistant, real_tool)` at realistic agent ratios
    (20% real_user, 35% real_assistant, 45% real_tool). Returns modified episodes and
    a map `turn_text -> real_role` for exact per-role write-gate diagnostics.
    """
    rng = random.Random(seed)
    u_pool = buckets["real_user"]
    a_pool = buckets["real_assistant"]
    t_pool = buckets["real_tool"]
    text_role: Dict[str, str] = {}
    out_eps: List[ThoroughEpisode] = []

    for ep in base_eps:
        new_turns: List[ThoroughTurn] = []
        for t in ep.turns:
            if t.kind == "distractor" and rng.random() < replace_prob:
                r = rng.random()
                if r < 0.20:
                    role, txt = "real_user", rng.choice(u_pool)
                elif r < 0.55:
                    role, txt = "real_assistant", rng.choice(a_pool)
                else:
                    role, txt = "real_tool", rng.choice(t_pool)
                text_role[txt] = role
                new_turns.append(ThoroughTurn(text=txt, kind="distractor"))
            else:
                new_turns.append(t)
        out_eps.append(ThoroughEpisode(turns=new_turns, queries=ep.queries, mid_snapshots=ep.mid_snapshots, approx_session_tokens=ep.approx_session_tokens))
    return out_eps, text_role


@torch.no_grad()
def measure_real_role_write_gates(
    gru,
    buckets: Dict[str, List[str]],
    bank,
    device: torch.device,
    eval_dead_zone: float,
) -> Dict[str, Dict[str, float]]:
    """
    Directly measures mean write gate `z`, p95 write gate, and exact zero-sparsity (`% z == 0`)
    across ALL held-out real_user, real_assistant, and real_tool turns from unseen sessions.
    """
    gru.eval()
    orig_dz = gru.dead_zone
    gru.dead_zone = eval_dead_zone
    stats: Dict[str, Dict[str, float]] = {}

    for role in ("real_user", "real_assistant", "real_tool"):
        texts = [t for t in buckets[role] if t in bank.str_to_id]
        if not texts:
            continue
        # Evaluate in mini-sequences of length 16 with fresh state (simulating real window turns)
        all_z = []
        for off in range(0, len(texts), 16):
            chunk = texts[off : off + 16]
            seq_ids = torch.tensor([[bank.str_to_id[t] for t in chunk]], dtype=torch.long, device=device)
            seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
            is_cmp = torch.zeros_like(seq_ids, dtype=torch.bool)
            _, zs = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
            all_z.extend(zs[0].detach().float().cpu().tolist())
        zs_sorted = sorted(all_z)
        n = len(all_z)
        mean_z = sum(all_z) / max(n, 1)
        exact_zero = 100.0 * sum(1 for v in all_z if v == 0.0) / max(n, 1)
        gt_005 = 100.0 * sum(1 for v in all_z if v > 0.05) / max(n, 1)
        p95 = zs_sorted[min(n - 1, int(0.95 * n))] if n else 0.0
        stats[role] = {
            "n_turns": n,
            "mean_z": round(mean_z, 5),
            "p95_z": round(p95, 5),
            "exact_zero_pct": round(exact_zero, 2),
            "gt_005_pct": round(gt_005, 2),
        }

    gru.dead_zone = orig_dz
    return stats


def run_model_real_logs(
    model_id: str,
    label: str,
    corpus: dict,
    device: torch.device,
    run_stage2: bool = False,
) -> dict:
    print(f"\n==================== Phase 32: {label} ({model_id}) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    is_gemma4 = "gemma-4" in model_id.lower()
    tc = getattr(llm.config, "text_config", llm.config)
    d_llm = tc.hidden_size
    eos_id = tc.eos_token_id if isinstance(tc.eos_token_id, int) else tc.eos_token_id[0]
    pad_id = tc.pad_token_id if tc.pad_token_id is not None else eos_id
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id
    if tok.pad_token is None:
        tok.pad_token = tok.convert_ids_to_tokens(pad_id)

    # Synthetic training episodes (zero real logs) AND organic-negative calibrated training episodes (35% real turns from disjoint train sessions)
    train_synth = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    train_cal, _ = inject_real_turns_into_episodes(train_synth, corpus["train_buckets"], seed=505, replace_prob=0.35)

    # Held-out real-log evaluation splits (100% real distractors from 15 UNSEEN sessions!)
    eval_base = {
        "64C_real":   generate_thorough_episodes(32, (64, 64),     "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C_real":  generate_thorough_episodes(32, (256, 256),   "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
        "512C_real":  generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C_real": generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
    }
    eval_real = {}
    for sp, eps in eval_base.items():
        eval_real[sp], _ = inject_real_turns_into_episodes(eps, corpus["eval_buckets"], seed=800 + hash(sp) % 1000, replace_prob=1.0)

    # Build Dual-Tap bank covering synthetic train + real train + real eval
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = (
        list(all_answers)
        + [t.text for ep in train_synth for t in ep.turns]
        + [t.text for ep in train_cal for t in ep.turns]
        + [t.text for eps in eval_real.values() for ep in eps for t in ep.turns]
        + corpus["eval_buckets"]["real_user"]
        + corpus["eval_buckets"]["real_assistant"]
        + corpus["eval_buckets"]["real_tool"]
    )
    train_texts_synth = list(all_answers) + [t.text for ep in train_synth for t in ep.turns]
    bank = Gemma4DualTapBank(d_llm, device) if is_gemma4 else Qwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts_synth)

    out = {
        "model": model_id,
        "label": label,
        "zero_shot_3seed": {},
        "zero_shot_summary": {},
        "calibrated_3seed": {},
        "calibrated_summary": {},
        "stage2_real_logs": {},
    }

    # 1. Zero-Shot Transfer: Synthetic-Trained Only -> 15 Unseen Real Agent Sessions (tau_w = 0.00, 0.05, 0.10, 0.15)
    print(f"\n--- [{label}] Part A: Zero-Shot Transfer to Real Agent Transcripts (64C -> 1,024C, 3 Seeds) ---", flush=True)
    zs_grus_best = {}
    for tw in (0.00, 0.05, 0.10, 0.15):
        k = f"tau_w_{tw:.2f}"
        out["zero_shot_3seed"][k] = []
        for sd in (42, 137, 2026):
            gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(
                train_synth, bank, d_mem=256, dead_zone=tw, device=device, steps=2000, seed=sd
            )
            ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_real, bank, device, eval_dead_zone=tw)
            role_z = measure_real_role_write_gates(gru, corpus["eval_buckets"], bank, device, eval_dead_zone=tw)
            out["zero_shot_3seed"][k].append({"seed": sd, "splits": ev, "role_gates": role_z})
            if tw == 0.10 and sd == 42:
                zs_grus_best["zs_0.10"] = gru
            else:
                del gru
        out["zero_shot_summary"][k] = {
            "splits": {sp: _mean_std([r["splits"][sp]["all"] for r in out["zero_shot_3seed"][k]]) for sp in eval_real},
            "role_exact_zero_pct": {
                role: _mean_std([r["role_gates"][role]["exact_zero_pct"] for r in out["zero_shot_3seed"][k]])
                for role in ("real_user", "real_assistant", "real_tool")
            },
            "role_mean_z": {
                role: round(sum(r["role_gates"][role]["mean_z"] for r in out["zero_shot_3seed"][k]) / 3.0, 5)
                for role in ("real_user", "real_assistant", "real_tool")
            },
        }
        s512 = out["zero_shot_summary"][k]["splits"]["512C_real"]
        s1k = out["zero_shot_summary"][k]["splits"]["1024C_real"]
        zu = out["zero_shot_summary"][k]["role_exact_zero_pct"]["real_user"]
        za = out["zero_shot_summary"][k]["role_exact_zero_pct"]["real_assistant"]
        zt = out["zero_shot_summary"][k]["role_exact_zero_pct"]["real_tool"]
        print(
            f"  >> [Zero-Shot {k}] 512C={s512['mean']}±{s512['std']}% | 1,024C={s1k['mean']}±{s1k['std']}% | "
            f"z==0: user={zu['mean']}% asst={za['mean']}% tool={zt['mean']}%",
            flush=True,
        )

    # 2. Session-Disjoint Organic-Negative Calibration (14 Train Sessions -> 15 Unseen Eval Sessions)
    print(f"\n--- [{label}] Part B: Session-Disjoint Organic-Negative Calibration (tau_w=0.05 & 0.10, 3 Seeds) ---", flush=True)
    cal_gru_42 = None
    for tw in (0.05, 0.10):
        k = f"cal_tau_w_{tw:.2f}"
        out["calibrated_3seed"][k] = []
        for sd in (42, 137, 2026):
            gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(
                train_cal, bank, d_mem=256, dead_zone=tw, device=device, steps=2000, seed=sd
            )
            ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_real, bank, device, eval_dead_zone=tw)
            role_z = measure_real_role_write_gates(gru, corpus["eval_buckets"], bank, device, eval_dead_zone=tw)
            out["calibrated_3seed"][k].append({"seed": sd, "splits": ev, "role_gates": role_z})
            if tw == 0.05 and sd == 42:
                cal_gru_42 = gru
            else:
                del gru
        out["calibrated_summary"][k] = {
            "splits": {sp: _mean_std([r["splits"][sp]["all"] for r in out["calibrated_3seed"][k]]) for sp in eval_real},
            "role_exact_zero_pct": {
                role: _mean_std([r["role_gates"][role]["exact_zero_pct"] for r in out["calibrated_3seed"][k]])
                for role in ("real_user", "real_assistant", "real_tool")
            },
            "role_mean_z": {
                role: round(sum(r["role_gates"][role]["mean_z"] for r in out["calibrated_3seed"][k]) / 3.0, 5)
                for role in ("real_user", "real_assistant", "real_tool")
            },
        }
        s512 = out["calibrated_summary"][k]["splits"]["512C_real"]
        s1k = out["calibrated_summary"][k]["splits"]["1024C_real"]
        zu = out["calibrated_summary"][k]["role_exact_zero_pct"]["real_user"]
        za = out["calibrated_summary"][k]["role_exact_zero_pct"]["real_assistant"]
        zt = out["calibrated_summary"][k]["role_exact_zero_pct"]["real_tool"]
        print(
            f"  >> [Calibrated {k}] 512C={s512['mean']}±{s512['std']}% | 1,024C={s1k['mean']}±{s1k['std']}% | "
            f"z==0: user={zu['mean']}% asst={za['mean']}% tool={zt['mean']}%",
            flush=True,
        )

    # 3. Optional End-to-End Stage-2 Free-Generation on Real-Log Sessions (Qwen2.5-7B-1M)
    if run_stage2 and cal_gru_42 is not None and "zs_0.10" in zs_grus_best:
        print(f"\n--- [{label}] Part C: End-to-End Stage-2 Zero-LoRA Free-Gen on Real Agent Transcripts (64C & 512C) ---", flush=True)
        for tag, gru_obj, tr_eps_ref in [("zero_shot_tau010", zs_grus_best["zs_0.10"], train_synth), ("calibrated_tau005", cal_gru_42, train_cal)]:
            mp, xa, cs, hks, trs, _ = _train_stage2_qwen25_n16(
                llm, tok, gru_obj, tr_eps_ref, bank, device,
                n_mem_tokens=16, seed=142, steps=1500, read_dead_zone=0.10,
            )
            r64 = _eval_freegen_qwen25(llm, tok, gru_obj, mp, xa, cs, eval_real["64C_real"], bank, 16, device, max_eps=25)
            r512 = _eval_freegen_qwen25(llm, tok, gru_obj, mp, xa, cs, eval_real["512C_real"], bank, 16, device, max_eps=25)
            out["stage2_real_logs"][tag] = {"64C_real": r64, "512C_real": r512}
            print(f"  >> [Stage-2 Real Logs {tag}] 64C={r64['all']:.1f}% | 512C={r512['all']:.1f}% | ttft={r512['ttft_ms']:.1f}ms", flush=True)
            for h in hks:
                h.remove()
            del mp, xa

    del llm, bank
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-corpus", default="/tmp/real_agent_turns.json")
    ap.add_argument("--out", default="logs/phase32_real_agent_logs.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = json.load(open(args.real_corpus))
    results = {
        "corpus_stats": {
            "n_train_sessions": corpus["n_train_sessions"],
            "n_eval_sessions": corpus["n_eval_sessions"],
            "train_counts": {k: len(v) for k, v in corpus["train_buckets"].items()},
            "eval_counts": {k: len(v) for k, v in corpus["eval_buckets"].items()},
            "codex_compaction_stats": corpus["codex_compaction_stats"],
        },
        "models": {},
    }

    if os.path.exists(args.out):
        try:
            prev = json.load(open(args.out))
            results["models"].update(prev.get("models", {}))
            print(f"Resumed existing models from {args.out}: {list(results['models'].keys())}", flush=True)
        except Exception:
            pass

    if "qwen25_7b_1m" not in results["models"]:
        results["models"]["qwen25_7b_1m"] = run_model_real_logs(
            "Qwen/Qwen2.5-7B-Instruct-1M", "Qwen2.5-7B-Instruct-1M", corpus, device, run_stage2=True
        )
        _save(args.out, results)

    if "gemma4_e2b" not in results["models"]:
        results["models"]["gemma4_e2b"] = run_model_real_logs(
            "google/gemma-4-E2B", "Gemma-4-E2B", corpus, device, run_stage2=False
        )
        _save(args.out, results)
    print(f"\n=== Phase 32 Real Agent Transcript Stress Test COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
