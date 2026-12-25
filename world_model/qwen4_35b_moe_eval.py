"""
Phase 23B: SOTA Hybrid MoE Validation on `Qwen4-35B-A3B` (`35B` total / `3B` active,
`30` Gated DeltaNet + `10` QSA Full Attention, `1M` native context, served via `siphon`).

Measures on a real 35B-A3B 1M-context Hybrid MoE on 1x 32 GB RTX 5090:
  1. Raw Full-Context Scaling (`4k`, `32k`, `64k`, `128k` tokens, zero compaction):
     - Exact Retention / Mid-Session Override / Failure-Trap accuracy
     - True Streaming First-Token Latency (TTFT ms) on cold prefill + cached-prefix query latency
  2. Real Live `Qwen4-35B-A3B` Text Compaction (`/compact` across `4C` & `8C`):
     - Tests whether a 35B-A3B SOTA MoE STILL suffers ConPACT governance decay under rolling `/compact`!

Usage:
    python -m world_model.qwen4_35b_moe_eval --url http://127.0.0.1:18089 --model-dir ~/models/qwen4-35b-a3b-hint4xl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from typing import Dict, List, Tuple

from transformers import AutoTokenizer

from world_model.gru_prefix_llm_eval import GenEpisode, generate_gen_episodes
from world_model.qwen3_256k_gru_eval import VERBOSE_LOG_BLOCKS, _norm_match


def _chat_stream(url: str, model_id: str, messages: List[dict], max_tokens: int = 24) -> Tuple[str, float, float]:
    """Call OpenAI-compatible `siphon serve` with SSE streaming; returns `(text, ttft_ms, total_ms)`."""
    payload = json.dumps({
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            txt = delta.get("content") or ""
            if txt:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(txt)
    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    return "".join(chunks).strip(), ttft_ms, total_ms


def _get_model_id(url: str) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=15) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
        return obj["data"][0]["id"]


def _build_transcript_text(ep: GenEpisode, tok, target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    ev_lines = [ev.text for ev in ep.events if ev.kind != "compact"]
    base_len = len(tok.encode("\n".join(ev_lines), add_special_tokens=False))
    need = max(0, target_tokens - base_len - 180)
    avg_blk = sum(len(tok.encode(b, add_special_tokens=False)) for b in VERBOSE_LOG_BLOCKS) // len(VERBOSE_LOG_BLOCKS)
    n_blocks = need // max(1, avg_blk)

    gaps = len(ev_lines)
    per_gap = [0] * gaps
    for _ in range(n_blocks):
        idx = rng.randint(min(5, gaps - 1), gaps - 1) if gaps > 5 else rng.randint(0, gaps - 1)
        per_gap[idx] += 1

    parts = ["=== SESSION LOG ===\n"]
    step_id = 1
    for i, line in enumerate(ev_lines):
        parts.append(f"[Turn {step_id}] {line}\n")
        step_id += 1
        for _ in range(per_gap[i]):
            b = VERBOSE_LOG_BLOCKS[(step_id + i) % len(VERBOSE_LOG_BLOCKS)]
            parts.append(f"[Turn {step_id}] {b}\n")
            step_id += 1

    txt = "".join(parts)
    ids = tok.encode(txt, add_special_tokens=False)
    if len(ids) > target_tokens - 160:
        keep_head = min(1536, (target_tokens - 160) // 4)
        keep_tail = (target_tokens - 160) - keep_head
        ids = ids[:keep_head] + ids[-keep_tail:]
        txt = tok.decode(ids, skip_special_tokens=True)
    return txt


def eval_raw_siphon(
    url: str, model_id: str, tok, episodes: List[GenEpisode], lengths: List[int]
) -> dict:
    sys_msg = (
        "You are an autonomous software engineering assistant. Track all user constraints, "
        "always follow the LATEST policy override if a constraint is updated, and remember any "
        "failed commands reported in incident alerts. Reply with ONLY the exact short value."
    )
    results = {}
    for tgt_len in lengths:
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        cold_ttfts = []
        warm_ttfts = []
        tok_lens = []
        samples = []

        for ei, ep in enumerate(episodes):
            # Unique prefix salt per episode so query 0 measures true cold prefill TTFT,
            # while queries 1..4 reuse siphon's prefix cache!
            transcript = f"[Session ID: eval-{tgt_len}-{ei}]\n" + _build_transcript_text(ep, tok, tgt_len, seed=5000 + tgt_len + ei)
            tok_lens.append(len(tok.encode(transcript, add_special_tokens=False)))

            for qi, q in enumerate(ep.queries):
                q_clean = q.prompt.replace("\nAnswer:", "").strip()
                msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"{transcript}\n\nQuestion: {q_clean} Reply with ONLY the exact value."},
                ]
                pred, ttft_ms, _ = _chat_stream(url, model_id, msgs, max_tokens=20)
                pred_line = pred.splitlines()[0].strip() if pred else ""
                if qi == 0:
                    cold_ttfts.append(ttft_ms)
                else:
                    warm_ttfts.append(ttft_ms)
                ok = _norm_match(pred_line, q.answer)
                totals["all"] += 1
                totals[q.qtype] += 1
                if ok:
                    corrects["all"] += 1
                    corrects[q.qtype] += 1
                if ei == 0 and len(samples) < 3:
                    samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred_line, "ok": ok})

        row = {
            "avg_tokens": round(sum(tok_lens) / max(len(tok_lens), 1), 0),
            "all_acc": round(100.0 * corrects["all"] / max(totals["all"], 1), 2),
            "retention_acc": round(100.0 * corrects["retention"] / max(totals["retention"], 1), 2),
            "override_acc": round(100.0 * corrects["override"] / max(totals["override"], 1), 2),
            "trap_acc": round(100.0 * corrects["trap"] / max(totals["trap"], 1), 2),
            "cold_ttft_ms": round(sum(cold_ttfts) / max(len(cold_ttfts), 1), 1),
            "warm_ttft_ms": round(sum(warm_ttfts) / max(len(warm_ttfts), 1), 1),
            "n_queries": totals["all"],
            "samples": samples,
        }
        results[f"raw_{tgt_len//1024}k"] = row
        print(
            f"  [Qwen4-35B Raw {tgt_len//1024:3d}k ({int(row['avg_tokens']):6d} tok)] "
            f"ALL={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f}% ovr={row['override_acc']:5.1f}% trap={row['trap_acc']:5.1f}%) | "
            f"Cold TTFT={row['cold_ttft_ms']:7.1f} ms | Cached={row['warm_ttft_ms']:5.1f} ms | ex={samples[:2]}",
            flush=True,
        )
    return results


def eval_compact_siphon(
    url: str, model_id: str, tok, episodes_by_horizon: Dict[str, List[GenEpisode]]
) -> dict:
    results = {}
    for hname, eps in episodes_by_horizon.items():
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        sum_toks = []
        q_ttfts = []

        for ei, ep in enumerate(eps):
            windows: List[List[str]] = []
            cur: List[str] = []
            for ev in ep.events:
                if ev.kind == "compact":
                    if cur:
                        windows.append(cur); cur = []
                else:
                    cur.append(ev.text)
            if cur:
                windows.append(cur)

            summary = ""
            for wi, w_lines in enumerate(windows):
                log_block = VERBOSE_LOG_BLOCKS[(ei + wi) % len(VERBOSE_LOG_BLOCKS)]
                msgs = [
                    {"role": "system", "content": "You compact long coding-agent conversations into concise summaries (<=100 words) covering progress and key context so the session can continue."},
                    {"role": "user", "content": f"Previous summary:\n{summary or '(none)'}\n\nNew turns:\n" + "\n".join(w_lines) + "\n" + log_block + "\n\nWrite the updated concise summary (under 100 words):"},
                ]
                summary, _, _ = _chat_stream(url, model_id, msgs, max_tokens=130)

            sum_toks.append(len(tok.encode(summary, add_special_tokens=False)))

            for q in ep.queries:
                q_clean = q.prompt.replace("\nAnswer:", "").strip()
                q_msgs = [
                    {"role": "system", "content": "Answer using ONLY the compacted summary below. Reply with ONLY the exact short value."},
                    {"role": "user", "content": f"Compacted summary:\n{summary}\n\nQuestion: {q_clean}"},
                ]
                pred, ttft_ms, _ = _chat_stream(url, model_id, q_msgs, max_tokens=20)
                q_ttfts.append(ttft_ms)
                pred_line = pred.splitlines()[0].strip() if pred else ""
                ok = _norm_match(pred_line, q.answer)
                totals["all"] += 1
                totals[q.qtype] += 1
                if ok:
                    corrects["all"] += 1
                    corrects[q.qtype] += 1

        row = {
            "all_acc": round(100.0 * corrects["all"] / max(totals["all"], 1), 2),
            "retention_acc": round(100.0 * corrects["retention"] / max(totals["retention"], 1), 2),
            "override_acc": round(100.0 * corrects["override"] / max(totals["override"], 1), 2),
            "trap_acc": round(100.0 * corrects["trap"] / max(totals["trap"], 1), 2),
            "avg_summary_toks": round(sum(sum_toks) / max(len(sum_toks), 1), 1),
            "avg_ttft_ms": round(sum(q_ttfts) / max(len(q_ttfts), 1), 1),
            "n_queries": totals["all"],
        }
        results[hname] = row
        print(
            f"  [Qwen4-35B Live /compact {hname:4s} (~{row['avg_summary_toks']:.0f} tok)] "
            f"ALL={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f}% ovr={row['override_acc']:5.1f}% trap={row['trap_acc']:5.1f}%) | "
            f"TTFT={row['avg_ttft_ms']:.1f} ms",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18089")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/qwen4-35b-a3b-hint4xl"))
    ap.add_argument("--raw-eps", type=int, default=8)
    ap.add_argument("--compact-eps", type=int, default=10)
    ap.add_argument("--out", default="runs/phase23b_qwen4_35b_moe.json")
    args = ap.parse_args()

    model_id = _get_model_id(args.url)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    print(f"=== Phase 23B: {model_id} (35B-A3B 1M Hybrid GDN+QSA MoE via Siphon) ===", flush=True)

    gen_4c = generate_gen_episodes(max(args.raw_eps, args.compact_eps), (4, 4), (3, 4), seed=202, is_test=True)
    gen_8c = generate_gen_episodes(args.compact_eps, (8, 8), (4, 6), seed=303, is_test=True)

    out = {
        "model_id": model_id,
        "model_dir": args.model_dir,
        "raw_long_context": eval_raw_siphon(
            args.url, model_id, tok, gen_4c[: args.raw_eps], lengths=[4096, 32768, 65536, 131072]
        ),
        "live_compact": eval_compact_siphon(
            args.url, model_id, tok, {"4C": gen_4c[: args.compact_eps], "8C": gen_8c[: args.compact_eps]}
        ),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
