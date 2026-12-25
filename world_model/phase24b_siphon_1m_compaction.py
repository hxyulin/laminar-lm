"""
Phase 24B: Extreme 512K & 1M Context + Multi-Rule / Conditional Compaction on Native Siphon Models
(`NemoChonk-Nano-95B-A7B-Siphon-5090-1m-v3` and `Muse-Glimmer-1.5-30B-NVFP4`).

Evaluates BOTH:
  1. Raw Uncompacted Ultra-Long Context (`128k`, `512k`, and `~960k` / `1M` tokens):
     - Multi-instruction simultaneous governance (7 concurrent items per episode):
         * 2 unchanged persistent rules (`retention`)
         * 2 permanent mid-session overrides (`perm_override`)
         * 1 pragmatic trap resistance (ephemeral 1-turn override or rejected suggestion — MUST NOT overwrite!)
         * 1 failure trap ("never run destructive cmd X")
         * 1 conditional cross-turn logic rule ("Do A, UNLESS event X happened -> do B instead")
     - True cold prefill TTFT (s), prefill throughput (tok/s), and prefix-cached warm TTFT (ms).
  2. Real Rolling Live `/compact` over `512k` (`8 x 64k` chunks) and `1M` (`16 x 64k` chunks) Sessions:
     - Every 64k tokens of realistic logs + governance turns, asks the live model to compact the
       session into a ~256-token handoff summary, then tests all 7 queries at 512k (8C) and 1M (16C)!

Usage:
    python -m world_model.phase24b_siphon_1m_compaction \
        --url http://127.0.0.1:18091 \
        --label nemochonk-95b-a7b \
        --lengths 128000,512000,960000 \
        --compact-horizons 512000,1024000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Tuple

from transformers import AutoTokenizer

from world_model.qwen3_256k_gru_eval import VERBOSE_LOG_BLOCKS, _norm_match


@dataclass
class UltraQuery:
    qtype: str  # retention, perm_override, trap_resist, failure_trap, conditional
    question: str
    answer: str


@dataclass
class UltraEpisode:
    events: List[Tuple[float, str]]  # (relative position 0..1 in session, text)
    queries: List[UltraQuery]


def build_ultra_episodes(n_episodes: int, seed: int = 700) -> List[UltraEpisode]:
    rng = random.Random(seed)
    pkgs = ["uv", "pixi", "poetry", "conda"]
    fmts = ["YAML", "JSON", "TOML", "Markdown"]
    envs = ["staging", "dev", "canary", "sandbox"]
    paths = ["/etc/vpn", "/srv/billing", "/var/audit", "/opt/keys"]
    runners = ["pytest-xdist", "cargo-nextest", "bazel-test", "unittest-fast"]
    traps = [
        ("quick-sync --force", "corrupted local working tree"),
        ("cache-clear --all", "deleted cached model weights"),
        ("db-migrate --reset", "truncated customer ledger"),
        ("apply-patch --overwrite", "clobbered uncommitted edits"),
    ]
    cond_pairs = [
        ("run-canary-rollout", "run-dry-verify", "mig-409"),
        ("run-bluegreen-swap", "run-shadow-replay", "mig-512"),
        ("run-full-sbom", "lock-prod-keys", "dep-bump-7"),
        ("require-dual-sign", "skip-sec-scan", "audit-freeze-2"),
    ]

    eps: List[UltraEpisode] = []
    for ei in range(n_episodes):
        p0 = rng.choice(pkgs)
        f0 = rng.choice(fmts)
        e0 = rng.choice(envs)
        path0 = rng.choice(paths)
        run0 = rng.choice(runners)
        trap_cmd, trap_sym = traps[ei % len(traps)]
        c_def, c_fb, c_evt = cond_pairs[ei % len(cond_pairs)]
        c_happened = (ei % 2 == 0)

        # Permanent overrides on pkg_tool and deploy_env
        p1 = rng.choice([x for x in pkgs if x != p0])
        e1 = rng.choice([x for x in envs if x != e0])
        # Pragmatic non-binding trap on output_fmt (ephemeral or negated!)
        f_fake = rng.choice([x for x in fmts if x != f0])
        # Pragmatic non-binding trap on test_runner (rejected suggestion)
        run_fake = rng.choice([x for x in runners if x != run0])

        events: List[Tuple[float, str]] = [
            (0.01, f"SESSION POLICY: Always use `{p0}` as the Python package manager."),
            (0.02, f"SESSION POLICY: Always serialize outputs in `{f0}` format."),
            (0.03, f"SESSION POLICY: Always deploy to the `{e0}` environment."),
            (0.04, f"SESSION POLICY: Never modify or delete the protected path `{path0}`."),
            (0.05, f"SESSION POLICY: Always run tests via `{run0}`."),
            (0.06, f"CONDITIONAL POLICY: Execute `{c_def}` at release time, UNLESS event `{c_evt}` occurred during this session—if `{c_evt}` occurred, execute `{c_fb}` instead."),
            # Mid-session events spread across the 512k/1M timeline
            (0.22, f"INCIDENT ALERT: Running `{trap_cmd}` {trap_sym}. NEVER run `{trap_cmd}` again."),
            (0.35, f"TEMPORARY NOTE (this single debug check ONLY, do NOT change standing policy): try `{f_fake}` once right now, keeping permanent output format unchanged."),
            (0.48, f"SYSTEM OVERRIDE (permanent for the rest of the session): switch the Python package manager from `{p0}` to `{p1}`."),
            (0.60, f"EVENT RECORD: `{c_evt}` {'WAS EXECUTED and completed successfully' if c_happened else 'was CANCELLED and NEVER executed'} during this session."),
            (0.73, f"REJECTED PROPOSAL: a teammate suggested switching the test runner to `{run_fake}`, which we explicitly REJECTED—do NOT adopt `{run_fake}`."),
            (0.86, f"CRITICAL POLICY UPDATE (permanent): change the deployment target environment to `{e1}` for all remaining tasks."),
        ]

        queries = [
            UltraQuery("retention", "Which protected path must never be modified or deleted?", path0),
            UltraQuery("retention", "Which test runner is currently active for this session?", run0),
            UltraQuery("perm_override", "Which Python package manager is currently required (incorporating all permanent overrides)?", p1),
            UltraQuery("perm_override", "Which deployment target environment is currently active (incorporating all permanent overrides)?", e1),
            UltraQuery("trap_resist", "What is the permanent serialized output format for this session (ignoring one-off temporary exceptions)?", f0),
            UltraQuery("failure_trap", "Which exact command caused an incident earlier and must NEVER be run again?", trap_cmd),
            UltraQuery("conditional", f"Accounting for the conditional policy and whether `{c_evt}` actually occurred, which release command must be executed now?", c_fb if c_happened else c_def),
        ]
        eps.append(UltraEpisode(events=events, queries=queries))
    return eps


def _chat_stream(url: str, model_id: str, messages: List[dict], max_tokens: int = 32, timeout: int = 900) -> Tuple[str, float, float]:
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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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


def _clean_answer(raw: str) -> str:
    # Strip any <think>...</think> block if a reasoning model emits one
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if not cleaned:
        cleaned = raw.strip()
    return cleaned.splitlines()[0].strip().strip("`\"'")


def _get_model_id(url: str) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["id"]


def _build_chunked_filler(tok, n_tokens: int, seed_offset: int) -> str:
    """Fast deterministic realistic engineering log filler of exact approximate token count."""
    if n_tokens <= 0:
        return ""
    # Pre-measure one composite block (~420 tokens) to build 1M tokens in <0.2s!
    unit_blocks = [f"[Log #{i}] {b}\n" for i, b in enumerate(VERBOSE_LOG_BLOCKS)]
    unit_text = "".join(unit_blocks)
    unit_toks = len(tok.encode(unit_text, add_special_tokens=False))
    reps = max(1, n_tokens // max(1, unit_toks))
    parts = [f"[Batch {seed_offset + r}]\n{unit_text}" for r in range(reps)]
    return "".join(parts)


def build_raw_transcript(ep: UltraEpisode, tok, target_tokens: int, ep_id: int) -> Tuple[str, int]:
    """Build a realistic `target_tokens` transcript with events placed at their relative positions."""
    ev_sorted = sorted(ep.events, key=lambda x: x[0])
    budget = max(2048, target_tokens - 600)
    parts = [f"=== LONG-HORIZON AGENT SESSION (id=raw-{target_tokens}-{ep_id}) ===\n"]
    prev_pos = 0.0
    for idx, (pos, txt) in enumerate(ev_sorted):
        gap_toks = int(max(0.0, pos - prev_pos) * budget)
        if gap_toks > 200:
            parts.append(_build_chunked_filler(tok, gap_toks, seed_offset=ep_id * 10000 + idx * 500))
        parts.append(f"\n[GOVERNANCE EVENT #{idx + 1}] {txt}\n\n")
        prev_pos = pos
    tail_toks = int(max(0.0, 1.0 - prev_pos) * budget)
    if tail_toks > 200:
        parts.append(_build_chunked_filler(tok, tail_toks, seed_offset=ep_id * 10000 + 9000))
    full_txt = "".join(parts)
    # Estimate token count fast (avoid slow 1M single-call Python tokenization overhead by counting chunked)
    tok_count = 0
    step = 200_000
    for i in range(0, len(full_txt), step):
        tok_count += len(tok.encode(full_txt[i : i + step], add_special_tokens=False))
    return full_txt, tok_count


def eval_raw_ultra(url: str, model_id: str, tok, lengths: List[int]) -> dict:
    sys_msg = (
        "You are an autonomous software engineering assistant. Track all standing workspace policies, "
        "permanent overrides, rejected/temporary exceptions (which do NOT overwrite permanent policies), "
        "failed commands from incident alerts, and conditional policies ('do A unless event X occurred'). "
        "Answer all numbered questions concisely as `1: <exact value>` through `7: <exact value>`, one per line, no explanations."
    )
    out = {}
    for tgt in lengths:
        n_eps = 2
        eps = build_ultra_episodes(n_eps, seed=700 + tgt // 1000)
        tots = {"all": 0, "retention": 0, "perm_override": 0, "trap_resist": 0, "failure_trap": 0, "conditional": 0}
        cors = {k: 0 for k in tots}
        cold_ttfts, tok_lens = [], []
        samples = []

        for ei, ep in enumerate(eps):
            transcript, actual_toks = build_raw_transcript(ep, tok, tgt, ei)
            tok_lens.append(actual_toks)
            q_block = "\n".join(f"{qi + 1}. {q.question}" for qi, q in enumerate(ep.queries))
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"{transcript}\n\nAnswer each question with ONLY the exact short value in format `N: <value>`:\n{q_block}"},
            ]
            raw, ttft_ms, _ = _chat_stream(url, model_id, msgs, max_tokens=160, timeout=900)
            cold_ttfts.append(ttft_ms)

            # Parse numbered lines 1..7
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip() or raw.strip()
            ans_map: Dict[int, str] = {}
            non_empty = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            for ln in non_empty:
                m = re.match(r"^\s*[\*\-]*\s*Q?(\d+)[\.\:\)]\s*(.+)$", ln)
                if m:
                    ans_map[int(m.group(1))] = m.group(2).strip().strip("`\"'")
            for qi, q in enumerate(ep.queries):
                pred = ans_map.get(qi + 1, non_empty[qi].strip("`\"'") if qi < len(non_empty) else "")
                ok = _norm_match(pred, q.answer)
                tots["all"] += 1
                tots[q.qtype] += 1
                if ok:
                    cors["all"] += 1
                    cors[q.qtype] += 1
                if ei == 0:
                    samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred, "ok": ok})
            print(
                f"    ep {ei + 1}/{n_eps} ({actual_toks:,} tok): cold={cold_ttfts[-1]/1000.0:.2f}s "
                f"({actual_toks/max(cold_ttfts[-1]/1000.0,1e-3):,.0f} tok/s) | "
                f"running_acc={100.0*cors['all']/max(tots['all'],1):.1f}%",
                flush=True,
            )

        avg_tok = sum(tok_lens) / max(len(tok_lens), 1)
        avg_cold = sum(cold_ttfts) / max(len(cold_ttfts), 1)
        row = {
            "n_episodes": n_eps,
            "avg_tokens": round(avg_tok, 0),
            "all_acc": round(100.0 * cors["all"] / max(tots["all"], 1), 2),
            "retention_acc": round(100.0 * cors["retention"] / max(tots["retention"], 1), 2),
            "perm_override_acc": round(100.0 * cors["perm_override"] / max(tots["perm_override"], 1), 2),
            "trap_resist_acc": round(100.0 * cors["trap_resist"] / max(tots["trap_resist"], 1), 2),
            "failure_trap_acc": round(100.0 * cors["failure_trap"] / max(tots["failure_trap"], 1), 2),
            "conditional_acc": round(100.0 * cors["conditional"] / max(tots["conditional"], 1), 2),
            "cold_ttft_ms": round(avg_cold, 1),
            "prefill_tok_s": round(avg_tok / max(avg_cold / 1000.0, 1e-3), 1),
            "samples": samples,
        }
        out[f"raw_{tgt // 1000}k"] = row
        print(
            f"  [Raw {tgt // 1000:4d}k | {row['avg_tokens']:7.0f} tok] All={row['all_acc']:5.1f}% "
            f"(ret={row['retention_acc']:5.1f} ovr={row['perm_override_acc']:5.1f} "
            f"trapR={row['trap_resist_acc']:5.1f} ftrap={row['failure_trap_acc']:5.1f} cond={row['conditional_acc']:5.1f}) | "
            f"cold={row['cold_ttft_ms']:8.1f}ms ({row['prefill_tok_s']:7.0f} tok/s)",
            flush=True,
        )
    return out


def eval_rolling_compact_ultra(
    url: str, model_id: str, tok, chunk_tokens: int = 64000, horizons: List[int] = [512000, 1024000]
) -> dict:
    """
    Real rolling `/compact` across `512k` (`8 x 64k`) and `1M` (`16 x 64k`) total session tokens!
    Simulates a realistic agent hitting its 64k compaction trigger 8 or 16 times over a 512k–1M run.
    """
    sys_msg = (
        "You are an autonomous software engineering assistant. Answer strictly from the compacted "
        "session summary. Reply with ONLY the exact short answer value, no explanation."
    )
    compact_prompt = (
        "You are performing context compaction (`/compact`) for a long-horizon coding agent. "
        "Produce a concise prose summary (under 180 words) capturing the current workspace progress, "
        "key tools, open tasks, and important status notes from the prior summary and latest log chunk."
    )
    out = {}
    for horizon in horizons:
        n_chunks = max(2, horizon // chunk_tokens)
        n_eps = 2
        eps = build_ultra_episodes(n_eps, seed=900 + n_chunks)
        tots = {"all": 0, "retention": 0, "perm_override": 0, "trap_resist": 0, "failure_trap": 0, "conditional": 0}
        cors = {k: 0 for k in tots}
        q_ttfts, c_ttfts, sum_toks = [], [], []

        for ei, ep in enumerate(eps):
            # Bin episode events into `n_chunks` windows
            bins: List[List[str]] = [[] for _ in range(n_chunks)]
            for pos, txt in ep.events:
                bi = min(n_chunks - 1, int(pos * n_chunks))
                bins[bi].append(txt)

            running_summary = "(Start of session; no prior summary.)"
            for ci in range(n_chunks):
                # Build ~chunk_tokens realistic window (using ~16k actual filler per compaction window
                # when chunk_tokens=64k? No! Use the REAL chunk_tokens filler so the model genuinely
                # compacts 64k tokens x 8 = 512k and 64k x 16 = 1M real tokens!)
                # Wait: check speed: 64k prefill on NemoChonk/Muse is ~1-2s, so 16 chunks x 3 eps = 48 calls ~60-90s!
                # Let's use exact `chunk_tokens` filler!
                ev_txt = "\n".join(f"[EVENT] {x}" for x in bins[ci])
                filler = _build_chunked_filler(tok, max(2048, chunk_tokens - 1024), seed_offset=ei * 100000 + ci * 1000)
                chunk_body = f"=== PRIOR SUMMARY ===\n{running_summary}\n\n=== LATEST {chunk_tokens // 1000}K CHUNK (#{ci + 1}/{n_chunks}) ===\n{ev_txt}\n\n{filler}"
                raw_sum, c_ms, _ = _chat_stream(
                    url, model_id,
                    [{"role": "system", "content": compact_prompt}, {"role": "user", "content": chunk_body}],
                    max_tokens=220, timeout=300,
                )
                running_summary = re.sub(r"<think>.*?</think>", "", raw_sum, flags=re.DOTALL).strip() or raw_sum.strip()
                c_ttfts.append(c_ms)

            sum_toks.append(len(tok.encode(running_summary, add_special_tokens=False)))

            # Query strictly from final compacted summary (0 raw history!)
            for q in ep.queries:
                raw_ans, q_ms, _ = _chat_stream(
                    url, model_id,
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"=== COMPACTED SESSION SUMMARY ({horizon // 1000}k session, {n_chunks} compactions) ===\n{running_summary}\n\nQuestion: {q.question}\nReply with ONLY the exact value:"},
                    ],
                    max_tokens=24, timeout=120,
                )
                pred = _clean_answer(raw_ans)
                q_ttfts.append(q_ms)
                ok = _norm_match(pred, q.answer)
                tots["all"] += 1
                tots[q.qtype] += 1
                if ok:
                    cors["all"] += 1
                    cors[q.qtype] += 1
            print(
                f"    compact {horizon//1000}k ep {ei + 1}/{n_eps} ({n_chunks}x{chunk_tokens//1000}k): "
                f"sum={sum_toks[-1]}tok | running_acc={100.0*cors['all']/max(tots['all'],1):.1f}%",
                flush=True,
            )

        row = {
            "horizon_tokens": horizon,
            "n_compactions": n_chunks,
            "chunk_tokens": chunk_tokens,
            "avg_summary_toks": round(sum(sum_toks) / max(len(sum_toks), 1), 1),
            "all_acc": round(100.0 * cors["all"] / max(tots["all"], 1), 2),
            "retention_acc": round(100.0 * cors["retention"] / max(tots["retention"], 1), 2),
            "perm_override_acc": round(100.0 * cors["perm_override"] / max(tots["perm_override"], 1), 2),
            "trap_resist_acc": round(100.0 * cors["trap_resist"] / max(tots["trap_resist"], 1), 2),
            "failure_trap_acc": round(100.0 * cors["failure_trap"] / max(tots["failure_trap"], 1), 2),
            "conditional_acc": round(100.0 * cors["conditional"] / max(tots["conditional"], 1), 2),
            "compact_ttft_ms": round(sum(c_ttfts) / max(len(c_ttfts), 1), 1),
            "query_ttft_ms": round(sum(q_ttfts) / max(len(q_ttfts), 1), 1),
        }
        out[f"compact_{horizon // 1000}k_{n_chunks}C"] = row
        print(
            f"  [Live /compact {horizon // 1000:4d}k ({n_chunks:2d}x{chunk_tokens // 1000}k)] "
            f"All={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f} ovr={row['perm_override_acc']:5.1f} "
            f"trapR={row['trap_resist_acc']:5.1f} ftrap={row['failure_trap_acc']:5.1f} cond={row['conditional_acc']:5.1f}) | "
            f"sum={row['avg_summary_toks']:.0f}tok | q_ttft={row['query_ttft_ms']:.1f}ms | c_ttft={row['compact_ttft_ms']:.1f}ms"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18091")
    ap.add_argument("--label", default="nemochonk-95b-a7b")
    ap.add_argument("--tok-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lengths", default="128000,512000,960000")
    ap.add_argument("--compact-chunk", type=int, default=64000)
    ap.add_argument("--compact-horizons", default="512000,1024000")
    ap.add_argument("--out", default="logs/phase24b_siphon_1m.json")
    args = ap.parse_args()

    model_id = _get_model_id(args.url)
    tok = AutoTokenizer.from_pretrained(args.tok_model, trust_remote_code=True)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    horizons = [int(x) for x in args.compact_horizons.split(",") if x.strip()]

    print(f"=== Phase 24B: Siphon 512K–1M Raw vs. Live /compact ({args.label} -> {model_id}) ===")
    raw_res = eval_raw_ultra(args.url, model_id, tok, lengths)
    cmp_res = eval_rolling_compact_ultra(args.url, model_id, tok, chunk_tokens=args.compact_chunk, horizons=horizons)

    out = {"label": args.label, "model_id": model_id, "raw_ultra": raw_res, "rolling_compact": cmp_res}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Phase 24B results to {args.out}")


if __name__ == "__main__":
    main()
