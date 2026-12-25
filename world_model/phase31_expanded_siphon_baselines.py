"""
Phase 31: Expanded Long-Context & Rolling Compaction Baselines — Closing Limitation #3a:
  1. Large 30B-95B Siphon Models (Qwen4-35B-A3B, Muse-Glimmer-30B, NemoChonk-95B-A7B):
     - Expand rolling live `/compact` (4C, 8C, 16C with 4k chunks) from n=2 (14 queries) to
       n=8 episodes (56 queries per horizon, per-episode mean +/- std).
     - Uses `/home/hxyulin/.local/bin/siphon serve` with CUDA 13 toolkit PATH/LD_LIBRARY_PATH.
  2. Smaller Native Long-Context Models (Qwen3-4B-Instruct-2507 [256k], Qwen2.5-7B-Instruct-1M [1M]):
     - Native PyTorch BF16 SDPA with chunked prefill (4,096 tok/chunk, DynamicCache):
       * Raw uncompacted multi-context sessions across 64k / 128k / 256k (n=4 episodes, 28 queries)
         measuring exact cold TTFT, prefill tok/s, and 7-query accuracy.
       * Rolling live `/compact` (4C, 8C, 16C, 4k chunks, n=8 episodes, 56 queries per horizon).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from world_model.phase24b_siphon_1m_compaction import (
    _build_chunked_filler,
    _chat_stream,
    _clean_answer,
    _get_model_id,
    build_raw_transcript,
    build_ultra_episodes,
)
from world_model.qwen3_256k_gru_eval import _norm_match


SIPHON_BIN = "/home/hxyulin/.local/bin/siphon"
CU13_ROOT = "/home/hxyulin/.local/state/inkling-ingine-bench/source/.cuda-toolkit/nvidia/cu13"

SIPHON_MODELS = [
    {
        "key": "qwen4_35b_a3b",
        "label": "Qwen4-35B-A3B",
        "dir": "/home/hxyulin/models/qwen4-35b-a3b-nvidia-nvfp4",
        "serve_args": ["--preset", "latency", "--context", "65536"],
        "compact_chunk": 4000,
        "compact_cycles": [4, 8, 16],
        "compact_episodes": 8,
    },
    {
        "key": "muse_glimmer_30b",
        "label": "Muse-Glimmer-30B",
        "dir": "/home/hxyulin/models/Muse-Glimmer-1.5-30B-NVFP4",
        "serve_args": ["--preset", "latency", "--context", "65536"],
        "compact_chunk": 4000,
        "compact_cycles": [4, 8, 16],
        "compact_episodes": 8,
    },
    {
        "key": "nemochonk_95b_a7b",
        "label": "NemoChonk-95B-A7B",
        "dir": "/home/hxyulin/models/NemoChonk-Nano-95B-A7B-Siphon-5090-1m-v3",
        "serve_args": ["--preset", "latency", "--context", "65536"],
        "compact_chunk": 4000,
        "compact_cycles": [4, 8, 16],
        "compact_episodes": 8,
    },
]

PYTORCH_SMALL_MODELS = [
    {
        "key": "qwen25_7b_instruct_1m",
        "label": "Qwen2.5-7B-Instruct-1M",
        "model_id": "Qwen/Qwen2.5-7B-Instruct-1M",
        "raw_lengths": [64000, 128000, 256000],
        "raw_episodes": 4,
        "compact_chunk": 4000,
        "compact_cycles": [4, 8, 16],
        "compact_episodes": 8,
    },
    {
        "key": "qwen3_4b_instruct",
        "label": "Qwen3-4B-Instruct-2507",
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "raw_lengths": [64000, 128000, 256000],
        "raw_episodes": 4,
        "compact_chunk": 4000,
        "compact_cycles": [4, 8, 16],
        "compact_episodes": 8,
    },
]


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


def _wait_ready(url: str, proc: subprocess.Popen, timeout_s: int = 300) -> Optional[str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        try:
            return _get_model_id(url)
        except Exception:
            time.sleep(1.5)
    return None


def _start_siphon(model_dir: str, port: int, extra_args: List[str], log_path: str) -> Tuple[subprocess.Popen, Optional[str]]:
    env = os.environ.copy()
    cu_bin = os.path.join(CU13_ROOT, "bin")
    cu_lib = os.path.join(CU13_ROOT, "lib")
    env["PATH"] = f"{cu_bin}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{cu_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [SIPHON_BIN, "serve", model_dir, "--host", "127.0.0.1", "--port", str(port), "--default-reasoning-effort", "off"] + extra_args
    print(f"  [Siphon] Launching: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid, env=env)
    url = f"http://127.0.0.1:{port}"
    mid = _wait_ready(url, proc, timeout_s=300)
    if mid is None:
        _stop_siphon(proc)
        try:
            tail = Path(log_path).read_text(errors="ignore")[-1500:]
            print(f"  [Siphon] Launch failed; log tail:\n{tail}", flush=True)
        except Exception:
            pass
    return proc, mid


def _stop_siphon(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(3.0)


@torch.no_grad()
def _pytorch_chat_chunked(
    llm,
    tok,
    messages: List[dict],
    device: torch.device,
    max_new_tokens: int = 160,
    prefill_chunk: int = 4096,
) -> Tuple[str, float]:
    """Exact greedy chat generation with chunked prefill (fits up to 256k tokens in 32 GB VRAM!)."""
    prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(prompt_str, add_special_tokens=False)
    n_tok = len(ids)
    eos_id = tok.eos_token_id
    cache = DynamicCache()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = None
    for off in range(0, n_tok, prefill_chunk):
        chunk = torch.tensor([ids[off : off + prefill_chunk]], dtype=torch.long, device=device)
        out = llm(input_ids=chunk, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        del out
    nxt = int(logits.argmax(dim=-1).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = []
    if nxt != eos_id:
        gen_ids.append(nxt)
        for _ in range(max_new_tokens - 1):
            cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
            out = llm(input_ids=cur, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax().item())
            del out
            if nxt == eos_id:
                break
            gen_ids.append(nxt)

    del cache
    torch.cuda.empty_cache()
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), ttft_ms


def eval_rolling_compact_generic(
    chat_fn, tok, chunk_tokens: int = 4000, cycles: List[int] = [4, 8, 16], n_eps: int = 8
) -> dict:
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
    for n_chunks in cycles:
        horizon = n_chunks * chunk_tokens
        eps = build_ultra_episodes(n_eps, seed=900 + n_chunks)
        tots = {"all": 0, "retention": 0, "perm_override": 0, "trap_resist": 0, "failure_trap": 0, "conditional": 0}
        cors = {k: 0 for k in tots}
        ep_accs, q_ttfts, c_ttfts, sum_toks = [], [], [], []

        for ei, ep in enumerate(eps):
            bins: List[List[str]] = [[] for _ in range(n_chunks)]
            for pos, txt in ep.events:
                bi = min(n_chunks - 1, int(pos * n_chunks))
                bins[bi].append(txt)

            running_summary = "(Start of session; no prior summary.)"
            for ci in range(n_chunks):
                ev_txt = "\n".join(f"[EVENT] {x}" for x in bins[ci])
                filler = _build_chunked_filler(tok, max(2048, chunk_tokens - 1024), seed_offset=ei * 100000 + ci * 1000)
                chunk_body = f"=== PRIOR SUMMARY ===\n{running_summary}\n\n=== LATEST {chunk_tokens // 1000}K CHUNK (#{ci + 1}/{n_chunks}) ===\n{ev_txt}\n\n{filler}"
                raw_sum, c_ms = chat_fn(
                    [{"role": "system", "content": compact_prompt}, {"role": "user", "content": chunk_body}],
                    max_tokens=220,
                )
                running_summary = re.sub(r"<think>.*?</think>", "", raw_sum, flags=re.DOTALL).strip() or raw_sum.strip()
                c_ttfts.append(c_ms)

            sum_toks.append(len(tok.encode(running_summary, add_special_tokens=False)))
            ep_ok = 0
            for q in ep.queries:
                raw_ans, q_ms = chat_fn(
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"=== COMPACTED SESSION SUMMARY ({horizon // 1000}k session, {n_chunks} compactions) ===\n{running_summary}\n\nQuestion: {q.question}\nReply with ONLY the exact value:"},
                    ],
                    max_tokens=24,
                )
                pred = _clean_answer(raw_ans)
                q_ttfts.append(q_ms)
                ok = _norm_match(pred, q.answer)
                tots["all"] += 1
                tots[q.qtype] += 1
                if ok:
                    cors["all"] += 1
                    cors[q.qtype] += 1
                    ep_ok += 1
            ep_accs.append(100.0 * ep_ok / len(ep.queries))
            print(
                f"    [Compact {n_chunks:2d}C ({horizon//1000:2d}k)] ep {ei+1}/{n_eps} | sum={sum_toks[-1]}tok | ep_acc={ep_accs[-1]:.1f}% | running={100.0*cors['all']/max(tots['all'],1):.1f}%",
                flush=True,
            )

        row = {
            "n_episodes": n_eps,
            "n_queries": tots["all"],
            "horizon_tokens": horizon,
            "n_compactions": n_chunks,
            "chunk_tokens": chunk_tokens,
            "avg_summary_toks": round(sum(sum_toks) / max(len(sum_toks), 1), 1),
            "all_acc": round(100.0 * cors["all"] / max(tots["all"], 1), 2),
            "ep_acc_stats": _mean_std(ep_accs),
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
            f"  >> [Compact {n_chunks:2d}C | n={n_eps}, {tots['all']}q] All={row['all_acc']:5.1f}% "
            f"(ep={row['ep_acc_stats']['mean']}±{row['ep_acc_stats']['std']}%) | "
            f"ret={row['retention_acc']:.1f} ovr={row['perm_override_acc']:.1f} trapR={row['trap_resist_acc']:.1f} "
            f"ftrap={row['failure_trap_acc']:.1f} cond={row['conditional_acc']:.1f} | q_ttft={row['query_ttft_ms']:.1f}ms",
            flush=True,
        )
    return out


def eval_raw_multi_generic(chat_fn, tok, lengths: List[int], n_eps: int = 4) -> dict:
    sys_msg = (
        "You are an autonomous software engineering assistant. Track all standing workspace policies, "
        "permanent overrides, rejected/temporary exceptions (which do NOT overwrite permanent policies), "
        "failed commands from incident alerts, and conditional policies ('do A unless event X occurred'). "
        "Answer all numbered questions concisely as `1: <exact value>` through `7: <exact value>`, one per line, no explanations."
    )
    out = {}
    for tgt in lengths:
        eps = build_ultra_episodes(n_eps, seed=700 + tgt // 1000)
        tots = {"all": 0, "retention": 0, "perm_override": 0, "trap_resist": 0, "failure_trap": 0, "conditional": 0}
        cors = {k: 0 for k in tots}
        ep_accs, cold_ttfts, tok_lens = [], [], []
        failed = False

        for ei, ep in enumerate(eps):
            transcript, actual_toks = build_raw_transcript(ep, tok, tgt, ei)
            q_block = "\n".join(f"{qi + 1}. {q.question}" for qi, q in enumerate(ep.queries))
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"{transcript}\n\nAnswer each question with ONLY the exact short value in format `N: <value>`:\n{q_block}"},
            ]
            try:
                raw, ttft_ms = chat_fn(msgs, max_tokens=160)
            except Exception as e:
                print(f"    [Raw {tgt//1000}k ep {ei+1}] FAILED ({type(e).__name__}: {e}); skipping length.", flush=True)
                out[f"raw_{tgt // 1000}k"] = {"error": f"{type(e).__name__}: {e}"}
                torch.cuda.empty_cache()
                failed = True
                break
            tok_lens.append(actual_toks)
            cold_ttfts.append(ttft_ms)

            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip() or raw.strip()
            ans_map: Dict[int, str] = {}
            non_empty = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            for ln in non_empty:
                m = re.match(r"^\s*[\*\-]*\s*Q?(\d+)[\.\:\)]\s*(.+)$", ln)
                if m:
                    ans_map[int(m.group(1))] = m.group(2).strip().strip("`\"'")
            ep_ok = 0
            for qi, q in enumerate(ep.queries):
                pred = ans_map.get(qi + 1, non_empty[qi].strip("`\"'") if qi < len(non_empty) else "")
                ok = _norm_match(pred, q.answer)
                tots["all"] += 1
                tots[q.qtype] += 1
                if ok:
                    cors["all"] += 1
                    cors[q.qtype] += 1
                    ep_ok += 1
            ep_accs.append(100.0 * ep_ok / len(ep.queries))
            print(
                f"    [Raw {tgt//1000:3d}k] ep {ei+1}/{n_eps} ({actual_toks:,} tok): cold={ttft_ms/1000.0:.2f}s "
                f"({actual_toks/max(ttft_ms/1000.0,1e-3):,.0f} tok/s) | ep_acc={ep_accs[-1]:.1f}%",
                flush=True,
            )

        if failed:
            continue
        avg_tok = sum(tok_lens) / max(len(tok_lens), 1)
        avg_cold = sum(cold_ttfts) / max(len(cold_ttfts), 1)
        row = {
            "n_episodes": n_eps,
            "n_queries": tots["all"],
            "avg_tokens": round(avg_tok, 0),
            "all_acc": round(100.0 * cors["all"] / max(tots["all"], 1), 2),
            "ep_acc_stats": _mean_std(ep_accs),
            "retention_acc": round(100.0 * cors["retention"] / max(tots["retention"], 1), 2),
            "perm_override_acc": round(100.0 * cors["perm_override"] / max(tots["perm_override"], 1), 2),
            "trap_resist_acc": round(100.0 * cors["trap_resist"] / max(tots["trap_resist"], 1), 2),
            "failure_trap_acc": round(100.0 * cors["failure_trap"] / max(tots["failure_trap"], 1), 2),
            "conditional_acc": round(100.0 * cors["conditional"] / max(tots["conditional"], 1), 2),
            "cold_ttft_ms": round(avg_cold, 1),
            "prefill_tok_s": round(avg_tok / max(avg_cold / 1000.0, 1e-3), 1),
        }
        out[f"raw_{tgt // 1000}k"] = row
        print(
            f"  >> [Raw {tgt//1000:3d}k | n={n_eps}, {tots['all']}q] All={row['all_acc']:5.1f}% "
            f"(ep={row['ep_acc_stats']['mean']}±{row['ep_acc_stats']['std']}%) | "
            f"cold={row['cold_ttft_ms']:.0f}ms ({row['prefill_tok_s']:.0f} tok/s)",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="logs/phase31_expanded_siphon_baselines.json")
    args = ap.parse_args()

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    results = {}
    if os.path.exists(args.out):
        try:
            prev = json.load(open(args.out))
            # Keep only successful entries
            results = {k: v for k, v in prev.items() if isinstance(v, dict) and "error" not in v}
        except Exception:
            results = {}

    default_tok_dir = "/home/hxyulin/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
    count_tok = AutoTokenizer.from_pretrained(default_tok_dir, local_files_only=True)

    # Part 1: 30B-95B Siphon Models (n=8 rolling compaction, 56 queries per horizon)
    for spec in SIPHON_MODELS:
        key = spec["key"]
        if (only_set and key not in only_set) or key in results:
            continue
        print(f"\n==================== Phase 31 (Siphon): {spec['label']} ====================", flush=True)
        log_path = f"/tmp/siphon_p31_{key}.log"
        proc, mid = _start_siphon(spec["dir"], args.port, spec["serve_args"], log_path)
        if mid is None:
            results[key] = {"label": spec["label"], "error": "siphon_launch_failed"}
            _save(args.out, results)
            continue

        url = f"http://127.0.0.1:{args.port}"
        def _siphon_chat(msgs, max_tokens=160, _u=url, _m=mid):
            txt, ttft, _ = _chat_stream(_u, _m, msgs, max_tokens=max_tokens, timeout=300)
            return txt, ttft

        entry = {"label": spec["label"], "backend": "siphon", "model_id": mid, "rolling_compact": {}}
        try:
            entry["rolling_compact"] = eval_rolling_compact_generic(
                _siphon_chat, count_tok, chunk_tokens=spec["compact_chunk"], cycles=spec["compact_cycles"], n_eps=spec["compact_episodes"]
            )
            results[key] = entry
            _save(args.out, results)
        finally:
            _stop_siphon(proc)

    # Part 2: Smaller Native Long-Context Models (PyTorch BF16 SDPA, 64k/128k/256k raw + n=8 rolling compaction)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for spec in PYTORCH_SMALL_MODELS:
        key = spec["key"]
        if (only_set and key not in only_set) or key in results:
            continue
        print(f"\n==================== Phase 31 (PyTorch SDPA): {spec['label']} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(spec["model_id"], local_files_only=True)
        llm = AutoModelForCausalLM.from_pretrained(
            spec["model_id"], dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(device)
        llm.eval()

        def _pt_chat(msgs, max_tokens=160, _l=llm, _t=tok):
            return _pytorch_chat_chunked(_l, _t, msgs, device, max_new_tokens=max_tokens, prefill_chunk=4096)

        entry = {"label": spec["label"], "backend": "pytorch_sdpa_bf16", "model_id": spec["model_id"], "raw_multi": {}, "rolling_compact": {}}
        entry["raw_multi"] = eval_raw_multi_generic(_pt_chat, tok, spec["raw_lengths"], n_eps=spec["raw_episodes"])
        results[key] = entry
        _save(args.out, results)

        entry["rolling_compact"] = eval_rolling_compact_generic(
            _pt_chat, tok, chunk_tokens=spec["compact_chunk"], cycles=spec["compact_cycles"], n_eps=spec["compact_episodes"]
        )
        results[key] = entry
        _save(args.out, results)

        del llm
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== Phase 31 Expanded Baselines COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
