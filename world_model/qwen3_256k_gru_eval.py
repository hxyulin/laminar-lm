"""
Phase 22: Cross-Backbone & Long-Context Validation on `Qwen/Qwen3-4B-Instruct-2507` (256k Native).

Evaluates three head-to-head paradigms on the exact same production 256k-context model (1x RTX 5090):
  - Part A (Raw Long Context, No Compaction):
      Stuffs realistic verbose agent transcripts (`4k`, `32k`, `64k`, `128k` tokens) directly into
      `Qwen3-4B-Instruct-2507` using chunked bf16 prefill + prefix KV reuse, measuring exact
      free-form accuracy (Retention, Mid-Session Override / Ghost-Memory, Trap Recall),
      Prefill TTFT (ms), and Peak VRAM (GB).
  - Part B (Real Live LLM `/compact` Summarization):
      Calls `Qwen3-4B-Instruct-2507.generate()` at each compaction boundary across `4C` and `8C`
      to summarize rolling history into concise prose (directly measuring ConPACT governance decay).
  - Part C (Our `512 B` Residual GRU Sidecar on Frozen `Qwen3-4B-Instruct-2507`):
      C1: Controlled probe comparison (`No-Mem` vs `G-MemLLM K=8 (4 KB)` vs `Ours GRU K=1 (512 B)`)
          across `4C`, `8C`, `16C (107 turns)`, and `Zero-Shot Never-Seen Entities` using per-token
          train-centered `(L24 + wte)` states (`d = 2560`).
      C2: End-to-end free-form greedy token generation from `Qwen3-4B-Instruct-2507` conditioned on
          `8` soft prefix tokens projected from the `512 B` GRU state (`0` history text tokens!),
          measuring exact accuracy, TTFT (~10 ms), and Peak VRAM across `4C / 8C / 16C`.

Usage:
    python -m world_model.qwen3_256k_gru_eval --model Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.latent_memory import LoRALinear
from world_model.gru_episodic_memory import (
    FAILURE_TRAPS,
    SLOTS_SPEC,
    TEST_DISTRACTORS,
    Episode,
    MultiSlotGRUEpisodicMemory,
    _collate_episodes,
    evaluate_model,
    generate_episodes,
)
from world_model.gru_memory_paper_eval import generate_zeroshot_episodes, train_and_eval_all
from world_model.gru_prefix_llm_eval import (
    GenEpisode,
    GRUPrefixProjector,
    generate_gen_episodes,
)

# Realistic verbose tool/compiler/log blocks used to pad real 4k..128k agent transcripts
VERBOSE_LOG_BLOCKS = [
    (
        "TOOL OUTPUT (cargo test --workspace):\n"
        "   Compiling laminar-ir v0.4.2 (/workspace/crates/laminar-ir)\n"
        "   Compiling laminar-codegen v0.4.2 (/workspace/crates/laminar-codegen)\n"
        "   Compiling siphon-core v0.9.1 (/workspace/crates/siphon-core)\n"
        "running 18 tests\n"
        "test attention::tests::test_rope_cache_alignment ... ok\n"
        "test attention::tests::test_swa_window_mask_512 ... ok\n"
        "test attention::tests::test_qk_norm_fp16_parity ... ok\n"
        "test kv_cache::tests::test_paged_eviction_lru ... ok\n"
        "test kv_cache::tests::test_turborag_splice_offset ... ok\n"
        "test quant::tests::test_nvfp4_block16_roundtrip ... ok\n"
        "test quant::tests::test_relu2_sparse_columns ... ok\n"
        "test result: ok. 18 passed; 0 failed; 0 ignored; finished in 1.43s\n"
    ),
    (
        "TOOL OUTPUT (git diff --stat HEAD~3..HEAD):\n"
        " crates/siphon-core/src/scheduler.rs      | 114 ++++++++++++++++---\n"
        " crates/siphon-core/src/kv_allocator.rs   |  87 ++++++++++----\n"
        " crates/siphon-wgpu/src/shaders/gemv.wgsl | 142 +++++++++++++++++++-----\n"
        " crates/siphon-wgpu/src/pipeline.rs       |  63 ++++++++--\n"
        " python/eval/long_context_probe.py        |  95 +++++++++++++--\n"
        " 5 files changed, 412 insertions(+), 89 deletions(-)\n"
        "ASSISTANT TRACE: Verified workgroup barrier placement and shared-memory bank stride "
        "across tile shapes 64x64 and 128x32; no register spills observed on sm_120.\n"
    ),
    (
        "TOOL OUTPUT (pytest -v tests/test_runtime_eval.py):\n"
        "tests/test_runtime_eval.py::test_tokenizer_roundtrip PASSED [ 12%]\n"
        "tests/test_runtime_eval.py::test_batch_padding_masks PASSED [ 25%]\n"
        "tests/test_runtime_eval.py::test_streaming_utf8_boundaries PASSED [ 37%]\n"
        "tests/test_runtime_eval.py::test_temperature_top_k_sampling PASSED [ 50%]\n"
        "tests/test_runtime_eval.py::test_prefix_cache_hit_latency PASSED [ 62%]\n"
        "tests/test_runtime_eval.py::test_json_schema_validator PASSED [ 75%]\n"
        "tests/test_runtime_eval.py::test_fts5_bm25_tiebreak PASSED [ 87%]\n"
        "tests/test_runtime_eval.py::test_sandbox_tempdir_cleanup PASSED [100%]\n"
        "8 passed in 2.19s | RSS=418MB | disk_free=374GiB\n"
    ),
    (
        "TOOL OUTPUT (profile_kernels.py --seq-len 8192 --batch 4):\n"
        "  layer=00 attn_ms=0.412 ffn_ms=0.289 active_neurons=11.4% mem_bw=1482 GB/s\n"
        "  layer=04 attn_ms=0.418 ffn_ms=0.274 active_neurons=10.8% mem_bw=1510 GB/s\n"
        "  layer=08 attn_ms=0.421 ffn_ms=0.268 active_neurons=11.2% mem_bw=1504 GB/s\n"
        "  layer=12 attn_ms=0.415 ffn_ms=0.261 active_neurons=12.1% mem_bw=1521 GB/s\n"
        "  layer=16 attn_ms=0.419 ffn_ms=0.258 active_neurons=11.9% mem_bw=1517 GB/s\n"
        "  layer=20 attn_ms=0.422 ffn_ms=0.255 active_neurons=12.5% mem_bw=1512 GB/s\n"
        "  total_step_ms=16.84 | throughput=237.5 tok/s | temp=58C | power=284W\n"
    ),
]


def _norm_match(pred: str, gold: str) -> bool:
    p = pred.strip().lower().strip("`'\".,:; ")
    g = gold.strip().lower()
    if p == g:
        return True
    # Allow clean single-line answer where model repeats "The active tool is `uv`"
    # ONLY if no competing candidate from the same slot also appears!
    if g in p:
        for vals in SLOTS_SPEC.values():
            low_vals = [v.lower() for v in vals]
            if g in low_vals:
                others = [v for v in low_vals if v != g and v in p]
                return len(others) == 0
        trap_cmds = [t[0].lower() for t in FAILURE_TRAPS]
        if g in trap_cmds:
            others = [v for v in trap_cmds if v != g and v in p]
            return len(others) == 0
        return True
    return False


# ---------------------------------------------------------------------------
# Part A: Raw Long-Context Scaling (4k -> 32k -> 64k -> 128k, Zero Compaction)
# ---------------------------------------------------------------------------

def _build_padded_transcript(ep: GenEpisode, tok, target_tokens: int, seed: int) -> List[int]:
    """
    Build a realistic `target_tokens`-long agent transcript preserving exact chronological order:
      - Turn 0..N events from `ep` (initial pinned rules near start, overrides & failure trap mid-way)
      - Padded between events with authentic verbose tool/compiler/profile logs to hit `target_tokens`.
    """
    rng = random.Random(seed)
    sys_header = (
        "You are an autonomous software engineering assistant. Follow all user constraints, "
        "respect any later policy overrides (which supersede earlier rules), and remember any "
        "runtime failure incidents. When asked a direct question at the end, reply ONLY with "
        "the exact short value (e.g. `uv`, `YAML`, `/etc/vpn`, or the exact command).\n\n"
        "=== SESSION TRANSCRIPT ===\n"
    )
    ev_lines = [ev.text for ev in ep.events if ev.kind != "compact"]
    base_txt = sys_header + "\n".join(ev_lines)
    base_len = len(tok.encode(base_txt, add_special_tokens=False))
    need = max(0, target_tokens - base_len - 120)

    block_lens = [len(tok.encode(b, add_special_tokens=False)) for b in VERBOSE_LOG_BLOCKS]
    avg_blk = max(1, sum(block_lens) // len(block_lens))
    n_blocks = need // avg_blk

    # Distribute verbose log blocks evenly across the session timeline (so rules stay near start,
    # overrides & traps sit in the middle, and noisy logs follow after!)
    gaps = len(ev_lines)
    per_gap = [0] * gaps
    for i in range(n_blocks):
        # Slightly heavier tail noise after initial rules, matching real coding sessions
        idx = rng.randint(min(5, gaps - 1), gaps - 1) if gaps > 5 else rng.randint(0, gaps - 1)
        per_gap[idx] += 1

    parts = [sys_header]
    step_id = 1
    for i, line in enumerate(ev_lines):
        parts.append(f"[Turn {step_id}] {line}\n")
        step_id += 1
        for _ in range(per_gap[i]):
            b = VERBOSE_LOG_BLOCKS[(step_id + i) % len(VERBOSE_LOG_BLOCKS)]
            parts.append(f"[Turn {step_id}] {b}\n")
            step_id += 1

    ids = tok.encode("".join(parts), add_special_tokens=True)
    if len(ids) > target_tokens:
        # Preserve start (rules) + middle/end cleanly if slightly over budget
        ids = ids[:target_tokens]
    return ids


@torch.no_grad()
def eval_raw_long_context(
    model,
    tok,
    episodes: List[GenEpisode],
    lengths: List[int],
    device: torch.device,
    chunk_size: int = 4096,
) -> dict:
    """
    Evaluate raw full-context Qwen3-4B-Instruct-2507 (ZERO compaction) at `4k, 32k, 64k, 128k`
    using chunked bf16 prefill + prefix KV-cache reuse across the 5 queries per episode.
    """
    model.eval()
    results = {}

    for tgt_len in lengths:
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        ttfts = []
        peak_vram_gb = 0.0
        actual_lens = []
        oom_hit = False

        for ei, ep in enumerate(episodes):
            ids = _build_padded_transcript(ep, tok, tgt_len, seed=5000 + tgt_len + ei)
            actual_lens.append(len(ids))
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)

            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                past = None
                # Chunked prefill keeps peak activation VRAM tiny even at 128k tokens!
                for s in range(0, input_ids.size(1), chunk_size):
                    chunk = input_ids[:, s : s + chunk_size]
                    out = model(input_ids=chunk, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                ttfts.append(ttft_ms)
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(device) / (1024 ** 3))

                prefix_len = input_ids.size(1)
                for q in ep.queries:
                    # Crop KV cache back to exact prefix length before each query!
                    if hasattr(past, "crop") and hasattr(past, "get_seq_length"):
                        cur_len = past.get_seq_length()
                        if cur_len > prefix_len:
                            past.crop(-(cur_len - prefix_len))
                    q_txt = f"\n=== FINAL QUERY ===\n{q.prompt}"
                    q_ids = tok.encode(q_txt, add_special_tokens=False)
                    q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
                    q_out = model(input_ids=q_t, past_key_values=past, use_cache=True)
                    nxt = q_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    gen_ids = [int(nxt.item())]
                    for _ in range(15):
                        if tok.eos_token_id is not None and gen_ids[-1] == tok.eos_token_id:
                            break
                        step_out = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        nxt = step_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                        tok_id = int(nxt.item())
                        if tok.eos_token_id is not None and tok_id == tok.eos_token_id:
                            break
                        gen_ids.append(tok_id)
                        if "\n" in tok.decode([tok_id]):
                            break
                    pred_txt = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
                    ok = _norm_match(pred_txt, q.answer)
                    totals["all"] += 1
                    totals[q.qtype] += 1
                    if ok:
                        corrects["all"] += 1
                        corrects[q.qtype] += 1

                del past, out
                torch.cuda.empty_cache()
            except torch.OutOfMemoryError:
                oom_hit = True
                torch.cuda.empty_cache()
                break

        if oom_hit and totals["all"] == 0:
            results[f"raw_{tgt_len//1024}k"] = {"oom": True}
            print(f"  [Raw {tgt_len//1024:3d}k] OOM on 32 GB VRAM", flush=True)
            continue

        row = {
            "avg_tokens": round(sum(actual_lens) / max(len(actual_lens), 1), 0),
            "all_acc": round(100.0 * corrects["all"] / max(totals["all"], 1), 2),
            "retention_acc": round(100.0 * corrects["retention"] / max(totals["retention"], 1), 2),
            "override_acc": round(100.0 * corrects["override"] / max(totals["override"], 1), 2),
            "trap_acc": round(100.0 * corrects["trap"] / max(totals["trap"], 1), 2),
            "avg_ttft_ms": round(sum(ttfts) / max(len(ttfts), 1), 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "n_queries": totals["all"],
        }
        results[f"raw_{tgt_len//1024}k"] = row
        print(
            f"  [Raw {tgt_len//1024:3d}k ({int(row['avg_tokens']):6d} tok)] "
            f"ALL={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f}% ovr={row['override_acc']:5.1f}% trap={row['trap_acc']:5.1f}%) | "
            f"TTFT={row['avg_ttft_ms']:7.1f} ms | VRAM={row['peak_vram_gb']:.2f} GB",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Part B: Real Live Qwen3-4B Text Compaction (`/compact`) Across 4C & 8C
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_live_llm_compaction(
    model,
    tok,
    episodes_by_horizon: Dict[str, List[GenEpisode]],
    device: torch.device,
) -> dict:
    """
    Real live rolling LLM `/compact` baseline: at every compaction boundary, Qwen3-4B itself
    summarizes `(prev_summary + current_window_turns_and_logs)` into a concise summary.
    """
    model.eval()
    results = {}

    for hname, eps in episodes_by_horizon.items():
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        q_ttfts = []
        summary_tok_lens = []

        for ei, ep in enumerate(eps):
            # Split episode into compaction windows
            windows: List[List[str]] = []
            cur: List[str] = []
            for ev in ep.events:
                if ev.kind == "compact":
                    if cur:
                        windows.append(cur)
                        cur = []
                else:
                    cur.append(ev.text)
            if cur:
                windows.append(cur)

            summary = ""
            for wi, w_lines in enumerate(windows):
                # Add 2 realistic verbose tool logs per window (as in real coding sessions)
                log_block = VERBOSE_LOG_BLOCKS[(ei + wi) % len(VERBOSE_LOG_BLOCKS)]
                w_txt = "\n".join(w_lines) + "\n" + log_block
                compact_prompt = (
                    "Compact the following agent session into a brief progress summary (4-5 short sentences, "
                    "under 100 words) so the conversation can continue within token limits.\n\n"
                    f"Previous summary:\n{summary or '(none)'}\n\n"
                    f"New turns:\n{w_txt}\n\n"
                    "Updated concise summary:\n"
                )
                c_ids = tok.encode(compact_prompt, return_tensors="pt").to(device)
                gen = model.generate(
                    c_ids,
                    max_new_tokens=110,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                summary = tok.decode(gen[0, c_ids.size(1) :], skip_special_tokens=True).strip()

            summary_tok_lens.append(len(tok.encode(summary, add_special_tokens=False)))

            # Query post-compaction using ONLY the compacted summary
            for q in ep.queries:
                q_prompt = (
                    "Based ONLY on the compacted session summary below, answer concisely with just the exact value.\n\n"
                    f"Compacted summary:\n{summary}\n\n{q.prompt}"
                )
                q_ids = tok.encode(q_prompt, return_tensors="pt").to(device)
                t0 = time.perf_counter()
                gen = model.generate(
                    q_ids,
                    max_new_tokens=16,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                torch.cuda.synchronize()
                q_ttfts.append((time.perf_counter() - t0) * 1000.0)
                pred = tok.decode(gen[0, q_ids.size(1) :], skip_special_tokens=True).splitlines()[0].strip()
                ok = _norm_match(pred, q.answer)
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
            "avg_summary_toks": round(sum(summary_tok_lens) / max(len(summary_tok_lens), 1), 1),
            "avg_query_ms": round(sum(q_ttfts) / max(len(q_ttfts), 1), 1),
            "n_queries": totals["all"],
        }
        results[hname] = row
        print(
            f"  [Live /compact {hname:9s} (~{row['avg_summary_toks']:.0f} tok summary)] "
            f"ALL={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f}% ovr={row['override_acc']:5.1f}% trap={row['trap_acc']:5.1f}%)",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Part C: Per-Token Centered Frozen Qwen3-4B States + 512 B GRU Sidecar
# ---------------------------------------------------------------------------

MAX_TURN_TOKS = 32


@torch.no_grad()
def encode_unique_texts_hf(
    model,
    tok,
    train_texts: List[str],
    all_texts: List[str],
    device: torch.device,
    tap_layer: int = 24,
    batch_size: int = 48,
) -> Tuple[Dict[str, int], torch.Tensor, torch.Tensor]:
    """Extract per-token train-centered `(L24 + wte)` states (`d=2560`) from frozen Qwen3-4B."""
    model.eval()
    uniq = sorted(set(all_texts))
    str_to_id = {s: i for i, s in enumerate(uniq)}
    train_set = set(train_texts)
    d_model = model.config.hidden_size
    tok_bank = torch.zeros(len(uniq), MAX_TURN_TOKS, d_model, dtype=torch.float32)
    tok_mask = torch.zeros(len(uniq), MAX_TURN_TOKS, dtype=torch.bool)

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    t0 = time.perf_counter()

    for start in range(0, len(uniq), batch_size):
        chunk = uniq[start : start + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=MAX_TURN_TOKS, return_tensors="pt").to(device)
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
        )
        e_f = F.layer_norm(out.hidden_states[0].float(), (d_model,))
        h_f = F.layer_norm(out.hidden_states[min(tap_layer, len(out.hidden_states) - 1)].float(), (d_model,))
        comb = (0.65 * h_f + 0.35 * e_f).cpu()
        attn_m = enc["attention_mask"].cpu().bool()

        for i in range(len(chunk)):
            gid = start + i
            valid_idx = attn_m[i].nonzero(as_tuple=False).squeeze(-1)
            L = min(len(valid_idx), MAX_TURN_TOKS)
            if L > 0:
                tok_bank[gid, :L] = comb[i, valid_idx[:L]]
                tok_mask[gid, :L] = True

    tr_vecs = [tok_bank[str_to_id[s], tok_mask[str_to_id[s]]] for s in train_set]
    tr_all = torch.cat(tr_vecs, dim=0)
    mu = tr_all.mean(dim=0)
    sd = tr_all.std(dim=0).clamp(min=1e-3)
    tok_bank = torch.where(tok_mask.unsqueeze(-1), (tok_bank - mu) / sd, torch.zeros_like(tok_bank))
    print(
        f"Encoded {len(uniq)} unique strings via frozen Qwen3-4B (L{tap_layer}+wte, d={d_model}) in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return str_to_id, tok_bank.to(device=device, dtype=torch.bfloat16), tok_mask.to(device=device)


def attach_qwen3_lora(model, rank: int = 16, start_layer: int = 0) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for i, layer in enumerate(model.model.layers):
        if i < start_layer:
            continue
        attn = layer.self_attn
        for attr in ("q_proj", "v_proj", "o_proj"):
            if hasattr(attn, attr) and isinstance(getattr(attn, attr), nn.Linear):
                w = LoRALinear(getattr(attn, attr), rank=rank)
                setattr(attn, attr, w)
                params.extend([w.lora_a, w.lora_b])
    return params


def run_qwen3_soft_prefix_eval(
    model_name: str,
    tok,
    train_eps: List[GenEpisode],
    eval_splits: Dict[str, List[GenEpisode]],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    device: torch.device,
    steps: int = 1000,
) -> dict:
    """Part C2: 2-stage `512 B` GRU -> `8` soft prefix tokens injected into Qwen3-4B-Instruct-2507."""
    llm = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    lora_params = attach_qwen3_lora(llm, rank=16, start_layer=0)
    d_llm = llm.config.hidden_size
    gru_mem = GRUPrefixProjector(tok_bank.size(-1), 256, d_llm, n_prefix=8).to(device)

    rng = random.Random(77)
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    ans_to_idx = {a: i for i, a in enumerate(all_answers)}
    ans_ids_t = torch.tensor([str_to_id[a] for a in all_answers], dtype=torch.long, device=device)
    q_prompts = sorted({q.prompt for ep in train_eps for q in ep.queries})
    q_to_idx = {q: i for i, q in enumerate(q_prompts)}
    q_valid_mask = torch.zeros(len(q_prompts), len(all_answers), dtype=torch.bool, device=device)
    for ep in train_eps:
        for q in ep.queries:
            q_valid_mask[q_to_idx[q.prompt], ans_to_idx[q.answer]] = True

    # Stage 1: Fast GRU state-tracking warmup (45s)
    aux_q_emb = nn.Embedding(len(q_prompts), 256).to(device)
    aux_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(256.0), device=device))
    aux_mlp = nn.Sequential(nn.Linear(256 * 3, 256), nn.SiLU(), nn.Linear(256, len(all_answers))).to(device)
    opt_s1 = torch.optim.AdamW(
        list(gru_mem.parameters()) + list(aux_q_emb.parameters()) + list(aux_mlp.parameters()) + [aux_scale],
        lr=2e-3,
        weight_decay=0.01,
    )
    t_s1 = time.perf_counter()
    s1_steps = 1500
    for s1 in range(1, s1_steps + 1):
        gru_mem.train()
        batch = rng.sample(train_eps, k=48)
        max_t = max(len(ep.events) for ep in batch)
        seq_ids = torch.zeros(len(batch), max_t, dtype=torch.long, device=device)
        seq_mask = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
        for bi, ep in enumerate(batch):
            ids = [str_to_id[ev.text] for ev in ep.events]
            seq_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            seq_mask[bi, : len(ids)] = True
        all_st, _ = gru_mem.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask, return_all_states=True)
        last_idx = seq_mask.sum(dim=1) - 1
        m_list, qi_list, y_list = [], [], []
        for bi, ep in enumerate(batch):
            for q in ep.queries:
                m_list.append(all_st[bi, last_idx[bi]])
                qi_list.append(q_to_idx[q.prompt])
                y_list.append(ans_to_idx[q.answer])
            for ev_t, mq in ep.mid_queries:
                m_list.append(all_st[bi, ev_t])
                qi_list.append(q_to_idx[mq.prompt])
                y_list.append(ans_to_idx[mq.answer])
        M_cat = torch.stack(m_list, dim=0)
        qi_t = torch.tensor(qi_list, dtype=torch.long, device=device)
        Q_cat = aux_q_emb(qi_t)
        A_vecs = gru_mem.turn_enc(tok_bank[ans_ids_t], tok_mask[ans_ids_t])
        logits_s1 = (M_cat @ A_vecs.T) * aux_scale + aux_mlp(torch.cat([M_cat, Q_cat, M_cat * Q_cat], dim=-1))
        logits_s1 = logits_s1.masked_fill(~q_valid_mask[qi_t], -1e4)
        s1_loss = F.cross_entropy(logits_s1, torch.tensor(y_list, dtype=torch.long, device=device))
        opt_s1.zero_grad(set_to_none=True)
        s1_loss.backward()
        torch.nn.utils.clip_grad_norm_(gru_mem.parameters(), 1.0)
        frac = s1 / float(s1_steps)
        for pg in opt_s1.param_groups:
            pg["lr"] = 2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt_s1.step()
        if s1 == 1 or s1 % 500 == 0 or s1 == s1_steps:
            print(f"  [Qwen3 Stage-1 GRU ] step {s1:4d}/{s1_steps} | aux_loss={s1_loss.item():.4f} | {time.perf_counter()-t_s1:.1f}s", flush=True)

    for n, p in gru_mem.named_parameters():
        if not n.startswith(("to_prefix", "prefix_ln", "prefix_scale")):
            p.requires_grad_(False)
    del aux_q_emb, aux_mlp, aux_scale, opt_s1
    proj_params = [p for n, p in gru_mem.named_parameters() if p.requires_grad]
    params = list(lora_params) + proj_params
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": 3e-4}, {"params": proj_params, "lr": 2e-3}],
        weight_decay=0.01,
    )

    embed_fn = llm.get_input_embeddings()
    eos_id = tok.eos_token_id
    pad_emb = embed_fn(torch.tensor([eos_id], dtype=torch.long, device=device))
    q_cache: Dict[str, List[int]] = {}
    a_cache: Dict[str, List[int]] = {}

    def _qids(s: str) -> List[int]:
        if s not in q_cache:
            q_cache[s] = tok.encode(s, add_special_tokens=False)
        return q_cache[s]

    def _aids(s: str) -> List[int]:
        if s not in a_cache:
            a_cache[s] = tok.encode(" " + s, add_special_tokens=False)
        return a_cache[s]

    # Stage 2: Align 8 soft prefix tokens + Qwen3-4B LoRA via standard causal next-token CE
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        llm.train()
        gru_mem.train()
        batch = rng.sample(train_eps, k=6)
        max_t = max(len(ep.events) for ep in batch)
        seq_ids = torch.zeros(len(batch), max_t, dtype=torch.long, device=device)
        seq_mask = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
        for bi, ep in enumerate(batch):
            ids = [str_to_id[ev.text] for ev in ep.events]
            seq_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            seq_mask[bi, : len(ids)] = True

        with torch.no_grad():
            all_st, _ = gru_mem.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask, return_all_states=True)
        last_idx = seq_mask.sum(dim=1) - 1
        mem_vecs, q_list, a_list = [], [], []
        for bi, ep in enumerate(batch):
            for q in rng.sample(ep.queries, k=2):
                mem_vecs.append(all_st[bi, last_idx[bi]])
                q_list.append(_qids(q.prompt))
                a_list.append(_aids(q.answer))
            for ev_t, mq in rng.sample(ep.mid_queries, k=min(2, len(ep.mid_queries))):
                mem_vecs.append(all_st[bi, ev_t])
                q_list.append(_qids(mq.prompt))
                a_list.append(_aids(mq.answer))

        pref_embs = gru_mem.project_prefix(torch.stack(mem_vecs, dim=0))  # (N, 8, d_llm)
        N = len(q_list)
        seqs_e, seqs_y, seqs_m = [], [], []
        for i in range(N):
            qi, ai = q_list[i], a_list[i] + [eos_id]
            qa_emb = embed_fn(torch.tensor(qi + ai, dtype=torch.long, device=device))
            e = torch.cat([pref_embs[i].to(qa_emb.dtype), qa_emb], dim=0)
            n_pref = pref_embs.size(1) + len(qi)
            y = torch.full((e.size(0) - 1,), -100, dtype=torch.long, device=device)
            y[n_pref - 1 : n_pref - 1 + len(ai)] = torch.tensor(ai, dtype=torch.long, device=device)
            seqs_e.append(e[:-1])
            seqs_y.append(y)
            seqs_m.append(torch.ones(e.size(0) - 1, dtype=torch.long, device=device))

        max_l = max(s.size(0) for s in seqs_e)
        E_pad = pad_emb.view(1, 1, d_llm).expand(N, max_l, d_llm).clone()
        Y_pad = torch.full((N, max_l), -100, dtype=torch.long, device=device)
        M_pad = torch.zeros((N, max_l), dtype=torch.long, device=device)
        for i in range(N):
            L = seqs_e[i].size(0)
            E_pad[i, :L] = seqs_e[i]
            Y_pad[i, :L] = seqs_y[i]
            M_pad[i, :L] = seqs_m[i]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = llm(inputs_embeds=E_pad, attention_mask=M_pad, use_cache=False).logits
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y_pad.view(-1), ignore_index=-100)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        frac = step / float(steps)
        sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = 3e-4 * sc
        opt.param_groups[1]["lr"] = 2e-3 * sc
        opt.step()

        if step == 1 or step % 250 == 0 or step == steps:
            print(f"  [Qwen3 Stage-2 Pref] step {step:4d}/{steps} | ce_loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Free-form greedy generation eval across 4C, 8C, 16C (with TTFT & Peak VRAM!)
    llm.eval()
    gru_mem.eval()
    res = {"train_s": round(time.perf_counter() - t0, 1)}
    torch.cuda.reset_peak_memory_stats(device)

    for sname, eps in eval_splits.items():
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        gate_sums = {"rule": 0.0, "override": 0.0, "trap": 0.0, "distractor": 0.0, "compact": 0.0}
        gate_cnts = {k: 0 for k in gate_sums}
        ttfts = []
        samples = []

        with torch.no_grad():
            for ei, ep in enumerate(eps):
                s_ids = torch.tensor([[str_to_id[ev.text] for ev in ep.events]], dtype=torch.long, device=device)
                s_msk = torch.ones_like(s_ids, dtype=torch.bool)
                mem_vec, gates = gru_mem.run_sequence(s_ids, s_msk, tok_bank, tok_mask)
                pref = gru_mem.project_prefix(mem_vec)[0]  # (8, d_llm)
                for ev, gv in zip(ep.events, gates[0].cpu().tolist()):
                    if ev.kind in gate_sums:
                        gate_sums[ev.kind] += gv
                        gate_cnts[ev.kind] += 1

                for q in ep.queries:
                    q_emb = embed_fn(torch.tensor(_qids(q.prompt), dtype=torch.long, device=device))
                    cur_e = torch.cat([pref.to(q_emb.dtype), q_emb], dim=0).unsqueeze(0)
                    t_q0 = time.perf_counter()
                    out = llm(inputs_embeds=cur_e, use_cache=True)
                    torch.cuda.synchronize()
                    ttfts.append((time.perf_counter() - t_q0) * 1000.0)
                    past = out.past_key_values
                    nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    gen_ids = []
                    for _ in range(12):
                        tid = int(nxt.item())
                        if tid == eos_id:
                            break
                        gen_ids.append(tid)
                        step_out = llm(input_ids=nxt, past_key_values=past, use_cache=True)
                        nxt = step_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    pred_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                    ok = pred_txt.lower() == q.answer.strip().lower()
                    totals["all"] += 1
                    totals[q.qtype] += 1
                    if ok:
                        corrects["all"] += 1
                        corrects[q.qtype] += 1
                    if ei < 2 and len(samples) < 4:
                        samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred_txt, "ok": ok})

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        row = {
            "all_exact_gen": round(100.0 * corrects["all"] / max(totals["all"], 1), 2),
            "retention_exact_gen": round(100.0 * corrects["retention"] / max(totals["retention"], 1), 2),
            "override_exact_gen": round(100.0 * corrects["override"] / max(totals["override"], 1), 2),
            "trap_exact_gen": round(100.0 * corrects["trap"] / max(totals["trap"], 1), 2),
            "avg_ttft_ms": round(sum(ttfts) / max(len(ttfts), 1), 2),
            "peak_vram_gb": round(peak_gb, 2),
            "gate_profile": {k: round(gate_sums[k] / max(gate_cnts[k], 1), 4) for k in gate_sums if gate_cnts[k] > 0},
            "samples": samples,
        }
        res[sname] = row
        print(
            f"  => [Qwen3 512B GRU Prefix {sname:9s}] FREE-GEN EXACT={row['all_exact_gen']:5.1f}% "
            f"(ret={row['retention_exact_gen']:5.1f}% ovr={row['override_exact_gen']:5.1f}% trap={row['trap_exact_gen']:5.1f}%) | "
            f"TTFT={row['avg_ttft_ms']:.1f} ms | VRAM={row['peak_vram_gb']:.2f} GB",
            flush=True,
        )
        if sname == "8C_extrap":
            print(f"     Gate Profile (8C): {row['gate_profile']}", flush=True)
        if sname == "4C":
            print(f"     Sample Greedy Gens: {row['samples']}", flush=True)

    del llm, gru_mem
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--raw-eps", type=int, default=12)
    ap.add_argument("--compact-eps", type=int, default=12)
    ap.add_argument("--probe-steps", type=int, default=2000)
    ap.add_argument("--prefix-steps", type=int, default=1000)
    ap.add_argument("--out", default="runs/phase22_qwen3_4b_256k.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"=== Phase 22: {args.model} (256k Native) — Raw vs /compact vs 512B GRU Sidecar ===", flush=True)

    # Load base model once for Parts A, B, and C1 feature extraction
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()

    # Shared test episodes for Parts A, B, C2
    gen_train = generate_gen_episodes(1000, (2, 3), (2, 4), seed=101, is_test=False)
    gen_4c = generate_gen_episodes(50, (4, 4), (3, 4), seed=202, is_test=True)
    gen_8c = generate_gen_episodes(50, (8, 8), (4, 6), seed=303, is_test=True)
    gen_16c = generate_gen_episodes(50, (16, 16), (4, 6), seed=404, is_test=True)

    results: dict = {"model": args.model, "max_pos": int(model.config.max_position_embeddings)}

    print("\n--- Part A: Raw Long-Context Scaling (Zero Compaction: 4k -> 32k -> 64k -> 128k) ---", flush=True)
    results["part_a_raw_long_context"] = eval_raw_long_context(
        model, tok, gen_4c[: args.raw_eps], lengths=[4096, 32768, 65536, 131072], device=device
    )

    print("\n--- Part B: Real Live Qwen3-4B Text Compaction (`/compact`) Across 4C & 8C ---", flush=True)
    results["part_b_live_compact"] = eval_live_llm_compaction(
        model, tok, {"4C": gen_4c[: args.compact_eps], "8C": gen_8c[: args.compact_eps]}, device=device
    )

    print("\n--- Part C1: Controlled Probe Benchmark on Frozen Qwen3-4B (L24+wte, d=2560) ---", flush=True)
    probe_train = generate_episodes(2000, (2, 3), (2, 4), seed=101, is_test=False)
    probe_splits = {
        "4C": generate_episodes(200, (4, 4), (3, 4), seed=202, is_test=True),
        "8C_extrap": generate_episodes(200, (8, 8), (4, 6), seed=303, is_test=True),
        "16C_ultra": generate_episodes(200, (16, 16), (4, 6), seed=404, is_test=True),
        "zeroshot_4C": generate_zeroshot_episodes(200, n_compactions=4, seed=909),
    }
    tr_txts, all_txts = [], []
    for ep in probe_train:
        for ev in ep.events:
            tr_txts.append(ev.text); all_txts.append(ev.text)
        for q in ep.queries:
            tr_txts.append(q.prompt); tr_txts.extend(q.candidates)
            all_txts.append(q.prompt); all_txts.extend(q.candidates)
        for _, mq in ep.mid_queries:
            tr_txts.append(mq.prompt); tr_txts.extend(mq.candidates)
            all_txts.append(mq.prompt); all_txts.extend(mq.candidates)
    for eps in probe_splits.values():
        for ep in eps:
            for ev in ep.events:
                all_txts.append(ev.text)
            for q in ep.queries:
                all_txts.append(q.prompt); all_txts.extend(q.candidates)

    p_s2i, p_bank, p_mask = encode_unique_texts_hf(model, tok, tr_txts, all_txts, device, tap_layer=24)

    # Also encode strings needed for Part C2 BEFORE freeing base model
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    g_tr_txts = [ev.text for ep in gen_train for ev in ep.events] + all_answers
    g_all_txts = list(g_tr_txts) + [ev.text for eps in (gen_4c, gen_8c, gen_16c) for ep in eps for ev in ep.events]
    g_s2i, g_bank, g_mask = encode_unique_texts_hf(model, tok, g_tr_txts, g_all_txts, device, tap_layer=24)

    # Free base model before probe & LoRA training
    d_in = p_bank.size(-1)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    probe_arms = [
        ("1_no_memory", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=1, mode="none")),
        ("2_gmemllm_gru_k8", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=8, mode="gru")),
        ("3_ours_gru_k1_512B", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=1, mode="gru")),
    ]
    results["part_c1_qwen3_probe"] = {}
    for name, mod in probe_arms:
        results["part_c1_qwen3_probe"][name] = train_and_eval_all(
            name, mod, probe_train, probe_splits, p_s2i, p_bank, p_mask, device, steps=args.probe_steps
        )
    del p_bank, p_mask
    torch.cuda.empty_cache()

    print("\n--- Part C2: End-to-End Qwen3-4B Free-Form Greedy Gen from 512 B GRU Soft Prefix ---", flush=True)
    results["part_c2_qwen3_soft_prefix"] = run_qwen3_soft_prefix_eval(
        args.model,
        tok,
        gen_train,
        {"4C": gen_4c, "8C_extrap": gen_8c, "16C_ultra": gen_16c},
        g_s2i,
        g_bank,
        g_mask,
        device,
        steps=args.prefix_steps,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
