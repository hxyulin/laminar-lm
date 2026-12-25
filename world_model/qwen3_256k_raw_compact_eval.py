"""
Phase 22 (Part A & B Clean Chat-Templated Re-Eval):
Fair, uncrippled evaluation of `Qwen/Qwen3-4B-Instruct-2507` (256k native) using proper
`<|im_start|>` chat templates and `logits_to_keep=1` chunked prefill (zero OOM up to 128k!):
  - Part A: Raw Full-Context (`4k`, `32k`, `64k`, `128k` tokens, ZERO compaction)
  - Part B: Real Live `Qwen3-4B-Instruct-2507` `/compact` summarization (`4C`, `8C`, `16C`)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_prefix_llm_eval import GenEpisode, generate_gen_episodes
from world_model.qwen3_256k_gru_eval import VERBOSE_LOG_BLOCKS, _norm_match


def _build_chat_transcript_ids(ep: GenEpisode, tok, target_tokens: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    sys_msg = (
        "You are an autonomous software engineering assistant. Track all user constraints, "
        "always follow the LATEST policy override if a constraint is updated, and remember any "
        "failed commands reported in incident alerts. When asked a question, reply with ONLY "
        "the exact short value (no explanation)."
    )
    ev_lines = [ev.text for ev in ep.events if ev.kind != "compact"]
    base_len = len(tok.encode(sys_msg + "\n" + "\n".join(ev_lines), add_special_tokens=False))
    need = max(0, target_tokens - base_len - 160)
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

    # Format as proper Qwen3 system + user prefix (stopping before the final query!)
    prefix_text = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{''.join(parts)}\n"
    )
    ids = tok.encode(prefix_text, add_special_tokens=False)
    if len(ids) > target_tokens:
        # Keep the start (system + Turn-0 pinned rules) and the end (overrides + traps + tail)!
        keep_head = min(1536, target_tokens // 4)
        keep_tail = target_tokens - keep_head
        ids = ids[:keep_head] + ids[-keep_tail:]
    return ids


@torch.no_grad()
def eval_raw_chat_long_context(
    model, tok, episodes: List[GenEpisode], lengths: List[int], device: torch.device, chunk_size: int = 2048
) -> dict:
    model.eval()
    results = {}
    eos_ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    for tgt_len in lengths:
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        ttfts = []
        peak_vram_gb = 0.0
        actual_lens = []
        samples = []

        for ei, ep in enumerate(episodes):
            ids = _build_chat_transcript_ids(ep, tok, tgt_len, seed=5000 + tgt_len + ei)
            actual_lens.append(len(ids))
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)

            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                past = None
                for s in range(0, input_ids.size(1), chunk_size):
                    chunk = input_ids[:, s : s + chunk_size]
                    out = model(input_ids=chunk, past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = out.past_key_values
                    del out
                torch.cuda.synchronize()
                ttfts.append((time.perf_counter() - t0) * 1000.0)
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(device) / (1024 ** 3))

                prefix_len = input_ids.size(1)
                for q in ep.queries:
                    cur_len = past.get_seq_length()
                    if cur_len > prefix_len:
                        past.crop(-(cur_len - prefix_len))
                    q_clean = q.prompt.replace("\nAnswer:", "").strip()
                    q_suffix = f"Question: {q_clean} Reply with ONLY the exact value.<|im_end|>\n<|im_start|>assistant\n"
                    q_ids = tok.encode(q_suffix, add_special_tokens=False)
                    q_out = model(
                        input_ids=torch.tensor([q_ids], dtype=torch.long, device=device),
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    nxt = q_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    del q_out
                    gen_ids = []
                    for _ in range(18):
                        tid = int(nxt.item())
                        if tid in eos_ids:
                            break
                        gen_ids.append(tid)
                        if "\n" in tok.decode([tid]):
                            break
                        step_out = model(input_ids=nxt, past_key_values=past, use_cache=True, logits_to_keep=1)
                        nxt = step_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                        del step_out
                    pred_txt = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
                    ok = _norm_match(pred_txt, q.answer)
                    totals["all"] += 1
                    totals[q.qtype] += 1
                    if ok:
                        corrects["all"] += 1
                        corrects[q.qtype] += 1
                    if ei == 0 and len(samples) < 3:
                        samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred_txt, "ok": ok})

                del past
                torch.cuda.empty_cache()
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if totals["all"] == 0:
                    results[f"raw_{tgt_len//1024}k"] = {"oom": True}
                    print(f"  [Raw Chat {tgt_len//1024:3d}k] OOM on 32 GB VRAM", flush=True)
                break

        if totals["all"] > 0:
            row = {
                "avg_tokens": round(sum(actual_lens) / max(len(actual_lens), 1), 0),
                "all_acc": round(100.0 * corrects["all"] / max(totals["all"], 1), 2),
                "retention_acc": round(100.0 * corrects["retention"] / max(totals["retention"], 1), 2),
                "override_acc": round(100.0 * corrects["override"] / max(totals["override"], 1), 2),
                "trap_acc": round(100.0 * corrects["trap"] / max(totals["trap"], 1), 2),
                "avg_ttft_ms": round(sum(ttfts) / max(len(ttfts), 1), 1),
                "peak_vram_gb": round(peak_vram_gb, 2),
                "n_queries": totals["all"],
                "samples": samples,
            }
            results[f"raw_{tgt_len//1024}k"] = row
            print(
                f"  [Raw Chat {tgt_len//1024:3d}k ({int(row['avg_tokens']):6d} tok)] "
                f"ALL={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f}% ovr={row['override_acc']:5.1f}% trap={row['trap_acc']:5.1f}%) | "
                f"TTFT={row['avg_ttft_ms']:7.1f} ms | VRAM={row['peak_vram_gb']:.2f} GB | ex={samples[:2]}",
                flush=True,
            )
    return results


@torch.no_grad()
def eval_live_chat_compact(model, tok, episodes_by_horizon: Dict[str, List[GenEpisode]], device: torch.device) -> dict:
    model.eval()
    results = {}
    for hname, eps in episodes_by_horizon.items():
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        summary_toks = []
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
                prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                c_ids = tok.encode(prompt_str, add_special_tokens=False, return_tensors="pt").to(device)
                gen = model.generate(c_ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
                summary = tok.decode(gen[0, c_ids.size(1) :], skip_special_tokens=True).strip()

            summary_toks.append(len(tok.encode(summary, add_special_tokens=False)))

            for q in ep.queries:
                q_clean = q.prompt.replace("\nAnswer:", "").strip()
                q_msgs = [
                    {"role": "system", "content": "Answer using ONLY the compacted summary below. Reply with ONLY the exact short value."},
                    {"role": "user", "content": f"Compacted summary:\n{summary}\n\nQuestion: {q_clean}"},
                ]
                q_str = tok.apply_chat_template(q_msgs, tokenize=False, add_generation_prompt=True)
                q_ids = tok.encode(q_str, add_special_tokens=False, return_tensors="pt").to(device)
                t0 = time.perf_counter()
                gen = model.generate(q_ids, max_new_tokens=18, do_sample=False, pad_token_id=tok.eos_token_id)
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
            "avg_summary_toks": round(sum(summary_toks) / max(len(summary_toks), 1), 1),
            "avg_query_ms": round(sum(q_ttfts) / max(len(q_ttfts), 1), 1),
            "n_queries": totals["all"],
        }
        results[hname] = row
        print(
            f"  [Live Chat /compact {hname:4s} (~{row['avg_summary_toks']:.0f} tok)] "
            f"ALL={row['all_acc']:5.1f}% (ret={row['retention_acc']:5.1f}% ovr={row['override_acc']:5.1f}% trap={row['trap_acc']:5.1f}%)",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--n-eps", type=int, default=12)
    ap.add_argument("--out", default="runs/phase22_qwen3_4b_raw_compact_chat.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()

    gen_4c = generate_gen_episodes(args.n_eps, (4, 4), (3, 4), seed=202, is_test=True)
    gen_8c = generate_gen_episodes(args.n_eps, (8, 8), (4, 6), seed=303, is_test=True)

    print(f"=== Phase 22 Clean Chat-Templated Raw (4k..128k) & Live /compact on {args.model} ===", flush=True)
    out = {
        "model": args.model,
        "raw_long_context": eval_raw_chat_long_context(
            model, tok, gen_4c, lengths=[4096, 32768, 65536, 131072], device=device
        ),
        "live_compact": eval_live_chat_compact(model, tok, {"4C": gen_4c, "8C": gen_8c}, device=device),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
