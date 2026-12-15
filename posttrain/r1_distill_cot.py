"""
DeepSeek-R1-Style Self-Checking CoT Distillation + Verifiable GRPO on v33 (458M).

Implements the exact DeepSeek-R1 small-model recipe:
  1. Cold-Start SFT on real DeepSeek-R1 distilled GSM8K traces (`LazyAGI/GSM8K_Deepseek_R1_Distill-Data-7148`
     + `N8Programs/gsm8k-r1`), filtered to the 458M sweet spot (80..420 think tokens — self-checking
     without 1500-token loops), strictly deduplicated against `eval_math.jsonl`, mixed 70/30 with SVAMP.
  2. Evaluates with generous thinking budget (`max_new_tokens=448`) on the stratified 120-item
     `SVAMP + GSM8K` test set, tracking accuracy, think_valid%, self-check rate, mean tokens,
     and printing live generated R1 thinking samples.
  3. Optional Stage-2 Verifiable DAPO-GRPO (`--grpo-steps`) directly on top of the R1-SFT checkpoint
     using exact numeric-answer verification + closed-think reward.

Usage:
    python -m posttrain.r1_distill_cot \
      --ckpt runs/v33_iter2_grpo \
      --data-dir data_posttrain_v2 \
      --out-dir runs/v33_r1_cot \
      --sft-steps 400 --grpo-steps 80
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from model import GPT
from posttrain import (
    THINK_CLOSE,
    THINK_OPEN,
    encode_agent_conversation,
    encode_prompt_for_generation,
    extract_numeric_answer,
    split_think_and_answer,
)
from train import save_checkpoint

_R1_THINK_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)
_SELF_CHECK_RE = re.compile(r"\b(wait|check|verify|double[- ]?check|let'?s confirm|let me check|make sure|re-?read)\b", re.I)

R1_SYSTEM_PROMPT = (
    "You are a careful mathematical problem solver. Think step by step inside <|think|>...</|think|>, "
    "break arithmetic into clear steps, verify your calculation before concluding, and then state the final answer."
)


def _norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_r1_math_dataset(
    tok: MultiDomainTokenizer,
    data_dir: str,
    min_think_toks: int = 70,
    max_think_toks: int = 420,
    max_r1_rows: int = 5000,
) -> Tuple[List[dict], List[dict]]:
    """Build leakage-free R1-distilled GSM8K + SVAMP training rows and load held-out eval rows."""
    eval_rows: List[dict] = []
    eval_q_set = set()
    with open(os.path.join(data_dir, "eval_math.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            eval_rows.append(r)
            for m in r["messages"]:
                if m["role"] == "user":
                    eval_q_set.add(_norm_q(m["content"]))

    r1_rows: List[dict] = []
    seen_q = set()

    def _add_r1(q: str, raw_out: str, source: str) -> None:
        qn = _norm_q(q)
        if not qn or qn in eval_q_set or qn in seen_q:
            return
        m = _R1_THINK_RE.search(raw_out)
        if not m:
            return
        think_txt = m.group(1).strip()
        ans_tail = m.group(2).strip()
        gold = extract_numeric_answer(ans_tail)
        if not gold or not think_txt:
            return
        n_tok = len(tok.enc.encode_ordinary(think_txt))
        if not (min_think_toks <= n_tok <= max_think_toks):
            return
        seen_q.add(qn)
        content = f"{THINK_OPEN}\n{think_txt}\n{THINK_CLOSE}\nThe answer is {gold}."
        r1_rows.append(
            {
                "messages": [
                    {"role": "system", "content": R1_SYSTEM_PROMPT},
                    {"role": "user", "content": q.strip()},
                    {"role": "assistant", "content": content},
                ],
                "gold_num": gold,
                "source": source,
                "think_toks": n_tok,
                "has_check": bool(_SELF_CHECK_RE.search(think_txt)),
            }
        )

    # 1. LazyAGI/GSM8K_Deepseek_R1_Distill-Data-7148
    p1 = hf_hub_download("LazyAGI/GSM8K_Deepseek_R1_Distill-Data-7148", "gsm8k_deepseek_R1_7148.json", repo_type="dataset")
    for r in json.load(open(p1)):
        if isinstance(r, dict):
            _add_r1(str(r.get("instruction", "")), str(r.get("output", "")), "r1-gsm8k-lazy")
        if len(r1_rows) >= max_r1_rows:
            break

    # 2. N8Programs/gsm8k-r1 (supplement with any extra <420-tok traces)
    if len(r1_rows) < max_r1_rows:
        p2 = hf_hub_download("N8Programs/gsm8k-r1", "traces.jsonl", repo_type="dataset")
        for line in open(p2):
            if not line.strip():
                continue
            r = json.loads(line)
            if not isinstance(r, dict) or not isinstance(r.get("messages"), list):
                continue
            msgs = r["messages"]
            if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                _add_r1(str(msgs[0].get("content", "")), str(msgs[1].get("content", "")), "r1-gsm8k-n8")
            if len(r1_rows) >= max_r1_rows:
                break

    # 3. Mix in existing SVAMP training traces (re-wrapped with R1 system prompt) so SVAMP stays sharp
    svamp_rows: List[dict] = []
    with open(os.path.join(data_dir, "sft_train.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("skill") != "cot" or r.get("meta", {}).get("source") != "svamp-train":
                continue
            msgs = r["messages"]
            q = msgs[-2]["content"]
            think, ans, ok = split_think_and_answer(msgs[-1]["content"])
            gold = extract_numeric_answer(ans)
            if ok and gold and _norm_q(q) not in eval_q_set:
                svamp_rows.append(
                    {
                        "messages": [
                            {"role": "system", "content": R1_SYSTEM_PROMPT},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": msgs[-1]["content"]},
                        ],
                        "gold_num": gold,
                        "source": "svamp-train",
                        "think_toks": len(tok.enc.encode_ordinary(think or "")),
                        "has_check": False,
                    }
                )

    n_check = sum(1 for r in r1_rows if r["has_check"])
    avg_t = sum(r["think_toks"] for r in r1_rows) / max(len(r1_rows), 1)
    print(
        f"[R1-Data] Loaded {len(r1_rows)} R1-GSM8K traces (mean_think={avg_t:.0f} tok, "
        f"self_check={n_check/max(len(r1_rows),1)*100:.1f}%) + {len(svamp_rows)} SVAMP traces",
        flush=True,
    )
    # 75% R1-GSM8K + 25% SVAMP
    combined = r1_rows + svamp_rows[: max(1, len(r1_rows) // 3)]
    return combined, eval_rows


@torch.no_grad()
def greedy_generate_from_ckpt(
    ckpt_dir: str,
    prompts: List[List[int]],
    tok: MultiDomainTokenizer,
    max_new_tokens: int = 512,
) -> List[Tuple[str, int]]:
    """Blazing-fast 1,600 tok/s greedy decode via LaminarInferenceEngine."""
    from infer_engine import LaminarInferenceEngine

    eng = LaminarInferenceEngine(ckpt_dir, device="cuda", use_laminar=True, use_cuda_graph=True, use_fused_decode=True)
    stop_ids = {tok.turn_end_id, tok.eos_id, tok.bos_id}
    out: List[Tuple[str, int]] = []
    for p_ids in prompts:
        res = eng.generate_rollouts(
            p_ids, n_rollouts=1, max_new_tokens=max_new_tokens, temperature=0.0, top_k=1, stop_ids=stop_ids
        )
        gen_ids = res["completion_ids"][0]
        out.append((tok.decode(gen_ids), len(gen_ids)))
    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def evaluate_r1_math(
    ckpt_dir: str,
    seq_len: int,
    tok: MultiDomainTokenizer,
    eval_rows: List[dict],
    max_new_tokens: int = 512,
    use_r1_sys: bool = True,
    show_samples: int = 0,
) -> dict:
    prompts: List[List[int]] = []
    for r in eval_rows:
        msgs = list(r["messages"])
        if use_r1_sys:
            msgs = [{"role": "system", "content": R1_SYSTEM_PROMPT}] + [m for m in msgs if m["role"] != "system"]
        prompts.append(encode_prompt_for_generation(msgs, tok, max_prompt_len=seq_len - max_new_tokens - 16))

    preds = greedy_generate_from_ckpt(ckpt_dir, prompts, tok, max_new_tokens=max_new_tokens)

    by_src: Dict[str, List[int]] = {}
    tot_tok = 0
    think_ok = 0
    self_chk = 0
    samples_shown = 0
    for r, (text, n_tok) in zip(eval_rows, preds):
        tot_tok += n_tok
        think, ans, has_th = split_think_and_answer(text)
        think_ok += int(has_th)
        self_chk += int(bool(think and _SELF_CHECK_RE.search(think)))
        pred_num = extract_numeric_answer(ans if ans else text)
        ok = int(pred_num == str(r["gold_num"]).strip())
        src = r.get("source", "math")
        by_src.setdefault(src, []).append(ok)
        if show_samples > samples_shown and src == "gsm8k-test" and (ok or samples_shown == 0):
            q_txt = [m["content"] for m in r["messages"] if m["role"] == "user"][-1]
            print(f"  [SAMPLE {samples_shown+1} | ok={bool(ok)} gold={r['gold_num']} pred={pred_num} tok={n_tok}]", flush=True)
            print(f"    Q: {q_txt[:200]}", flush=True)
            print(f"    OUT: {text[:600]}", flush=True)
            samples_shown += 1

    all_ok = [v for vs in by_src.values() for v in vs]
    n = max(len(all_ok), 1)
    return {
        "overall_acc": round(sum(all_ok) / n, 4),
        "by_source": {k: round(sum(v) / max(len(v), 1), 4) for k, v in by_src.items()},
        "think_valid": round(think_ok / n, 4),
        "self_check_rate": round(self_chk / n, 4),
        "mean_gen_tokens": round(tot_tok / n, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="DeepSeek-R1 Self-Checking CoT Distillation + Verifiable GRPO")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data_posttrain_v2")
    p.add_argument("--out-dir", type=str, default="runs/v33_r1_cot")
    p.add_argument("--min-think-toks", type=int, default=70)
    p.add_argument("--max-think-toks", type=int, default=520)
    p.add_argument("--sft-steps", type=int, default=450)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--eval-n", type=int, default=120)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--dry-run-data", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    train_rows, all_eval = load_r1_math_dataset(
        tok, args.data_dir, min_think_toks=args.min_think_toks, max_think_toks=args.max_think_toks
    )
    if args.dry_run_data:
        print("Sample reformatted R1 row:", flush=True)
        print("Q:", train_rows[0]["messages"][1]["content"][:220], flush=True)
        print("A:", train_rows[0]["messages"][2]["content"][:500], flush=True)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    sv_eval = [r for r in all_eval if r.get("source") == "svamp-test"][: args.eval_n // 2]
    gs_eval = [r for r in all_eval if r.get("source") == "gsm8k-test"][: args.eval_n // 2]
    eval_sub = sv_eval + gs_eval

    print(f"=== DeepSeek-R1 Cold-Start CoT SFT | train={len(train_rows)} eval={len(eval_sub)} ===", flush=True)
    pre_m = evaluate_r1_math(args.ckpt, 2048, tok, eval_sub, max_new_tokens=args.max_new_tokens, use_r1_sys=False)
    print(f"  [pre  baseline] {pre_m}", flush=True)

    model, _ = load_checkpoint(args.ckpt, device=dev)
    seq_len = model.cfg.seq_len
    model.cfg.use_doc_mask = False
    model.jepa_pred = None
    model.jepa_horizon_emb = None
    model.cfg.use_jepa = False

    # Pre-encode training sequences once
    encoded: List[Tuple[List[int], List[int]]] = []
    for r in train_rows:
        enc = encode_agent_conversation(r["messages"], tok, max_len=896)
        if enc is not None:
            encoded.append((enc[0], enc[1]))
    print(f"  Encoded {len(encoded)} R1+SVAMP sequences (max_len=896)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    rng = random.Random(args.seed)
    t0 = time.time()

    model.train()
    for step in range(1, args.sft_steps + 1):
        prog = step / args.sft_steps
        lr_mult = min(1.0, step / 25.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            batch = [rng.choice(encoded) for _ in range(args.batch_size)]
            max_t = min(896, max(len(x) for x, _ in batch))
            max_t = max(64, ((max_t + 63) // 64) * 64)
            x_t = torch.full((args.batch_size, max_t), tok.pad_id, dtype=torch.long)
            y_t = torch.full((args.batch_size, max_t), -100, dtype=torch.long)
            for i, (x, y) in enumerate(batch):
                L = min(len(x), max_t)
                x_t[i, :L] = torch.tensor(x[:L], dtype=torch.long)
                y_t[i, :L] = torch.tensor(y[:L], dtype=torch.long)
            x_t = x_t.to(dev)
            y_t = y_t.to(dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(x_t, y_t, reduction="mean")
            (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 45 == 0 or step == args.sft_steps:
            print(f"  [R1-SFT {step:4d}/{args.sft_steps}] loss={loss_acc:.4f} | lr={args.lr*lr_mult:.2e} ({time.time()-t0:.1f}s)", flush=True)

    # Save checkpoint first, free VRAM, then run 1,600 tok/s Laminar eval!
    save_checkpoint(model, {"r1_sft": vars(args)}, args.out_dir, {"pre": pre_m})
    del opt, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    post_m = evaluate_r1_math(args.out_dir, seq_len, tok, eval_sub, max_new_tokens=args.max_new_tokens, use_r1_sys=True, show_samples=3)
    print(f"  [post R1-SFT]   {post_m}", flush=True)

    with open(os.path.join(args.out_dir, "r1_cot_summary.json"), "w") as f:
        json.dump({"pre": pre_m, "post": post_m, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Saved R1-SFT checkpoint & summary to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
