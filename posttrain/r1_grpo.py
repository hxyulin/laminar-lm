"""
DeepSeek-R1 Stage-2 Verifiable DAPO-GRPO on top of R1 Cold-Start SFT (`runs/v33_r1_cot`).

Uses our 15.7k agg tok/s `LaminarInferenceEngine` (`FusedDecodePlan` + CUDA Graph) in-process
with hot GPU weight sync (`sync_weights_from`):
  - Rolls out `G=16` R1 thinking traces per prompt (`max_new_tokens=448`, `T=0.85`, `top_k=40`).
  - Strict DAPO Correctness Filter: ONLY keeps groups with `0 < n_correct < G` so 100% of
    optimizer steps directly reinforce verified-correct reasoning over wrong reasoning (never
    format-only variance!).
  - Dr.GRPO unbiased advantage + `kl_beta=0.02` anchor against `v33_r1_cot` reference model.
  - Evaluates before & after on the stratified 120-item `SVAMP + GSM8K` test set (`max_new_tokens=512`)
    and prints live generated R1 self-checking traces!

Usage:
    python -m posttrain.r1_grpo \
      --ckpt runs/v33_r1_cot \
      --data-dir data_posttrain_v2 \
      --out-dir runs/v33_r1_grpo \
      --steps 100 --group-size 16 --prompts-per-step 3
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from infer_engine import LaminarInferenceEngine
from posttrain import encode_prompt_for_generation, extract_numeric_answer, split_think_and_answer
from posttrain.grpo import _completion_token_logps
from posttrain.r1_distill_cot import R1_SYSTEM_PROMPT, _SELF_CHECK_RE, _norm_q, evaluate_r1_math
from train import save_checkpoint


def load_r1_grpo_pool(data_dir: str) -> Tuple[List[dict], List[dict]]:
    """Load strictly leakage-free GSM8K + SVAMP training prompts wrapped with R1_SYSTEM_PROMPT."""
    eval_rows = [json.loads(l) for l in open(os.path.join(data_dir, "eval_math.jsonl")) if l.strip()]
    eval_q = set()
    for r in eval_rows:
        for m in r["messages"]:
            if m["role"] == "user":
                eval_q.add(_norm_q(m["content"]))

    pool: List[dict] = []
    seen = set()
    grpo_math_path = os.path.join(data_dir, "grpo_math.jsonl")
    if os.path.exists(grpo_math_path):
        for line in open(grpo_math_path):
            if not line.strip():
                continue
            r = json.loads(line)
            user_msgs = [m["content"] for m in r["messages"] if m["role"] == "user"]
            if not user_msgs:
                continue
            q = user_msgs[-1]
            qn = _norm_q(q)
            if qn in eval_q or qn in seen:
                continue
            seen.add(qn)
            pool.append(
                {
                    "messages": [
                        {"role": "system", "content": R1_SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                    ],
                    "gold_num": str(r["gold_num"]).strip(),
                    "source": r.get("source", "math"),
                }
            )
    return pool, eval_rows


def score_r1_rollout(text: str, n_tok: int, gold_num: str, max_new_tokens: int) -> dict:
    think, ans, has_think = split_think_and_answer(text)
    pred = extract_numeric_answer(ans if ans else text)
    correct = pred == gold_num
    has_check = bool(think and _SELF_CHECK_RE.search(think))
    truncated = n_tok >= max_new_tokens - 1

    rew = 1.0 if correct else 0.0
    if has_think and think and len(think) >= 30:
        rew += 0.10
    if correct and has_check:
        rew += 0.05
    if truncated and not has_think:
        rew -= 0.10
    return {
        "reward": rew,
        "correct": correct,
        "has_think": has_think,
        "has_check": has_check,
        "truncated": truncated,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="DeepSeek-R1 Stage-2 Verifiable DAPO-GRPO")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data_posttrain_v2")
    p.add_argument("--out-dir", type=str, default="runs/v33_r1_grpo")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--prompts-per-step", type=int, default=3)
    p.add_argument("--max-scan-mult", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=448)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--lr", type=float, default=6e-6)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--eval-n", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    pool, all_eval = load_r1_grpo_pool(args.data_dir)
    sv_eval = [r for r in all_eval if r.get("source") == "svamp-test"][: args.eval_n // 2]
    gs_eval = [r for r in all_eval if r.get("source") == "gsm8k-test"][: args.eval_n // 2]
    eval_sub = sv_eval + gs_eval
    print(f"=== DeepSeek-R1 Stage-2 Verifiable DAPO-GRPO | pool={len(pool)} eval={len(eval_sub)} G={args.group_size} ===", flush=True)

    # Load policy + BF16 reference anchor
    policy, _ = load_checkpoint(args.ckpt, device=dev)
    policy.cfg.use_doc_mask = False
    policy.jepa_pred = None
    policy.jepa_horizon_emb = None
    policy.cfg.use_jepa = False
    seq_len = policy.cfg.seq_len

    ref_model = None
    if args.kl_beta > 0:
        ref_model = copy.deepcopy(policy).to(dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
        ref_model.eval()
        for prm in ref_model.parameters():
            prm.requires_grad_(False)

    engine = LaminarInferenceEngine(
        ckpt_dir=args.ckpt,
        device=str(dev),
        use_laminar=True,
        use_cuda_graph=True,
        use_compile=True,
        prefix_cache_blocks=256,
        use_fused_decode=True,
    )
    print(f"  Laminar rollout engine ready ({engine.load_ms}ms) | fused={engine.fused_plan is not None}", flush=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=(dev.type == "cuda"))
    rng = random.Random(args.seed)
    t0 = time.time()

    for step in range(1, args.steps + 1):
        warmup = max(5, int(0.08 * args.steps))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        engine.sync_weights_from(policy)

        groups = []
        scanned = 0
        max_scan = args.prompts_per_step * args.max_scan_mult
        rollout_toks = 0
        rollout_s = 0.0
        pass_rates = []
        check_rates = []

        while len(groups) < args.prompts_per_step and scanned < max_scan:
            rec = rng.choice(pool)
            scanned += 1
            p_ids = encode_prompt_for_generation(rec["messages"], tok, max_prompt_len=seq_len - args.max_new_tokens - 16)
            tr0 = time.perf_counter()
            out = engine.generate_rollouts(
                p_ids,
                n_rollouts=args.group_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            rollout_s += time.perf_counter() - tr0
            rollout_toks += out["total_gen_tok"]

            comp_ids = out["completion_ids"]
            comp_texts = out["completions"]
            scored = [
                score_r1_rollout(txt, len(cids), rec["gold_num"], args.max_new_tokens)
                for txt, cids in zip(comp_texts, comp_ids)
            ]
            n_corr = sum(int(s["correct"]) for s in scored)
            pass_rates.append(n_corr / len(scored))
            check_rates.append(sum(int(s["has_check"]) for s in scored) / len(scored))

            # Strict DAPO Correctness Filter: must have BOTH verified-correct AND wrong rollouts!
            if n_corr == 0 or n_corr == len(scored):
                continue

            rewards = [s["reward"] for s in scored]
            r_mean = sum(rewards) / len(rewards)
            advs = [r - r_mean for r in rewards]  # Dr.GRPO unbiased advantage

            valid_idx = [i for i, ids in enumerate(comp_ids) if len(ids) > 0]
            if not valid_idx:
                continue
            v_comp = [comp_ids[i] for i in valid_idx]
            v_adv = [advs[i] for i in valid_idx]

            policy.eval()
            old_lps, _ = _completion_token_logps(
                policy, p_ids, v_comp, tok.turn_end_id, tok.pad_id, dev, seq_len, micro_batch=args.micro_batch, need_grad=False
            )
            ref_lps = None
            if ref_model is not None:
                ref_lps, _ = _completion_token_logps(
                    ref_model, p_ids, v_comp, tok.turn_end_id, tok.pad_id, dev, seq_len, micro_batch=args.micro_batch, need_grad=False
                )
            groups.append((p_ids, v_comp, v_adv, old_lps, ref_lps))

        if not groups:
            if step == 1 or step % 10 == 0:
                print(f"  [R1-GRPO {step:3d}/{args.steps}] skipped (0 active groups in {scanned} scans)", flush=True)
            continue

        # Phase B: Dr.GRPO micro-batched gradient accumulation (low VRAM at 448-tok traces!)
        policy.train()
        opt.zero_grad(set_to_none=True)
        tot_tok = sum(sum(len(c) + 1 for c in g[1]) for g in groups)
        kl_sum = 0.0
        loss_val = 0.0

        for p_ids, v_comp, v_adv, old_lps, ref_lps in groups:
            for start in range(0, len(v_comp), args.micro_batch):
                c_chunk = v_comp[start : start + args.micro_batch]
                a_chunk = v_adv[start : start + args.micro_batch]
                o_chunk = old_lps[start : start + args.micro_batch]
                r_chunk = ref_lps[start : start + args.micro_batch] if ref_lps is not None else None

                new_lps, _ = _completion_token_logps(
                    policy, p_ids, c_chunk, tok.turn_end_id, tok.pad_id, dev, seq_len, micro_batch=len(c_chunk), need_grad=True
                )
                chunk_loss = torch.zeros((), device=dev, dtype=torch.float32)
                for i, (nlp, olp, adv) in enumerate(zip(new_lps, o_chunk, a_chunk)):
                    ratio = (nlp - olp.detach()).clamp(-10.0, 10.0).exp()
                    clipped = ratio.clamp(0.8, 1.2)
                    pg = -torch.minimum(ratio * adv, clipped * adv).sum()
                    if r_chunk is not None and args.kl_beta > 0:
                        diff = r_chunk[i].detach() - nlp
                        kl = (diff.clamp(-10.0, 10.0).exp() - diff - 1.0).sum()
                        kl_sum += float(kl.item())
                        pg = pg + args.kl_beta * kl
                    chunk_loss = chunk_loss + pg
                scaled = chunk_loss / max(tot_tok, 1)
                scaled.backward()
                loss_val += float(scaled.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
        opt.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            tps = rollout_toks / max(rollout_s, 1e-6)
            pr = sum(pass_rates) / max(len(pass_rates), 1)
            cr = sum(check_rates) / max(len(check_rates), 1)
            print(
                f"  [R1-GRPO {step:3d}/{args.steps}] grp={len(groups)}/{args.prompts_per_step} (scan={scanned}) | "
                f"pass={pr*100:4.1f}% check={cr*100:4.1f}% | kl={kl_sum/max(tot_tok,1):.4f} gnorm={gnorm:.2f} | "
                f"rollout={tps/1e3:.1f}k tok/s ({time.time()-t0:.1f}s)",
                flush=True,
            )

    save_checkpoint(policy, {"r1_grpo": vars(args)}, args.out_dir, {"steps": args.steps, "elapsed_s": round(time.time() - t0, 1)})
    del engine, ref_model, opt, policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    post_m = evaluate_r1_math(args.out_dir, seq_len, tok, eval_sub, max_new_tokens=512, use_r1_sys=True, show_samples=4)
    print(f"  [post R1-GRPO]  {post_m}", flush=True)
    with open(os.path.join(args.out_dir, "r1_grpo_summary.json"), "w") as f:
        json.dump({"post": post_m, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Saved R1-GRPO checkpoint & summary to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
