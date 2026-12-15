"""
Stage-2 In-Process Prefix-Cached Verifiable Dr.GRPO Trainer.

Uses our 18k agg tok/s `LaminarInferenceEngine` in-process on a single RTX 5090
with hot GPU weight sync (`sync_weights_from`) and zero CUDA-Graph recapture:
  1. Tool-Calling Verifier (`grpo_tool.jsonl`): JSON validity, exact tool & args, no-tool negatives.
  2. Math CoT Verifier (`grpo_math.jsonl`): GSM8K numeric match + concise `<|think|>` format bonus.
  3. Calibration / Anti-Hallucination Verifier (`grpo_calibration.jsonl`):
       +1.0 correct | +0.35 honest abstention or `web_search` | -1.0 confident hallucination.

Usage:
    python -m posttrain.grpo \
      --ckpt runs/v33_agent_sft \
      --data-dir data_posttrain \
      --out-dir runs/v33_agent_grpo \
      --steps 200 --group-size 16 --prompts-per-step 4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from infer_engine import LaminarInferenceEngine
from model import GPT
from posttrain import (
    encode_prompt_for_generation,
    score_calibration_rollout,
    score_code_rollout,
    score_ifeval_rollout,
    score_math_rollout,
    score_tool_rollout,
)
from train import save_checkpoint


def _load_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def score_record(rec: dict, text: str, abstain_reward: float = 0.25) -> dict:
    task = rec["task"]
    if task == "tool":
        return score_tool_rollout(text, rec["available_tools"], rec["gold_calls"])
    if task == "math":
        return score_math_rollout(text, rec["gold_num"])
    if task == "code":
        return score_code_rollout(text, rec["test_list"], rec.get("test_setup_code", ""))
    if task == "ifeval":
        return score_ifeval_rollout(text, rec["instruction_id_list"], rec["kwargs"])
    if task == "calibration":
        return score_calibration_rollout(
            text,
            rec["gold_aliases"],
            is_unanswerable=bool(rec.get("is_unanswerable", False)),
            allow_search_tool=bool(rec.get("allow_search_tool", False)),
            abstain_reward=abstain_reward,
        )
    raise ValueError(f"Unknown GRPO task: {task}")


def _completion_token_logps(
    model: GPT,
    prompt_ids: List[int],
    comp_ids_list: List[List[int]],
    turn_end_id: int,
    pad_id: int,
    device: torch.device,
    max_seq_len: int,
    micro_batch: int = 4,
    need_grad: bool = False,
) -> Tuple[List[torch.Tensor], List[int]]:
    """
    Compute per-token log-probabilities for each completion sequence `comp_ids + [turn_end_id]`
    conditioned on `prompt_ids`. Returns `(list_of_1d_logp_tensors, list_of_lengths)`.
    """
    p_len = len(prompt_ids)
    seqs = []
    for c_ids in comp_ids_list:
        c_full = list(c_ids) + [turn_end_id]
        avail = max(1, max_seq_len - p_len)
        c_full = c_full[:avail]
        seqs.append(c_full)

    out_logps: List[torch.Tensor] = []
    out_lens: List[int] = []
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        for start in range(0, len(seqs), micro_batch):
            chunk = seqs[start : start + micro_batch]
            B = len(chunk)
            max_t = max(p_len + len(c) - 1 for c in chunk)
            max_t = max(16, ((max_t + 15) // 16) * 16)
            x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
            y_t = torch.full((B, max_t), -100, dtype=torch.long)
            spans = []
            for b, c in enumerate(chunk):
                full = prompt_ids + c
                sl = len(full) - 1
                x_t[b, :sl] = torch.tensor(full[:-1], dtype=torch.long)
                y_t[b, :sl] = torch.tensor(full[1:], dtype=torch.long)
                # Completion targets live at positions [p_len - 1 .. p_len - 1 + len(c))
                spans.append((p_len - 1, p_len - 1 + len(c)))
            x_dev = x_t.to(device, non_blocking=True)
            y_dev = y_t.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x_dev)
            # Gather exact target log-probs cleanly without allocating full FP32 softmax if avoidable
            for b, (lo, hi) in enumerate(spans):
                l_slice = logits[b, lo:hi, :].float()
                t_slice = y_dev[b, lo:hi]
                lp = -F.cross_entropy(l_slice, t_slice, reduction="none")
                out_logps.append(lp)
                out_lens.append(hi - lo)
    return out_logps, out_lens


def main():
    p = argparse.ArgumentParser(description="Stage-2 Prefix-Cached Verifiable Dr.GRPO Trainer")
    p.add_argument("--ckpt", type=str, required=True, help="Stage-1 SFT checkpoint directory")
    p.add_argument("--data-dir", type=str, default="data_posttrain")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--tasks", type=str, default="tool,math,code,ifeval,calibration")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--max-gen-tool", type=int, default=128)
    p.add_argument("--max-gen-math", type=int, default=224)
    p.add_argument("--max-gen-code", type=int, default=224)
    p.add_argument("--max-gen-ifeval", type=int, default=224)
    p.add_argument("--max-gen-cal", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--abstain-reward", type=float, default=0.25)
    p.add_argument("--no-dynamic-sampling", action="store_true", help="Disable DAPO dynamic sampling of non-zero-variance groups")
    p.add_argument("--max-scan-mult", type=int, default=4, help="Max candidate prompts scanned per step = mult * prompts_per_step")
    p.add_argument("--norm-std", action="store_true", help="Divide group advantages by std (classic GRPO); default is Dr.GRPO")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    # Load task prompt pools
    wanted_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    pools: Dict[str, List[dict]] = {}
    for t in wanted_tasks:
        rows = _load_jsonl(os.path.join(args.data_dir, f"grpo_{t}.jsonl"))
        if not rows:
            raise FileNotFoundError(f"Empty or missing GRPO pool: {os.path.join(args.data_dir, f'grpo_{t}.jsonl')}")
        pools[t] = rows
    print(f"=== Stage-2 Dr.GRPO: {args.ckpt} -> {args.out_dir} | pools={{k: len(v) for k, v in pools.items()}} ===", flush=True)
    print(f"  pools: { {k: len(v) for k, v in pools.items()} }", flush=True)

    # 1. Load live trainable policy (FP32 master weights)
    policy, _ = load_checkpoint(args.ckpt, device=dev)
    policy.cfg.use_doc_mask = False
    policy.train()

    # 2. Optional frozen BF16 reference model (~0.92 GB VRAM on 458M)
    ref_model: Optional[GPT] = None
    if args.kl_beta > 0:
        ref_model = copy.deepcopy(policy).to(dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    # 3. In-process prefix-cached CUDA-Graph rollout engine (18k agg tok/s!)
    engine = LaminarInferenceEngine(
        ckpt_dir=args.ckpt,
        device=str(dev),
        use_laminar=True,
        use_cuda_graph=True,
        use_compile=True,
        prefix_cache_blocks=256,
    )
    print(
        f"  Rollout engine ready in {engine.load_ms}ms | laminar={engine.laminar_active} "
        f"| cuda_graph={engine.use_cuda_graph} | G={args.group_size}",
        flush=True,
    )

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(args.seed)
    max_gen_by_task = {
        "tool": args.max_gen_tool,
        "math": args.max_gen_math,
        "code": args.max_gen_code,
        "ifeval": args.max_gen_ifeval,
        "calibration": args.max_gen_cal,
    }
    dyn_sampling = not args.no_dynamic_sampling
    task_cursor = 0

    metrics_log: List[dict] = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        # Warmup 5% + cosine decay to 20%
        warmup = max(5, int(0.05 * args.steps))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        # Hot-sync live policy weights into CUDA-Graph rollout buffers (~0.5ms, zero graph recapture)
        engine.sync_weights_from(policy)

        # Phase A: DAPO-style Dynamic Sampling until we collect `prompts_per_step` active non-zero-var groups
        groups = []
        task_rewards: Dict[str, List[float]] = defaultdict(list)
        halluc_flags: List[int] = []
        rollout_toks = 0
        rollout_s = 0.0
        max_candidates = (args.prompts_per_step * args.max_scan_mult) if dyn_sampling else args.prompts_per_step

        scanned = 0
        while len(groups) < args.prompts_per_step and scanned < max_candidates:
            t_name = wanted_tasks[task_cursor % len(wanted_tasks)]
            task_cursor += 1
            rec = rng.choice(pools[t_name])
            scanned += 1

            task = rec["task"]
            max_gen = max_gen_by_task.get(task, 160)
            prompt_ids = encode_prompt_for_generation(rec["messages"], tok, max_prompt_len=policy.cfg.seq_len - max_gen - 8)
            tr0 = time.perf_counter()
            out = engine.generate_rollouts(
                prompt_ids,
                n_rollouts=args.group_size,
                max_new_tokens=max_gen,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            rollout_s += time.perf_counter() - tr0
            rollout_toks += out["total_gen_tok"]

            comp_ids = out["completion_ids"]
            comp_texts = out["completions"]
            scored = [score_record(rec, txt, abstain_reward=args.abstain_reward) for txt in comp_texts]
            rewards = [s["reward"] for s in scored]
            task_rewards[task].extend(rewards)
            if task == "calibration":
                halluc_flags.extend(int(s.get("hallucinated", False)) for s in scored)

            r_mean = sum(rewards) / len(rewards)
            r_std = math.sqrt(sum((r - r_mean) ** 2 for r in rewards) / len(rewards))
            if max(rewards) - min(rewards) < 1e-4:
                continue  # Zero-variance group (0/16 or 16/16) -> skip cleanly & scan next candidate!

            if args.norm_std:
                advs = [(r - r_mean) / max(r_std, 1e-3) for r in rewards]
            else:
                # Dr.GRPO: unbiased mean-centered advantage (no std-division difficulty distortion)
                advs = [r - r_mean for r in rewards]

            # Filter out empty completions safely
            valid_idx = [i for i, ids in enumerate(comp_ids) if len(ids) > 0]
            if not valid_idx:
                continue
            v_comp_ids = [comp_ids[i] for i in valid_idx]
            v_advs = [advs[i] for i in valid_idx]

            policy.eval()
            old_lps, _ = _completion_token_logps(
                policy, prompt_ids, v_comp_ids, tok.turn_end_id, tok.pad_id, dev, policy.cfg.seq_len,
                micro_batch=args.micro_batch, need_grad=False,
            )
            ref_lps = None
            if ref_model is not None:
                ref_lps, _ = _completion_token_logps(
                    ref_model, prompt_ids, v_comp_ids, tok.turn_end_id, tok.pad_id, dev, policy.cfg.seq_len,
                    micro_batch=args.micro_batch, need_grad=False,
                )
            policy.train()

            groups.append(
                {
                    "task": task,
                    "prompt_ids": prompt_ids,
                    "comp_ids": v_comp_ids,
                    "advs": v_advs,
                    "old_lps": [lp.detach() for lp in old_lps],
                    "ref_lps": [lp.detach() for lp in ref_lps] if ref_lps is not None else None,
                    "max_gen": max_gen,
                }
            )

        # Phase B: Dr.GRPO Policy Update (micro-batched gradient accumulation)
        total_loss_val = 0.0
        mean_kl_val = 0.0
        n_active_rollouts = sum(len(g["comp_ids"]) for g in groups)

        if n_active_rollouts > 0:
            for _ in range(args.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                kl_sum = 0.0
                kl_cnt = 0
                for g in groups:
                    norm_denom = float(n_active_rollouts * g["max_gen"])
                    for start in range(0, len(g["comp_ids"]), args.micro_batch):
                        c_chunk = g["comp_ids"][start : start + args.micro_batch]
                        a_chunk = g["advs"][start : start + args.micro_batch]
                        old_chunk = g["old_lps"][start : start + args.micro_batch]
                        ref_chunk = g["ref_lps"][start : start + args.micro_batch] if g["ref_lps"] is not None else None

                        cur_lps, _ = _completion_token_logps(
                            policy, g["prompt_ids"], c_chunk, tok.turn_end_id, tok.pad_id, dev, policy.cfg.seq_len,
                            micro_batch=args.micro_batch, need_grad=True,
                        )
                        mb_loss = torch.zeros((), device=dev)
                        for idx_c, (cur_lp, old_lp, adv) in enumerate(zip(cur_lps, old_chunk, a_chunk)):
                            log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                            ratio = torch.exp(log_ratio)
                            surr1 = ratio * adv
                            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                            pg_loss = -torch.minimum(surr1, surr2).sum()

                            kl_term = torch.zeros((), device=dev)
                            if ref_chunk is not None and args.kl_beta > 0:
                                diff = (ref_chunk[idx_c] - cur_lp).clamp(-10.0, 10.0)
                                kl_tok = torch.exp(diff) - diff - 1.0
                                kl_term = args.kl_beta * kl_tok.sum()
                                kl_sum += float(kl_tok.sum().item())
                                kl_cnt += int(kl_tok.numel())

                            mb_loss = mb_loss + (pg_loss + kl_term) / norm_denom
                        mb_loss.backward()
                        total_loss_val += float(mb_loss.item())

                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                mean_kl_val = kl_sum / max(kl_cnt, 1)

        rec_m = {
            "step": step,
            "active_groups": len(groups),
            "rollout_tok_s": round(rollout_toks / max(rollout_s, 1e-6), 1),
            "loss": round(total_loss_val, 5),
            "kl": round(mean_kl_val, 4),
            "rewards": {k: round(sum(v) / len(v), 3) for k, v in task_rewards.items()},
            "cal_halluc_rate": round(sum(halluc_flags) / len(halluc_flags), 3) if halluc_flags else None,
        }
        metrics_log.append(rec_m)

        if step == 1 or step % 10 == 0 or step == args.steps:
            r_str = " ".join(f"{k}={v:+.3f}" for k, v in rec_m["rewards"].items())
            h_str = f" halluc={rec_m['cal_halluc_rate']*100:.1f}%" if rec_m["cal_halluc_rate"] is not None else ""
            print(
                f"  [step {step:4d}/{args.steps}] {r_str}{h_str} | kl={rec_m['kl']:.4f} "
                f"| grp={len(groups)}/{args.prompts_per_step} | roll={rec_m['rollout_tok_s']:.0f} tok/s ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            ckpt_step = os.path.join(args.out_dir, f"step_{step}")
            os.makedirs(ckpt_step, exist_ok=True)
            save_checkpoint(policy, vars(args), ckpt_step, extra_meta={"steps": step, "grpo_step": step})

    os.makedirs(args.out_dir, exist_ok=True)
    save_checkpoint(
        policy,
        vars(args),
        args.out_dir,
        extra_meta={"steps": args.steps, "grpo_args": vars(args)},
    )
    with open(os.path.join(args.out_dir, "grpo_log.json"), "w") as f:
        json.dump({"args": vars(args), "elapsed_s": round(time.time() - t0, 1), "steps": metrics_log}, f, indent=2)
    print(f"Saved Stage-2 GRPO checkpoint to {args.out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
