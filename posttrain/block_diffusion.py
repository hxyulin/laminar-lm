"""
Exp 10c: BD3-LM Semi-Autoregressive Block Diffusion Adaptation & Parallel Unmasking on v33.

Adapts our existing AR checkpoint (`v33_iter2_grpo`) using its built-in `<|mask|>` token (32755):
  - Splits assistant responses into `B`-token blocks (default `B=8`).
  - Exact BD3-LM block-causal attention mask:
      * Prompt + all completed prior blocks: strictly causal (100% KV-cacheable!)
      * Current noisy block `[start .. start + B)`: bidirectional attention across the B slots
        so masked tokens coordinate in parallel (ideal for JSON tool schemas & code!).
  - Trains on random per-block mask ratios `p ~ U(0.15, 1.0)` with exact masked cross-entropy.
  - Benchmarks parallel block decoding at `S = 2, 4, 8` denoising steps per 8-token block
    (`4x`, `2x`, `1x` theoretical step reduction) on held-out Tool Calling (`eval_tool.jsonl`),
    measuring JSON validity, exact call accuracy, and effective `tokens / forward step`!

Usage:
    python -m posttrain.block_diffusion \
      --ckpt runs/v33_iter2_grpo \
      --data-dir data_posttrain_v2 \
      --out-dir runs/v33_bd3lm_b8 \
      --block-size 8 --steps 500
"""

from __future__ import annotations

import argparse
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
from model import GPT
from posttrain import encode_agent_conversation, encode_prompt_for_generation, score_tool_rollout


def build_bd3lm_mask(prompt_len: int, block_size: int, total_len: int, device: torch.device) -> torch.Tensor:
    """
    Build exact BD3-LM block-causal boolean attention mask `(1, 1, T, T)` (True = attend):
      - Positions `< prompt_len`: standard causal (prompt).
      - Positions `>= prompt_len`: grouped into blocks of size `block_size`; each position attends
        to all earlier blocks (and prompt) + bidirectionally to every token in its own block!
    """
    pos = torch.arange(total_len, device=device)
    # Prompt tokens have unique negative block IDs so they remain strictly causal
    blk_id = torch.where(pos < prompt_len, pos - prompt_len - 1, (pos - prompt_len) // block_size)
    # Attend iff key is in same or earlier block (and for prompt, key <= query)
    q_b = blk_id[:, None]
    k_b = blk_id[None, :]
    q_p = pos[:, None]
    k_p = pos[None, :]
    in_prompt = q_p < prompt_len
    causal = k_p <= q_p
    block_causal = k_b <= q_b
    mask = torch.where(in_prompt, causal, block_causal)
    return mask.view(1, 1, total_len, total_len)


@torch.no_grad()
def generate_block_diffusion(
    model: GPT,
    prompt_ids: List[int],
    tok: MultiDomainTokenizer,
    block_size: int = 8,
    steps_per_block: int = 4,
    max_blocks: int = 16,
) -> Tuple[str, int, int]:
    """
    Confidence-based iterative parallel unmasking (BD3-LM / LLaDA style):
      - Appends `block_size` `<|mask|>` tokens and unmasks `block_size / steps_per_block`
        highest-confidence tokens per forward pass!
      - Stops cleanly as soon as `<|turn_end|>` or `<|eos|>` appears in a completed block.
    Returns `(decoded_text, n_generated_tokens, n_forward_steps)`.
    """
    dev = next(model.parameters()).device
    mask_id = model.cfg.mask_token_id
    stop_ids = {tok.turn_end_id, tok.eos_id, tok.bos_id}

    seq = list(prompt_ids)
    p_len = len(prompt_ids)
    fwd_steps = 0
    gen_ids: List[int] = []

    for _ in range(max_blocks):
        if len(seq) + block_size > model.cfg.seq_len:
            break
        blk_start = len(seq)
        cur_blk = [mask_id] * block_size
        unmasked = [False] * block_size
        rem = block_size

        for s in range(steps_per_block):
            full_seq = seq + cur_blk
            T = len(full_seq)
            x = torch.tensor([full_seq], dtype=torch.long, device=dev)
            attn_m = build_bd3lm_mask(p_len, block_size, T, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x, attn_mask=attn_m)
            fwd_steps += 1

            blk_logits = logits[0, blk_start : blk_start + block_size, :].float()
            probs = F.softmax(blk_logits, dim=-1)
            conf, pred = probs.max(dim=-1)

            # How many tokens to commit on this denoising step
            steps_left = steps_per_block - s
            k_commit = rem if steps_left == 1 else max(1, math.ceil(rem / steps_left))

            cand = [(float(conf[i].item()), i, int(pred[i].item())) for i in range(block_size) if not unmasked[i]]
            cand.sort(reverse=True)
            for _, idx_i, tid in cand[:k_commit]:
                cur_blk[idx_i] = tid
                unmasked[idx_i] = True
                rem -= 1
            if rem <= 0:
                break

        hit_stop = False
        for tid in cur_blk:
            if tid in stop_ids:
                hit_stop = True
                break
            gen_ids.append(tid)
        seq.extend(cur_blk)
        if hit_stop:
            break

    return tok.decode(gen_ids), len(gen_ids), fwd_steps


@torch.no_grad()
def evaluate_bd3lm_tools(
    model: GPT,
    tok: MultiDomainTokenizer,
    eval_rows: List[dict],
    block_size: int,
    steps_per_block: int,
) -> dict:
    model.eval()
    json_ok = tool_ok = exact_ok = 0
    tot_tok = tot_steps = 0
    for r in eval_rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=model.cfg.seq_len - 136)
        pred, n_tok, n_steps = generate_block_diffusion(
            model, p_ids, tok, block_size=block_size, steps_per_block=steps_per_block, max_blocks=12
        )
        sc = score_tool_rollout(pred, r["available_tools"], r["gold_calls"])
        json_ok += int(sc.get("json_ok", False))
        tool_ok += int(sc.get("tool_match", False))
        exact_ok += int(sc.get("exact", False))
        tot_tok += n_tok
        tot_steps += max(n_steps, 1)
    n = max(len(eval_rows), 1)
    return {
        "steps_per_block": steps_per_block,
        "json_valid": round(json_ok / n, 4),
        "tool_match": round(tool_ok / n, 4),
        "exact_call": round(exact_ok / n, 4),
        "eff_tok_per_step": round(tot_tok / max(tot_steps, 1), 3),
    }


def main():
    p = argparse.ArgumentParser(description="Exp 10c: BD3-LM Block Diffusion Adaptation & Parallel Decode")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data_posttrain_v2")
    p.add_argument("--out-dir", type=str, default="runs/v33_bd3lm")
    p.add_argument("--block-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--eval-n", type=int, default=60)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    model, _ = load_checkpoint(args.ckpt, device=dev)
    model.cfg.use_doc_mask = False
    B_blk = args.block_size
    mask_id = model.cfg.mask_token_id

    # Load tool + code + cot + chat examples (keep prompt/response split exact!)
    train_pairs: List[Tuple[List[int], List[int]]] = []
    with open(os.path.join(args.data_dir, "sft_train.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("skill") not in ("tool", "code", "cot", "chat"):
                continue
            msgs = r["messages"]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            p_ids = encode_prompt_for_generation(msgs[:-1], tok, max_prompt_len=768)
            a_ids = tok.enc.encode(msgs[-1]["content"], allowed_special={"<|think|>", "</|think|>"}, disallowed_special=()) + [tok.turn_end_id]
            if 4 <= len(a_ids) <= 256:
                train_pairs.append((p_ids, a_ids))
            if len(train_pairs) >= 6000:
                break

    eval_tools = [json.loads(line) for line in open(os.path.join(args.data_dir, "eval_tool.jsonl")) if line.strip()]
    eval_pos = [r for r in eval_tools if r["gold_calls"]][: args.eval_n]
    print(f"=== Exp 10c BD3-LM Block Diffusion (B={B_blk}) | train={len(train_pairs)} eval_tool={len(eval_pos)} ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(args.seed)
    t0 = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        prog = step / args.steps
        lr_mult = min(1.0, step / 25.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            p_ids, a_ids = rng.choice(train_pairs)
            # Pad answer to a multiple of B_blk using <|turn_end|>
            rem = (-len(a_ids)) % B_blk
            a_pad = a_ids + [tok.turn_end_id] * rem
            n_blks = len(a_pad) // B_blk

            # Pick 1 target block or mask every block independently with p_b ~ U(0.2, 1.0)
            # Note: clean BD3-LM single-block denoising gives exact unbiased conditioning on clean past blocks!
            b_idx = rng.randrange(n_blks)
            clean_prefix = p_ids + a_pad[: b_idx * B_blk]
            clean_blk = a_pad[b_idx * B_blk : (b_idx + 1) * B_blk]
            p_mask = rng.uniform(0.2, 1.0)
            noisy_blk = [mask_id if rng.random() < p_mask else tid for tid in clean_blk]
            if mask_id not in noisy_blk:
                noisy_blk[rng.randrange(B_blk)] = mask_id

            inp = clean_prefix + noisy_blk
            T = len(inp)
            x = torch.tensor([inp], dtype=torch.long, device=dev)
            attn_m = build_bd3lm_mask(len(clean_prefix), B_blk, T, dev)

            tgt = torch.full((1, B_blk), -100, dtype=torch.long, device=dev)
            for j in range(B_blk):
                if noisy_blk[j] == mask_id:
                    tgt[0, j] = clean_blk[j]

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x, attn_mask=attn_m)
                blk_logits = logits[:, -B_blk:, :].float()
                loss = F.cross_entropy(blk_logits.reshape(-1, blk_logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
            (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0:
            print(f"  [step {step:4d}/{args.steps}] bd3_mask_ce={loss_acc:.4f} | lr={args.lr*lr_mult:.2e} ({time.time()-t0:.1f}s)", flush=True)

    # Benchmark parallel unmasking speed vs accuracy across S = 2, 4, 8 steps per 8-token block!
    results = {}
    for s_per_b in (2, 4, 8):
        m = evaluate_bd3lm_tools(model, tok, eval_pos, block_size=B_blk, steps_per_block=s_per_b)
        results[f"steps_{s_per_b}"] = m
        print(
            f"  [BD3-LM B={B_blk}, S={s_per_b}] json={m['json_valid']*100:5.1f}%  tool={m['tool_match']*100:5.1f}%  "
            f"exact={m['exact_call']*100:5.1f}%  eff_tok/step={m['eff_tok_per_step']:.2f}",
            flush=True,
        )

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "bd3lm_summary.json"), "w") as f:
        json.dump({"block_size": B_blk, "steps": args.steps, "elapsed_s": round(time.time() - t0, 1), "eval": results}, f, indent=2)
    print(f"Saved {args.out_dir}/bd3lm_summary.json", flush=True)


if __name__ == "__main__":
    main()
