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


def build_bd3lm_train_mask(
    prompt_len: int,
    resp_len: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact vectorized BD3-LM / Fast-dLLM 2-stream mask for `[prompt, clean_resp, noisy_resp]`:
      - Clean stream `[0 .. P + M)`: strictly causal (`k <= q`).
      - Noisy stream `[P + M .. P + 2M)` block `b`:
          * attends to prompt `[0 .. P)` + all strictly earlier clean blocks `[P .. P + b*B)`
          * attends bidirectionally to its own noisy block `[P + M + b*B .. P + M + (b+1)*B)`
          * never attends to future/same clean blocks or other noisy blocks!
      - Returns `(attn_mask [1, 1, L, L], pos_ids [1, L])` where noisy stream shares `pos_ids`
        with `clean_resp` (`P .. P + M - 1`).
    """
    P, M, B = prompt_len, resp_len, block_size
    L = P + 2 * M
    idx = torch.arange(L, device=device)

    pos_clean = torch.arange(P + M, device=device)
    pos_noisy = torch.arange(P, P + M, device=device)
    pos_ids = torch.cat((pos_clean, pos_noisy), dim=0).unsqueeze(0)

    is_noisy = idx >= (P + M)
    # Block index for response tokens (-1 for prompt)
    blk_clean = torch.where(pos_clean < P, torch.full_like(pos_clean, -1), (pos_clean - P) // B)
    blk_noisy = (pos_noisy - P) // B
    blk = torch.cat((blk_clean, blk_noisy), dim=0)

    q_noisy = is_noisy[:, None]
    k_noisy = is_noisy[None, :]
    q_idx = idx[:, None]
    k_idx = idx[None, :]
    q_blk = blk[:, None]
    k_blk = blk[None, :]

    # Clean queries attend causally within clean stream only
    clean_mask = (~k_noisy) & (k_idx <= q_idx)
    # Noisy queries attend to clean tokens strictly before their block OR same noisy block bidirectionally
    noisy_mask = ((~k_noisy) & (k_blk < q_blk)) | (k_noisy & (k_blk == q_blk))
    mask = torch.where(q_noisy, noisy_mask, clean_mask)
    return mask.view(1, 1, L, L), pos_ids


@torch.no_grad()
def generate_block_diffusion(
    model: GPT,
    prompt_ids: List[int],
    tok: MultiDomainTokenizer,
    block_size: int = 8,
    steps_per_block: int = 4,
    max_blocks: int = 16,
    shift_ar: bool = False,
    conf_thresh: float = 0.0,
) -> Tuple[str, int, int]:
    """
    Confidence-based iterative parallel unmasking (BD3-LM / Fast-dLLM style):
      - If `shift_ar=True`: slot `j` uses `logits[blk_start + j - 1]` (AR-aligned +1 shift!).
      - If `conf_thresh > 0`: Fast-dLLM dynamic unmasking commits ALL remaining masked tokens
        whose `p_max >= conf_thresh` in parallel (and at least the top-1 token per step).
    Returns `(decoded_text, n_generated_tokens, n_forward_steps)`.
    """
    dev = next(model.parameters()).device
    mask_id = model.cfg.mask_token_id
    stop_ids = {tok.turn_end_id, tok.eos_id, tok.bos_id}

    seq = list(prompt_ids)
    p_len = len(prompt_ids)
    fwd_steps = 0
    gen_ids: List[int] = []

    max_s = block_size if conf_thresh > 0.0 else steps_per_block

    for _ in range(max_blocks):
        if len(seq) + block_size > model.cfg.seq_len:
            break
        blk_start = len(seq)
        cur_blk = [mask_id] * block_size
        unmasked = [False] * block_size
        rem = block_size

        for s in range(max_s):
            full_seq = seq + cur_blk
            T = len(full_seq)
            x = torch.tensor([full_seq], dtype=torch.long, device=dev)
            attn_m = build_bd3lm_mask(p_len, block_size, T, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x, attn_mask=attn_m)
            fwd_steps += 1

            if shift_ar:
                blk_logits = logits[0, blk_start - 1 : blk_start + block_size - 1, :].float()
            else:
                blk_logits = logits[0, blk_start : blk_start + block_size, :].float()
            probs = F.softmax(blk_logits, dim=-1)
            conf, pred = probs.max(dim=-1)

            cand = [(float(conf[i].item()), i, int(pred[i].item())) for i in range(block_size) if not unmasked[i]]
            cand.sort(reverse=True)
            if conf_thresh > 0.0:
                chosen = [c for c in cand if c[0] >= conf_thresh]
                if not chosen:
                    chosen = cand[:1]
            else:
                steps_left = max_s - s
                k_commit = rem if steps_left == 1 else max(1, math.ceil(rem / steps_left))
                chosen = cand[:k_commit]

            for _, idx_i, tid in chosen:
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
    shift_ar: bool = False,
    conf_thresh: float = 0.0,
) -> dict:
    model.eval()
    json_ok = tool_ok = exact_ok = 0
    tot_tok = tot_steps = 0
    for r in eval_rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=model.cfg.seq_len - 136)
        pred, n_tok, n_steps = generate_block_diffusion(
            model,
            p_ids,
            tok,
            block_size=block_size,
            steps_per_block=steps_per_block,
            max_blocks=24 if block_size <= 4 else 12,
            shift_ar=shift_ar,
            conf_thresh=conf_thresh,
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
        "conf_thresh": conf_thresh,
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
    p.add_argument("--shift-ar", action="store_true", help="Fast-dLLM AR-aligned shift=+1 + multi-block 2-stream training")
    p.add_argument("--kl-weight", type=float, default=0.3, help="Self-distillation KL from clean AR stream (when --shift-ar)")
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
            rem = (-len(a_ids)) % B_blk
            a_pad = a_ids + [tok.turn_end_id] * rem
            M = len(a_pad)
            n_blks = M // B_blk

            if args.shift_ar:
                # Vectorized 2-stream Fast-dLLM / BD3-LM training over ALL blocks at once!
                # Clean stream [prompt, a_pad] + Noisy stream [noisy_a_pad] (shared pos_ids).
                P = len(p_ids)
                if P + 2 * M > model.cfg.seq_len:
                    continue
                noisy_a = []
                mask_flags = []
                for b in range(n_blks):
                    blk = a_pad[b * B_blk : (b + 1) * B_blk]
                    p_mask = rng.uniform(0.25, 1.0)
                    nb = [mask_id if rng.random() < p_mask else tid for tid in blk]
                    if mask_id not in nb:
                        nb[rng.randrange(B_blk)] = mask_id
                    noisy_a.extend(nb)
                    mask_flags.extend([t == mask_id for t in nb])

                full_inp = p_ids + a_pad + noisy_a
                x = torch.tensor([full_inp], dtype=torch.long, device=dev)
                attn_m, pos_ids = build_bd3lm_train_mask(P, M, B_blk, dev)

                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits = model(x, attn_mask=attn_m, pos_ids=pos_ids)
                    # Build shift=+1 predictions for all M response tokens:
                    # slot j=0 of block b comes from clean position P + b*B - 1;
                    # slot j>=1 of block b comes from noisy position P + M + b*B + j - 1!
                    pred_indices = []
                    for b in range(n_blks):
                        pred_indices.append(P + b * B_blk - 1)
                        for j in range(1, B_blk):
                            pred_indices.append(P + M + b * B_blk + j - 1)
                    idx_t = torch.tensor(pred_indices, dtype=torch.long, device=dev)
                    pred_logits = logits[0, idx_t, :].float()  # (M, V)
                    tgt = torch.tensor(
                        [a_pad[k] if mask_flags[k] else -100 for k in range(M)], dtype=torch.long, device=dev
                    )
                    loss_ce = F.cross_entropy(pred_logits, tgt, ignore_index=-100)
                    # Keep clean AR stream anchor + optional AR-teacher KL on masked slots (zero extra fwd!)
                    clean_ar_logits = logits[0, P - 1 : P + M - 1, :].float()
                    loss_ar = F.cross_entropy(clean_ar_logits, torch.tensor(a_pad, dtype=torch.long, device=dev))
                    loss = loss_ce + 0.25 * loss_ar
                    if args.kl_weight > 0.0:
                        m_sel = torch.tensor(mask_flags, dtype=torch.bool, device=dev)
                        if m_sel.any():
                            p_tea = F.softmax(clean_ar_logits[m_sel].detach(), dim=-1)
                            l_kl = F.kl_div(F.log_softmax(pred_logits[m_sel], dim=-1), p_tea, reduction="batchmean")
                            loss = loss + args.kl_weight * l_kl
            else:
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

    results = {}
    if args.shift_ar:
        # Fast-dLLM confidence-threshold sweep + exact AR-step floor!
        for tau in (0.92, 0.80, 0.65):
            m = evaluate_bd3lm_tools(model, tok, eval_pos, block_size=B_blk, steps_per_block=B_blk, shift_ar=True, conf_thresh=tau)
            results[f"fast_tau_{tau:.2f}"] = m
            print(
                f"  [Fast-dLLM B={B_blk}, tau={tau:.2f}] json={m['json_valid']*100:5.1f}%  tool={m['tool_match']*100:5.1f}%  "
                f"exact={m['exact_call']*100:5.1f}%  eff_tok/step={m['eff_tok_per_step']:.2f}",
                flush=True,
            )
    else:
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
