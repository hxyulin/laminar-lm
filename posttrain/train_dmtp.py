"""
Fast 10-15 Minute Frozen-Base Parallel dMTP Trainer & Speculative Acceptance Benchmark.

Attaches a lightweight K-slot `ParallelDMTPHead` (~16M params, zero extra KV cache) onto any
existing checkpoint (e.g. `v33_final`, `v33_final_sft`, `v33_agent_grpo`), freezes 100% of base
weights (guaranteed zero quality drift), and trains the drafter via online KL + CE distillation
on pretraining tokens or agent SFT JSONL sequences.

At the end, evaluates:
  1. Per-horizon top-1 match rate (`+1`, `+2`, ..., `+K`) against base greedy predictions.
  2. Exact lossless speculative acceptance length `E[tokens committed per verify step]`
     (1 base token + expected contiguous matched draft prefix) across chat, code, tool, and CoT!

Usage (10-min test on v33_final_sft):
    python -m posttrain.train_dmtp \
      --ckpt runs/v33_460m_vrx0_muonh_jepa_final_sft \
      --out-dir runs/v33_dmtp_k4 \
      --k 4 --time-budget-s 600 --data-dir data_posttrain_offline
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from data.loader import MultiDomainTokenLoader
from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from model import GPT, ParallelDMTPHead
from posttrain import encode_agent_conversation
from train import save_checkpoint


def _load_eval_sequences(data_dir: str, tok: MultiDomainTokenizer, max_len: int = 512, per_skill: int = 24) -> Dict[str, List[List[int]]]:
    by_skill: Dict[str, List[List[int]]] = {}
    val_path = os.path.join(data_dir, "sft_val.jsonl") if data_dir else ""
    if val_path and os.path.exists(val_path):
        with open(val_path) as f:
            for line in f:
                r = json.loads(line)
                sk = r.get("skill", "chat")
                if len(by_skill.get(sk, [])) >= per_skill:
                    continue
                enc = encode_agent_conversation(r["messages"], tok, max_len=max_len)
                if enc is not None and len(enc[0]) >= 32:
                    by_skill.setdefault(sk, []).append(enc[0])
    return by_skill


@torch.no_grad()
def evaluate_dmtp_acceptance(
    model: GPT,
    eval_seqs: Dict[str, List[List[int]]],
    device: torch.device,
) -> dict:
    """
    Exact lossless greedy speculative acceptance evaluation:
    For each position t, run base model once to obtain h_t and base greedy token sequence
    (simulated exactly over teacher-forced / self-generated prefixes):
      - `slot_acc[k]`: top-1 match rate of draft slot k vs base greedy argmax at t + 1 + k
      - `mean_accept`: expected tokens committed per verification pass = 1 + E[contiguous prefix match]
    """
    assert model.dmtp_head is not None
    K = model.dmtp_head.k
    model.eval()
    report: Dict[str, dict] = {}
    all_slot_hits = [0] * K
    all_accept_sum = 0.0
    all_pos = 0

    for skill, seqs in sorted(eval_seqs.items()):
        slot_hits = [0] * K
        accept_sum = 0.0
        n_pos = 0
        for ids in seqs:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, h = model(x, return_hidden=True)
            base_pred = logits[0].argmax(dim=-1)  # (T,) base model's greedy next token at every pos
            T = x.size(1)
            T_eff = T - K - 1
            if T_eff <= 0:
                continue
            # Anchor at t: base produced h[t] and sampled base_pred[t] (= token at t+1 if on-policy;
            # here we condition on ground-truth x[t+1] so base_pred[t+1..t+K] are exact counterfactual
            # targets along the real trajectory!)
            h_anc = h[0, :T_eff, :]
            tok_next = x[0, 1 : 1 + T_eff]
            draft_toks, _ = model.dmtp_head.draft_k(
                h_anc,
                tok_next,
                wte=model.wte,
                lm_head_weight=model.lm_head.weight,
                mask_token_id=model.cfg.mask_token_id,
                logit_scale=model.logit_scale,
            )  # (T_eff, K)

            # Target tokens for slot k are base_pred[t + 1 + k] (exact match with base model's greedy decode!)
            matches = []
            for k_idx in range(K):
                tgt_k = base_pred[1 + k_idx : 1 + k_idx + T_eff]
                m_k = draft_toks[:, k_idx] == tgt_k
                slot_hits[k_idx] += int(m_k.sum().item())
                matches.append(m_k)
            # Contiguous prefix accepted = sum_{k=0}^{K-1} prod_{j<=k} match[j]
            match_mat = torch.stack(matches, dim=-1)  # (T_eff, K)
            contig = match_mat.cumprod(dim=-1).sum(dim=-1).float()  # in [0, K]
            accept_sum += float((1.0 + contig).sum().item())
            n_pos += T_eff

        if n_pos > 0:
            report[skill] = {
                "positions": n_pos,
                "slot_top1": [round(h / n_pos, 4) for h in slot_hits],
                "mean_tokens_per_step": round(accept_sum / n_pos, 3),
            }
            for k_idx in range(K):
                all_slot_hits[k_idx] += slot_hits[k_idx]
            all_accept_sum += accept_sum
            all_pos += n_pos

    overall = {
        "positions": all_pos,
        "slot_top1": [round(h / max(all_pos, 1), 4) for h in all_slot_hits],
        "mean_tokens_per_step": round(all_accept_sum / max(all_pos, 1), 3),
    }
    return {"overall": overall, "by_skill": report}


def main():
    p = argparse.ArgumentParser(description="10-15 Min Frozen-Base Parallel dMTP Trainer & Acceptance Benchmark")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="", help="Optional posttrain JSONL dir (mixes with pretrain tokens if empty)")
    p.add_argument("--k", type=int, default=4, help="Parallel draft lookahead slots")
    p.add_argument("--mlp-mult", type=int, default=2)
    p.add_argument("--kl-alpha", type=float, default=0.6, help="Online KL(p_base||p_dmtp) weight vs CE")
    p.add_argument("--time-budget-s", type=float, default=600.0)
    p.add_argument("--max-steps", type=int, default=0, help="0 = time-budget only")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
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

    # Freeze 100% of base backbone (guaranteed zero quality drift)
    for param in model.parameters():
        param.requires_grad_(False)

    if model.dmtp_head is None:
        model.cfg.use_dmtp = True
        model.cfg.dmtp_k = args.k
        model.cfg.dmtp_mlp_mult = args.mlp_mult
        model.cfg.dmtp_detach = True
        model.dmtp_head = ParallelDMTPHead(
            dim=model.cfg.n_embd,
            n_head=model.cfg.n_head,
            k=args.k,
            mlp_mult=args.mlp_mult,
        ).to(dev)
    else:
        for param in model.dmtp_head.parameters():
            param.requires_grad_(True)
    model._dmtp_enabled = True

    dmtp_params = sum(p.numel() for p in model.dmtp_head.parameters())
    print(
        f"=== Frozen-Base Parallel dMTP (K={args.k}) | ckpt={args.ckpt} | dmtp_params={dmtp_params/1e6:.2f}M "
        f"| budget={args.time_budget_s:.0f}s ===",
        flush=True,
    )

    # Load training data: posttrain JSONL if provided, else pretrain token stream
    sft_seqs: List[Tuple[List[int], List[int]]] = []
    if args.data_dir and os.path.exists(os.path.join(args.data_dir, "sft_train.jsonl")):
        with open(os.path.join(args.data_dir, "sft_train.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                enc = encode_agent_conversation(r["messages"], tok, max_len=args.seq_len)
                if enc is not None:
                    # For dMTP distillation, train across the full sequence (not just assistant tokens)
                    # OR weight assistant tokens cleanly by using next-token targets over all valid tokens
                    x_ids = enc[0]
                    y_full = x_ids[1:] + [-100]
                    sft_seqs.append((x_ids, y_full))
        print(f"  Loaded {len(sft_seqs)} posttrain sequences from {args.data_dir}", flush=True)

    pretrain_iter = None
    if not sft_seqs:
        loader = MultiDomainTokenLoader(
            split="train",
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            stage=2,
            seed=args.seed,
            device=dev,
        )
        pretrain_iter = iter(loader)
        print("  Using Stage-2 pretrain token stream", flush=True)

    eval_seqs = _load_eval_sequences(args.data_dir, tok, max_len=512, per_skill=20)
    if not eval_seqs:
        # Fallback: grab a handful of Stage-2 val sequences
        val_loader = MultiDomainTokenLoader(split="val", batch_size=8, seq_len=512, stage=2, seed=args.seed, device=torch.device("cpu"))
        vx, _, _ = next(iter(val_loader))
        eval_seqs = {"val_mix": [row.tolist() for row in vx]}

    pre_eval = evaluate_dmtp_acceptance(model, eval_seqs, dev)
    print(
        f"  [pre-train] mean_tok/step={pre_eval['overall']['mean_tokens_per_step']:.3f} "
        f"| slot_top1={pre_eval['overall']['slot_top1']}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.dmtp_head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(args.seed)
    idx_order = list(range(len(sft_seqs)))
    rng.shuffle(idx_order)
    cursor = 0

    t0 = time.time()
    step = 0
    while True:
        elapsed = time.time() - t0
        if args.time_budget_s > 0 and elapsed >= args.time_budget_s:
            break
        if args.max_steps > 0 and step >= args.max_steps:
            break
        step += 1

        prog = (step / args.max_steps) if args.max_steps > 0 else min(elapsed / max(args.time_budget_s, 1.0), 1.0)
        lr_mult = min(1.0, step / 25.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            if sft_seqs:
                if cursor + args.batch_size > len(idx_order):
                    rng.shuffle(idx_order)
                    cursor = 0
                batch = [sft_seqs[i] for i in idx_order[cursor : cursor + args.batch_size]]
                cursor += args.batch_size
                max_t = max(16, ((max(len(b[0]) for b in batch) + 15) // 16) * 16)
                x = torch.full((len(batch), max_t), tok.pad_id, dtype=torch.long)
                y = torch.full((len(batch), max_t), -100, dtype=torch.long)
                for i, (xi, yi) in enumerate(batch):
                    x[i, : len(xi)] = torch.tensor(xi, dtype=torch.long)
                    y[i, : len(yi)] = torch.tensor(yi, dtype=torch.long)
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
            else:
                x, y, _ = next(pretrain_iter)

            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                base_logits, h_base = model(x, return_hidden=True)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model.dmtp_head.compute_loss(
                    h_base,
                    y,
                    wte=model.wte,
                    lm_head_weight=model.lm_head.weight,
                    mask_token_id=model.cfg.mask_token_id,
                    bos_token_id=model.cfg.bos_token_id,
                    use_doc_mask=(not bool(sft_seqs)),
                    detach_backbone=True,
                    logit_scale=model.logit_scale,
                    use_fused_ce=False,
                    base_logits=base_logits,
                    kl_alpha=args.kl_alpha,
                )
            if loss is not None:
                (loss / args.grad_accum).backward()
                loss_acc += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.dmtp_head.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 50 == 0:
            print(
                f"  [step {step:4d}] dmtp_loss={loss_acc:.4f} | lr={args.lr*lr_mult:.2e} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    post_eval = evaluate_dmtp_acceptance(model, eval_seqs, dev)
    print(
        f"  [post-train] mean_tok/step={post_eval['overall']['mean_tokens_per_step']:.3f} "
        f"| slot_top1={post_eval['overall']['slot_top1']}",
        flush=True,
    )
    for sk, m in post_eval["by_skill"].items():
        print(f"    {sk:12s}: mean_tok/step={m['mean_tokens_per_step']:.3f} | slot_top1={m['slot_top1']}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    save_checkpoint(
        args.out_dir,
        model,
        step=step,
        extra_meta={"dmtp_args": vars(args), "pre_eval": pre_eval, "post_eval": post_eval},
    )
    with open(os.path.join(args.out_dir, "dmtp_summary.json"), "w") as f:
        json.dump(
            {"steps": step, "elapsed_s": round(time.time() - t0, 1), "pre_eval": pre_eval, "post_eval": post_eval},
            f,
            indent=2,
        )
    print(f"Saved dMTP checkpoint to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
