"""
Stage-1 Multi-Skill Agent SFT + Prompt->Response JEPA-SFT + Optional ORPO Anti-Hallucination.

Trains on `data_posttrain/sft_train.jsonl` (chat + tool + <|think|> CoT + self-probed R-Tuning)
with assistant-only loss masking (system/user/tool turns masked with -100), tracks per-skill
validation BPB (`chat`, `tool`, `cot`, `rtune`), and optionally mixes in Odds-Ratio Preference
Optimization (ORPO) on `dpo_hallucination.jsonl` (zero extra reference-model VRAM!).

Usage:
    python -m posttrain.sft_agent \
      --ckpt runs/v33_460m_vrx0_muonh_jepa_final \
      --data-dir data_posttrain \
      --out-dir runs/v33_agent_sft \
      --max-steps 1200 --jepa-weight 0.2 --orpo-beta 0.1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer, get_token_bytes
from eval.downstream import load_checkpoint
from model import GPT, ParallelDMTPHead
from posttrain import encode_agent_conversation
from train import save_checkpoint


def _load_sft_jsonl(
    path: str,
    tok: MultiDomainTokenizer,
    max_len: int,
) -> List[Tuple[str, List[int], List[int], List[Tuple[int, int, int]]]]:
    out = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            skill = row.get("skill", "chat")
            enc = encode_agent_conversation(row["messages"], tok, max_len=max_len)
            if enc is not None:
                x, y, spans = enc
                out.append((skill, x, y, spans))
    return out


def _load_orpo_jsonl(
    path: str,
    tok: MultiDomainTokenizer,
    max_len: int,
) -> List[Tuple[List[int], List[int], List[int], List[int]]]:
    """Encode `(chosen_x, chosen_y, rejected_x, rejected_y)` pairs from `dpo_hallucination.jsonl`."""
    pairs = []
    if not os.path.exists(path):
        return pairs
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            base_msgs = row["messages"]
            c_enc = encode_agent_conversation(base_msgs + [{"role": "assistant", "content": row["chosen"]}], tok, max_len)
            r_enc = encode_agent_conversation(base_msgs + [{"role": "assistant", "content": row["rejected"]}], tok, max_len)
            if c_enc is not None and r_enc is not None:
                pairs.append((c_enc[0], c_enc[1], r_enc[0], r_enc[1]))
    return pairs


def _collate_sft(
    batch: List[Tuple[str, List[int], List[int], List[Tuple[int, int, int]]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int, int]]]:
    max_t = max(len(x) for _, x, _, _ in batch)
    max_t = max(16, ((max_t + 15) // 16) * 16)
    B = len(batch)
    x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
    y_t = torch.full((B, max_t), -100, dtype=torch.long)
    spans_out: List[Tuple[int, int, int, int]] = []
    for i, (_, x, y, spans) in enumerate(batch):
        x_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)
        for p_pos, r_start, r_end in spans:
            spans_out.append((i, p_pos, r_start, r_end))
    return x_t.to(device, non_blocking=True), y_t.to(device, non_blocking=True), spans_out


def _seq_mean_logp(model: GPT, seqs: List[Tuple[List[int], List[int]]], pad_id: int, device: torch.device) -> torch.Tensor:
    """Compute average per-assistant-token log-probability `(B,)` for ORPO."""
    max_t = max(16, ((max(len(x) for x, _ in seqs) + 15) // 16) * 16)
    B = len(seqs)
    x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
    y_t = torch.full((B, max_t), -100, dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        x_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    x_t = x_t.to(device, non_blocking=True)
    y_t = y_t.to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x_t)
    nll = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y_t.view(-1), ignore_index=-100, reduction="none").view(B, max_t)
    mask = (y_t != -100).float()
    return -(nll * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)


def compute_orpo_loss(
    model: GPT,
    pairs: List[Tuple[List[int], List[int], List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    """
    Odds-Ratio Preference Optimization (Hong et al., 2024):
      odds(y|x) = P(y|x) / (1 - P(y|x)),  L_OR = -log sigmoid(log odds(y_w) - log odds(y_l))
    Needs ZERO reference model while strongly pushing down rejected hallucinations!
    """
    lp_w = _seq_mean_logp(model, [(cx, cy) for cx, cy, _, _ in pairs], pad_id, device)
    lp_l = _seq_mean_logp(model, [(rx, ry) for _, _, rx, ry in pairs], pad_id, device)
    # log(p / (1 - p)) = lp - log(1 - exp(lp)) cleanly clamped for numerical stability
    log_odds_w = lp_w - torch.log1p(-torch.exp(lp_w.clamp(max=-1e-6)))
    log_odds_l = lp_l - torch.log1p(-torch.exp(lp_l.clamp(max=-1e-6)))
    ratio = log_odds_w - log_odds_l
    loss_or = -F.logsigmoid(ratio).mean()
    win_rate = float((ratio > 0).float().mean().item())
    return loss_or, win_rate


@torch.no_grad()
def evaluate_val_by_skill(
    model: GPT,
    val_examples: List[Tuple[str, List[int], List[int], List[Tuple[int, int, int]]]],
    token_bytes: torch.Tensor,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    was_training = model.training
    model.eval()
    by_skill: Dict[str, List[Tuple[str, List[int], List[int], List[Tuple[int, int, int]]]]] = defaultdict(list)
    for ex in val_examples:
        by_skill[ex[0]].append(ex)

    skill_bpb: Dict[str, float] = {}
    tot_nats = 0.0
    tot_bytes = 0
    tot_toks = 0
    use_amp = device.type == "cuda"

    for skill, rows in sorted(by_skill.items()):
        s_nats = 0.0
        s_bytes = 0
        for start in range(0, len(rows), batch_size):
            x, y, _ = _collate_sft(rows[start : start + batch_size], pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            nll = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="none")
            y_flat = y.view(-1)
            valid = y_flat != -100
            s_nats += nll[valid].sum().item()
            s_bytes += int(token_bytes[y_flat[valid]].sum().item())
            tot_toks += int(valid.sum().item())
        skill_bpb[skill] = round(s_nats / (math.log(2.0) * max(s_bytes, 1)), 4)
        tot_nats += s_nats
        tot_bytes += s_bytes

    if was_training:
        model.train()
    macro = round(sum(skill_bpb.values()) / max(len(skill_bpb), 1), 4)
    return {
        "overall_bpb": round(tot_nats / (math.log(2.0) * max(tot_bytes, 1)), 4),
        "macro_skill_bpb": macro,
        "by_skill_bpb": skill_bpb,
        "val_tokens": tot_toks,
    }


def _compute_jepa_sft_loss(
    hidden: torch.Tensor,
    turn_spans: List[Tuple[int, int, int, int]],
    jepa_head: nn.Module,
) -> Optional[torch.Tensor]:
    if not turn_spans:
        return None
    p_vecs = []
    r_vecs = []
    for b, p_pos, r_start, r_end in turn_spans:
        p_vecs.append(hidden[b, p_pos])
        r_vecs.append(hidden[b, r_start:r_end].mean(dim=0).detach())
    z_p = torch.stack(p_vecs, dim=0)
    z_r = torch.stack(r_vecs, dim=0)
    pred = jepa_head(z_p)
    return (1.0 - F.cosine_similarity(pred.float(), z_r.float(), dim=-1)).mean()


def main():
    p = argparse.ArgumentParser(description="Stage-1 Multi-Skill Agent SFT + JEPA-SFT + ORPO")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data_posttrain")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-len", type=int, default=1280)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--jepa-weight", type=float, default=0.2)
    p.add_argument("--dmtp", action="store_true", help="Attach or co-train parallel K-slot dMTP head (detached + KL)")
    p.add_argument("--dmtp-k", type=int, default=4)
    p.add_argument("--dmtp-weight", type=float, default=0.2)
    p.add_argument("--dmtp-kl-alpha", type=float, default=0.5, help="Blend (1-a)*CE + a*KL(p_base||p_dmtp)")
    p.add_argument("--orpo-beta", type=float, default=0.1, help="ORPO contrastive weight on dpo_hallucination.jsonl (0 to disable)")
    p.add_argument("--orpo-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    token_bytes = get_token_bytes(device=dev, tokenizer_dir=TOKENIZER_DIR)
    model, _ = load_checkpoint(args.ckpt, device=dev)
    model.cfg.use_doc_mask = False
    if args.dmtp and model.dmtp_head is None:
        model.cfg.use_dmtp = True
        model.cfg.dmtp_k = args.dmtp_k
        model.cfg.dmtp_weight = args.dmtp_weight
        model.cfg.dmtp_detach = True
        model.dmtp_head = ParallelDMTPHead(
            dim=model.cfg.n_embd,
            n_head=model.cfg.n_head,
            k=args.dmtp_k,
            mlp_mult=model.cfg.dmtp_mlp_mult,
        ).to(dev)
        model._dmtp_enabled = True
    model.train()

    train_ex = _load_sft_jsonl(os.path.join(args.data_dir, "sft_train.jsonl"), tok, max_len=args.max_len)
    val_ex = _load_sft_jsonl(os.path.join(args.data_dir, "sft_val.jsonl"), tok, max_len=args.max_len)
    orpo_pairs = (
        _load_orpo_jsonl(os.path.join(args.data_dir, "dpo_hallucination.jsonl"), tok, max_len=512)
        if args.orpo_beta > 0
        else []
    )
    print(
        f"=== Agent SFT: {args.ckpt} -> {args.out_dir} | train={len(train_ex)} val={len(val_ex)} orpo_pairs={len(orpo_pairs)} ===",
        flush=True,
    )

    # Reuse pretrained JEPA predictor head if present; otherwise create a compact 2-layer MLP
    jepa_head: Optional[nn.Module] = None
    if args.jepa_weight > 0:
        if getattr(model, "jepa_pred", None) is not None and not isinstance(model.jepa_pred, nn.Identity):
            jepa_head = model.jepa_pred
        else:
            d = model.cfg.n_embd
            jepa_head = nn.Sequential(nn.Linear(d, d, bias=False), nn.GELU(), nn.Linear(d, d, bias=False)).to(dev)

    params = list(model.parameters())
    if jepa_head is not None and not any(p is next(jepa_head.parameters()) for p in params):
        params += list(jepa_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    pre_val = evaluate_val_by_skill(model, val_ex, token_bytes, tok.pad_id, dev)
    print(f"  [step    0] pre-val: overall={pre_val['overall_bpb']:.4f} macro={pre_val['macro_skill_bpb']:.4f} {pre_val['by_skill_bpb']}", flush=True)

    history = [{"step": 0, **pre_val}]
    t0 = time.time()
    rng = random.Random(args.seed)
    idx_order = list(range(len(train_ex)))
    rng.shuffle(idx_order)
    cursor = 0
    orpo_cursor = 0

    for step in range(1, args.max_steps + 1):
        # Warmup 5% + cosine decay to 10% lr
        warmup = max(10, int(0.05 * args.max_steps))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(args.max_steps - warmup, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        jepa_acc = 0.0
        dmtp_acc = 0.0
        need_hidden = (jepa_head is not None) or (args.dmtp and model.dmtp_head is not None)
        for _ in range(args.grad_accum):
            if cursor + args.batch_size > len(idx_order):
                rng.shuffle(idx_order)
                cursor = 0
            batch = [train_ex[i] for i in idx_order[cursor : cursor + args.batch_size]]
            cursor += args.batch_size
            x, y, turn_spans = _collate_sft(batch, tok.pad_id, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                if need_hidden:
                    logits, hidden = model(x, return_hidden=True)
                else:
                    logits = model(x)
                    hidden = None
                loss_ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                loss = loss_ce
                if jepa_head is not None and hidden is not None:
                    j_loss = _compute_jepa_sft_loss(hidden, turn_spans, jepa_head)
                    if j_loss is not None:
                        loss = loss + args.jepa_weight * j_loss
                        jepa_acc += float(j_loss.item()) / args.grad_accum
                if args.dmtp and model.dmtp_head is not None and hidden is not None:
                    d_loss = model.dmtp_head.compute_loss(
                        hidden,
                        y,
                        wte=model.wte,
                        lm_head_weight=model.lm_head.weight,
                        mask_token_id=model.cfg.mask_token_id,
                        bos_token_id=model.cfg.bos_token_id,
                        use_doc_mask=False,
                        detach_backbone=True,
                        logit_scale=model.logit_scale,
                        use_fused_ce=False,
                        base_logits=logits,
                        kl_alpha=args.dmtp_kl_alpha,
                    )
                    if d_loss is not None:
                        loss = loss + args.dmtp_weight * d_loss
                        dmtp_acc += float(d_loss.item()) / args.grad_accum
            (loss / args.grad_accum).backward()
            ce_acc += float(loss_ce.item()) / args.grad_accum

        orpo_win = None
        if orpo_pairs and args.orpo_beta > 0:
            if orpo_cursor + args.orpo_batch > len(orpo_pairs):
                rng.shuffle(orpo_pairs)
                orpo_cursor = 0
            p_batch = orpo_pairs[orpo_cursor : orpo_cursor + args.orpo_batch]
            orpo_cursor += args.orpo_batch
            loss_or, orpo_win = compute_orpo_loss(model, p_batch, tok.pad_id, dev)
            (args.orpo_beta * loss_or).backward()

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 50 == 0 or step == 1:
            extra = f" | orpo_win={orpo_win*100:.1f}%" if orpo_win is not None else ""
            dmtp_s = f" dmtp={dmtp_acc:.4f}" if args.dmtp else ""
            print(
                f"  [step {step:4d}/{args.max_steps}] ce={ce_acc:.4f} jepa={jepa_acc:.4f}{dmtp_s}{extra} lr={args.lr*lr_mult:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.max_steps:
            val_m = evaluate_val_by_skill(model, val_ex, token_bytes, tok.pad_id, dev)
            history.append({"step": step, **val_m})
            print(
                f"  >>> [val @{step:4d}] overall={val_m['overall_bpb']:.4f} macro={val_m['macro_skill_bpb']:.4f} {val_m['by_skill_bpb']}",
                flush=True,
            )

    os.makedirs(args.out_dir, exist_ok=True)
    save_checkpoint(
        model,
        vars(args),
        args.out_dir,
        extra_meta={"steps": args.max_steps, "sft_agent_args": vars(args), "val_history": history},
    )
    with open(os.path.join(args.out_dir, "sft_agent_summary.json"), "w") as f:
        json.dump({"args": vars(args), "history": history, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Saved Stage-1 Agent SFT checkpoint to {args.out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
