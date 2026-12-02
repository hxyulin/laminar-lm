"""
Standardized Tier-2 SFT Plasticity Probe & Stage-3 Chat SFT (smol-smoltalk).

Measures how cleanly a pretrained checkpoint adapts to multi-turn instruction following
using our 32K tokenizer's special chat tokens (<|system|>, <|user|>, <|assistant|>, <|turn_end|>),
with assistant-only loss masking (prompt tokens masked with ignore_index=-100).

Usage (3-min plasticity probe):
    python sft.py --ckpt runs/v6_fused_relu2_gqa --time-budget-s 180
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR, build_domain_specs, resolve_local_path
from data.tokenizer import MultiDomainTokenizer, get_token_bytes
from eval.downstream import load_checkpoint
from model import GPT
from train import save_checkpoint


def encode_sft_example(
    messages: list[dict],
    tok: MultiDomainTokenizer,
    max_len: int,
) -> Tuple[List[int], List[int]] | None:
    """
    Encode chat messages into (input_ids, labels) where labels mask non-assistant tokens with -100.
    """
    role_map = {
        "system": tok.system_id,
        "user": tok.user_id,
        "assistant": tok.assistant_id,
    }
    ids: List[int] = [tok.bos_id]
    labels: List[int] = [-100]

    for msg in messages:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content or role not in role_map:
            continue
        ids.append(role_map[role])
        labels.append(-100)
        body = tok.enc.encode_ordinary(content)
        ids.extend(body)
        if role == "assistant":
            labels.extend(body)
            ids.append(tok.turn_end_id)
            labels.append(tok.turn_end_id)
        else:
            labels.extend([-100] * len(body))
            ids.append(tok.turn_end_id)
            labels.append(-100)

    if len(ids) < 8:
        return None
    ids = ids[: max_len + 1]
    labels = labels[: max_len + 1]
    # Shift by 1 for next-token prediction
    x = ids[:-1]
    y = labels[1:]
    if not any(v != -100 for v in y):
        return None
    return x, y


def load_sft_split(
    split: str,
    tok: MultiDomainTokenizer,
    max_len: int = 1024,
    max_examples: int = 20000,
) -> List[Tuple[List[int], List[int]]]:
    specs = build_domain_specs()
    chat_spec = specs["chat"]
    files = chat_spec.train_files if split == "train" else chat_spec.val_files
    examples: List[Tuple[List[int], List[int]]] = []
    for rf in files:
        path = resolve_local_path(chat_spec, rf)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing chat parquet: {path}")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024, columns=[rf.text_col]):
            for msgs in batch.column(0).to_pylist():
                if not msgs:
                    continue
                enc = encode_sft_example(msgs, tok, max_len=max_len)
                if enc is not None:
                    examples.append(enc)
                    if len(examples) >= max_examples:
                        return examples
    return examples


def collate_padded(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_t = max(len(x) for x, _ in batch)
    # Pad to multiple of 16 for clean FlashAttention / Tensor Core alignment
    max_t = ((max_t + 15) // 16) * 16
    B = len(batch)
    x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
    y_t = torch.full((B, max_t), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        x_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return x_t.to(device, non_blocking=True), y_t.to(device, non_blocking=True)


@torch.no_grad()
def evaluate_sft_val(
    model: GPT,
    val_examples: List[Tuple[List[int], List[int]]],
    token_bytes: torch.Tensor,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    was_training = model.training
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    use_amp = device.type == "cuda"

    for start in range(0, len(val_examples), batch_size):
        x, y = collate_padded(val_examples[start : start + batch_size], pad_id, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        loss_flat = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="none")
        y_flat = y.view(-1)
        valid = y_flat != -100
        total_nats += loss_flat[valid].sum().item()
        total_tokens += int(valid.sum().item())
        valid_ids = y_flat[valid]
        tb = token_bytes[valid_ids]
        total_bytes += int(tb.sum().item())

    if was_training:
        model.train()
    return {
        "assistant_nll": round(total_nats / max(total_tokens, 1), 6),
        "assistant_bpb": round(total_nats / (math.log(2.0) * max(total_bytes, 1)), 6),
        "assistant_tokens": total_tokens,
    }


@torch.no_grad()
def sample_chat(model: GPT, tok: MultiDomainTokenizer, device: torch.device) -> List[Tuple[str, str]]:
    prompts = [
        "Explain in two sentences why the sky appears blue.",
        "Write a short Python function to reverse a string.",
        "What is 15 multiplied by 4?",
    ]
    was_training = model.training
    model.eval()
    out_samples = []
    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        for q in prompts:
            ids = [tok.bos_id, tok.user_id] + tok.enc.encode_ordinary(q) + [tok.turn_end_id, tok.assistant_id]
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            gen = model.generate(idx, max_new_tokens=96, temperature=0.7, top_k=40)[0].tolist()
            reply_ids = gen[len(ids) :]
            if tok.turn_end_id in reply_ids:
                reply_ids = reply_ids[: reply_ids.index(tok.turn_end_id)]
            out_samples.append((q, tok.decode(reply_ids).strip()))
    if was_training:
        model.train()
    return out_samples


def run_sft(
    ckpt_dir: str,
    time_budget_s: float = 180.0,
    lr: float = 2e-4,
    batch_size: int = 8,
    grad_accum: int = 4,
    max_len: int = 1024,
    seed: int = 42,
    save_sft: bool = False,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    model, _ = load_checkpoint(ckpt_dir, device=device)
    # Disable doc_mask during padded SFT batches (1 conversation per row, no cross-doc packing)
    model.cfg.use_doc_mask = False
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    token_bytes = get_token_bytes(device=device, tokenizer_dir=TOKENIZER_DIR)

    val_ex = load_sft_split("val", tok, max_len=max_len, max_examples=512)
    train_ex = load_sft_split("train", tok, max_len=max_len, max_examples=25000)

    pre_val = evaluate_sft_val(model, val_ex, token_bytes, tok.pad_id, device)
    print(f"Pre-SFT  val | assistant_nll={pre_val['assistant_nll']:.4f} | assistant_bpb={pre_val['assistant_bpb']:.4f}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=use_cuda)
    model.train()
    step = 0
    t_start = time.perf_counter()
    rng = random.Random(seed)
    order = list(range(len(train_ex)))
    rng.shuffle(order)
    cursor = 0

    while True:
        elapsed = time.perf_counter() - t_start
        progress = elapsed / max(time_budget_s, 1e-6)
        if step > 0 and progress >= 1.0:
            break
        # Cosine decay with 5% warmup
        if progress < 0.05:
            cur_lr = lr * (progress / 0.05)
        else:
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (progress - 0.05) / 0.95)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            if cursor + batch_size > len(order):
                rng.shuffle(order)
                cursor = 0
            batch = [train_ex[i] for i in order[cursor : cursor + batch_size]]
            cursor += batch_size
            x, y = collate_padded(batch, tok.pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                (loss / grad_accum).backward()
            loss_sum += loss.detach().item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step == 1 or step % 25 == 0:
            print(f"sft step {step:4d} | loss {loss_sum:.4f} | lr {cur_lr:.2e} | {elapsed:5.1f}s")

    post_val = evaluate_sft_val(model, val_ex, token_bytes, tok.pad_id, device)
    gain_bpb = round(pre_val["assistant_bpb"] - post_val["assistant_bpb"], 6)
    gain_nll = round(pre_val["assistant_nll"] - post_val["assistant_nll"], 6)
    print(
        f"Post-SFT val | assistant_nll={post_val['assistant_nll']:.4f} (gain={gain_nll:+.4f}) "
        f"| assistant_bpb={post_val['assistant_bpb']:.4f} (gain={gain_bpb:+.4f}) | steps={step}"
    )

    samples = sample_chat(model, tok, device)
    print("\n=== Post-SFT Chat Samples ===")
    for q, a in samples:
        print(f"Q: {q}\nA: {a[:240]}\n")

    report = {
        "ckpt_dir": ckpt_dir,
        "sft_steps": step,
        "time_budget_s": time_budget_s,
        "pre_sft": pre_val,
        "post_sft": post_val,
        "plasticity_gain_nll": gain_nll,
        "plasticity_gain_bpb": gain_bpb,
        "samples": [{"q": q, "a": a} for q, a in samples],
    }
    with open(os.path.join(ckpt_dir, "eval_sft_probe.json"), "w") as f:
        json.dump(report, f, indent=2)

    if save_sft:
        from train import TrainConfig

        sft_dir = ckpt_dir.rstrip("/") + "_sft"
        save_checkpoint(model, TrainConfig(run_name=os.path.basename(sft_dir)), sft_dir, report)
        print(f"Saved SFT checkpoint to {sft_dir}")
    return report


def main():
    p = argparse.ArgumentParser(description="Tier-2 SFT Plasticity Probe / Stage-3 Chat SFT")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--time-budget-s", type=float, default=180.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--save-sft", action="store_true")
    a = p.parse_args()
    run_sft(
        ckpt_dir=a.ckpt,
        time_budget_s=a.time_budget_s,
        lr=a.lr,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        max_len=a.max_len,
        save_sft=a.save_sft,
    )


if __name__ == "__main__":
    main()
