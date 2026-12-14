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
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR, build_domain_specs, resolve_local_path
from data.tokenizer import MultiDomainTokenizer, get_token_bytes
from eval.downstream import load_checkpoint
from model import DiffJEPAPredictor, GPT
from train import save_checkpoint


def encode_sft_example(
    messages: list[dict],
    tok: MultiDomainTokenizer,
    max_len: int,
) -> Tuple[List[int], List[int], List[Tuple[int, int, int]]] | None:
    """
    Encode chat messages into (x, y, spans) where:
      - y masks non-assistant tokens with -100
      - spans holds (prompt_pos, resp_start, resp_end) indices in x for each
        (prompt -> assistant response) turn pair, used by JEPA-SFT.
    """
    role_map = {
        "system": tok.system_id,
        "user": tok.user_id,
        "assistant": tok.assistant_id,
    }
    ids: List[int] = [tok.bos_id]
    labels: List[int] = [-100]
    raw_spans: List[Tuple[int, int, int]] = []

    for msg in messages:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content or role not in role_map:
            continue
        header_pos = len(ids)
        ids.append(role_map[role])
        labels.append(-100)
        body = tok.enc.encode_ordinary(content)
        resp_start = len(ids)
        ids.extend(body)
        resp_end = len(ids)
        if role == "assistant":
            raw_spans.append((header_pos, resp_start, resp_end))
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
    x_len = len(x)
    spans = []
    for p_pos, r_start, r_end in raw_spans:
        r_end_c = min(r_end, x_len)
        if p_pos < x_len and (r_end_c - r_start) >= 2:
            spans.append((p_pos, r_start, r_end_c))
    return x, y, spans


def load_sft_split(
    split: str,
    tok: MultiDomainTokenizer,
    max_len: int = 1024,
    max_examples: int = 20000,
) -> List[Tuple[List[int], List[int], List[Tuple[int, int, int]]]]:
    specs = build_domain_specs()
    chat_spec = specs["chat"]
    files = chat_spec.train_files if split == "train" else chat_spec.val_files
    examples: List[Tuple[List[int], List[int], List[Tuple[int, int, int]]]] = []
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
    batch: List[Tuple[List[int], List[int], List[Tuple[int, int, int]]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int, int]]]:
    max_t = max(len(x) for x, _, _ in batch)
    # Pad to multiple of 16 for clean FlashAttention / Tensor Core alignment
    max_t = ((max_t + 15) // 16) * 16
    B = len(batch)
    x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
    y_t = torch.full((B, max_t), -100, dtype=torch.long)
    turn_spans: List[Tuple[int, int, int, int]] = []
    for i, (x, y, spans) in enumerate(batch):
        x_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)
        for p_pos, r_start, r_end in spans:
            turn_spans.append((i, p_pos, r_start, r_end))
    return x_t.to(device, non_blocking=True), y_t.to(device, non_blocking=True), turn_spans


@torch.no_grad()
def evaluate_sft_val(
    model: GPT,
    val_examples: List[Tuple[List[int], List[int], List[Tuple[int, int, int]]]],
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
        x, y, _ = collate_padded(val_examples[start : start + batch_size], pad_id, device)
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


def _build_sft_jepa_head(dim: int, device: torch.device) -> nn.Module:
    head = nn.Sequential(
        nn.Linear(dim, dim * 2, bias=False),
        nn.SiLU(),
        nn.Linear(dim * 2, dim, bias=False),
    ).to(device)
    for m in head.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
    return head


def compute_prompt_response_jepa_loss(
    hidden: torch.Tensor,
    turn_spans: List[Tuple[int, int, int, int]],
    jepa_head: nn.Module,
    loss_type: str = "cosine",
    temp: float = 0.1,
    horizon_emb: nn.Embedding | None = None,
) -> torch.Tensor | None:
    """
    Prompt -> Response LLM-JEPA loss for SFT:
      z_c = hidden[b, prompt_pos]                      (<|assistant|> boundary state)
      z_t = hidden[b, resp_start:resp_end].mean(0)     (stop-grad response semantic mean)
      loss = cosine (1 - cos) or in-batch InfoNCE over all turn pairs in the micro-batch.
    """
    if not turn_spans:
        return None
    z_c = torch.stack([hidden[b, p] for (b, p, _, _) in turn_spans], dim=0)
    if horizon_emb is not None:
        z_c = z_c + horizon_emb.weight[0]
    z_t = torch.stack([hidden[b, s:e].mean(dim=0) for (b, _, s, e) in turn_spans], dim=0).detach()
    pred = jepa_head(z_c)
    if loss_type == "infonce" and z_c.size(0) >= 2:
        p_n = F.normalize(pred.float(), dim=-1)
        t_n = F.normalize(z_t.float(), dim=-1)
        logits = (p_n @ t_n.T) / max(temp, 1e-4)
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)
    return (1.0 - F.cosine_similarity(pred.float(), z_t.float(), dim=-1)).mean()


def compute_official_llm_jepa_loss(
    model: GPT,
    batch: List[Tuple[List[int], List[int], List[Tuple[int, int, int]]]],
    pred_token_ids: Tuple[int, int],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor | None:
    """
    Official rbalestr-lab/llm-jepa (--additive_mask) single-pass 4D-masked view loss:
      - View 1 = [Prompt .. <|assistant|>, <|PRED_0|>, <|PRED_1|>]
      - View 2 = [Assistant Response] (strictly isolated via block-diagonal causal mask + reset RoPE pos_ids)
      - Full Transformer backbone acts as predictor: pred = h[view1_last_pred], tgt = stopgrad(h[view2_last])
      - Loss = 1 - cosine_similarity(pred, tgt)
    """
    max_seq = model.cfg.seq_len
    views: List[Tuple[List[int], List[int]]] = []
    for x, _, spans in batch:
        if not spans:
            continue
        p_pos, r_start, r_end = spans[0]
        v1 = x[: p_pos + 1] + list(pred_token_ids)
        v2 = x[r_start:r_end]
        if len(v1) < 3 or len(v2) < 2:
            continue
        if len(v1) + len(v2) > max_seq:
            keep_v1 = min(len(v1), max_seq // 2)
            v1 = v1[: keep_v1 - len(pred_token_ids)] + list(pred_token_ids)
            v2 = v2[: max_seq - len(v1)]
        if len(v2) < 2:
            continue
        views.append((v1, v2))
    if not views:
        return None

    B = len(views)
    max_t = max(len(v1) + len(v2) for v1, v2 in views)
    max_t = min(max_seq, ((max_t + 15) // 16) * 16)
    seq_t = torch.full((B, max_t), pad_id, dtype=torch.long)
    pos_t = torch.zeros((B, max_t), dtype=torch.long)
    mask_t = torch.zeros((B, 1, max_t, max_t), dtype=torch.bool)
    pred_pos: List[int] = []
    tgt_pos: List[int] = []
    eye = torch.eye(max_t, dtype=torch.bool)
    tril = torch.tril(torch.ones((max_t, max_t), dtype=torch.bool))

    for i, (v1, v2) in enumerate(views):
        l1, l2 = len(v1), len(v2)
        seq_t[i, :l1] = torch.tensor(v1, dtype=torch.long)
        seq_t[i, l1 : l1 + l2] = torch.tensor(v2, dtype=torch.long)
        pos_t[i, :l1] = torch.arange(l1, dtype=torch.long)
        pos_t[i, l1 : l1 + l2] = torch.arange(l2, dtype=torch.long)
        m = eye.clone()
        m[:l1, :l1] = tril[:l1, :l1]
        m[l1 : l1 + l2, l1 : l1 + l2] = tril[:l2, :l2]
        mask_t[i, 0] = m
        pred_pos.append(l1 - 1)
        tgt_pos.append(l1 + l2 - 1)

    seq_t = seq_t.to(device, non_blocking=True)
    pos_t = pos_t.to(device, non_blocking=True)
    mask_t = mask_t.to(device, non_blocking=True)
    _, h = model(seq_t, return_hidden=True, attn_mask=mask_t, pos_ids=pos_t)
    idx_b = torch.arange(B, device=device)
    z_pred = h[idx_b, torch.tensor(pred_pos, device=device)]
    z_tgt = h[idx_b, torch.tensor(tgt_pos, device=device)].detach()
    return (1.0 - F.cosine_similarity(z_pred.float(), z_tgt.float(), dim=-1)).mean()


def run_sft(
    ckpt_dir: str,
    time_budget_s: float = 180.0,
    max_steps: int = 0,
    max_train_examples: int = 25000,
    lr: float = 2e-4,
    batch_size: int = 8,
    grad_accum: int = 4,
    max_len: int = 1024,
    jepa_weight: float = 0.0,
    jepa_loss: str = "cosine",
    jepa_temp: float = 0.1,
    eval_every: int = 0,
    seed: int = 42,
    save_sft: bool = False,
    out_dir: str | None = None,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    model, _ = load_checkpoint(ckpt_dir, device=device)
    # Disable doc_mask during padded SFT batches (1 conversation per row, no cross-doc packing)
    orig_doc_mask = model.cfg.use_doc_mask
    model.cfg.use_doc_mask = False
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    token_bytes = get_token_bytes(device=device, tokenizer_dir=TOKENIZER_DIR)

    val_ex = load_sft_split("val", tok, max_len=max_len, max_examples=512)
    train_ex = load_sft_split("train", tok, max_len=max_len, max_examples=max_train_examples)

    jepa_head: nn.Module | None = None
    reused_pretrained_jepa = False
    official_llm_jepa = jepa_weight > 0.0 and jepa_loss == "llm_jepa"
    pred_token_ids = (tok.special_ids["<|reserved_0|>"], tok.special_ids["<|reserved_1|>"])
    opt_params = [p for p in model.parameters() if p.requires_grad]
    if jepa_weight > 0.0 and not official_llm_jepa:
        if model.jepa_pred is not None and not isinstance(model.jepa_pred, DiffJEPAPredictor):
            jepa_head = model.jepa_pred
            reused_pretrained_jepa = True
        else:
            jepa_head = _build_sft_jepa_head(model.cfg.n_embd, device)
            opt_params = opt_params + list(jepa_head.parameters())

    pre_val = evaluate_sft_val(model, val_ex, token_bytes, tok.pad_id, device)
    mode_tag = (
        f"Official LLM-JEPA SFT (4D-mask 2x[PRED], w={jepa_weight})"
        if official_llm_jepa
        else (
            f"JEPA-SFT ({jepa_loss}, w={jepa_weight}, {'pretrained' if reused_pretrained_jepa else 'fresh'} head)"
            if jepa_weight > 0.0
            else "CE-only SFT"
        )
    )
    print(
        f"[{mode_tag}] train_n={len(train_ex)} | "
        f"Pre-SFT val | assistant_nll={pre_val['assistant_nll']:.4f} | assistant_bpb={pre_val['assistant_bpb']:.4f}"
    )

    opt = torch.optim.AdamW(opt_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=use_cuda)
    model.train()
    if jepa_head is not None:
        jepa_head.train()
    step = 0
    t_start = time.perf_counter()
    rng = random.Random(seed)
    order = list(range(len(train_ex)))
    rng.shuffle(order)
    cursor = 0

    val_curve = [
        {
            "step": 0,
            "assistant_nll": pre_val["assistant_nll"],
            "assistant_bpb": pre_val["assistant_bpb"],
        }
    ]
    best_val_bpb = pre_val["assistant_bpb"]
    best_val_step = 0
    jepa_loss_accum = 0.0
    jepa_loss_steps = 0

    while True:
        elapsed = time.perf_counter() - t_start
        if max_steps > 0:
            if step >= max_steps:
                break
            progress = step / max(max_steps, 1)
        else:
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
        ce_sum = 0.0
        jepa_sum = 0.0
        for _ in range(grad_accum):
            if cursor + batch_size > len(order):
                rng.shuffle(order)
                cursor = 0
            batch = [train_ex[i] for i in order[cursor : cursor + batch_size]]
            cursor += batch_size
            x, y, turn_spans = collate_padded(batch, tok.pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                if jepa_head is not None:
                    logits, hidden = model(x, return_hidden=True)
                else:
                    logits = model(x)
                    hidden = None
                loss_ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                if official_llm_jepa:
                    # Free CE activation graph before running the isolated 4D-masked view pass (identical grads, 2x less VRAM)
                    (loss_ce / grad_accum).backward()
                    l_jepa = compute_official_llm_jepa_loss(model, batch, pred_token_ids, tok.pad_id, device)
                    if l_jepa is not None:
                        ((jepa_weight * l_jepa) / grad_accum).backward()
                        jepa_sum += l_jepa.detach().item() / grad_accum
                else:
                    loss = loss_ce
                    if jepa_head is not None and hidden is not None:
                        h_emb = getattr(model, "jepa_horizon_emb", None) if reused_pretrained_jepa else None
                        l_jepa = compute_prompt_response_jepa_loss(
                            hidden,
                            turn_spans,
                            jepa_head,
                            loss_type=jepa_loss,
                            temp=jepa_temp,
                            horizon_emb=h_emb,
                        )
                        if l_jepa is not None:
                            loss = loss + jepa_weight * l_jepa
                            jepa_sum += l_jepa.detach().item() / grad_accum
                    (loss / grad_accum).backward()
            ce_sum += loss_ce.detach().item() / grad_accum

        torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
        opt.step()
        step += 1
        if jepa_head is not None or official_llm_jepa:
            jepa_loss_accum += jepa_sum
            jepa_loss_steps += 1
        if step == 1 or step % 25 == 0:
            extra = f" | jepa {jepa_sum:.4f}" if (jepa_head is not None or official_llm_jepa) else ""
            print(f"sft step {step:4d} | ce {ce_sum:.4f}{extra} | lr {cur_lr:.2e} | {elapsed:5.1f}s")

        if eval_every > 0 and step % eval_every == 0 and (max_steps == 0 or step < max_steps):
            mid_val = evaluate_sft_val(model, val_ex, token_bytes, tok.pad_id, device)
            val_curve.append(
                {
                    "step": step,
                    "train_ce": round(ce_sum, 4),
                    "assistant_nll": mid_val["assistant_nll"],
                    "assistant_bpb": mid_val["assistant_bpb"],
                }
            )
            if mid_val["assistant_bpb"] < best_val_bpb:
                best_val_bpb = mid_val["assistant_bpb"]
                best_val_step = step
            print(f"  [val @ step {step:4d}] assistant_bpb={mid_val['assistant_bpb']:.4f} | assistant_nll={mid_val['assistant_nll']:.4f}")

    post_val = evaluate_sft_val(model, val_ex, token_bytes, tok.pad_id, device)
    val_curve.append(
        {
            "step": step,
            "assistant_nll": post_val["assistant_nll"],
            "assistant_bpb": post_val["assistant_bpb"],
        }
    )
    if post_val["assistant_bpb"] < best_val_bpb:
        best_val_bpb = post_val["assistant_bpb"]
        best_val_step = step
    gain_bpb = round(pre_val["assistant_bpb"] - post_val["assistant_bpb"], 6)
    gain_nll = round(pre_val["assistant_nll"] - post_val["assistant_nll"], 6)
    overfit_gap = round(post_val["assistant_bpb"] - best_val_bpb, 6)
    print(
        f"Post-SFT val | assistant_nll={post_val['assistant_nll']:.4f} (gain={gain_nll:+.4f}) "
        f"| assistant_bpb={post_val['assistant_bpb']:.4f} (gain={gain_bpb:+.4f}, best={best_val_bpb:.4f}@{best_val_step}) | steps={step}"
    )

    samples = sample_chat(model, tok, device)
    print("\n=== Post-SFT Chat Samples ===")
    for q, a in samples:
        print(f"Q: {q}\nA: {a[:240]}\n")

    report = {
        "ckpt_dir": ckpt_dir,
        "sft_steps": step,
        "max_steps": max_steps,
        "max_train_examples": len(train_ex),
        "time_budget_s": time_budget_s,
        "jepa_weight": jepa_weight,
        "jepa_loss": jepa_loss if jepa_weight > 0.0 else None,
        "jepa_temp": jepa_temp if (jepa_weight > 0.0 and jepa_loss == "infonce") else None,
        "reused_pretrained_jepa": reused_pretrained_jepa,
        "seed": seed,
        "pre_sft": pre_val,
        "post_sft": post_val,
        "best_val_bpb": best_val_bpb,
        "best_val_step": best_val_step,
        "overfit_gap_bpb": overfit_gap,
        "avg_jepa_loss": round(jepa_loss_accum / max(jepa_loss_steps, 1), 6) if jepa_loss_steps > 0 else None,
        "plasticity_gain_nll": gain_nll,
        "plasticity_gain_bpb": gain_bpb,
        "val_curve": val_curve,
        "samples": [{"q": q, "a": a} for q, a in samples],
    }

    target_dir = out_dir or ckpt_dir
    os.makedirs(target_dir, exist_ok=True)
    with open(os.path.join(target_dir, "eval_sft_probe.json"), "w") as f:
        json.dump(report, f, indent=2)

    if save_sft:
        from train import TrainConfig

        # Restore original doc_mask setting before persisting so packed evals match pretraining config
        model.cfg.use_doc_mask = orig_doc_mask
        sft_dir = out_dir if out_dir else (ckpt_dir.rstrip("/") + "_sft")
        save_checkpoint(model, TrainConfig(run_name=os.path.basename(sft_dir)), sft_dir, report)
        print(f"Saved SFT checkpoint to {sft_dir}")
    return report


def main():
    p = argparse.ArgumentParser(description="Tier-2 SFT Plasticity Probe / Stage-3 Chat SFT")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--time-budget-s", type=float, default=180.0)
    p.add_argument("--max-steps", type=int, default=0, help="If >0, run exact step count instead of wall-clock budget")
    p.add_argument("--max-train-examples", type=int, default=25000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--jepa-weight", type=float, default=0.0, help="Prompt->Response LLM-JEPA SFT regularization weight")
    p.add_argument("--jepa-loss", type=str, default="cosine", choices=["cosine", "infonce", "llm_jepa"])
    p.add_argument("--jepa-temp", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=0, help="If >0, evaluate val BPB every K steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-sft", action="store_true")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for report (and checkpoint if --save-sft)")
    a = p.parse_args()
    run_sft(
        ckpt_dir=a.ckpt,
        time_budget_s=a.time_budget_s,
        max_steps=a.max_steps,
        max_train_examples=a.max_train_examples,
        lr=a.lr,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        max_len=a.max_len,
        jepa_weight=a.jepa_weight,
        jepa_loss=a.jepa_loss,
        jepa_temp=a.jepa_temp,
        eval_every=a.eval_every,
        seed=a.seed,
        save_sft=a.save_sft,
        out_dir=a.out_dir,
    )


if __name__ == "__main__":
    main()
