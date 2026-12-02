"""
Multi-Domain Validation BPB Suite + Position-Bucketed Long-Context BPB.

Evaluates any model supporting `model(x, y, reduction="none") -> (B*T,) or (B, T) per-token nats`
across all 6 pinned, strictly disjoint validation domains:
  - web     (climbmix shard_06542 — direct continuity with legacy Mini-LLM v1-v4!)
  - edu     (FineWeb-Edu held-out)
  - longdoc (FinePDFs-Edu held-out + unpacked single-doc position buckets:
             [0-256], [256-512], [512-1024], [1024-2048])
  - code    (codeparrot-clean held-out)
  - math    (FineMath-4+ held-out)
  - chat    (smol-smoltalk test split)

Reports per-domain BPB, position-bucketed long-context BPB + long-range gain (pos[0-256] - pos[1024-2048]),
and the weighted composite BPB.
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Tuple

import torch

from data.loader import load_unpacked_longdoc_val, make_domain_val_loader
from data.mix_config import (
    DEFAULT_SEQ_LEN,
    TOKENIZER_DIR,
    VAL_COMPOSITE_WEIGHTS,
    VAL_DOMAINS,
    VAL_EVAL_TOKENS_PER_DOMAIN,
)
from data.tokenizer import get_token_bytes

POSITION_BUCKETS: List[Tuple[str, int, int]] = [
    ("pos_0_256", 0, 256),
    ("pos_256_512", 256, 512),
    ("pos_512_1024", 512, 1024),
    ("pos_1024_2048", 1024, 2048),
]


@torch.no_grad()
def evaluate_domain_bpb(
    model: torch.nn.Module,
    domain: str,
    token_bytes: torch.Tensor,
    batch_size: int = 16,
    seq_len: int = DEFAULT_SEQ_LEN,
    eval_tokens: int = VAL_EVAL_TOKENS_PER_DOMAIN,
    device: str | torch.device = "cuda",
    autocast_dtype: torch.dtype = torch.bfloat16,
) -> float:
    dev = torch.device(device)
    loader = make_domain_val_loader(domain, batch_size=batch_size, seq_len=seq_len, device=dev)
    steps = max(1, eval_tokens // (batch_size * seq_len))
    total_nats = 0.0
    total_bytes = 0

    use_amp = dev.type == "cuda"
    with torch.amp.autocast(device_type=dev.type, dtype=autocast_dtype, enabled=use_amp):
        for _ in range(steps):
            x, y = next(loader)
            loss_flat = model(x, y, reduction="none").reshape(-1)
            y_flat = y.reshape(-1)
            nbytes = token_bytes[y_flat]
            mask = nbytes > 0
            total_nats += (loss_flat.float() * mask).sum().item()
            total_bytes += nbytes.sum().item()

    return total_nats / (math.log(2.0) * max(total_bytes, 1))


@torch.no_grad()
def evaluate_longdoc_position_bpb(
    model: torch.nn.Module,
    token_bytes: torch.Tensor,
    batch_size: int = 16,
    seq_len: int = DEFAULT_SEQ_LEN,
    max_seqs: int = 512,
    device: str | torch.device = "cuda",
    autocast_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    """
    Evaluate BPB stratified by token position on unpacked single-document sequences.
    Healthy long-context models show monotonically decreasing BPB across buckets:
        pos_0_256 > pos_256_512 > pos_512_1024 > pos_1024_2048
    """
    dev = torch.device(device)
    arr = load_unpacked_longdoc_val(seq_len=seq_len)
    n_seqs = min(len(arr), max_seqs)

    bucket_nats = {name: 0.0 for name, _, _ in POSITION_BUCKETS}
    bucket_bytes = {name: 0 for name, _, _ in POSITION_BUCKETS}

    use_amp = dev.type == "cuda"
    with torch.amp.autocast(device_type=dev.type, dtype=autocast_dtype, enabled=use_amp):
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            batch = torch.from_numpy(arr[start:end].astype("int64")).to(dev, non_blocking=use_amp)
            x = batch[:, :-1].contiguous()
            y = batch[:, 1:].contiguous()
            B, T = y.shape
            loss_bt = model(x, y, reduction="none").reshape(B, T).float()
            nbytes_bt = token_bytes[y]
            mask_bt = nbytes_bt > 0
            for name, lo, hi in POSITION_BUCKETS:
                if lo >= T:
                    continue
                hi_c = min(hi, T)
                bucket_nats[name] += (loss_bt[:, lo:hi_c] * mask_bt[:, lo:hi_c]).sum().item()
                bucket_bytes[name] += nbytes_bt[:, lo:hi_c].sum().item()

    out: Dict[str, float] = {}
    for name, _, _ in POSITION_BUCKETS:
        if bucket_bytes[name] > 0:
            out[name] = bucket_nats[name] / (math.log(2.0) * bucket_bytes[name])
    if "pos_0_256" in out and "pos_1024_2048" in out:
        out["long_ctx_gain"] = out["pos_0_256"] - out["pos_1024_2048"]
    return out


@torch.no_grad()
def evaluate_bpb_suite(
    model: torch.nn.Module,
    batch_size: int = 16,
    seq_len: int = DEFAULT_SEQ_LEN,
    eval_tokens_per_domain: int = VAL_EVAL_TOKENS_PER_DOMAIN,
    domains: List[str] | None = None,
    device: str | torch.device = "cuda",
    tokenizer_dir: str = TOKENIZER_DIR,
    save_json: str | None = None,
) -> dict:
    """Run the full 6-domain BPB + position-bucketed long-context suite."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    token_bytes = get_token_bytes(device=dev, tokenizer_dir=tokenizer_dir)
    eval_domains = domains or list(VAL_DOMAINS)

    t0 = time.time()
    domain_bpb: Dict[str, float] = {}
    for d in eval_domains:
        domain_bpb[d] = evaluate_domain_bpb(
            model, d, token_bytes,
            batch_size=batch_size, seq_len=seq_len,
            eval_tokens=eval_tokens_per_domain, device=dev,
        )

    pos_bpb: Dict[str, float] = {}
    if "longdoc" in eval_domains:
        pos_bpb = evaluate_longdoc_position_bpb(
            model, token_bytes, batch_size=batch_size, seq_len=seq_len, device=dev,
        )

    # Weighted composite BPB
    w_sum = sum(VAL_COMPOSITE_WEIGHTS.get(d, 0.0) for d in eval_domains)
    composite_bpb = (
        sum(domain_bpb[d] * VAL_COMPOSITE_WEIGHTS.get(d, 0.0) for d in eval_domains) / w_sum
        if w_sum > 0 else sum(domain_bpb.values()) / max(len(domain_bpb), 1)
    )

    dt = time.time() - t0
    if was_training:
        model.train()

    report = {
        "composite_bpb": round(composite_bpb, 6),
        "domain_bpb": {k: round(v, 6) for k, v in domain_bpb.items()},
        "longdoc_pos_bpb": {k: round(v, 6) for k, v in pos_bpb.items()},
        "eval_tokens_per_domain": eval_tokens_per_domain,
        "seq_len": seq_len,
        "elapsed_s": round(dt, 2),
    }

    if save_json:
        with open(save_json, "w") as f:
            json.dump(report, f, indent=2)
    return report


def format_bpb_report(report: dict) -> str:
    lines = [
        f"=== Multi-Domain Validation BPB Suite ({report['elapsed_s']:.1f}s) ===",
        f"  composite_bpb : {report['composite_bpb']:.6f}",
    ]
    for d, v in report["domain_bpb"].items():
        w = VAL_COMPOSITE_WEIGHTS.get(d, 0.0)
        lines.append(f"  val_{d:8s}  : {v:.6f}  (weight={w:.2f})")
    if report.get("longdoc_pos_bpb"):
        lines.append("  --- Long-Context Unpacked Position Buckets ---")
        for k, v in report["longdoc_pos_bpb"].items():
            lines.append(f"  {k:14s}: {v:+.6f}" if k == "long_ctx_gain" else f"  {k:14s}: {v:.6f}")
    return "\n".join(lines)
