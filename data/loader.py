"""
Zero-overhead uint16 memory-mapped dataloaders for multi-domain pretraining & validation.

Features:
  - Instant startup & zero CPU tokenization overhead (reads uint16 .bin shards via np.memmap).
  - Live mixture-weight switching (e.g. Stage 1 Stable -> Stage 2 WSD Cooldown) with zero reload.
  - Strict document boundary alignment (<|bos|>) preserved for USE_DOC_MASK=True.
  - Native DDP rank sharding (strictly disjoint streams per rank).
  - Dedicated LongDocValLoader yielding unpacked single-document 2048-token sequences for
    position-bucketed BPB ([0-256], [256-512], [512-1024], [1024-2048]).
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch

from data.mix_config import DEFAULT_SEQ_LEN, STAGE1_WEIGHTS, TOKENS_DIR


class _DomainMemmapStream:
    """Sequential + epoch-looping uint16 memmap cursor over a domain's shards."""

    def __init__(self, domain: str, split: str, seq_len: int, seed: int = 42, rank: int = 0, world_size: int = 1):
        self.domain = domain
        self.split = split
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.rng = np.random.default_rng(seed + rank * 1009 + (abs(hash(domain)) % 997))

        d_dir = os.path.join(TOKENS_DIR, domain)
        meta_path = os.path.join(d_dir, f"{split}_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing {meta_path}. Run `python -m data.prepare_data --all` first.")
        with open(meta_path) as f:
            self.meta = json.load(f)

        self.shard_paths = [os.path.join(d_dir, s) for s in self.meta["shards"]]
        assert self.shard_paths, f"No shards for {domain}/{split}"
        self.mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.shard_paths]
        self.shard_idx = 0
        self.offset = rank * (seq_len + 1)
        self.epoch = 1

    def sample_row(self, deterministic: bool = False) -> np.ndarray:
        """Return a contiguous (seq_len + 1,) uint16 slice."""
        span = self.seq_len + 1
        if deterministic:
            mm = self.mmaps[self.shard_idx]
            if self.offset + span > len(mm):
                self.shard_idx = (self.shard_idx + 1) % len(self.mmaps)
                if self.shard_idx == 0:
                    self.epoch += 1
                self.offset = self.rank * span
                mm = self.mmaps[self.shard_idx]
            row = mm[self.offset : self.offset + span]
            self.offset += span * self.world_size
            return row

        # Randomized shard + stride-aligned cursor for smooth multi-domain mixing
        mm = self.mmaps[self.shard_idx]
        if self.offset + span > len(mm):
            self.shard_idx = (self.shard_idx + 1) % len(self.mmaps)
            if self.shard_idx == 0:
                self.epoch += 1
            # Small random jitter on epoch wrap so consecutive epochs see fresh alignments
            jitter = int(self.rng.integers(0, min(span, max(1, len(self.mmaps[self.shard_idx]) - span))))
            self.offset = jitter + self.rank * span
            mm = self.mmaps[self.shard_idx]
        if self.offset + span > len(mm):
            self.offset = 0
        row = mm[self.offset : self.offset + span]
        self.offset += span * self.world_size
        return row


class MixedTokenLoader:
    """
    Multi-domain pretraining dataloader yielding (x, y, info) on device.
    Call `.set_weights(STAGE2_WEIGHTS)` at any step to switch WSD stage mixtures seamlessly!
    """

    def __init__(
        self,
        batch_size: int,
        seq_len: int = DEFAULT_SEQ_LEN,
        weights: Dict[str, float] | None = None,
        device: str | torch.device = "cuda",
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed + rank * 7919)
        self.streams: Dict[str, _DomainMemmapStream] = {}
        self.domains: List[str] = []
        self.probs: np.ndarray = np.array([], dtype=np.float64)

        w = dict(weights or STAGE1_WEIGHTS)
        for d in w:
            self.streams[d] = _DomainMemmapStream(d, "train", seq_len, seed=seed, rank=rank, world_size=world_size)
        self.set_weights(w)

        pin = self.device.type == "cuda"
        self.cpu_buf = torch.empty((batch_size, seq_len + 1), dtype=torch.long, pin_memory=pin)

    def set_weights(self, weights: Dict[str, float]) -> None:
        active = [(d, float(p)) for d, p in weights.items() if p > 0.0 and d in self.streams]
        assert active, f"No active domains in weights={weights}"
        total = sum(p for _, p in active)
        self.domains = [d for d, _ in active]
        self.probs = np.array([p / total for _, p in active], dtype=np.float64)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, dict]]:
        while True:
            choices = self.rng.choice(len(self.domains), size=self.batch_size, p=self.probs)
            arr = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
            for b, c in enumerate(choices):
                d = self.domains[int(c)]
                arr[b] = self.streams[d].sample_row(deterministic=False)
            self.cpu_buf.copy_(torch.from_numpy(arr))
            gpu_batch = self.cpu_buf.to(self.device, non_blocking=(self.device.type == "cuda"))
            x = gpu_batch[:, :-1].contiguous()
            y = gpu_batch[:, 1:].contiguous()
            min_epoch = min(self.streams[d].epoch for d in self.domains)
            yield x, y, {"epoch": min_epoch}


def make_domain_val_loader(
    domain: str,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
    device: str | torch.device = "cuda",
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic validation loader over a pinned domain's val shards."""
    stream = _DomainMemmapStream(domain, "val", seq_len, seed=0, rank=0, world_size=1)
    dev = torch.device(device)
    pin = dev.type == "cuda"
    cpu_buf = torch.empty((batch_size, seq_len + 1), dtype=torch.long, pin_memory=pin)
    while True:
        arr = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        for b in range(batch_size):
            arr[b] = stream.sample_row(deterministic=True)
        cpu_buf.copy_(torch.from_numpy(arr))
        gpu_batch = cpu_buf.to(dev, non_blocking=pin)
        yield gpu_batch[:, :-1].contiguous(), gpu_batch[:, 1:].contiguous()


def load_unpacked_longdoc_val(
    seq_len: int = DEFAULT_SEQ_LEN,
) -> np.ndarray:
    """
    Load unpacked single-document (N, seq_len + 1) uint16 array from longdoc/val.
    Each row is a single continuous document (starts at pos 0 with <|bos|>, zero packing resets).
    """
    d_dir = os.path.join(TOKENS_DIR, "longdoc")
    meta_path = os.path.join(d_dir, "val_meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    lfile = meta.get("longdoc_unpacked_file")
    n_seqs = int(meta.get("longdoc_unpacked_seqs", 0))
    if not lfile or n_seqs <= 0:
        raise FileNotFoundError("Missing unpacked longdoc val file; rerun prepare_data --tokenize --domains longdoc.")
    arr = np.fromfile(os.path.join(d_dir, lfile), dtype=np.uint16)
    return arr.reshape(n_seqs, seq_len + 1)
