"""
Build length-filtered genuine long-context (16k / 32k / 64k) training & held-out eval shards
directly from existing pre-tokenized uint16 domain shards (zero network downloads!).

Why this matters:
  With `use_doc_mask=True`, training at `--seq-len 32768` on normal short-doc shards (median ~1.3k)
  resets FlashAttention varlen masks every ~1.3k tokens, so the model NEVER practices 16k-64k attention.
  This builder extracts genuine >=16k single documents across `longdoc`, `code`, `math`, `edu`, `web`
  into `TOKENS_DIR/longctx/` so `--longctx-frac 0.5 --seq-len 32768` mixes 50% genuine long docs
  with 50% standard short-context replay (exact ProLong / Qwen2.5 / Llama-3.1 recipe).

Usage:
    python -m data.prepare_longctx --min-train-len 16384
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from data.mix_config import TOKENS_DIR
from data.tokenizer import MultiDomainTokenizer

SOURCE_DOMAINS = ("longdoc", "code", "math", "edu", "web")


def _extract_long_docs_from_shards(
    shard_paths: List[str],
    min_len: int,
    bos_id: int = 32752,
    max_docs: int = 0,
) -> List[np.ndarray]:
    """Scan uint16 shards and return single-document arrays starting with <|bos|> of len >= min_len."""
    docs: List[np.ndarray] = []
    for sp in sorted(shard_paths):
        arr = np.memmap(sp, dtype=np.uint16, mode="r")
        bos_pos = np.flatnonzero(arr == bos_id)
        if len(bos_pos) == 0:
            continue
        for i in range(len(bos_pos)):
            s = int(bos_pos[i])
            e = int(bos_pos[i + 1]) if (i + 1) < len(bos_pos) else len(arr)
            if (e - s) >= min_len:
                docs.append(np.array(arr[s:e], dtype=np.uint16))
                if max_docs > 0 and len(docs) >= max_docs:
                    return docs
    return docs


def build_longctx_dataset(
    tokens_dir: str = TOKENS_DIR,
    min_train_len: int = 16384,
    seed: int = 42,
    max_val_32k: int = 64,
    max_val_64k: int = 32,
) -> dict:
    t0 = time.time()
    out_dir = os.path.join(tokens_dir, "longctx")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    bos_id = 32752
    tok_dir = os.path.join(os.path.dirname(tokens_dir), "tokenizer")
    if os.path.exists(os.path.join(tok_dir, "tokenizer.pkl")):
        bos_id = MultiDomainTokenizer.from_directory(tok_dir).bos_id

    # 1. Extract genuine >= min_train_len single documents from existing TRAIN shards
    train_docs: List[np.ndarray] = []
    train_counts: Dict[str, int] = {}
    train_tokens_by_dom: Dict[str, int] = {}
    for dom in SOURCE_DOMAINS:
        d_dir = os.path.join(tokens_dir, dom)
        shards = sorted(glob.glob(os.path.join(d_dir, "train_*.bin")))
        if not shards:
            continue
        found = _extract_long_docs_from_shards(shards, min_len=min_train_len, bos_id=bos_id)
        train_counts[dom] = len(found)
        train_tokens_by_dom[dom] = int(sum(len(d) for d in found))
        train_docs.extend(found)
        print(
            f"  [train/{dom:7s}] {len(found):5d} docs >= {min_train_len:,} tok "
            f"({train_tokens_by_dom[dom]/1e6:6.2f}M tok)",
            flush=True,
        )

    assert train_docs, f"No training docs >= {min_train_len} found under {tokens_dir}"
    perm = rng.permutation(len(train_docs))
    shuffled_train = [train_docs[int(i)] for i in perm]
    flat_train = np.concatenate(shuffled_train, axis=0).astype(np.uint16, copy=False)
    train_bin = os.path.join(out_dir, "train_0000.bin")
    flat_train.tofile(train_bin)

    lens_tr = np.array([len(d) for d in shuffled_train], dtype=np.int64)
    train_meta = {
        "domain": "longctx",
        "split": "train",
        "shards": ["train_0000.bin"],
        "total_tokens": int(len(flat_train)),
        "num_docs": int(len(shuffled_train)),
        "min_doc_len": int(min_train_len),
        "median_doc_len": int(np.median(lens_tr)),
        "p90_doc_len": int(np.percentile(lens_tr, 90)),
        "max_doc_len": int(lens_tr.max()),
        "docs_ge_32k": int((lens_tr >= 32768).sum()),
        "docs_ge_64k": int((lens_tr >= 65536).sum()),
        "counts_by_domain": train_counts,
        "tokens_by_domain": train_tokens_by_dom,
    }
    with open(os.path.join(out_dir, "train_meta.json"), "w") as f:
        json.dump(train_meta, f, indent=2)

    # 2. Extract strictly held-out single-doc >= 16k / 32k / 64k rows from VAL shards
    val_docs_all: List[Tuple[str, np.ndarray]] = []
    for dom in SOURCE_DOMAINS:
        d_dir = os.path.join(tokens_dir, dom)
        shards = sorted(glob.glob(os.path.join(d_dir, "val_*.bin")))
        shards = [s for s in shards if "unpacked" not in os.path.basename(s)]
        if not shards:
            continue
        found = _extract_long_docs_from_shards(shards, min_len=8192, bos_id=bos_id)
        for d in found:
            val_docs_all.append((dom, d))

    # Build unpacked single-document eval arrays at 16k, 32k, 64k
    val_meta: Dict[str, object] = {
        "domain": "longctx",
        "split": "val",
        "source_val_docs_ge_8k": len(val_docs_all),
    }
    for tag, slen, cap in (("16k", 16384, 64), ("32k", 32768, max_val_32k), ("64k", 65536, max_val_64k)):
        need = slen + 1
        rows = [d[:need] for _, d in val_docs_all if len(d) >= need][:cap]
        if rows:
            fname = f"val_unpacked_{tag}.bin"
            np.stack(rows, axis=0).astype(np.uint16, copy=False).tofile(os.path.join(out_dir, fname))
            val_meta[f"unpacked_{tag}_file"] = fname
            val_meta[f"unpacked_{tag}_seqs"] = len(rows)
            print(f"  [val/{tag:3s} single-doc] saved {len(rows):3d} seqs -> {fname}", flush=True)
        else:
            val_meta[f"unpacked_{tag}_file"] = ""
            val_meta[f"unpacked_{tag}_seqs"] = 0
            print(f"  [val/{tag:3s} single-doc] 0 held-out docs >= {need:,} tok", flush=True)

    # Also build a contiguous held-out long-val stream (`val_0000.bin`) from >= 8k val docs for fallback/64k concat eval
    if val_docs_all:
        flat_val = np.concatenate([d for _, d in val_docs_all], axis=0).astype(np.uint16, copy=False)
        flat_val.tofile(os.path.join(out_dir, "val_0000.bin"))
        val_meta["shards"] = ["val_0000.bin"]
        val_meta["total_tokens"] = int(len(flat_val))

    with open(os.path.join(out_dir, "val_meta.json"), "w") as f:
        json.dump(val_meta, f, indent=2)

    dt = time.time() - t0
    print(
        f"[prepare_longctx] Done in {dt:.1f}s -> {out_dir}\n"
        f"  train: {train_meta['num_docs']:,} docs | {train_meta['total_tokens']/1e6:.2f}M tok | "
        f"med={train_meta['median_doc_len']:,} | >=32k={train_meta['docs_ge_32k']:,} | >=64k={train_meta['docs_ge_64k']:,}",
        flush=True,
    )
    return {"train": train_meta, "val": val_meta}


def main() -> None:
    p = argparse.ArgumentParser(description="Build genuine >=16k/32k/64k long-context shards from existing cache")
    p.add_argument("--tokens-dir", type=str, default=TOKENS_DIR)
    p.add_argument("--min-train-len", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    build_longctx_dataset(tokens_dir=args.tokens_dir, min_train_len=args.min_train_len, seed=args.seed)


if __name__ == "__main__":
    main()
