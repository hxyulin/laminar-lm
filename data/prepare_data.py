"""
Multi-domain data downloader, 32K BPE tokenizer trainer, and uint16 shard pre-tokenizer.

Usage:
    python -m data.prepare_data --all                  # download + train tokenizer + tokenize all domains
    python -m data.prepare_data --download             # download raw shards only
    python -m data.prepare_data --train-tokenizer      # train 32K multi-domain BPE tokenizer
    python -m data.prepare_data --tokenize             # pre-tokenize train & val into uint16 .bin shards
    python -m data.prepare_data --verify               # inspect shard stats, compression & leakage check
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests

from data.mix_config import (
    DEFAULT_SEQ_LEN,
    RAW_DIR,
    TOKENIZER_DIR,
    TOKENIZER_MIX_BYTES,
    TOKENS_DIR,
    VAL_EVAL_TOKENS_PER_DOMAIN,
    DomainSpec,
    RemoteFile,
    build_domain_specs,
    resolve_local_path,
)
from data.tokenizer import MultiDomainTokenizer, train_bpe_tokenizer

# Maximum tokens per binary shard (100M uint16 tokens = 200 MB/shard)
TOKENS_PER_SHARD = 100_000_000


def download_file(url: str, dst: str, timeout: int = 60, max_attempts: int = 5) -> Tuple[str, bool, str]:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst, True, "cached"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    for attempt in range(1, max_attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            os.replace(tmp, dst)
            return dst, True, f"downloaded {total / 1e6:.1f} MB"
        except Exception as e:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt < max_attempts:
                time.sleep(min(2 ** attempt, 16))
            else:
                return dst, False, f"FAILED: {e}"
    return dst, False, "FAILED"


def download_all(specs: Dict[str, DomainSpec], domains: List[str], workers: int = 6) -> None:
    jobs: List[Tuple[str, str, str]] = []
    for dname in domains:
        spec = specs[dname]
        for rf in list(spec.train_files) + list(spec.val_files):
            dst = resolve_local_path(spec, rf)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            jobs.append((dname, rf.url, dst))

    if not jobs:
        print("Download: all requested raw shards already cached.")
        return

    print(f"Download: fetching {len(jobs)} raw shards across {len(domains)} domains (workers={workers})...")
    t0 = time.time()
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_file, url, dst): (dname, dst) for dname, url, dst in jobs}
        for fut in as_completed(futs):
            dname, _ = futs[fut]
            dst, success, msg = fut.result()
            status = "OK " if success else "ERR"
            print(f"  [{status}] {dname:8s} {os.path.basename(dst):36s} -> {msg}", flush=True)
            if success:
                ok += 1
    dt = time.time() - t0
    print(f"Download finished: {ok}/{len(jobs)} succeeded in {dt:.1f}s")
    if ok != len(jobs):
        raise RuntimeError(f"{len(jobs) - ok} shard downloads failed!")


def iter_documents(path: str, rf: RemoteFile, min_chars: int = 64, max_chars: int = 200_000) -> Iterator[str | list]:
    """Yield clean text strings (or message lists for chat) from a raw shard."""
    if rf.fmt == "parquet_text":
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            col = pf.read_row_group(rg_idx, columns=[rf.text_col]).column(rf.text_col)
            for text in col.to_pylist():
                if not text or len(text) < min_chars:
                    continue
                yield text[:max_chars] if len(text) > max_chars else text
    elif rf.fmt == "parquet_messages":
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            col = pf.read_row_group(rg_idx, columns=[rf.text_col]).column(rf.text_col)
            for msgs in col.to_pylist():
                if msgs:
                    yield msgs
    elif rf.fmt == "jsonl_gz_content":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get(rf.text_col, "")
                if not text or len(text) < min_chars:
                    continue
                yield text[:max_chars] if len(text) > max_chars else text
    elif rf.fmt == "jsonl_content":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get(rf.text_col, "")
                if not text or len(text) < min_chars:
                    continue
                yield text[:max_chars] if len(text) > max_chars else text
    else:
        raise ValueError(f"Unknown format: {rf.fmt}")


def tokenizer_text_iterator(specs: Dict[str, DomainSpec], doc_cap: int = 16_000) -> Iterator[str]:
    """Balanced multi-domain text stream drawn strictly from TRAIN shards only."""
    for dname, byte_budget in TOKENIZER_MIX_BYTES.items():
        spec = specs[dname]
        seen_bytes = 0
        seen_docs = 0
        for rf in spec.train_files:
            path = resolve_local_path(spec, rf)
            if not os.path.exists(path):
                continue
            for doc in iter_documents(path, rf, min_chars=spec.min_chars, max_chars=doc_cap):
                if not isinstance(doc, str):
                    continue
                seen_bytes += len(doc.encode("utf-8", errors="ignore"))
                seen_docs += 1
                yield doc
                if seen_bytes >= byte_budget:
                    break
            if seen_bytes >= byte_budget:
                break
        print(f"  Tokenizer stream [{dname:8s}]: {seen_docs:,} docs, {seen_bytes / 1e6:.1f} MB", flush=True)


def tokenize_split(
    tok: MultiDomainTokenizer,
    spec: DomainSpec,
    split: str,
    files: List[RemoteFile],
    token_cap: int = 0,
    batch_size: int = 512,
    num_threads: int = 12,
    force: bool = False,
) -> dict:
    """
    Pre-tokenize a domain split into uint16 .bin shards under TOKENS_DIR/<domain>/.
    Every document starts with <|bos|>.
    For longdoc/val, also saves `val_longdoc_seqs.bin` (unpacked single-doc 2049-token chunks)
    so position-bucketed BPB [0-256, 256-512, 512-1024, 1024-2048] has zero doc-boundary resets!
    """
    out_dir = os.path.join(TOKENS_DIR, spec.name)
    meta_path = os.path.join(out_dir, f"{split}_meta.json")
    if not force and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"  [cached] {spec.name:8s}/{split:5s}: {meta['total_tokens']:,} tok ({meta['num_shards']} shards)")
        return meta

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    shard_idx = 0
    buf: List[np.ndarray] = []
    buf_len = 0
    shard_files: List[str] = []
    total_tokens = 0
    total_docs = 0
    total_bytes = 0

    # Extra unpacked single-doc sequences for longdoc validation position-bucketed BPB
    capture_longdoc = (spec.name == "longdoc" and split == "val")
    longdoc_seqs: List[np.ndarray] = []
    longdoc_seq_target = 512  # 512 unpacked single documents * 2048 = 1.05M tokens

    def flush_shard() -> None:
        nonlocal shard_idx, buf, buf_len
        if buf_len == 0:
            return
        arr = np.concatenate(buf) if len(buf) > 1 else buf[0]
        fname = f"{split}_{shard_idx:04d}.bin"
        fpath = os.path.join(out_dir, fname)
        arr.tofile(fpath + ".tmp")
        os.replace(fpath + ".tmp", fpath)
        shard_files.append(fname)
        shard_idx += 1
        buf = []
        buf_len = 0

    def push_tokens(doc_ids_list: List[List[int]], raw_bytes: int) -> bool:
        nonlocal buf_len, total_tokens, total_docs, total_bytes
        total_bytes += raw_bytes
        flat: List[int] = []
        for ids in doc_ids_list:
            if len(ids) < 2:
                continue
            if capture_longdoc and len(longdoc_seqs) < longdoc_seq_target and len(ids) >= DEFAULT_SEQ_LEN + 1:
                longdoc_seqs.append(np.asarray(ids[: DEFAULT_SEQ_LEN + 1], dtype=np.uint16))
            flat.extend(ids)
            total_docs += 1
        if not flat:
            return False
        arr = np.asarray(flat, dtype=np.uint16)
        buf.append(arr)
        buf_len += len(arr)
        total_tokens += len(arr)
        if buf_len >= TOKENS_PER_SHARD:
            flush_shard()
        return token_cap > 0 and total_tokens >= token_cap

    done = False
    for rf in files:
        if done:
            break
        path = resolve_local_path(spec, rf)
        if not os.path.exists(path):
            print(f"  [WARN] missing {path}, skipping")
            continue

        batch_docs: List[str | list] = []
        batch_bytes = 0
        for doc in iter_documents(path, rf, min_chars=spec.min_chars, max_chars=spec.max_doc_chars):
            batch_docs.append(doc)
            if isinstance(doc, str):
                batch_bytes += len(doc.encode("utf-8", errors="ignore"))
            else:
                batch_bytes += sum(len((m.get("content") or "").encode("utf-8", errors="ignore")) for m in doc)
            if len(batch_docs) >= batch_size:
                if rf.fmt == "parquet_messages":
                    encoded = [tok.encode_chat(m, add_bos=True) for m in batch_docs]
                else:
                    encoded = tok.encode(batch_docs, prepend=tok.bos_id, num_threads=num_threads)
                hit_cap = push_tokens(encoded, batch_bytes)
                batch_docs = []
                batch_bytes = 0
                if hit_cap and (not capture_longdoc or len(longdoc_seqs) >= longdoc_seq_target):
                    done = True
                    break

        if batch_docs and not done:
            if rf.fmt == "parquet_messages":
                encoded = [tok.encode_chat(m, add_bos=True) for m in batch_docs]
            else:
                encoded = tok.encode(batch_docs, prepend=tok.bos_id, num_threads=num_threads)
            hit_cap = push_tokens(encoded, batch_bytes)
            if hit_cap and (not capture_longdoc or len(longdoc_seqs) >= longdoc_seq_target):
                done = True

    flush_shard()

    longdoc_file = None
    if capture_longdoc and longdoc_seqs:
        longdoc_arr = np.stack(longdoc_seqs, axis=0)  # (N, 2049) uint16
        longdoc_file = "val_longdoc_unpacked.bin"
        lpath = os.path.join(out_dir, longdoc_file)
        longdoc_arr.tofile(lpath + ".tmp")
        os.replace(lpath + ".tmp", lpath)

    dt = time.time() - t0
    bpt = total_bytes / max(total_tokens, 1)
    meta = {
        "domain": spec.name,
        "split": split,
        "vocab_size": tok.get_vocab_size(),
        "bos_id": tok.bos_id,
        "num_shards": len(shard_files),
        "shards": shard_files,
        "total_tokens": total_tokens,
        "total_docs": total_docs,
        "total_bytes": total_bytes,
        "bytes_per_token": round(bpt, 4),
        "source_files": [rf.local_name for rf in files],
        "longdoc_unpacked_file": longdoc_file,
        "longdoc_unpacked_seqs": len(longdoc_seqs),
        "elapsed_s": round(dt, 2),
    }
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_path + ".tmp", meta_path)

    extra = f" + {len(longdoc_seqs)} unpacked 2K docs" if capture_longdoc else ""
    print(
        f"  [done  ] {spec.name:8s}/{split:5s}: {total_tokens/1e6:7.2f}M tok | "
        f"{total_docs:8,} docs | {bpt:.2f} B/tok | {dt:.1f}s{extra}",
        flush=True,
    )
    return meta


def verify_all(specs: Dict[str, DomainSpec], domains: List[str]) -> None:
    print("\n=== Multi-Domain Dataset Verification ===")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    print(f"Tokenizer: vocab={tok.get_vocab_size():,}, bos={tok.bos_id}, mask={tok.mask_id}, dir={TOKENIZER_DIR}")

    total_train_tok = 0
    total_val_tok = 0
    for dname in domains:
        out_dir = os.path.join(TOKENS_DIR, dname)
        tr_meta_p = os.path.join(out_dir, "train_meta.json")
        va_meta_p = os.path.join(out_dir, "val_meta.json")
        tr_src, va_src = set(), set()
        if os.path.exists(tr_meta_p):
            m = json.load(open(tr_meta_p))
            tr_src = set(m["source_files"])
            total_train_tok += m["total_tokens"]
            print(f"  {dname:8s} TRAIN: {m['total_tokens']/1e6:8.2f}M tok | {m['bytes_per_token']:.2f} B/tok | {m['num_shards']} shard(s)")
        if os.path.exists(va_meta_p):
            m = json.load(open(va_meta_p))
            va_src = set(m["source_files"])
            total_val_tok += m["total_tokens"]
            extra = f" | unpacked_2k={m['longdoc_unpacked_seqs']}" if m.get("longdoc_unpacked_seqs") else ""
            print(f"  {dname:8s} VAL  : {m['total_tokens']/1e6:8.2f}M tok | {m['bytes_per_token']:.2f} B/tok | {m['num_shards']} shard(s){extra}")
        overlap = tr_src & va_src
        assert not overlap, f"LEAKAGE detected in {dname}: {overlap}"
    print(f"TOTAL TRAIN: {total_train_tok / 1e9:.3f}B tokens | TOTAL VAL: {total_val_tok / 1e6:.2f}M tokens | Overlap: 0")


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare multi-domain pretraining & validation dataset + 32K tokenizer")
    p.add_argument("--all", action="store_true", help="Run download + train-tokenizer + tokenize + verify")
    p.add_argument("--download", action="store_true")
    p.add_argument("--train-tokenizer", action="store_true")
    p.add_argument("--tokenize", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--force", action="store_true", help="Overwrite existing tokenizer / tokenized shards")
    p.add_argument("--domains", type=str, default="web,edu,longdoc,synth,code,math,chat")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=12)
    # Per-domain train shard counts (all expandable later without changing val shards!)
    p.add_argument("--web-shards", type=int, default=40)
    p.add_argument("--edu-shards", type=int, default=2)
    p.add_argument("--longdoc-shards", type=int, default=1)
    p.add_argument("--synth-shards", type=int, default=1)
    p.add_argument("--code-shards", type=int, default=6)
    p.add_argument("--math-shards", type=int, default=3)
    # Token caps per split (0 = full shards; val capped around 12M tok for fast build)
    p.add_argument("--val-token-cap", type=int, default=12_000_000)
    p.add_argument("--train-token-cap", type=int, default=0, help="Optional per-domain train token cap (0 = all)")
    args = p.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    specs = build_domain_specs(
        web_train_shards=args.web_shards,
        edu_train_shards=args.edu_shards,
        longdoc_train_shards=args.longdoc_shards,
        synth_train_shards=args.synth_shards,
        code_train_shards=args.code_shards,
        math_train_shards=args.math_shards,
    )

    if args.all or args.download:
        download_all(specs, domains, workers=args.workers)

    if args.all or args.train_tokenizer:
        pkl_path = os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
        if os.path.exists(pkl_path) and not args.force:
            print(f"Tokenizer already exists at {pkl_path} (pass --force to retrain).")
        else:
            print("Training 32,768-vocab multi-domain BPE tokenizer...")
            train_bpe_tokenizer(tokenizer_text_iterator(specs), tokenizer_dir=TOKENIZER_DIR)

    if args.all or args.tokenize:
        tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
        print(f"Pre-tokenizing domains={domains} with vocab={tok.get_vocab_size():,}...")
        for dname in domains:
            spec = specs[dname]
            tokenize_split(
                tok, spec, "val", spec.val_files,
                token_cap=max(args.val_token_cap, VAL_EVAL_TOKENS_PER_DOMAIN * 2),
                num_threads=args.threads, force=args.force,
            )
            if dname != "chat":
                tokenize_split(
                    tok, spec, "train", spec.train_files,
                    token_cap=args.train_token_cap,
                    num_threads=args.threads, force=args.force,
                )

    if args.all or args.verify:
        verify_all(specs, domains)


if __name__ == "__main__":
    main()
