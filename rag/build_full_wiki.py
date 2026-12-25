"""
Build full 41-shard English Wikipedia (`20231101.en`, ~6.4M articles) SQLite FTS5 DB.

Downloads shards in parallel (reusing any already-cached shards in `en_shards/`),
indexes lead chunks into `wiki_en_full_fts5.db` with `PRAGMA synchronous=OFF`,
and optionally removes temporary downloaded parquet shards after indexing to save disk.

Usage:
    python -m rag.build_full_wiki --n-shards 41 --max-chunks 2
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from rag.wiki_index import DEFAULT_WIKI_DIR, _chunk_article

REPO_ID = "wikimedia/wikipedia"
TOTAL_SHARDS = 41


def _download_shard(idx: int, shard_dir: str) -> str:
    fname = f"train-{idx:05d}-of-{TOTAL_SHARDS:05d}.parquet"
    dst = os.path.join(shard_dir, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 50_000_000:
        return dst
    os.makedirs(shard_dir, exist_ok=True)
    p = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"20231101.en/{fname}",
        repo_type="dataset",
        local_dir=shard_dir,
    )
    # Move from local_dir/20231101.en/fname -> shard_dir/fname if needed
    nested = os.path.join(shard_dir, "20231101.en", fname)
    if os.path.exists(nested) and not os.path.exists(dst):
        os.replace(nested, dst)
    return dst if os.path.exists(dst) else p


def build_full_en_wiki(
    n_shards: int = 41,
    max_chunks: int = 2,
    db_path: str = "",
    workers: int = 4,
    cleanup_new_shards: bool = True,
) -> str:
    shard_dir = os.path.join(DEFAULT_WIKI_DIR, "en_shards")
    if not db_path:
        db_path = os.path.join(DEFAULT_WIKI_DIR, "wiki_en_full_fts5.db")
    tmp_db = db_path + ".building"
    if os.path.exists(tmp_db):
        os.remove(tmp_db)

    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    pre_existing = set(os.listdir(shard_dir)) if os.path.isdir(shard_dir) else set()

    conn = sqlite3.connect(tmp_db)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=OFF;")
    cur.execute("PRAGMA synchronous=OFF;")
    cur.execute("PRAGMA temp_store=MEMORY;")
    cur.execute("PRAGMA cache_size=-1048576;")  # 1 GB write cache
    cur.execute("CREATE VIRTUAL TABLE docs USING fts5(title, passage, tokenize='porter unicode61');")

    t0 = time.perf_counter()
    n_articles = 0
    n_chunks = 0
    batch: List[tuple] = []

    # Process in waves of `workers` shards so downloads overlap with SQLite indexing
    indices = list(range(min(n_shards, TOTAL_SHARDS)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(indices), workers):
            wave = indices[start : start + workers]
            futs = [(idx, ex.submit(_download_shard, idx, shard_dir)) for idx in wave]
            for idx, fut in futs:
                pp = fut.result()
                tbl = pq.read_table(pp, columns=["title", "text"])
                titles = tbl["title"].to_pylist()
                texts = tbl["text"].to_pylist()
                for title, text in zip(titles, texts):
                    if not title or not text:
                        continue
                    t_clean = title.strip()
                    chunks = _chunk_article(t_clean, text, max_chars=480, max_chunks=max_chunks)
                    if not chunks:
                        continue
                    n_articles += 1
                    for ch in chunks:
                        batch.append((t_clean, ch))
                        n_chunks += 1
                    if len(batch) >= 50_000:
                        cur.executemany("INSERT INTO docs(title, passage) VALUES (?, ?)", batch)
                        batch.clear()
                if cleanup_new_shards and os.path.basename(pp) not in pre_existing and os.path.exists(pp):
                    os.remove(pp)
                print(
                    f"[shard {idx+1:2d}/{len(indices)}] articles={n_articles:,} chunks={n_chunks:,} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if batch:
        cur.executemany("INSERT INTO docs(title, passage) VALUES (?, ?)", batch)
        batch.clear()
    conn.commit()
    print(f"Optimizing FTS5 index ({n_articles:,} articles, {n_chunks:,} chunks)...", flush=True)
    cur.execute("INSERT INTO docs(docs) VALUES('optimize');")
    conn.commit()
    conn.close()

    os.replace(tmp_db, db_path)
    dt = time.perf_counter() - t0
    sz_gb = os.path.getsize(db_path) / (1024 ** 3)
    print(f"DONE: {n_articles:,} articles ({n_chunks:,} chunks) in {dt:.1f}s ({sz_gb:.2f} GB) -> {db_path}", flush=True)
    return db_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shards", type=int, default=41)
    ap.add_argument("--max-chunks", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--db", default="")
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()
    build_full_en_wiki(
        n_shards=args.n_shards,
        max_chunks=args.max_chunks,
        db_path=args.db,
        workers=args.workers,
        cleanup_new_shards=not args.keep_shards,
    )


if __name__ == "__main__":
    main()
