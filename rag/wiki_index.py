"""
Fast On-Disk Wikipedia SQLite FTS5 Knowledge Engine (<5 ms query, zero GPU RAM).

Indexes `wikimedia/wikipedia` (20231101.simple: 241k articles, or full EN wiki parquet shards)
into a chunked SQLite FTS5 BM25 database with title-boosted hybrid lookup.

Usage:
    python -m rag.wiki_index --build
    python -m rag.wiki_index --query "Who invented the telephone?" --top-k 3
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Dict, List

import pyarrow.parquet as pq

from data.mix_config import CACHE_ROOT

DEFAULT_WIKI_DIR = os.path.join(CACHE_ROOT, "wiki")
DEFAULT_PARQUET = os.path.join(DEFAULT_WIKI_DIR, "simple_wiki.parquet")
DEFAULT_DB = os.path.join(DEFAULT_WIKI_DIR, "wiki_simple_fts5.db")

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "about", "into",
    "through", "during", "before", "after", "above", "below", "between", "under",
    "and", "or", "but", "if", "then", "than", "so", "as", "that", "this", "these",
    "those", "it", "its", "they", "them", "their", "he", "she", "his", "her",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "can", "many", "much", "most", "some", "any", "all", "no", "not", "only",
    "named", "called", "known", "used", "make", "made", "take", "took", "give",
    "one", "two", "first", "new", "also", "very", "just", "there", "here",
})


@dataclass
class WikiHit:
    title: str
    passage: str
    score: float


def _chunk_article(title: str, text: str, max_chars: int = 520, max_chunks: int = 3) -> List[str]:
    """Extract clean lead + early informative passages from a Wikipedia article."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 40:
        return []
    # Split on sentence boundaries near max_chars
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n and len(chunks) < max_chunks:
        end = min(start + max_chars, n)
        if end < n:
            cut = text.rfind(". ", start + max_chars // 2, end)
            if cut != -1:
                end = cut + 1
        seg = text[start:end].strip()
        if len(seg) >= 40:
            chunks.append(seg)
        start = end
    return chunks


def build_wiki_fts5(
    parquet_paths: List[str] | str = DEFAULT_PARQUET,
    db_path: str = DEFAULT_DB,
    max_chunks_per_article: int = 3,
) -> str:
    """Build SQLite FTS5 BM25 index from one or more Wikipedia parquet files."""
    if isinstance(parquet_paths, str):
        parquet_paths = [parquet_paths]
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=OFF;")
    cur.execute("PRAGMA synchronous=OFF;")
    cur.execute("PRAGMA temp_store=MEMORY;")
    cur.execute("PRAGMA cache_size=-524288;")
    cur.execute(
        "CREATE VIRTUAL TABLE docs USING fts5(title, passage, tokenize='porter unicode61');"
    )

    batch = []
    seen_titles = set()
    n_articles = 0
    n_chunks = 0
    for pp in parquet_paths:
        tbl = pq.read_table(pp, columns=["title", "text"])
        titles = tbl["title"].to_pylist()
        texts = tbl["text"].to_pylist()
        for title, text in zip(titles, texts):
            if not title or not text:
                continue
            t_clean = title.strip()
            if t_clean in seen_titles:
                continue
            chunks = _chunk_article(t_clean, text, max_chars=520, max_chunks=max_chunks_per_article)
            if not chunks:
                continue
            seen_titles.add(t_clean)
            n_articles += 1
            for ch in chunks:
                batch.append((t_clean, ch))
                n_chunks += 1
            if len(batch) >= 25_000:
                cur.executemany("INSERT INTO docs(title, passage) VALUES (?, ?)", batch)
                batch.clear()
    if batch:
        cur.executemany("INSERT INTO docs(title, passage) VALUES (?, ?)", batch)
    conn.commit()
    cur.execute("INSERT INTO docs(docs) VALUES('optimize');")
    conn.commit()
    conn.close()

    dt = time.perf_counter() - t0
    sz_mb = os.path.getsize(db_path) / (1024 * 1024)
    print(
        f"Built Wiki FTS5: {n_articles:,} articles -> {n_chunks:,} passages in {dt:.1f}s ({sz_mb:.1f} MB) -> {db_path}",
        flush=True,
    )
    return db_path


class WikiIndex:
    """Sub-5ms on-disk SQLite FTS5 BM25 Wikipedia retriever."""

    def __init__(self, db_path: str = DEFAULT_DB):
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"Wiki FTS5 DB not found at {db_path}. Run `python -m rag.wiki_index --build`.")
        self.db_path = db_path
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        self.conn.execute("PRAGMA cache_size=-131072;")
        self._df_cache: Dict[str, int] = {}

    def _term_df(self, term: str, cap: int = 5000) -> int:
        """Capped FTS5 document frequency lookup (<0.3ms, cached in memory)."""
        if term in self._df_cache:
            return self._df_cache[term]
        try:
            row = self.conn.execute(
                "SELECT count(*) FROM (SELECT 1 FROM docs WHERE docs MATCH ? LIMIT ?)",
                (f'"{term}"', cap),
            ).fetchone()
            df = int(row[0]) if row else 0
        except sqlite3.OperationalError:
            df = cap
        self._df_cache[term] = df
        return df

    def _idf_coverage(self, terms: List[str], title: str, passage: str) -> float:
        """
        IDF-weighted query term coverage in `[0, 1]`.
        Rare entity terms (e.g. surnames, fictional names, specific years/nouns) carry high IDF
        weight, preventing loose matches on common words (`Dr.`, `personal`, `Eleanor`) from
        masquerading as hits for non-existent entities.
        """
        if not terms:
            return 0.0
        blob_tokens = set(re.findall(r"[a-z0-9]+", (title + " " + passage).lower()))
        blob_str = (title + " " + passage).lower()
        total_w = 0.0
        matched_w = 0.0
        for t in terms:
            df = self._term_df(t, cap=5000)
            # Smooth IDF: df=0 -> 8.85, df=10 -> 6.45, df=100 -> 4.24, df=5000 -> 0.34
            w = math.log((5000.0 + 2.0) / (df + 1.0)) + 0.34
            total_w += w
            # Exact token match or 5+ char prefix stem match (matches FTS5 porter stemmer)
            if t in blob_tokens or (len(t) >= 5 and t[:5] in blob_str):
                matched_w += w
        return matched_w / max(total_w, 1e-6)

    def _extract_terms(self, query: str, max_terms: int = 10) -> List[str]:
        toks = re.findall(r"[A-Za-z0-9]+", query)
        # Keep capitalized proper nouns / rare content words first
        kept = []
        seen = set()
        for t in toks:
            tl = t.lower()
            if len(tl) < 2 or tl in _STOPWORDS or tl in seen:
                continue
            seen.add(tl)
            kept.append((1 if t[0].isupper() else 0, len(tl), tl))
        # Prioritize capitalized terms & longer terms, preserve distinctness
        kept.sort(key=lambda x: (-x[0], -x[1]))
        return [x[2] for x in kept[:max_terms]]

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
        min_idf_cov: float = 0.0,
    ) -> List[WikiHit]:
        terms = self._extract_terms(query)
        if not terms:
            return []

        hits: List[WikiHit] = []
        seen_titles = set()

        # Pass 1: Strict AND over top-4 most salient terms (high precision for named entities)
        if len(terms) >= 2:
            q_and = " AND ".join(f'"{t}"' for t in terms[: min(4, len(terms))])
            try:
                rows = self.conn.execute(
                    "SELECT title, passage, bm25(docs, 4.0, 1.0) AS sc "
                    "FROM docs WHERE docs MATCH ? ORDER BY sc LIMIT ?",
                    (q_and, top_k * 2),
                ).fetchall()
                for title, passage, sc in rows:
                    score = -float(sc)
                    if score < min_score:
                        continue
                    if min_idf_cov > 0.0 and self._idf_coverage(terms, title, passage) < min_idf_cov:
                        continue
                    if title not in seen_titles:
                        seen_titles.add(title)
                        hits.append(WikiHit(title=title, passage=passage, score=score))
                        if len(hits) >= top_k:
                            return hits
            except sqlite3.OperationalError:
                pass

        # Pass 2: Broad OR over all salient terms (high recall, title weighted 4x)
        # Apply stricter cutoff + IDF-weighted entity coverage on loose OR fallback so
        # fictional/unanswerable entity queries return [] instead of spurious partial matches!
        or_cutoff = max(min_score, min_score * 1.35) if min_score > 0 else 0.0
        q_or = " OR ".join(f'"{t}"' for t in terms)
        try:
            rows = self.conn.execute(
                "SELECT title, passage, bm25(docs, 4.0, 1.0) AS sc "
                "FROM docs WHERE docs MATCH ? ORDER BY sc LIMIT ?",
                (q_or, top_k * 4),
            ).fetchall()
            for title, passage, sc in rows:
                score = -float(sc)
                if score < or_cutoff:
                    continue
                if min_idf_cov > 0.0 and self._idf_coverage(terms, title, passage) < min_idf_cov:
                    continue
                if min_score > 0 and len(terms) >= 3:
                    blob = (title + " " + passage).lower()
                    matched = sum(1 for t in terms if t in blob)
                    if matched < 2:
                        continue
                if title not in seen_titles:
                    seen_titles.add(title)
                    hits.append(WikiHit(title=title, passage=passage, score=score))
                    if len(hits) >= top_k:
                        break
        except sqlite3.OperationalError:
            pass
        return hits

    def close(self) -> None:
        self.conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--parquet", nargs="+", default=[DEFAULT_PARQUET])
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--max-chunks", type=int, default=3)
    ap.add_argument("--query", default="")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    if args.build:
        build_wiki_fts5(args.parquet, args.db, max_chunks_per_article=args.max_chunks)
    if args.query:
        idx = WikiIndex(args.db)
        t0 = time.perf_counter()
        res = idx.search(args.query, top_k=args.top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Query: {args.query!r} ({dt_ms:.2f} ms, {len(res)} hits)")
        for i, h in enumerate(res, 1):
            print(f"  [{i}] ({h.score:.2f}) {h.title}: {h.passage[:220]}...")
        idx.close()


if __name__ == "__main__":
    main()
