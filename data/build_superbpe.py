"""
Build a 32,768-vocab SuperBPE tokenizer (Liu et al., 2025) & re-tokenized Iso-600 cache.

Exact 2-phase SuperBPE curriculum inside native Rust `tiktoken.Encoding`:
  - Phase I  (ranks 0 .. t_switch - 1): Keep the first `t_switch` (default 24,576) standard
    word-bounded BPE tokens directly from our existing `~/.cache/autoresearch_v2/tokenizer`.
  - Phase II (ranks t_switch .. 32,751): Relax whitespace boundaries (while still isolating
    single digits `\\p{N}` and newlines so math & code indentation stay sharp!) and learn
    `8,176` cross-word "superword" merges (`" of the"`, `" in the"`, `"for i in range"`, ...)
    from our exact multi-domain pretraining shards.

Because Phase-II superwords have strictly higher ranks than Phase-I subwords, `tiktoken`
natively executes Phase I first (forming words) and then Phase II (merging frequent multi-word
phrases across spaces) — 100% compatible with `train.py` and `eval/bpb_suite.py` via:
    AUTORESEARCH_V2_CACHE=~/.cache/autoresearch_v2_superbpe python train.py ...
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import time
from typing import Dict, List, Tuple

import numpy as np
import regex as re
import tiktoken
import torch

from data.mix_config import (
    CACHE_ROOT,
    PRETRAIN_DOMAINS,
    TOKENIZER_DIR,
    TOKENS_DIR,
    VAL_DOMAINS,
    VOCAB_SIZE,
)
from data.tokenizer import SPECIAL_TOKENS, MultiDomainTokenizer

# Phase II SuperBPE regex: allows merges across single spaces, while keeping digits (\p{N}),
# newlines, and multi-space indentation ([ ]{2,}) isolated so math, code indents, and ICL stay sharp!
SUPERBPE_PATTERN = r"""\p{N}|[\r\n]+|[ ]{2,}|(?:[^\r\n\p{N} ]| (?! ))+"""


def _iter_decoded_docs_from_shards(src_tokens_dir: str, domain: str, src_tok: MultiDomainTokenizer, max_tokens: int):
    """Yield decoded text documents from existing uint16 .bin shards (zero raw re-download!)."""
    dom_dir = os.path.join(src_tokens_dir, domain)
    shards = sorted(f for f in os.listdir(dom_dir) if f.startswith("train_") and f.endswith(".bin"))
    bos_id = src_tok.bos_id
    read_toks = 0
    for sf in shards:
        arr = np.memmap(os.path.join(dom_dir, sf), dtype=np.uint16, mode="r")
        take = min(len(arr), max_tokens - read_toks)
        if take <= 0:
            break
        chunk = arr[:take].astype(np.int64)
        read_toks += take
        # Split on <|bos|> boundaries so we never merge across unrelated documents
        bos_pos = np.flatnonzero(chunk == bos_id)
        starts = [0] + [int(p) + 1 for p in bos_pos]
        ends = [int(p) for p in bos_pos] + [len(chunk)]
        for s, e in zip(starts, ends):
            if e - s < 8:
                continue
            ids = [int(t) for t in chunk[s:e] if int(t) < 32752]
            if ids:
                yield src_tok.enc.decode(ids)
        if read_toks >= max_tokens:
            break


def train_superbpe(
    src_cache: str,
    dst_cache: str,
    t_switch: int = 24576,
    vocab_size: int = VOCAB_SIZE,
    sample_tokens_per_domain: int = 4_000_000,
) -> MultiDomainTokenizer:
    t0 = time.time()
    src_tok = MultiDomainTokenizer.from_directory(os.path.join(src_cache, "tokenizer"))
    src_tokens_dir = os.path.join(src_cache, "tokens")

    # 1. Extract Phase I base vocabulary (ranks 0 .. t_switch - 1) from existing BPE tokenizer
    base_ranks: Dict[bytes, int] = {
        tok_bytes: rank for tok_bytes, rank in src_tok.enc._mergeable_ranks.items() if rank < t_switch
    }
    assert len(base_ranks) == t_switch, f"Expected {t_switch} Phase-I tokens, got {len(base_ranks)}"
    phase1_enc = tiktoken.Encoding(
        name="phase1_base",
        pat_str=src_tok.enc._pat_str,
        mergeable_ranks=base_ranks,
        special_tokens={},
    )
    id_to_bytes: Dict[int, bytes] = {r: b for b, r in base_ranks.items()}

    # 2. Pre-tokenize corpus chunks with SUPERBPE_PATTERN -> encode each chunk with Phase I subwords
    pat_re = re.compile(SUPERBPE_PATTERN)
    print(f"[SuperBPE] Collecting Phase-II superword chunks from {len(PRETRAIN_DOMAINS)} domains ...", flush=True)
    # Represent each unique chunk sequence of Phase-I IDs with its frequency for super-fast BPE merging!
    chunk_counts: Dict[Tuple[int, ...], int] = collections.Counter()
    total_bytes = 0
    for dom in PRETRAIN_DOMAINS:
        for doc in _iter_decoded_docs_from_shards(src_tokens_dir, dom, src_tok, max_tokens=sample_tokens_per_domain):
            total_bytes += len(doc.encode("utf-8"))
            for m in pat_re.finditer(doc):
                seg = m.group(0)
                if len(seg) < 4:
                    continue
                ids = tuple(phase1_enc.encode_ordinary(seg))
                if len(ids) >= 2:
                    chunk_counts[ids] += 1

    print(
        f"[SuperBPE] Collected {len(chunk_counts):,} unique spans ({total_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # 3. Fast indexed Phase-II BPE merge loop (t_switch -> vocab_size - 16)
    target_no_special = vocab_size - len(SPECIAL_TOKENS)
    n_merges = target_no_special - t_switch

    seqs: List[List[int]] = []
    freqs: List[int] = []
    pair_counts: Dict[Tuple[int, int], int] = collections.Counter()
    pair_to_seqs: Dict[Tuple[int, int], set] = collections.defaultdict(set)

    for seq_tup, cnt in chunk_counts.items():
        if cnt < 2 and len(chunk_counts) > 250_000:
            continue
        idx = len(seqs)
        s_list = list(seq_tup)
        seqs.append(s_list)
        freqs.append(cnt)
        for j in range(len(s_list) - 1):
            pair = (s_list[j], s_list[j + 1])
            pair_counts[pair] += cnt
            pair_to_seqs[pair].add(idx)

    import heapq

    heap = [(-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= 2]
    heapq.heapify(heap)

    super_ranks = dict(base_ranks)
    next_id = t_switch
    sample_superwords: List[str] = []

    m_idx = 0
    while len(super_ranks) < target_no_special:
        best_pair = None
        best_cnt = 0
        while heap:
            neg_c, pair = heapq.heappop(heap)
            cur_c = pair_counts.get(pair, 0)
            if cur_c <= 0:
                continue
            if -neg_c == cur_c:
                best_pair = pair
                best_cnt = cur_c
                break
            heapq.heappush(heap, (-cur_c, pair))
        if best_pair is None or best_cnt < 2:
            print(f"[SuperBPE] Stopped early at {m_idx}/{n_merges} merges (no pair >= 2)", flush=True)
            break

        a, b = best_pair
        merged_bytes = id_to_bytes[a] + id_to_bytes[b]
        if merged_bytes in super_ranks:
            pair_counts[best_pair] = 0
            continue

        m_idx += 1

        new_id = next_id
        next_id += 1
        super_ranks[merged_bytes] = new_id
        id_to_bytes[new_id] = merged_bytes
        if len(sample_superwords) < 25 and b" " in merged_bytes:
            sample_superwords.append(merged_bytes.decode("utf-8", errors="replace"))

        affected = list(pair_to_seqs.pop(best_pair, ()))
        pair_counts[best_pair] = 0
        touched_pairs = set()

        for s_idx in affected:
            s = seqs[s_idx]
            f = freqs[s_idx]
            new_s: List[int] = []
            j = 0
            L = len(s)
            changed = False
            while j < L:
                if j + 1 < L and s[j] == a and s[j + 1] == b:
                    new_s.append(new_id)
                    j += 2
                    changed = True
                else:
                    new_s.append(s[j])
                    j += 1
            if not changed:
                continue
            # Subtract old pairs, add new pairs
            for k in range(L - 1):
                p_old = (s[k], s[k + 1])
                if p_old != best_pair:
                    pair_counts[p_old] -= f
                    touched_pairs.add(p_old)
            seqs[s_idx] = new_s
            for k in range(len(new_s) - 1):
                p_new = (new_s[k], new_s[k + 1])
                pair_counts[p_new] += f
                pair_to_seqs[p_new].add(s_idx)
                touched_pairs.add(p_new)

        for p_mod in touched_pairs:
            c_mod = pair_counts.get(p_mod, 0)
            if c_mod >= 2:
                heapq.heappush(heap, (-c_mod, p_mod))

        if (m_idx + 1) % 2000 == 0 or (m_idx + 1) == n_merges:
            print(f"  [SuperBPE merge {m_idx+1:4d}/{n_merges}] top_cnt={best_cnt:,} ({time.time()-t0:.1f}s)", flush=True)

    # Pad any remaining unused ranks from src_tok if stopped early
    if len(super_ranks) < target_no_special:
        for b, _ in sorted(src_tok.enc._mergeable_ranks.items(), key=lambda kv: kv[1]):
            if b not in super_ranks:
                super_ranks[b] = next_id
                next_id += 1
            if len(super_ranks) >= target_no_special:
                break

    special_tokens = {name: target_no_special + i for i, name in enumerate(SPECIAL_TOKENS)}
    enc = tiktoken.Encoding(
        name="autoresearch_v2_superbpe32k",
        pat_str=SUPERBPE_PATTERN,
        mergeable_ranks=super_ranks,
        special_tokens=special_tokens,
    )
    assert enc.n_vocab == vocab_size

    dst_tok_dir = os.path.join(dst_cache, "tokenizer")
    os.makedirs(dst_tok_dir, exist_ok=True)
    with open(os.path.join(dst_tok_dir, "tokenizer.pkl"), "wb") as f:
        pickle.dump(enc, f)

    special_set = set(SPECIAL_TOKENS)
    tb = [0 if enc.decode([i]) in special_set else len(enc.decode([i]).encode("utf-8")) for i in range(enc.n_vocab)]
    torch.save(torch.tensor(tb, dtype=torch.int32), os.path.join(dst_tok_dir, "token_bytes.pt"))
    print(f"[SuperBPE] Saved tokenizer to {dst_tok_dir} | sample superwords: {sample_superwords[:15]}", flush=True)
    return MultiDomainTokenizer(enc)


def retokenize_cache(
    src_cache: str,
    dst_cache: str,
    sup_tok: MultiDomainTokenizer,
    train_src_tokens_per_domain: int = 80_000_000,
) -> None:
    """Re-tokenize train shards + full val shards from src_cache into dst_cache (zero downloads!)."""
    src_tok = MultiDomainTokenizer.from_directory(os.path.join(src_cache, "tokenizer"))
    src_tokens_dir = os.path.join(src_cache, "tokens")
    dst_tokens_dir = os.path.join(dst_cache, "tokens")
    os.makedirs(dst_tokens_dir, exist_ok=True)

    all_domains = sorted(set(PRETRAIN_DOMAINS) | set(VAL_DOMAINS))
    for dom in all_domains:
        s_dir = os.path.join(src_tokens_dir, dom)
        if not os.path.isdir(s_dir):
            continue
        d_dir = os.path.join(dst_tokens_dir, dom)
        os.makedirs(d_dir, exist_ok=True)

        # 1. Re-tokenize val_0000.bin (EXACT same validation documents!)
        val_src = os.path.join(s_dir, "val_0000.bin")
        if os.path.exists(val_src):
            arr = np.memmap(val_src, dtype=np.uint16, mode="r")
            src_len = len(arr)
            bos_pos = np.flatnonzero(arr == src_tok.bos_id)
            starts = [0] + [int(p) + 1 for p in bos_pos]
            ends = [int(p) for p in bos_pos] + [len(arr)]
            docs = []
            for s, e in zip(starts, ends):
                if e - s < 2:
                    continue
                ids = [int(t) for t in arr[s:e] if int(t) < 32752]
                if ids:
                    docs.append(src_tok.enc.decode(ids))
            enc_docs = sup_tok.enc.encode_ordinary_batch(docs, num_threads=8)
            flat: List[int] = []
            for d_ids in enc_docs:
                flat.append(sup_tok.bos_id)
                flat.extend(d_ids)
            out_arr = np.array(flat, dtype=np.uint16)
            out_arr.tofile(os.path.join(d_dir, "val_0000.bin"))
            json.dump({"domain": dom, "split": "val", "shards": ["val_0000.bin"], "total_tokens": int(len(out_arr))}, open(os.path.join(d_dir, "val_meta.json"), "w"), indent=2)
            ratio = src_len / max(len(out_arr), 1)
            print(f"  [val/{dom:8s}] {src_len:,} BPE -> {len(out_arr):,} SuperBPE ({(1 - 1/ratio)*100:+.1f}% fewer tokens!)", flush=True)

        # 2. Build unpacked longdoc position-bucket file from full longdoc val docs (>= 2049 SuperBPE tokens)
        if dom == "longdoc" and os.path.exists(val_src):
            rows_out = []
            for d_ids in enc_docs:
                seq = [sup_tok.bos_id] + d_ids
                if len(seq) >= 2049:
                    rows_out.append(seq[:2049])
                if len(rows_out) >= 256:
                    break
            if rows_out:
                np.array(rows_out, dtype=np.uint16).tofile(os.path.join(d_dir, "val_longdoc_unpacked.bin"))
                vm_path = os.path.join(d_dir, "val_meta.json")
                vm = json.load(open(vm_path))
                vm["longdoc_unpacked_file"] = "val_longdoc_unpacked.bin"
                vm["longdoc_unpacked_seqs"] = len(rows_out)
                json.dump(vm, open(vm_path, "w"), indent=2)
                print(f"  [val/longdoc ] unpacked position-bucket seqs: {len(rows_out)}", flush=True)

        # 3. Re-tokenize train shards (enough for Iso-600 / 15m experiments!)
        if dom in PRETRAIN_DOMAINS:
            tr_dst = os.path.join(d_dir, "train_0000.bin")
            if os.path.exists(os.path.join(d_dir, "train_00000.bin")) and not os.path.exists(tr_dst):
                os.replace(os.path.join(d_dir, "train_00000.bin"), tr_dst)
            if not os.path.exists(tr_dst):
                docs = list(_iter_decoded_docs_from_shards(src_tokens_dir, dom, src_tok, max_tokens=train_src_tokens_per_domain))
                enc_docs = sup_tok.enc.encode_ordinary_batch(docs, num_threads=8)
                flat_tr: List[int] = []
                for d_ids in enc_docs:
                    flat_tr.append(sup_tok.bos_id)
                    flat_tr.extend(d_ids)
                tr_arr = np.array(flat_tr, dtype=np.uint16)
                tr_arr.tofile(tr_dst)
            tr_n = os.path.getsize(tr_dst) // 2
            meta = {"domain": dom, "split": "train", "shards": ["train_0000.bin"], "total_tokens": int(tr_n)}
            json.dump(meta, open(os.path.join(d_dir, "train_meta.json"), "w"), indent=2)
            print(f"  [trn/{dom:8s}] ready: {tr_n/1e6:.1f}M SuperBPE tokens", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build SuperBPE tokenizer & re-tokenized cache")
    p.add_argument("--src-cache", default=CACHE_ROOT)
    p.add_argument("--dst-cache", default=os.path.expanduser("~/.cache/autoresearch_v2_superbpe"))
    p.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    p.add_argument("--t-switch", type=int, default=24576)
    p.add_argument("--sample-tokens", type=int, default=3_000_000)
    p.add_argument("--train-src-tokens", type=int, default=80_000_000)
    args = p.parse_args()

    sup_tok = train_superbpe(
        args.src_cache,
        args.dst_cache,
        t_switch=args.t_switch,
        vocab_size=args.vocab_size,
        sample_tokens_per_domain=args.sample_tokens,
    )
    retokenize_cache(args.src_cache, args.dst_cache, sup_tok, train_src_tokens_per_domain=args.train_src_tokens)
    print(f"[SuperBPE] Cache ready at {args.dst_cache} (vocab_size={args.vocab_size}, t_switch={args.t_switch})!", flush=True)


if __name__ == "__main__":
    main()
