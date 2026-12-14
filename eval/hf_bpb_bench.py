"""
Tokenizer-Agnostic Multi-Domain BPB & Tier-2 Benchmark for Open-Weights HF Models.

Evaluates ANY HuggingFace CausalLM (SmolLM2, Pythia, Qwen2.5/3, Gemma-3, Llama-3.2,
OLMo-2, Inkling-2-Mini-Base, etc.) on the EXACT SAME held-out validation documents
and downstream benchmarks as our in-house models (`eval/bpb_suite.py` & `eval/downstream.py`):

  1. Exact UTF-8 Bits Per Byte (BPB = total_nats / (ln(2) * total_utf8_bytes)) across all
     6 pinned validation domains (web, edu, longdoc, code, math, chat), decoded losslessly
     from the exact 4.19M-token slices scored by `eval/bpb_suite.py`.
     Reports both full 6-domain `composite_bpb` and pure-text 5-domain `pretrain_5dom_bpb`.
  2. Tier-2 Guardrail Suite (identical seeds, prompts, and cached HF parquets):
     - Passkey Retrieval @ 256 / 512 / 1024 / 1800 tokens (exact match & NLL)
     - 1-shot & 8-shot In-Context Induction Copy
     - Curated Zero-Shot MCQ-24
     - ARC-Easy (570) & HellaSwag (1,000) byte-normalized + raw accuracy

Usage:
    python -m eval.hf_bpb_bench --model HuggingFaceTB/SmolLM2-135M --out-json runs/hf_bench/smollm2_135m.json
    python -m eval.hf_bpb_bench --model EleutherAI/pythia-160m --revision step512 --out-json runs/hf_bench/pythia_160m_step512.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.loader import load_unpacked_longdoc_val
from data.mix_config import (
    DEFAULT_SEQ_LEN,
    TOKENIZER_DIR,
    TOKENS_DIR,
    VAL_COMPOSITE_WEIGHTS,
    VAL_DOMAINS,
    VAL_EVAL_TOKENS_PER_DOMAIN,
)
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import MCQ_ITEMS, _ensure_hf_benchmark_parquet

PRETRAIN_5DOM_WEIGHTS: Dict[str, float] = {
    k: v / sum(VAL_COMPOSITE_WEIGHTS[d] for d in VAL_DOMAINS if d != "chat")
    for k, v in VAL_COMPOSITE_WEIGHTS.items()
    if k != "chat"
}


def _decode_val_docs_from_bin(
    domain: str,
    our_tok: MultiDomainTokenizer,
    eval_tokens: int = VAL_EVAL_TOKENS_PER_DOMAIN,
) -> List[str]:
    """
    Reconstruct the EXACT UTF-8 validation documents covered by `eval/bpb_suite.py`
    (the first `eval_tokens` tokens of `tokens/<domain>/val_0000.bin`).
    """
    bin_path = os.path.join(TOKENS_DIR, domain, "val_0000.bin")
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = min(len(arr), eval_tokens + 1)
    ids = arr[:n].astype(np.int64)

    bos_id = our_tok.bos_id
    split_pos = np.nonzero(ids == bos_id)[0].tolist()
    if not split_pos or split_pos[0] != 0:
        split_pos = [0] + split_pos
    split_pos.append(len(ids))

    # Special chat markers -> neutral plain-text role headers for foreign models
    special_map = {
        our_tok.system_id: "System: ",
        our_tok.user_id: "\nUser: ",
        our_tok.assistant_id: "\nAssistant: ",
        our_tok.turn_end_id: "\n",
    }
    special_set = set(special_map.keys()) | {bos_id, our_tok.pad_id, our_tok.mask_id}

    docs: List[str] = []
    for a, b in zip(split_pos[:-1], split_pos[1:]):
        chunk = ids[a:b].tolist()
        if chunk and chunk[0] == bos_id:
            chunk = chunk[1:]
        if not chunk:
            continue
        if domain == "chat":
            parts: List[str] = []
            buf: List[int] = []
            for t in chunk:
                if t in special_set:
                    if buf:
                        parts.append(our_tok.enc.decode(buf))
                        buf = []
                    if t in special_map:
                        parts.append(special_map[t])
                else:
                    buf.append(t)
            if buf:
                parts.append(our_tok.enc.decode(buf))
            text = "".join(parts).strip()
        else:
            clean = [t for t in chunk if t not in special_set]
            if not clean:
                continue
            text = our_tok.enc.decode(clean)
        if text:
            docs.append(text)
    return docs


def _pack_docs_for_hf(
    docs: List[str],
    hf_tok,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Tokenize docs with `hf_tok`, separate docs with a single BOS/EOS token (masked from loss),
    and pack into `(num_chunks, seq_len + 1)` int64 chunks.

    Returns:
        chunks:      (N, seq_len + 1) int64
        score_mask:  (N, seq_len) bool — True for non-separator target tokens
        total_bytes: Exact UTF-8 bytes corresponding to all scored target tokens
    """
    sep_id = hf_tok.bos_token_id
    if sep_id is None:
        sep_id = hf_tok.eos_token_id
    if sep_id is None:
        sep_id = 0

    # Batch tokenize for speed
    all_ids: List[int] = []
    # Track cumulative (token_index -> doc_end_byte_offset) to compute exact bytes even at final cutoff
    doc_encoded: List[Tuple[List[int], int]] = []
    bs = 512
    for i in range(0, len(docs), bs):
        batch_texts = docs[i : i + bs]
        enc = hf_tok(batch_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        for txt, toks in zip(batch_texts, enc):
            if not toks:
                continue
            doc_encoded.append((toks, len(txt.encode("utf-8"))))

    # Flatten with separator token between documents; compute exact byte weight per target token
    # Distribute each doc's exact UTF-8 bytes evenly across its tokens so any chunk-boundary cut is exact
    token_ids: List[int] = []
    token_byte_weights: List[float] = []
    for toks, nbytes in doc_encoded:
        token_ids.append(sep_id)
        token_byte_weights.append(0.0)
        b_per_tok = float(nbytes) / float(len(toks))
        token_ids.extend(toks)
        token_byte_weights.extend([b_per_tok] * len(toks))

    stride = seq_len + 1
    n_chunks = len(token_ids) // stride
    if n_chunks == 0:
        raise RuntimeError(f"Not enough tokens ({len(token_ids)}) to form a single {seq_len}-token chunk.")
    used = n_chunks * stride
    arr = torch.tensor(token_ids[:used], dtype=torch.long).view(n_chunks, stride)
    bw = torch.tensor(token_byte_weights[:used], dtype=torch.float64).view(n_chunks, stride)

    # Target positions are columns 1..seq_len (matching `y = batch[:, 1:]`)
    target_bw = bw[:, 1:]
    score_mask = target_bw > 0.0
    total_bytes = int(round(target_bw.sum().item()))
    return arr, score_mask, total_bytes


@torch.no_grad()
def evaluate_hf_domain_bpb(
    model,
    hf_tok,
    our_tok: MultiDomainTokenizer,
    domain: str,
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = 8,
    eval_tokens: int = VAL_EVAL_TOKENS_PER_DOMAIN,
    device: torch.device = torch.device("cuda"),
    polite_sleep_ms: float = 0.0,
) -> Tuple[float, int, int]:
    docs = _decode_val_docs_from_bin(domain, our_tok, eval_tokens=eval_tokens)
    chunks, score_mask, total_bytes = _pack_docs_for_hf(docs, hf_tok, seq_len=seq_len)

    total_nats = 0.0
    total_scored_tokens = int(score_mask.sum().item())
    n_chunks = chunks.size(0)
    sleep_s = max(0.0, float(polite_sleep_ms) / 1000.0)

    for start in range(0, n_chunks, batch_size):
        end = min(start + batch_size, n_chunks)
        batch = chunks[start:end].to(device, non_blocking=True)
        mask = score_mask[start:end].to(device, non_blocking=True)
        x = batch[:, :-1].contiguous()
        y = batch[:, 1:].contiguous()

        out = model(input_ids=x, use_cache=False)
        logits = out.logits  # (B, T, V)
        loss_bt = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y.view(-1),
            reduction="none",
        ).view_as(y)
        total_nats += (loss_bt * mask).sum().item()
        if sleep_s > 0.0:
            torch.cuda.synchronize(device)
            time.sleep(sleep_s)

    bpb = total_nats / (math.log(2.0) * max(total_bytes, 1))
    return bpb, total_bytes, total_scored_tokens


@torch.no_grad()
def _hf_score_continuation(
    model,
    prompt_ids: List[int],
    cont_ids: List[int],
    max_seq: int,
    device: torch.device,
) -> Tuple[float, bool]:
    full = prompt_ids + cont_ids
    if len(full) > max_seq:
        full = full[-max_seq:]
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    logits = model(input_ids=x, use_cache=False).logits
    k = len(cont_ids)
    target_logits = logits[0, -k:, :].float()
    target_ids = y[0, -k:]
    nll = F.cross_entropy(target_logits, target_ids, reduction="mean").item()
    exact = bool((target_logits.argmax(dim=-1) == target_ids).all().item())
    return nll, exact


@torch.no_grad()
def evaluate_hf_passkey(
    model,
    hf_tok,
    our_tok: MultiDomainTokenizer,
    device: torch.device,
    max_seq: int = 2048,
    lengths: Tuple[int, ...] = (256, 512, 1024, 1800),
    trials_per_len: int = 20,
    seed: int = 123,
) -> Dict[str, dict]:
    """Exact same Passkey Retrieval protocol as `eval/downstream.py` using decoded longdoc haystacks."""
    rng = random.Random(seed)
    haystack_arr = load_unpacked_longdoc_val(seq_len=2048)
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    bos_prefix = [hf_tok.bos_token_id] if hf_tok.bos_token_id is not None else []
    results: Dict[str, dict] = {}

    # Pre-decode filler texts once
    filler_texts: Dict[int, str] = {}
    for ctx_len in lengths:
        if ctx_len > max_seq - 32:
            continue
        nlls = []
        hits = 0
        for i in range(trials_per_len):
            code = f"{rng.randint(10000, 99999)}"
            needle_text = f"\nThe secret passkey is {code}. Remember this number: {code}.\n"
            query_text = "\nWhat is the secret passkey? The secret passkey is "
            needle_ids = hf_tok.encode(needle_text, add_special_tokens=False)
            query_ids = hf_tok.encode(query_text, add_special_tokens=False)
            ans_ids = hf_tok.encode(code, add_special_tokens=False)
            if not ans_ids:
                continue

            filler_budget = ctx_len - len(needle_ids) - len(query_ids) - len(ans_ids) - len(bos_prefix)
            if filler_budget < 16:
                continue
            row_idx = (i * 7 + ctx_len) % len(haystack_arr)
            if row_idx not in filler_texts:
                raw_ids = [tid for tid in haystack_arr[row_idx].tolist()[1:] if tid != our_tok.bos_id]
                filler_texts[row_idx] = our_tok.enc.decode(raw_ids)
            filler = hf_tok.encode(filler_texts[row_idx], add_special_tokens=False)[:filler_budget]

            depth = depths[i % len(depths)]
            split_at = int(len(filler) * depth)
            prompt_ids = bos_prefix + filler[:split_at] + needle_ids + filler[split_at:] + query_ids

            nll, exact = _hf_score_continuation(model, prompt_ids, ans_ids, max_seq, device)
            nlls.append(nll)
            hits += int(exact)

        results[f"len_{ctx_len}"] = {
            "exact_acc": round(hits / max(len(nlls), 1), 4),
            "digit_nll": round(sum(nlls) / max(len(nlls), 1), 4),
            "trials": len(nlls),
        }
    return results


@torch.no_grad()
def evaluate_hf_icl(
    model,
    hf_tok,
    device: torch.device,
    max_seq: int = 2048,
    trials: int = 32,
    seed: int = 456,
) -> dict:
    rng = random.Random(seed)
    words = [
        "apple", "river", "cloud", "stone", "flame", "metal", "spark", "frost",
        "cedar", "orbit", "prism", "vapor", "flint", "amber", "delta", "nexus",
        "coral", "lunar", "pulse", "grain", "ridge", "bloom", "crest", "drift",
    ]
    bos_prefix = [hf_tok.bos_token_id] if hf_tok.bos_token_id is not None else []
    nll_1shot, nll_8shot = [], []
    acc_1shot, acc_8shot = 0, 0

    for _ in range(trials):
        keys = rng.sample(words, 8)
        vals = [f"{rng.randint(100, 999)}" for _ in range(8)]
        target_k, target_v = keys[0], vals[0]

        p1 = f"Key: {target_k} -> Value: {target_v}\nKey: {target_k} -> Value: "
        n1, e1 = _hf_score_continuation(
            model,
            bos_prefix + hf_tok.encode(p1, add_special_tokens=False),
            hf_tok.encode(target_v, add_special_tokens=False),
            max_seq,
            device,
        )
        nll_1shot.append(n1)
        acc_1shot += int(e1)

        lines = [f"Key: {k} -> Value: {v}" for k, v in zip(keys, vals)]
        p8 = "\n".join(lines) + f"\nKey: {target_k} -> Value: "
        n8, e8 = _hf_score_continuation(
            model,
            bos_prefix + hf_tok.encode(p8, add_special_tokens=False),
            hf_tok.encode(target_v, add_special_tokens=False),
            max_seq,
            device,
        )
        nll_8shot.append(n8)
        acc_8shot += int(e8)

    return {
        "icl_1shot_nll": round(sum(nll_1shot) / trials, 4),
        "icl_1shot_acc": round(acc_1shot / trials, 4),
        "icl_8shot_nll": round(sum(nll_8shot) / trials, 4),
        "icl_8shot_acc": round(acc_8shot / trials, 4),
    }


@torch.no_grad()
def evaluate_hf_mcq(model, hf_tok, device: torch.device, max_seq: int = 2048) -> dict:
    bos_prefix = [hf_tok.bos_token_id] if hf_tok.bos_token_id is not None else []
    correct = 0
    for prompt, choices, ans_idx in MCQ_ITEMS:
        p_ids = bos_prefix + hf_tok.encode(prompt, add_special_tokens=False)
        scores = []
        for choice in choices:
            c_ids = hf_tok.encode(choice, add_special_tokens=False)
            nll, _ = _hf_score_continuation(model, p_ids, c_ids, max_seq, device)
            scores.append(nll)
        pred = min(range(len(scores)), key=lambda i: scores[i])
        correct += int(pred == ans_idx)
    return {
        "mcq_acc": round(correct / len(MCQ_ITEMS), 4),
        "mcq_correct": correct,
        "mcq_total": len(MCQ_ITEMS),
    }


@torch.no_grad()
def _hf_score_choices_batched(
    model,
    hf_tok,
    items: List[Tuple[List[int], List[Tuple[List[int], int]], int]],
    device: torch.device,
    max_seq: int = 2048,
    batch_size: int = 32,
) -> dict:
    pad_id = hf_tok.pad_token_id
    if pad_id is None:
        pad_id = hf_tok.eos_token_id if hf_tok.eos_token_id is not None else 0

    flat: List[Tuple[int, int, List[int], int, int]] = []
    for item_i, (p_ids, choices, _) in enumerate(items):
        for c_i, (c_ids, nbytes) in enumerate(choices):
            if not c_ids:
                continue
            full = p_ids + c_ids
            if len(full) > max_seq:
                full = full[-max_seq:]
            flat.append((item_i, c_i, full, len(c_ids), max(nbytes, 1)))

    order = sorted(range(len(flat)), key=lambda idx: len(flat[idx][2]))
    scores_norm: List[List[float]] = [[float("inf")] * len(choices) for _, choices, _ in items]
    scores_raw: List[List[float]] = [[float("inf")] * len(choices) for _, choices, _ in items]

    for start in range(0, len(order), batch_size):
        chunk = [flat[idx] for idx in order[start : start + batch_size]]
        B = len(chunk)
        max_t = max(len(c[2]) - 1 for c in chunk)
        max_t = max(16, ((max_t + 15) // 16) * 16)
        x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_t), dtype=torch.long)
        y_t = torch.full((B, max_t), -100, dtype=torch.long)
        spans: List[Tuple[int, int, int, int, int]] = []
        for b, (item_i, c_i, full, k, nbytes) in enumerate(chunk):
            seq_len = len(full) - 1
            x_t[b, :seq_len] = torch.tensor(full[:-1], dtype=torch.long)
            attn_mask[b, :seq_len] = 1
            y_t[b, :seq_len] = torch.tensor(full[1:], dtype=torch.long)
            spans.append((item_i, c_i, seq_len - k, seq_len, nbytes))

        x_t = x_t.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        y_t = y_t.to(device, non_blocking=True)
        logits = model(input_ids=x_t, attention_mask=attn_mask, use_cache=False).logits
        nll_bt = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, max_t)

        for b, (item_i, c_i, lo, hi, nbytes) in enumerate(spans):
            nll_sum = nll_bt[b, lo:hi].sum().item()
            scores_norm[item_i][c_i] = nll_sum / nbytes
            scores_raw[item_i][c_i] = nll_sum / max(hi - lo, 1)

    correct_norm = 0
    correct_raw = 0
    for item_i, (_, _, gold) in enumerate(items):
        if min(range(len(scores_norm[item_i])), key=lambda j: scores_norm[item_i][j]) == gold:
            correct_norm += 1
        if min(range(len(scores_raw[item_i])), key=lambda j: scores_raw[item_i][j]) == gold:
            correct_raw += 1
    n = max(len(items), 1)
    return {
        "acc_norm": round(correct_norm / n, 4),
        "acc_raw": round(correct_raw / n, 4),
        "correct_norm": correct_norm,
        "total": len(items),
    }


@torch.no_grad()
def evaluate_hf_arc_easy(model, hf_tok, device: torch.device, max_seq: int = 2048, batch_size: int = 32) -> dict:
    path = _ensure_hf_benchmark_parquet("allenai/ai2_arc", "ARC-Easy/validation-00000-of-00001.parquet")
    tbl = pq.read_table(path)
    bos_prefix = [hf_tok.bos_token_id] if hf_tok.bos_token_id is not None else []
    items = []
    for q, ch, ak in zip(
        tbl.column("question").to_pylist(),
        tbl.column("choices").to_pylist(),
        tbl.column("answerKey").to_pylist(),
    ):
        labels = ch["label"]
        texts = ch["text"]
        if ak not in labels:
            continue
        gold = labels.index(ak)
        p_ids = bos_prefix + hf_tok.encode(f"Question: {q.strip()}\nAnswer:", add_special_tokens=False)
        c_list = []
        for t in texts:
            ct = " " + t.strip()
            c_list.append((hf_tok.encode(ct, add_special_tokens=False), len(ct.encode("utf-8"))))
        items.append((p_ids, c_list, gold))
    return _hf_score_choices_batched(model, hf_tok, items, device=device, max_seq=max_seq, batch_size=batch_size)


@torch.no_grad()
def evaluate_hf_hellaswag(
    model, hf_tok, device: torch.device, max_seq: int = 2048, max_items: int = 1000, batch_size: int = 32
) -> dict:
    path = _ensure_hf_benchmark_parquet("Rowan/hellaswag", "data/validation-00000-of-00001.parquet")
    tbl = pq.read_table(path)
    bos_prefix = [hf_tok.bos_token_id] if hf_tok.bos_token_id is not None else []
    items = []
    for ctx, endings, label in zip(
        tbl.column("ctx").to_pylist(),
        tbl.column("endings").to_pylist(),
        tbl.column("label").to_pylist(),
    ):
        if label not in ("0", "1", "2", "3"):
            continue
        p_ids = bos_prefix + hf_tok.encode(ctx.strip(), add_special_tokens=False)
        c_list = []
        for e in endings:
            et = " " + e.strip()
            c_list.append((hf_tok.encode(et, add_special_tokens=False), len(et.encode("utf-8"))))
        items.append((p_ids, c_list, int(label)))
        if len(items) >= max_items:
            break
    return _hf_score_choices_batched(model, hf_tok, items, device=device, max_seq=max_seq, batch_size=batch_size)


def run_benchmark(
    model_id: str,
    revision: str | None = None,
    dtype: str = "bf16",
    seq_len: int = DEFAULT_SEQ_LEN,
    bpb_batch_size: int = 8,
    eval_tokens: int = VAL_EVAL_TOKENS_PER_DOMAIN,
    skip_bpb: bool = False,
    skip_tier2: bool = False,
    out_json: str | None = None,
    device_str: str = "cuda",
    vram_fraction: float = 0.0,
    polite_sleep_ms: float = 0.0,
) -> dict:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and 0.0 < vram_fraction < 1.0:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(vram_fraction, dev_idx)
    t0 = time.time()
    print(f"\n=== HF Benchmark: {model_id}" + (f" @{revision}" if revision else "") + f" ({dtype}) ===", flush=True)

    hf_tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    max_pos = getattr(model.config, "max_position_embeddings", seq_len) or seq_len
    eff_seq = min(seq_len, int(max_pos))
    print(f"Loaded {n_params / 1e6:.2f}M params | vocab={hf_tok.vocab_size} | max_pos={max_pos} | eval_seq={eff_seq}", flush=True)

    our_tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    report: dict = {
        "model_id": model_id,
        "revision": revision or "main",
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "vocab_size": int(hf_tok.vocab_size),
        "dtype": dtype,
        "eval_seq_len": eff_seq,
    }

    if not skip_bpb:
        t_bpb = time.time()
        domain_bpb: Dict[str, float] = {}
        domain_stats: Dict[str, dict] = {}
        for d in VAL_DOMAINS:
            bpb, nbytes, ntoks = evaluate_hf_domain_bpb(
                model,
                hf_tok,
                our_tok,
                domain=d,
                seq_len=eff_seq,
                batch_size=bpb_batch_size,
                eval_tokens=eval_tokens,
                device=device,
                polite_sleep_ms=polite_sleep_ms,
            )
            domain_bpb[d] = round(bpb, 6)
            domain_stats[d] = {
                "bpb": round(bpb, 6),
                "bytes": nbytes,
                "hf_tokens": ntoks,
                "bytes_per_tok": round(nbytes / max(ntoks, 1), 3),
            }
            print(f"  [{d:7s}] bpb={bpb:.6f} ({nbytes/1e6:.2f} MB, {ntoks/1e6:.2f}M hf_tok, {nbytes/max(ntoks,1):.2f} B/tok)", flush=True)

        composite_bpb = sum(domain_bpb[d] * VAL_COMPOSITE_WEIGHTS[d] for d in VAL_DOMAINS)
        pretrain_5dom_bpb = sum(domain_bpb[d] * PRETRAIN_5DOM_WEIGHTS[d] for d in PRETRAIN_5DOM_WEIGHTS)
        report["bpb"] = {
            "composite_bpb": round(composite_bpb, 6),
            "pretrain_5dom_bpb": round(pretrain_5dom_bpb, 6),
            "domain_bpb": domain_bpb,
            "domain_stats": domain_stats,
            "elapsed_s": round(time.time() - t_bpb, 2),
        }
        print(f"  => composite_bpb={composite_bpb:.6f} | pretrain_5dom_bpb={pretrain_5dom_bpb:.6f} ({report['bpb']['elapsed_s']:.1f}s)", flush=True)

    if not skip_tier2:
        t_t2 = time.time()
        passkey = evaluate_hf_passkey(model, hf_tok, our_tok, device=device, max_seq=eff_seq)
        icl = evaluate_hf_icl(model, hf_tok, device=device, max_seq=eff_seq)
        mcq = evaluate_hf_mcq(model, hf_tok, device=device, max_seq=eff_seq)
        arc = evaluate_hf_arc_easy(model, hf_tok, device=device, max_seq=eff_seq)
        hs = evaluate_hf_hellaswag(model, hf_tok, device=device, max_seq=eff_seq)
        report["tier2"] = {
            "passkey": passkey,
            "icl": icl,
            "mcq": mcq,
            "benchmarks": {"arc_easy": arc, "hellaswag_1k": hs},
            "elapsed_s": round(time.time() - t_t2, 2),
        }
        pk_str = "/".join(f"{int(round(passkey[k]['exact_acc']*100))}%" for k in ("len_256", "len_512", "len_1024", "len_1800") if k in passkey)
        print(
            f"  => Passkey={pk_str} | ICL 1s={icl['icl_1shot_acc']*100:.1f}% 8s={icl['icl_8shot_acc']*100:.1f}% (nll={icl['icl_8shot_nll']:.3f}) "
            f"| MCQ={mcq['mcq_acc']*100:.1f}% | ARC-E={arc['acc_norm']*100:.2f}% ({arc['acc_raw']*100:.2f}% raw) | HellaSwag={hs['acc_norm']*100:.2f}%",
            flush=True,
        )

    report["total_elapsed_s"] = round(time.time() - t0, 2)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report -> {out_json}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Tokenizer-agnostic multi-domain BPB & Tier-2 benchmark for HF models")
    p.add_argument("--model", type=str, required=True, help="HF model ID or local path")
    p.add_argument("--revision", type=str, default=None, help="Optional HF branch/step revision (e.g. step512)")
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--bpb-batch-size", type=int, default=8)
    p.add_argument("--eval-tokens", type=int, default=VAL_EVAL_TOKENS_PER_DOMAIN)
    p.add_argument("--skip-bpb", action="store_true")
    p.add_argument("--skip-tier2", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--vram-fraction", type=float, default=0.0, help="Optional hard CUDA VRAM cap (e.g. 0.50 for shared GPU)")
    p.add_argument("--polite-sleep-ms", type=float, default=0.0, help="Optional sleep ms between BPB batches on shared GPUs")
    a = p.parse_args()
    run_benchmark(
        model_id=a.model,
        revision=a.revision,
        dtype=a.dtype,
        seq_len=a.seq_len,
        bpb_batch_size=a.bpb_batch_size,
        eval_tokens=a.eval_tokens,
        skip_bpb=a.skip_bpb,
        skip_tier2=a.skip_tier2,
        out_json=a.out_json,
        device_str=a.device,
        vram_fraction=a.vram_fraction,
        polite_sleep_ms=a.polite_sleep_ms,
    )


if __name__ == "__main__":
    main()
