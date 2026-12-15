"""
Extract & remap Google Gemma-4-E2B Per-Layer Embeddings (PLE) into our 32,768 BPE vocab.

Runs 100% on CPU (safe while GPU is busy). Uses safetensors lazy loading so only
the `embed_tokens_per_layer` weight is read into RAM.

Output artifact (`ple_tables/gemma4_e2b_ple_32k.pt`):
  {
      "source_repo": "google/gemma-4-E2B",
      "tensor_name": ...,
      "vocab_size": 32768,
      "n_src_layers": 35,
      "ple_dim": 256,
      "scale": sqrt(256),
      "weight": Tensor[32768, 35, 256] (bfloat16, pre-scaled & per-layer RMS-normalized),
      "exact_match_rate": float,
      "subword_match_rate": float,
  }
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="google/gemma-4-E2B")
    p.add_argument("--tokenizer-dir", default=TOKENIZER_DIR)
    p.add_argument("--out", default="ple_tables/gemma4_e2b_ple_32k.pt")
    p.add_argument("--normalize-per-layer", action="store_true", default=True)
    args = p.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f"[PLE] Downloading metadata & weights for {args.repo} ...")
    cfg_path = hf_hub_download(args.repo, "config.json")
    tok_path = hf_hub_download(args.repo, "tokenizer.json")
    st_path = hf_hub_download(args.repo, "model.safetensors")

    cfg = json.load(open(cfg_path))
    tc = cfg.get("text_config", cfg)
    n_src_layers = int(tc["num_hidden_layers"])
    ple_dim = int(tc["hidden_size_per_layer_input"])
    src_vocab = int(tc.get("vocab_size_per_layer_input", tc["vocab_size"]))
    scale = math.sqrt(ple_dim)
    print(
        f"[PLE] Donor config: vocab={src_vocab}, layers={n_src_layers}, "
        f"ple_dim={ple_dim}, scale={scale:.2f} ({time.time() - t0:.1f}s)"
    )

    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        ple_candidates = [k for k in keys if "embed_tokens_per_layer" in k]
        if not ple_candidates:
            raise KeyError(f"Could not find embed_tokens_per_layer in {keys[:20]}")
        ple_key = ple_candidates[0]
        raw = f.get_tensor(ple_key)
        print(f"[PLE] Loaded {ple_key}: shape={tuple(raw.shape)}, dtype={raw.dtype}")

    # Reshape to [src_vocab, n_src_layers, ple_dim]
    assert raw.shape[0] == src_vocab, f"Expected vocab {src_vocab}, got {raw.shape}"
    if raw.ndim == 2:
        raw = raw.view(src_vocab, n_src_layers, ple_dim)
    raw_f = raw.float()

    # Load our 32k tiktoken tokenizer + donor HF tokenizer
    stu_tok = MultiDomainTokenizer.from_directory(args.tokenizer_dir)
    dst_vocab = stu_tok.get_vocab_size()
    donor_tok = Tokenizer.from_file(tok_path)

    out = torch.zeros((dst_vocab, n_src_layers, ple_dim), dtype=torch.float32)
    n_exact = 0
    n_subword = 0
    n_zero = 0

    special_set = set(stu_tok.special_ids.values())
    for tid in range(dst_vocab):
        if tid in special_set:
            n_zero += 1
            continue
        try:
            raw_bytes = stu_tok.enc.decode_single_token_bytes(tid)
            text = raw_bytes.decode("utf-8")
        except Exception:
            n_zero += 1
            continue
        if not text:
            n_zero += 1
            continue

        enc = donor_tok.encode(text, add_special_tokens=False)
        g_ids = [i for i in enc.ids if 0 <= i < src_vocab]
        if not g_ids:
            n_zero += 1
            continue
        if len(g_ids) == 1:
            out[tid] = raw_f[g_ids[0]]
            n_exact += 1
        else:
            # Variance-preserving average across subwords (sqrt(k) preserves vector RMS vs 1-token mean)
            vecs = raw_f[g_ids]
            mean_v = vecs.mean(dim=0)
            target_rms = vecs.pow(2).mean(dim=-1, keepdim=True).sqrt().mean(dim=0)
            cur_rms = mean_v.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            out[tid] = mean_v * (target_rms / cur_rms)
            n_subword += 1

    # Optionally RMS-normalize per layer so every layer enters our student's W_K/W_V at O(1) scale
    if args.normalize_per_layer:
        valid = out.abs().sum(dim=(1, 2)) > 0
        for l_idx in range(n_src_layers):
            layer_rms = out[valid, l_idx].pow(2).mean().sqrt().clamp(min=1e-6)
            out[valid, l_idx] /= layer_rms
    else:
        out *= scale

    out_bf16 = out.to(torch.bfloat16).contiguous()
    payload = {
        "source_repo": args.repo,
        "tensor_name": ple_key,
        "vocab_size": dst_vocab,
        "n_src_layers": n_src_layers,
        "ple_dim": ple_dim,
        "exact_match_rate": n_exact / max(1, dst_vocab - len(special_set)),
        "subword_match_rate": n_subword / max(1, dst_vocab - len(special_set)),
        "zero_count": n_zero,
        "weight": out_bf16,
    }
    torch.save(payload, args.out)
    mb = os.path.getsize(args.out) / (1024 * 1024)
    print(
        f"[PLE] Saved {args.out} ({mb:.1f} MB) in {time.time() - t0:.1f}s | "
        f"exact={n_exact} ({payload['exact_match_rate']*100:.1f}%), "
        f"subword={n_subword} ({payload['subword_match_rate']*100:.1f}%), "
        f"zero={n_zero}"
    )


if __name__ == "__main__":
    main()
