"""
RAM-resident Frozen Qwen4-35B-A3B FP8 2/3-gram PLE Provider (Zero GPU VRAM table storage!).

Loads the 128 FP8 (float8_e4m3fn) n-gram embedding shards (~20.48 GB) from a local
Qwen4-35B-A3B-NVFP4 checkpoint into contiguous CPU RAM, maps our 32k BPE token IDs
to Qwen4 token IDs via an exact-match LUT (90.6% 1-to-1 match!), hashes bigrams &
trigrams bit-for-bit identically to Qwen4 / siphon-engine, gathers 16 x 128 FP8 bytes
per token on CPU, transfers uint8 (2 KB/tok) over PCIe, and dequantizes to BF16 on GPU.
"""

from __future__ import annotations

import json
import os
import time

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer


def build_32k_to_qwen4_lut(qwen4_dir: str, tokenizer_dir: str = TOKENIZER_DIR) -> tuple[torch.Tensor, int, float]:
    """Map each 32k student BPE token ID -> Qwen4 token ID (specials/invalid -> eos_id)."""
    cfg = json.load(open(os.path.join(qwen4_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    eos_id = int(tc.get("eos_token_id", 248044))

    qtok_path = os.path.join(qwen4_dir, "tokenizer-compat", "tokenizer.json")
    if not os.path.exists(qtok_path):
        qtok_path = os.path.join(qwen4_dir, "tokenizer.json")
    qtok = Tokenizer.from_file(qtok_path)
    stok = MultiDomainTokenizer.from_directory(tokenizer_dir)

    V = stok.get_vocab_size()
    lut = torch.full((V,), eos_id, dtype=torch.int64)
    specials = set(stok.special_ids.values())
    n_exact = 0
    for tid in range(V):
        if tid in specials:
            continue
        try:
            s = stok.enc.decode_single_token_bytes(tid).decode("utf-8")
        except Exception:
            continue
        if not s:
            continue
        ids = qtok.encode(s, add_special_tokens=False).ids
        if len(ids) == 1:
            lut[tid] = int(ids[0])
            n_exact += 1
        elif len(ids) > 1:
            # Take last Qwen4 subword so the token's ending boundary aligns for upcoming bigrams
            lut[tid] = int(ids[-1])
    exact_rate = n_exact / max(1, V - len(specials))
    return lut, eos_id, exact_rate


class Qwen4FP8PLEProvider:
    """Host-RAM-backed Qwen4-35B-A3B 20.5B FP8 n-gram table with bit-exact Qwen4 hashing."""

    _CACHE: dict[str, "Qwen4FP8PLEProvider"] = {}

    @classmethod
    def get(cls, qwen4_dir: str, tokenizer_dir: str = TOKENIZER_DIR) -> "Qwen4FP8PLEProvider":
        key = os.path.abspath(qwen4_dir)
        if key not in cls._CACHE:
            cls._CACHE[key] = cls(key, tokenizer_dir=tokenizer_dir)
        return cls._CACHE[key]

    def __init__(self, qwen4_dir: str, tokenizer_dir: str = TOKENIZER_DIR):
        t0 = time.time()
        self.qwen4_dir = qwen4_dir
        idx_path = os.path.join(qwen4_dir, "model.safetensors.index.json")
        wm = json.load(open(idx_path))["weight_map"]
        prefix = "model.language_model.layers.1.ple.ple_embedding"

        meta_file = os.path.join(qwen4_dir, wm[f"{prefix}.layer_multipliers"])
        with safe_open(meta_file, framework="pt", device="cpu") as f:
            self.multipliers = f.get_tensor(f"{prefix}.layer_multipliers").to(torch.int64)
            self.head_offsets = f.get_tensor(f"{prefix}.ngram_heads_offsets").to(torch.int64)
            self.head_vocab_sizes = f.get_tensor(f"{prefix}.ngram_heads_vocab_sizes").to(torch.int64)
            self.weight_scale = float(f.get_tensor(f"{prefix}.ngram_embedding.weight_scale").item())

        self.n_heads = int(self.head_offsets.numel())  # 16 (8 bigram + 8 trigram)
        self.heads_per_ngram = self.n_heads // 2       # 8

        # Discover all shards and load sequentially into one contiguous uint8 RAM tensor (~20.48 GB)
        shard_keys = sorted(
            [k for k in wm if k.startswith(f"{prefix}.ngram_embedding.shard_")],
            key=lambda s: int(s.split("shard_")[1].split(".")[0]),
        )
        n_shards = len(shard_keys)
        first_file = os.path.join(qwen4_dir, wm[shard_keys[0]])
        with safe_open(first_file, framework="pt", device="cpu") as f:
            s0 = f.get_tensor(shard_keys[0])
            rows_per_shard, self.head_dim = int(s0.shape[0]), int(s0.shape[1])
        self.embed_dim = self.n_heads * self.head_dim  # 16 * 128 = 2048
        total_rows = n_shards * rows_per_shard

        print(
            f"[Qwen4-PLE] Loading {n_shards} FP8 shards ({total_rows:,} x {self.head_dim} = "
            f"{total_rows * self.head_dim / 1e9:.2f} GB) into CPU RAM ...",
            flush=True,
        )
        table_u8 = torch.empty((total_rows, self.head_dim), dtype=torch.uint8)
        # Group reads by safetensors file so each file is opened once
        by_file: dict[str, list[tuple[int, str]]] = {}
        for si, k in enumerate(shard_keys):
            by_file.setdefault(wm[k], []).append((si, k))
        for fname, items in sorted(by_file.items()):
            fpath = os.path.join(qwen4_dir, fname)
            with safe_open(fpath, framework="pt", device="cpu") as f:
                for si, k in items:
                    t = f.get_tensor(k).view(torch.uint8)
                    r0 = si * rows_per_shard
                    table_u8[r0 : r0 + t.shape[0]].copy_(t)
        self.table_u8 = table_u8

        # Calibrate unit-RMS output scale from a deterministic sample of rows
        sample_idx = torch.arange(0, total_rows, max(1, total_rows // 8192), dtype=torch.long)
        sample_f = self.table_u8[sample_idx].view(torch.float8_e4m3fn).float() * self.weight_scale
        rms = float(sample_f.pow(2).mean().sqrt().clamp(min=1e-6).item())
        self.eff_scale = self.weight_scale / rms

        self.lut, self.eos_id, exact_rate = build_32k_to_qwen4_lut(qwen4_dir, tokenizer_dir=tokenizer_dir)
        print(
            f"[Qwen4-PLE] Ready in {time.time() - t0:.1f}s | dim={self.embed_dim} | "
            f"32k->Qwen4 exact={exact_rate*100:.1f}% | raw_rms={rms:.4f} | eff_scale={self.eff_scale:.4f}",
            flush=True,
        )

    @torch.compiler.disable
    @torch.no_grad()
    def lookup(
        self,
        idx: torch.Tensor,
        bos_token_id: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Bit-exact Qwen4 bigram+trigram hash gather from CPU RAM -> GPU dequantized (B, T, 2048).
        Runs cleanly outside torch.compile so Inductor fuses the downstream GatedPLELayer at full speed.
        """
        B, T = idx.shape
        dev = idx.device
        idx_cpu = idx.detach().to("cpu")

        # Map 32k token IDs -> Qwen4 token IDs (BOS/specials map to eos_id, resetting history!)
        q0 = self.lut[idx_cpu]  # (B, T) int64
        if bos_token_id >= 0:
            q0 = torch.where(idx_cpu.eq(bos_token_id), torch.full_like(q0, self.eos_id), q0)

        eos_col = torch.full((B, 1), self.eos_id, dtype=torch.int64)
        q1 = torch.cat((eos_col, q0[:, :-1]), dim=1)
        q2_raw = torch.cat((eos_col, q1[:, :-1]), dim=1)
        q2 = torch.where(q1.eq(self.eos_id), torch.full_like(q2_raw, self.eos_id), q2_raw)

        m0, m1, m2 = int(self.multipliers[0]), int(self.multipliers[1]), int(self.multipliers[2])
        bigram = torch.bitwise_xor(q0 * m0, q1 * m1)    # (B, T) int64 wrapping_mul
        trigram = torch.bitwise_xor(bigram, q2 * m2)    # (B, T) int64 wrapping_mul

        # Heads 0..7 = bigram, heads 8..15 = trigram; non-negative Euclidean remainder + head offset
        H2 = self.heads_per_ngram
        mod_bi = self.head_vocab_sizes[:H2].view(1, 1, H2)
        off_bi = self.head_offsets[:H2].view(1, 1, H2)
        mod_tri = self.head_vocab_sizes[H2:].view(1, 1, H2)
        off_tri = self.head_offsets[H2:].view(1, 1, H2)

        rows_bi = torch.remainder(bigram.unsqueeze(-1), mod_bi) + off_bi
        rows_tri = torch.remainder(trigram.unsqueeze(-1), mod_tri) + off_tri
        row_ids = torch.cat((rows_bi, rows_tri), dim=-1).reshape(-1)  # (B * T * 16,)

        # Gather FP8 bytes in CPU RAM and ship compact uint8 (2 KB/tok) over PCIe to GPU
        gathered_u8 = self.table_u8.index_select(0, row_ids).view(B, T, self.embed_dim)
        if dev.type == "cuda":
            gathered_u8 = gathered_u8.to(dev, non_blocking=True)
        e = gathered_u8.view(torch.float8_e4m3fn).to(dtype=out_dtype) * self.eff_scale
        return e
