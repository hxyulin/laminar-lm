"""
Bit-exact NVMe-backed DeepSeek-V4.1-Flash Engram Extractor (L1 + L14, 196.6B MXFP4).

Matches `siphon-engine/crates/siphon-runtime/src/engram.rs` and `dsv41/cpu.rs` bit-for-bit:
  - Unicode NFKC -> NFD -> StripAccents (Mn/Mc/Me) -> Lowercase -> ASCII ws collapse -> strip
    (asserts exact `compressed_vocab_size == 99092`)
  - Deterministic prime bucket layout starting at `engram_vocab_size - 1`
    (asserts exact row sums `384006168` for L1 and `384016682` for L14)
  - NumPy `default_rng(10007 * layer_id)` odd `int64` multipliers + rolling XOR 2/3/4-gram hashing
  - Zero-RAM-load `os.pread` MXFP4 (`E2M1` + `UE8M0` block-32) direct shard reader (reads only
    unique touched rows off NVMe in milliseconds; optional full-RAM load for pretraining)
  - Exact FP8 block-32x32 `wkv` projection -> `value` (5120d), `key_mean` (5120d), and
    `key_weighted` (5120d, gate-aligned `(qw * kw) * RMSNorm(key_c)`).
"""

from __future__ import annotations

import json
import os
import struct
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from tokenizers import Tokenizer


E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Precomputed UE8M0 lookup table: 2^(b - 127), with 0xFF (NaN) -> 0.0
UE8M0_LUT = np.zeros(256, dtype=np.float32)
for _b in range(255):
    UE8M0_LUT[_b] = np.float32(2.0 ** (_b - 127))


def _is_prime_u64(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    r = 0
    while (d & 1) == 0:
        d >>= 1
        r += 1
    for a in small:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while cand in seen or not _is_prime_u64(cand):
        cand += 1
    return cand


def normalize_engram_str(text: str) -> str:
    """Exact match to `engram.rs::normalize_engram_str`."""
    nfkc = unicodedata.normalize("NFKC", text)
    nfd = unicodedata.normalize("NFD", nfkc)
    stripped = "".join(ch for ch in nfd if not unicodedata.category(ch).startswith("M")).lower()
    out: list[str] = []
    in_ws = False
    for ch in stripped:
        if ch in (" ", "\t", "\r", "\n"):
            if not in_ws:
                out.append(" ")
                in_ws = True
        else:
            in_ws = False
            out.append(ch)
    collapsed = "".join(out)
    if collapsed == " ":
        return collapsed
    return collapsed.strip()


def _byte_level_char_to_byte() -> dict[str, int]:
    direct = [False] * 256
    c2b: dict[str, int] = {}
    for b in list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)):
        direct[b] = True
        c2b[chr(b)] = b
    extra = 0
    for b in range(256):
        if not direct[b]:
            c2b[chr(256 + extra)] = b
            extra += 1
    return c2b


def _decode_byte_level_token(raw: str, c2b: dict[str, int]) -> str:
    buf = bytearray()
    for ch in raw:
        b = c2b.get(ch)
        if b is not None:
            buf.append(b)
        else:
            buf.extend(ch.encode("utf-8"))
    return buf.decode("utf-8", errors="replace")


def build_compressed_token_map(tokenizer_json_path: str) -> tuple[np.ndarray, int]:
    """Build exact `(lookup[vocab_size], compressed_vocab_size)` from DeepSeek `tokenizer.json`."""
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        root = json.load(f)
    dec_type = (root.get("decoder") or {}).get("type", "")
    is_byte_level = dec_type.lower() == "bytelevel"
    is_metaspace = dec_type.lower() == "metaspace"

    id_to_tok: dict[int, tuple[str, bool]] = {}
    max_id = 0
    for tok, tid in (root.get("model") or {}).get("vocab", {}).items():
        tid = int(tid)
        max_id = max(max_id, tid)
        id_to_tok[tid] = (tok, False)
    for item in root.get("added_tokens") or []:
        if "id" in item and "content" in item:
            tid = int(item["id"])
            max_id = max(max_id, tid)
            id_to_tok[tid] = (item["content"], True)

    vocab_len = max_id + 1
    c2b = _byte_level_char_to_byte() if is_byte_level else None
    key_to_new: dict[str, int] = {}
    lookup = np.zeros(vocab_len, dtype=np.int32)

    for tid in range(vocab_len):
        entry = id_to_tok.get(tid)
        if entry is None:
            key = f"\ue001{tid}"
        else:
            raw_tok, is_added = entry
            if is_added:
                text = raw_tok
            elif c2b is not None:
                text = _decode_byte_level_token(raw_tok, c2b)
            elif is_metaspace:
                text = raw_tok.replace("\u2581", " ")
            else:
                text = raw_tok

            if "\ufffd" in text:
                key = raw_tok
            else:
                norm = normalize_engram_str(text)
                key = norm if norm else text

        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid

    return lookup, len(key_to_new)


@dataclass
class _ShardMeta:
    path: str
    data_start: int
    w_off: int
    w_rows: int
    w_row_bytes: int
    s_off: int
    s_row_bytes: int


def _read_safetensors_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


def _load_fp8_b32_linear(path: str, data_start: int, hdr: dict, prefix: str, device: torch.device) -> torch.Tensor:
    """Load block-32x32 FP8 E4M3 + UE8M0 scaled matrix as float32 [out, in] on `device`."""
    wm = hdr[f"{prefix}.weight"]
    sm = hdr[f"{prefix}.scale"]
    w_shape = wm["shape"]
    s_shape = sm["shape"]
    w0, w1 = wm["data_offsets"]
    s0, s1 = sm["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + w0)
        w_raw = np.frombuffer(f.read(w1 - w0), dtype=np.uint8).copy()
        f.seek(data_start + s0)
        s_raw = np.frombuffer(f.read(s1 - s0), dtype=np.uint8).copy()

    w_t = torch.from_numpy(w_raw).view(torch.float8_e4m3fn).reshape(w_shape).to(device=device, dtype=torch.float32)
    s_f32 = torch.from_numpy(UE8M0_LUT[s_raw]).reshape(s_shape).to(device=device, dtype=torch.float32)
    s_exp = s_f32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return w_t * s_exp


def _load_bf16_tensor(path: str, data_start: int, hdr: dict, name: str, device: torch.device) -> torch.Tensor:
    m = hdr[name]
    o0, o1 = m["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + o0)
        raw = np.frombuffer(f.read(o1 - o0), dtype=np.uint16).copy()
    return torch.from_numpy(raw).view(torch.bfloat16).reshape(m["shape"]).to(device=device, dtype=torch.float32)


class DeepSeekV41EngramExtractor:
    """Bit-exact NVMe `pread` extractor for DeepSeek-V4.1-Flash L1 + L14 Engram."""

    def __init__(self, model_dir: str, device: str | torch.device = "cuda", verify: bool = True):
        t0 = time.time()
        self.model_dir = os.path.abspath(model_dir)
        self.device = torch.device(device)

        with open(os.path.join(self.model_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tc = cfg["text_config"]

        self.layer_ids: list[int] = list(tc["engram_layer_ids"])  # [1, 14]
        self.max_ngram: int = int(tc["engram_max_ngram_size"])    # 4
        self.n_heads: int = int(tc["engram_n_heads"])             # 8
        self.head_dim: int = int(tc["engram_head_dim"])           # 256
        self.engram_vocab_size: int = int(tc["engram_vocab_size"])
        self.expected_rows: list[int] = [int(x) for x in tc["engram_num_embeddings"]]
        self.expected_comp_vocab: int = int(tc["engram_compressed_vocab_size"])
        self.pad_token_id: int = int(tc["engram_pad_token_id"])
        self.bos_token_id: int = int(cfg.get("bos_token_id", 0))
        self.hidden_size: int = int(tc["hidden_size"])            # 5120
        self.hc_mult: int = int(tc.get("hc_mult", 4))             # 4
        self.rms_norm_eps: float = float(tc.get("rms_norm_eps", 1e-20))
        self.n_cols: int = (self.max_ngram - 1) * self.n_heads    # 24
        self.raw_dim: int = self.n_cols * self.head_dim           # 6144

        tok_path = os.path.join(self.model_dir, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.token_map, self.compressed_vocab_size = build_compressed_token_map(tok_path)
        if verify:
            assert self.compressed_vocab_size == self.expected_comp_vocab, (
                f"compressed_vocab_size mismatch: got {self.compressed_vocab_size}, "
                f"expected {self.expected_comp_vocab}"
            )
        self.pad_id: int = int(self.token_map[self.pad_token_id])

        # Build exact prime layout & offsets
        seen: set[int] = set()
        self.primes: list[list[list[int]]] = []
        self.offsets: list[list[int]] = []
        for li, lid in enumerate(self.layer_ids):
            per_ngram: list[list[int]] = []
            layer_offs: list[int] = []
            running = 0
            for _ in range(self.max_ngram - 1):
                sizes: list[int] = []
                cur = self.engram_vocab_size - 1
                for _ in range(self.n_heads):
                    cur = _next_prime(cur, seen)
                    seen.add(cur)
                    layer_offs.append(running)
                    running += cur
                    sizes.append(cur)
                per_ngram.append(sizes)
            if verify:
                assert running == self.expected_rows[li], (
                    f"layer {lid} prime sum {running} != expected {self.expected_rows[li]}"
                )
            self.primes.append(per_ngram)
            self.offsets.append(layer_offs)

        # Exact NumPy PCG64 odd int64 multipliers matching `engram.rs::compute_hash_multipliers`
        i64_max = (1 << 63) - 1
        mult_bound = max(1, (i64_max // max(1, self.compressed_vocab_size)) // 2)
        self.multipliers: list[list[int]] = []
        for lid in self.layer_ids:
            rng = np.random.default_rng(10_007 * lid)
            vals = rng.integers(0, mult_bound, size=self.max_ngram, dtype=np.int64)
            self.multipliers.append([int(v) * 2 + 1 for v in vals])

        # Locate shards & load small projection tensors (wkv, q_weight, k_weight)
        with open(os.path.join(self.model_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]

        self.shards: dict[int, _ShardMeta] = {}
        self.fds: dict[int, int] = {}
        self.wkv: dict[int, torch.Tensor] = {}
        self.q_weight: dict[int, torch.Tensor] = {}
        self.k_weight: dict[int, torch.Tensor] = {}

        for li, lid in enumerate(self.layer_ids):
            shard_rel = wm[f"layers.{lid}.engram.embed.weight"]
            shard_path = os.path.join(self.model_dir, shard_rel)
            data_start, hdr = _read_safetensors_header(shard_path)
            em = hdr[f"layers.{lid}.engram.embed.weight"]
            sm = hdr[f"layers.{lid}.engram.embed.scale"]
            assert em["shape"] == [self.expected_rows[li], self.head_dim // 2]
            assert sm["shape"] == [self.expected_rows[li], self.head_dim // 32]
            self.shards[lid] = _ShardMeta(
                path=shard_path,
                data_start=data_start,
                w_off=data_start + em["data_offsets"][0],
                w_rows=em["shape"][0],
                w_row_bytes=em["shape"][1],
                s_off=data_start + sm["data_offsets"][0],
                s_row_bytes=sm["shape"][1],
            )
            self.fds[lid] = os.open(shard_path, os.O_RDONLY)
            self.wkv[lid] = _load_fp8_b32_linear(shard_path, data_start, hdr, f"layers.{lid}.engram.wkv", self.device)
            self.q_weight[lid] = _load_bf16_tensor(shard_path, data_start, hdr, f"layers.{lid}.engram.q_weight", self.device)
            self.k_weight[lid] = _load_bf16_tensor(shard_path, data_start, hdr, f"layers.{lid}.engram.k_weight", self.device)

        print(
            f"[ds4_engram] Ready in {time.time() - t0:.2f}s | layers={self.layer_ids} "
            f"comp_vocab={self.compressed_vocab_size} rows={self.expected_rows}",
            flush=True,
        )

    def close(self) -> None:
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()

    def hash_sequence(self, token_ids: Sequence[int]) -> dict[int, np.ndarray]:
        """Return `{layer_id: int64[T, 24]}` exact Engram row indices for `token_ids`."""
        T = len(token_ids)
        comp = [int(self.token_map[tid]) for tid in token_ids]
        out: dict[int, np.ndarray] = {}
        u64_mask = (1 << 64) - 1

        for li, lid in enumerate(self.layer_ids):
            mults = self.multipliers[li]
            lprimes = self.primes[li]
            loffs = self.offsets[li]
            rows = np.empty((T, self.n_cols), dtype=np.int64)
            for t in range(T):
                # Lookback: shift=0 -> t, shift=1 -> t-1, ...
                lb = [comp[t - s] if t >= s else self.pad_id for s in range(self.max_ngram)]
                rolling = (lb[0] * mults[0]) & u64_mask
                col = 0
                for ng in range(1, self.max_ngram):
                    rolling ^= (lb[ng] * mults[ng]) & u64_mask
                    for p in lprimes[ng - 1]:
                        rows[t, col] = (rolling % p) + loffs[col]
                        col += 1
            out[lid] = rows
        return out

    def fetch_rows_f32(self, layer_id: int, row_ids: np.ndarray, workers: int = 8) -> np.ndarray:
        """Deduplicated, offset-sorted multi-threaded `os.pread` + MXFP4 dequant -> float32[..., 256]."""
        orig_shape = row_ids.shape
        flat = row_ids.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        n_uniq = len(uniq)
        meta = self.shards[layer_id]
        fd = self.fds[layer_id]
        w_rb = meta.w_row_bytes   # 128
        s_rb = meta.s_row_bytes   # 8
        w_base = meta.w_off
        s_base = meta.s_off

        w_buf = np.empty((n_uniq, w_rb), dtype=np.uint8)
        s_buf = np.empty((n_uniq, s_rb), dtype=np.uint8)

        def _read_chunk(lo: int, hi: int) -> None:
            for i in range(lo, hi):
                r = int(uniq[i])
                w_buf[i] = np.frombuffer(os.pread(fd, w_rb, w_base + r * w_rb), dtype=np.uint8)
                s_buf[i] = np.frombuffer(os.pread(fd, s_rb, s_base + r * s_rb), dtype=np.uint8)

        if workers > 1 and n_uniq >= 1024:
            chunk = (n_uniq + workers - 1) // workers
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_read_chunk, i, min(i + chunk, n_uniq)) for i in range(0, n_uniq, chunk)]
                for fut in futs:
                    fut.result()
        else:
            _read_chunk(0, n_uniq)

        # Vectorized MXFP4 dequant: low nibble -> even, high nibble -> odd, 32-elem UE8M0 blocks
        lo_n = E2M1_LUT[w_buf & 0x0F]
        hi_n = E2M1_LUT[w_buf >> 4]
        vals = np.empty((n_uniq, self.head_dim), dtype=np.float32)
        vals[:, 0::2] = lo_n
        vals[:, 1::2] = hi_n
        scales = UE8M0_LUT[s_buf]  # [n_uniq, 8]
        vals = (vals.reshape(n_uniq, 8, 32) * scales[:, :, None]).reshape(n_uniq, self.head_dim)
        return vals[inv].reshape(*orig_shape, self.head_dim)

    @torch.no_grad()
    def extract_batch_features(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = True,
        pool: str = "last",
        batch_gpu: int = 1024,
    ) -> dict[str, torch.Tensor]:
        """
        Tokenize each text with DeepSeek's tokenizer, read exact L1 + L14 Engram rows via NVMe `pread`,
        and return CPU float32 tensors `[N, D]` for:
          - `L{lid}_raw`          (`6144d`): raw concatenated 2/3/4-gram embeddings
          - `L{lid}_value`        (`5120d`): exact residual update `wkv[20480:25600] @ raw`
          - `L{lid}_key_mean`     (`5120d`): mean across 4 mHC stream keys `wkv[0:20480] @ raw`
          - `L{lid}_key_weighted` (`5120d`): mean across 4 streams of `(qw * kw) * RMSNorm(key_c)`
        `pool="last"` uses the last token of each text (matching Plato's Key subject-final position);
        `pool="mean"` averages over all non-BOS tokens of each text.
        """
        all_rows: dict[int, list[np.ndarray]] = {lid: [] for lid in self.layer_ids}
        spans: list[tuple[int, int]] = []
        cursor = 0

        for text in texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            if add_bos:
                seq = [self.bos_token_id] + list(ids)
                start_tok = 1 if len(seq) > 1 else 0
            else:
                seq = list(ids) if ids else [self.bos_token_id]
                start_tok = 0
            h = self.hash_sequence(seq)
            if pool == "last":
                for lid in self.layer_ids:
                    all_rows[lid].append(h[lid][-1:])  # [1, 24]
                spans.append((cursor, cursor + 1))
                cursor += 1
            elif pool == "mean":
                for lid in self.layer_ids:
                    all_rows[lid].append(h[lid][start_tok:])
                cnt = len(seq) - start_tok
                spans.append((cursor, cursor + cnt))
                cursor += cnt
            else:
                raise ValueError(f"Unknown pool={pool!r}")

        N = len(texts)
        results: dict[str, torch.Tensor] = {}
        d = self.hidden_size
        hc = self.hc_mult

        for lid in self.layer_ids:
            stacked = np.concatenate(all_rows[lid], axis=0)  # [M, 24]
            embs = self.fetch_rows_f32(lid, stacked).reshape(stacked.shape[0], self.raw_dim)  # [M, 6144]

            raw_out = torch.empty((N, self.raw_dim), dtype=torch.float32)
            val_out = torch.empty((N, d), dtype=torch.float32)
            km_out = torch.empty((N, d), dtype=torch.float32)
            kw_out = torch.empty((N, d), dtype=torch.float32)

            # Project on GPU in chunks
            M = embs.shape[0]
            val_all = torch.empty((M, d), dtype=torch.float32)
            km_all = torch.empty((M, d), dtype=torch.float32)
            kw_all = torch.empty((M, d), dtype=torch.float32)

            wkv_T = self.wkv[lid].T  # [6144, 25600]
            qkw = (self.q_weight[lid] * self.k_weight[lid]).unsqueeze(0)  # [1, 4, 5120]

            for s0 in range(0, M, batch_gpu):
                s1 = min(M, s0 + batch_gpu)
                x = torch.from_numpy(embs[s0:s1]).to(self.device)
                kv = x @ wkv_T  # [B, 25600]
                v = kv[:, hc * d : (hc + 1) * d]
                k = kv[:, : hc * d].view(-1, hc, d)
                k_rstd = torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
                k_norm_w = (k * k_rstd) * qkw

                val_all[s0:s1] = v.cpu()
                km_all[s0:s1] = k.mean(dim=1).cpu()
                kw_all[s0:s1] = k_norm_w.mean(dim=1).cpu()

            raw_t = torch.from_numpy(embs)
            if pool == "last":
                raw_out.copy_(raw_t)
                val_out.copy_(val_all)
                km_out.copy_(km_all)
                kw_out.copy_(kw_all)
            else:
                for i, (a, b) in enumerate(spans):
                    raw_out[i] = raw_t[a:b].mean(dim=0)
                    val_out[i] = val_all[a:b].mean(dim=0)
                    km_out[i] = km_all[a:b].mean(dim=0)
                    kw_out[i] = kw_all[a:b].mean(dim=0)

            results[f"L{lid}_raw"] = raw_out
            results[f"L{lid}_value"] = val_out
            results[f"L{lid}_key_mean"] = km_out
            results[f"L{lid}_key_weighted"] = kw_out

        return results
