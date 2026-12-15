"""
High-throughput Laminar-accelerated Inference Engine with Static KV-Cache,
Radix/Block Prefix Caching, CUDA Graph Decode, and Batched GRPO Rollouts.

Designed for Autoresearch Lab checkpoints (including v33: GQA, RoPE 100k,
QK-Norm, AttnGate, ReLU^2, Value-Residual v0, x0-Skip, BranchScale, LogitScale):

  1. Exact Static KV-Cache (`[L, B, n_kv, seq_len, D]`) — zero dynamic reallocs.
     Value-Residual mixing happens *before* KV write so v0 needs zero KV memory.
  2. Block Prefix Cache (16-token chained-hash blocks, LRU eviction):
     - Multi-turn chat & agentic tool loops reuse system+history KV in O(1) GPU copies.
     - GRPO / RLVR batched rollouts prefill the shared prompt ONCE and broadcast KV.
  3. Laminar + CUDA Graph Decode:
     - Uses Laminar's register-cached BF16 RMSNorm + `laminar-inductor` graph fusion.
     - Captures the entire 24-layer decode step into a single CUDA Graph (0 Python
       launch overhead per token, 0 CPU-GPU sync inside the step).

Usage (benchmark + correctness check):
    python infer_engine.py --ckpt runs/v33_460m_vrx0_muonh_jepa_final_sft --bench
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from model import GPT, GPTConfig

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _gqa_flash_decode_kernel(
        q_ptr,
        k_new_ptr,
        v_new_ptr,
        k_cache_ptr,
        v_cache_ptr,
        out_ptr,
        pos_ptr,
        stride_qb,
        stride_qh,
        stride_knb,
        stride_knh,
        stride_vnb,
        stride_vnh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_ob,
        stride_oh,
        sm_scale,
        GQA_RATIO: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        kv_h = h // GQA_RATIO
        pos = tl.load(pos_ptr)

        d_offs = tl.arange(0, HEAD_DIM)
        q = tl.load(q_ptr + b * stride_qb + h * stride_qh + d_offs).to(tl.float32) * sm_scale
        k_new_bf = tl.load(k_new_ptr + b * stride_knb + kv_h * stride_knh + d_offs)
        v_new_bf = tl.load(v_new_ptr + b * stride_vnb + kv_h * stride_vnh + d_offs)

        k_base = k_cache_ptr + b * stride_kb + kv_h * stride_kh
        v_base = v_cache_ptr + b * stride_vb + kv_h * stride_vh

        # Commit newest token's K/V once per KV-head (zero race: all Q heads attend to k_new/v_new directly)
        if h % GQA_RATIO == 0:
            tl.store(k_base + pos * stride_ks + d_offs, k_new_bf)
            tl.store(v_base + pos * stride_vs + d_offs, v_new_bf)

        # Online FlashAttention over past cached tokens [0, pos)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, pos, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            mask = n_offs < pos
            k = tl.load(
                k_base + n_offs[:, None] * stride_ks + d_offs[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(mask, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
            p = tl.exp(qk - m_ij)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(
                v_base + n_offs[:, None] * stride_vs + d_offs[None, :],
                mask=mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_ij

        # Attend to current token at `pos` directly from registers (zero HBM re-read)
        qk_cur = tl.sum(k_new_bf.to(tl.float32) * q, axis=0)
        m_new = tl.maximum(m_i, qk_cur)
        alpha_cur = tl.exp(m_i - m_new)
        p_cur = tl.exp(qk_cur - m_new)
        l_i = l_i * alpha_cur + p_cur
        acc = acc * alpha_cur + p_cur * v_new_bf.to(tl.float32)

        out = (acc / l_i).to(tl.bfloat16)
        tl.store(out_ptr + b * stride_ob + h * stride_oh + d_offs, out)

    @torch.library.custom_op("autoresearch::gqa_flash_decode", mutates_args=("k_cache", "v_cache"))
    def gqa_flash_decode(
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Zero-expansion fused KV-write + GQA Flash-Decode over static KV cache `[B, H_kv, S, D]`.
        `q`: `(B, H_q, 1, D)`, `k_new/v_new`: `(B, H_kv, 1, D)` BF16; returns `(B, H_q, 1, D)` BF16.
        100% CUDA-Graph & torch.compile safe (mutates k_cache/v_cache in-place with zero Inductor copies).
        """
        B, H_q, _, D = q.shape
        H_kv = k_cache.size(1)
        q_c = q.squeeze(2).contiguous()
        kn_c = k_new.squeeze(2).contiguous()
        vn_c = v_new.squeeze(2).contiguous()
        out = torch.empty_like(q_c)
        grid = (B, H_q)
        _gqa_flash_decode_kernel[grid](
            q_c,
            kn_c,
            vn_c,
            k_cache,
            v_cache,
            out,
            pos_idx,
            q_c.stride(0),
            q_c.stride(1),
            kn_c.stride(0),
            kn_c.stride(1),
            vn_c.stride(0),
            vn_c.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            out.stride(0),
            out.stride(1),
            1.0 / math.sqrt(D),
            GQA_RATIO=H_q // H_kv,
            HEAD_DIM=D,
            BLOCK_N=64,
            num_warps=4,
        )
        return out.unsqueeze(2)

    @gqa_flash_decode.register_fake
    def _gqa_flash_decode_fake(
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty_like(q)

    _HAS_TRITON_DECODE = True
except Exception:
    _HAS_TRITON_DECODE = False


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split GPT-NeoX RoPE on x: (B, H, T, D), cos/sin: (1, 1, T, D/2)."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class BlockPrefixCache:
    """
    Chained-hash GPU KV prefix cache (vLLM/SGLang-style fixed-size blocks).

    Each block stores K and V for `block_size` consecutive tokens across all layers:
      k_blk, v_blk: shape `(n_layer, n_kv_head, block_size, head_dim)` in BF16.
    Keyed by `(parent_hash, tuple(block_tokens))` so any shared prefix across
    multi-turn chat, agentic tool calls, or GRPO rollouts hits in O(1) per block.
    """

    def __init__(
        self,
        n_layer: int,
        n_kv_head: int,
        head_dim: int,
        block_size: int = 16,
        max_blocks: int = 512,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.n_layer = n_layer
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.device = torch.device(device)
        self.dtype = dtype

        # Pre-allocated GPU block pool (avoids allocator fragmentation)
        self.k_pool = torch.empty(
            (max_blocks, n_layer, n_kv_head, block_size, head_dim),
            dtype=dtype,
            device=self.device,
        )
        self.v_pool = torch.empty(
            (max_blocks, n_layer, n_kv_head, block_size, head_dim),
            dtype=dtype,
            device=self.device,
        )
        self.free_slots: List[int] = list(range(max_blocks - 1, -1, -1))
        # key (bytes) -> slot_id (OrderedDict for O(1) LRU)
        self.table: OrderedDict[bytes, int] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _hash_block(parent_hash: bytes, block_tokens: Tuple[int, ...]) -> bytes:
        h = hashlib.blake2b(parent_hash, digest_size=16)
        h.update(bytes(f"{block_tokens}", "ascii"))
        return h.digest()

    def clear(self) -> None:
        self.table.clear()
        self.free_slots = list(range(self.max_blocks - 1, -1, -1))

    def match_prefix(self, token_ids: List[int]) -> Tuple[int, List[int]]:
        """
        Return `(matched_tokens, slot_ids)` for the longest cached block-aligned prefix.
        Always leaves at least 1 token unmatched so caller computes next-token logits.
        """
        max_matchable = max(0, len(token_ids) - 1)
        n_full = max_matchable // self.block_size
        slots: List[int] = []
        parent = b"\x00" * 16
        for b in range(n_full):
            lo = b * self.block_size
            blk_toks = tuple(token_ids[lo : lo + self.block_size])
            key = self._hash_block(parent, blk_toks)
            slot = self.table.get(key)
            if slot is None:
                self.misses += 1
                break
            self.table.move_to_end(key)
            slots.append(slot)
            parent = key
            self.hits += 1
        return len(slots) * self.block_size, slots

    def load_into_kv(
        self,
        slot_ids: List[int],
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        batch_idx: int = 0,
    ) -> None:
        """Copy matched prefix blocks into static KV buffers `k_cache/v_cache[:, batch_idx, :, :matched, :]`."""
        if not slot_ids:
            return
        idx = torch.tensor(slot_ids, dtype=torch.long, device=self.device)
        # Gather: (n_blk, L, H_kv, B_sz, D) -> (L, H_kv, n_blk * B_sz, D)
        n_blk = len(slot_ids)
        k_src = self.k_pool.index_select(0, idx).permute(1, 2, 0, 3, 4).reshape(
            self.n_layer, self.n_kv_head, n_blk * self.block_size, self.head_dim
        )
        v_src = self.v_pool.index_select(0, idx).permute(1, 2, 0, 3, 4).reshape(
            self.n_layer, self.n_kv_head, n_blk * self.block_size, self.head_dim
        )
        n_tok = n_blk * self.block_size
        k_cache[:, batch_idx, :, :n_tok, :].copy_(k_src)
        v_cache[:, batch_idx, :, :n_tok, :].copy_(v_src)

    def insert_sequence(
        self,
        token_ids: List[int],
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        batch_idx: int = 0,
        start_block: int = 0,
    ) -> int:
        """Insert all complete blocks from `token_ids` into the GPU prefix pool."""
        n_full = len(token_ids) // self.block_size
        parent = b"\x00" * 16
        inserted = 0
        for b in range(n_full):
            lo = b * self.block_size
            hi = lo + self.block_size
            blk_toks = tuple(token_ids[lo:hi])
            key = self._hash_block(parent, blk_toks)
            if b >= start_block:
                if key in self.table:
                    self.table.move_to_end(key)
                else:
                    if self.free_slots:
                        slot = self.free_slots.pop()
                    else:
                        _, slot = self.table.popitem(last=False)
                    self.k_pool[slot].copy_(k_cache[:, batch_idx, :, lo:hi, :])
                    self.v_pool[slot].copy_(v_cache[:, batch_idx, :, lo:hi, :])
                    self.table[key] = slot
                    inserted += 1
            parent = key
        return inserted

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "cached_blocks": len(self.table),
            "max_blocks": self.max_blocks,
            "cached_tokens": len(self.table) * self.block_size,
            "block_hits": self.hits,
            "block_misses": self.misses,
            "hit_rate_pct": round(100.0 * self.hits / max(total, 1), 1),
        }


class FastBlock(nn.Module):
    """Inference-optimized Transformer block with static KV-cache & Laminar RMSNorm."""

    def __init__(self, src_block: nn.Module, cfg: GPTConfig, layer_idx: int, use_laminar_rms: bool):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head if cfg.attn_type == "gqa" else cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.kv_dim = self.n_kv_head * self.head_dim
        self.n_embd = cfg.n_embd
        self.use_qk_norm = cfg.use_qk_norm
        self.is_relu2 = cfg.mlp_act == "relu2"
        self.use_laminar_rms = use_laminar_rms

        # Copy weights cleanly as plain BF16 nn.Parameters / buffers
        self.w_qkv = nn.Parameter(src_block.attn.c_attn.weight.detach().clone(), requires_grad=False)
        self.w_o = nn.Parameter(src_block.attn.c_proj.weight.detach().clone(), requires_grad=False)
        self.w_gate = (
            nn.Parameter(src_block.attn.c_gate.weight.detach().clone(), requires_grad=False)
            if src_block.attn.c_gate is not None
            else None
        )
        self.w_fc = nn.Parameter(src_block.mlp.c_fc.weight.detach().clone(), requires_grad=False)
        self.w_mlp_proj = nn.Parameter(src_block.mlp.c_proj.weight.detach().clone(), requires_grad=False)

        # Pre-compute Value-Residual sigmoid gate (1, n_kv_head, 1, 1)
        if getattr(src_block.attn, "v_lambda_logit", None) is not None:
            v_lam = torch.sigmoid(src_block.attn.v_lambda_logit.detach().float()).view(1, self.n_kv_head, 1, 1)
            self.register_buffer("v_lam", v_lam.to(self.w_qkv.dtype))
            self.register_buffer("v_one_minus_lam", (1.0 - v_lam).to(self.w_qkv.dtype))
        else:
            self.v_lam = None
            self.v_one_minus_lam = None

        # Pre-store BranchScale & x0-Skip scalars as 0-D tensors (CUDA-Graph safe)
        if getattr(src_block, "alpha_attn", None) is not None:
            self.register_buffer("alpha_attn", src_block.alpha_attn.detach().to(self.w_qkv.dtype))
            self.register_buffer("alpha_mlp", src_block.alpha_mlp.detach().to(self.w_qkv.dtype))
        else:
            self.alpha_attn = None
            self.alpha_mlp = None

        if getattr(src_block, "x0_lambda_r", None) is not None:
            self.register_buffer("x0_lambda_r", src_block.x0_lambda_r.detach().to(self.w_qkv.dtype))
            self.register_buffer("x0_lambda_0", src_block.x0_lambda_0.detach().to(self.w_qkv.dtype))
        else:
            self.x0_lambda_r = None
            self.x0_lambda_0 = None

        self.register_buffer("ones_d", torch.ones(self.n_embd, dtype=self.w_qkv.dtype))

    @torch.no_grad()
    def sync_from_block(self, src_block) -> None:
        """In-place GPU weight sync (preserves tensor addresses for CUDA Graph safety)."""
        dt = self.w_qkv.dtype
        self.w_qkv.copy_(src_block.attn.c_attn.weight.detach().to(dt))
        self.w_o.copy_(src_block.attn.c_proj.weight.detach().to(dt))
        if self.w_gate is not None and src_block.attn.c_gate is not None:
            self.w_gate.copy_(src_block.attn.c_gate.weight.detach().to(dt))
        self.w_fc.copy_(src_block.mlp.c_fc.weight.detach().to(dt))
        self.w_mlp_proj.copy_(src_block.mlp.c_proj.weight.detach().to(dt))
        if self.v_lam is not None and getattr(src_block.attn, "v_lambda_logit", None) is not None:
            v_lam = torch.sigmoid(src_block.attn.v_lambda_logit.detach().float()).view(1, self.n_kv_head, 1, 1)
            self.v_lam.copy_(v_lam.to(dt))
            self.v_one_minus_lam.copy_((1.0 - v_lam).to(dt))
        if self.alpha_attn is not None and getattr(src_block, "alpha_attn", None) is not None:
            self.alpha_attn.copy_(src_block.alpha_attn.detach().to(dt))
            self.alpha_mlp.copy_(src_block.alpha_mlp.detach().to(dt))
        if self.x0_lambda_r is not None and getattr(src_block, "x0_lambda_r", None) is not None:
            self.x0_lambda_r.copy_(src_block.x0_lambda_r.detach().to(dt))
            self.x0_lambda_0.copy_(src_block.x0_lambda_0.detach().to(dt))

    def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_laminar_rms and x.is_cuda and x.dtype == torch.bfloat16:
            return torch.ops.laminar.rms_norm_fwd(x, self.ones_d, 1e-6, False)
        return F.rms_norm(x, (x.size(-1),), eps=1e-6)

    def forward_prefill(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_layer: torch.Tensor,
        v_layer: torch.Tensor,
        start_pos: int,
        x0: Optional[torch.Tensor],
        v0: Optional[torch.Tensor],
        return_v: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prefill T >= 1 tokens into static KV cache slice `[start_pos : start_pos + T]`."""
        B, T, C = x.shape
        if self.x0_lambda_r is not None and x0 is not None:
            x = self.x0_lambda_r * x + self.x0_lambda_0 * x0

        h = self._rms_norm(x)
        qkv = F.linear(h, self.w_qkv)
        q, k, v = qkv.split([C, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = _apply_rope_single(q, cos, sin)
        k = _apply_rope_single(k, cos, sin)
        if self.use_qk_norm:
            q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
            k = F.rms_norm(k, (self.head_dim,), eps=1e-6)

        v_raw = v if return_v else None
        if self.v_lam is not None and v0 is not None:
            v = self.v_one_minus_lam * v + self.v_lam * v0

        end_pos = start_pos + T
        k_layer[:B, :, start_pos:end_pos, :].copy_(k)
        v_layer[:B, :, start_pos:end_pos, :].copy_(v)

        k_all = k_layer[:B, :, :end_pos, :]
        v_all = v_layer[:B, :, :end_pos, :]

        if start_pos == 0:
            y = F.scaled_dot_product_attention(
                q, k_all, v_all, is_causal=True, enable_gqa=(self.n_kv_head != self.n_head)
            )
        else:
            q_pos = torch.arange(start_pos, end_pos, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, end_pos, device=x.device).unsqueeze(0)
            mask = k_pos <= q_pos  # (T, end_pos)
            y = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=mask, is_causal=False, enable_gqa=(self.n_kv_head != self.n_head)
            )

        y = y.transpose(1, 2)  # (B, T, H, D)
        if self.w_gate is not None:
            gate = 2.0 * torch.sigmoid(F.linear(h, self.w_gate))
            y = y * gate.unsqueeze(-1)
        attn_out = F.linear(y.contiguous().view(B, T, C), self.w_o)

        if self.alpha_attn is not None:
            x = x + self.alpha_attn * attn_out
            h2 = self._rms_norm(x)
            mlp_h = F.linear(h2, self.w_fc)
            mlp_h = F.relu(mlp_h).square() if self.is_relu2 else F.gelu(mlp_h, approximate="tanh")
            x = x + self.alpha_mlp * F.linear(mlp_h, self.w_mlp_proj)
        else:
            x = x + attn_out
            h2 = self._rms_norm(x)
            mlp_h = F.linear(h2, self.w_fc)
            mlp_h = F.relu(mlp_h).square() if self.is_relu2 else F.gelu(mlp_h, approximate="tanh")
            x = x + F.linear(mlp_h, self.w_mlp_proj)
        return x, v_raw

    def forward_decode(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_layer: torch.Tensor,
        v_layer: torch.Tensor,
        pos_idx: torch.Tensor,
        attn_mask: torch.Tensor,
        x0: Optional[torch.Tensor],
        v0: Optional[torch.Tensor],
        return_v: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        CUDA-Graph-safe single-token decode (T=1, static shapes, 0 CPU syncs).
        `pos_idx`: shape `(1,)` int64 GPU tensor.
        `attn_mask`: shape `(1, 1, 1, seq_len)` bool tensor (`arange(seq_len) <= pos_idx`).
        """
        B, _, C = x.shape
        if self.x0_lambda_r is not None and x0 is not None:
            x = self.x0_lambda_r * x + self.x0_lambda_0 * x0

        h = self._rms_norm(x)
        qkv = F.linear(h, self.w_qkv)
        q, k, v = qkv.split([C, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, 1, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, 1, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, 1, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = _apply_rope_single(q, cos, sin)
        k = _apply_rope_single(k, cos, sin)
        if self.use_qk_norm:
            q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
            k = F.rms_norm(k, (self.head_dim,), eps=1e-6)

        v_raw = v if return_v else None
        if self.v_lam is not None and v0 is not None:
            v = self.v_one_minus_lam * v + self.v_lam * v0

        # Fused in-place KV write + zero-expansion GQA Flash-Decode (CUDA-Graph & compile safe)
        if _HAS_TRITON_DECODE and q.is_cuda and q.dtype == torch.bfloat16:
            y = gqa_flash_decode(q, k, v, k_layer, v_layer, pos_idx)
        else:
            k_layer.index_copy_(2, pos_idx, k)
            v_layer.index_copy_(2, pos_idx, v)
            y = F.scaled_dot_product_attention(
                q,
                k_layer,
                v_layer,
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=(self.n_kv_head != self.n_head),
            )
        y = y.transpose(1, 2)  # (B, 1, H, D)
        if self.w_gate is not None:
            gate = 2.0 * torch.sigmoid(F.linear(h, self.w_gate))
            y = y * gate.unsqueeze(-1)
        attn_out = F.linear(y.contiguous().view(B, 1, C), self.w_o)

        if self.alpha_attn is not None:
            x = x + self.alpha_attn * attn_out
            h2 = self._rms_norm(x)
            mlp_h = F.linear(h2, self.w_fc)
            mlp_h = F.relu(mlp_h).square() if self.is_relu2 else F.gelu(mlp_h, approximate="tanh")
            x = x + self.alpha_mlp * F.linear(mlp_h, self.w_mlp_proj)
        else:
            x = x + attn_out
            h2 = self._rms_norm(x)
            mlp_h = F.linear(h2, self.w_fc)
            mlp_h = F.relu(mlp_h).square() if self.is_relu2 else F.gelu(mlp_h, approximate="tanh")
            x = x + F.linear(mlp_h, self.w_mlp_proj)
        return x, v_raw


class FastDecodeModel(nn.Module):
    """Full 24-layer decode & prefill module optimized for Laminar + CUDA Graphs."""

    def __init__(self, src: GPT, use_laminar_rms: bool):
        super().__init__()
        self.cfg = src.cfg
        self.n_layer = src.cfg.n_layer
        self.n_kv_head = src.cfg.n_kv_head if src.cfg.attn_type == "gqa" else src.cfg.n_head
        self.head_dim = src.cfg.n_embd // src.cfg.n_head
        self.seq_len = src.cfg.seq_len
        self.use_laminar_rms = use_laminar_rms

        self.wte = nn.Parameter(src.wte.weight.detach().clone(), requires_grad=False)
        self.lm_head_w = self.wte if src.cfg.tie_weights else nn.Parameter(
            src.lm_head.weight.detach().clone(), requires_grad=False
        )
        self.logit_scale = (
            nn.Parameter(src.logit_scale.detach().clone(), requires_grad=False)
            if getattr(src, "logit_scale", None) is not None
            else None
        )
        self.blocks = nn.ModuleList(
            [FastBlock(blk, src.cfg, i, use_laminar_rms=use_laminar_rms) for i, blk in enumerate(src.blocks)]
        )
        self.register_buffer("ones_d", torch.ones(src.cfg.n_embd, dtype=self.wte.dtype))
        self.register_buffer("seq_arange", torch.arange(self.seq_len, dtype=torch.long).view(1, 1, 1, self.seq_len))

        # Precompute half-split RoPE tables (seq_len, half) -> (1, 1, seq_len, half)
        half = self.head_dim // 2
        inv_freq = 1.0 / (src.cfg.rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(self.seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().to(self.wte.dtype).view(1, 1, self.seq_len, half))
        self.register_buffer("rope_sin", freqs.sin().to(self.wte.dtype).view(1, 1, self.seq_len, half))

    @torch.no_grad()
    def sync_from_gpt(self, src: GPT) -> None:
        """In-place GPU weight sync from a live training GPT instance (CUDA-Graph safe)."""
        dt = self.wte.dtype
        self.wte.copy_(src.wte.weight.detach().to(dt))
        if not self.cfg.tie_weights:
            self.lm_head_w.copy_(src.lm_head.weight.detach().to(dt))
        if self.logit_scale is not None and getattr(src, "logit_scale", None) is not None:
            self.logit_scale.copy_(src.logit_scale.detach().to(dt))
        for dst_blk, src_blk in zip(self.blocks, src.blocks):
            dst_blk.sync_from_block(src_blk)

    def _final_rms(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_laminar_rms and x.is_cuda and x.dtype == torch.bfloat16:
            return torch.ops.laminar.rms_norm_fwd(x, self.ones_d, 1e-6, False)
        return F.rms_norm(x, (x.size(-1),), eps=1e-6)

    def prefill(
        self,
        tokens: torch.Tensor,
        start_pos: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill `(B, T)` tokens starting at `start_pos`. Returns last-token logits `(B, V)`."""
        T = tokens.size(1)
        x = F.embedding(tokens, self.wte)
        x0 = x if self.cfg.use_x0_skip else None
        v0: Optional[torch.Tensor] = None
        cos = self.rope_cos[:, :, start_pos : start_pos + T, :]
        sin = self.rope_sin[:, :, start_pos : start_pos + T, :]
        for i, blk in enumerate(self.blocks):
            ret_v = self.cfg.use_value_residual and i == 0
            x, v_out = blk.forward_prefill(x, cos, sin, k_cache[i], v_cache[i], start_pos, x0, v0, ret_v)
            if ret_v:
                v0 = v_out
        last = self._final_rms(x[:, -1:, :])
        logits = F.linear(last, self.lm_head_w).squeeze(1)
        if self.logit_scale is not None:
            logits = logits * self.logit_scale.to(logits.dtype)
        return logits

    def decode_step(
        self,
        token: torch.Tensor,
        pos_idx: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """
        Single-token decode step `(B, 1)` at `pos_idx` `(1,)`.
        100% static shapes & CUDA-Graph capturable. Returns logits `(B, V)`.
        """
        x = F.embedding(token, self.wte)
        x0 = x if self.cfg.use_x0_skip else None
        v0: Optional[torch.Tensor] = None
        cos = self.rope_cos.index_select(2, pos_idx)
        sin = self.rope_sin.index_select(2, pos_idx)
        attn_mask = self.seq_arange <= pos_idx.view(1, 1, 1, 1)
        for i, blk in enumerate(self.blocks):
            ret_v = self.cfg.use_value_residual and i == 0
            x, v_out = blk.forward_decode(x, cos, sin, k_cache[i], v_cache[i], pos_idx, attn_mask, x0, v0, ret_v)
            if ret_v:
                v0 = v_out
        last = self._final_rms(x)
        logits = F.linear(last, self.lm_head_w).squeeze(1)
        if self.logit_scale is not None:
            logits = logits * self.logit_scale.to(logits.dtype)
        return logits


@dataclass
class _CapturedBatch:
    batch_size: int
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    token_buf: torch.Tensor
    pos_buf: torch.Tensor
    logits_buf: torch.Tensor
    graph: Optional[torch.cuda.CUDAGraph]
    decode_fn: object


class LaminarInferenceEngine:
    """
    Production-grade inference engine for Autoresearch Lab:
      - Laminar BF16 RMSNorm + `laminar-inductor` compiled decode step
      - Full-step CUDA Graph capture per batch size (B=1 chat, B=8/16/32 GRPO rollouts)
      - 16-token chained-hash GPU BlockPrefixCache (multi-turn + GRPO shared prompt KV)
    """

    def __init__(
        self,
        ckpt_dir: str,
        device: str = "cuda",
        use_laminar: bool = True,
        use_cuda_graph: bool = True,
        use_compile: bool = True,
        prefix_cache_blocks: int = 512,
        block_size: int = 16,
        quant: str = "bf16",
        use_fused_decode: bool = True,
    ):
        t0 = time.perf_counter()
        self.ckpt_dir = ckpt_dir
        self.quant = quant.strip().lower()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_cuda = self.device.type == "cuda"
        if self.use_cuda:
            torch.set_float32_matmul_precision("high")
        self.dtype = torch.bfloat16 if self.use_cuda else torch.float32

        # Register Laminar backend & BF16 RMSNorm custom op when on CUDA
        self.laminar_active = False
        self.laminar_lib = ""
        self._lam_mod = None
        if use_laminar and self.use_cuda:
            try:
                from laminar_backend import configure_laminar_ops, import_laminar, register_laminar_torch_backend

                reg = register_laminar_torch_backend()
                configure_laminar_ops(use_ce=False, use_fa2=False, use_rmsnorm=True)
                lam = import_laminar()
                lam.torch_backend._ensure_torch_ops_registered()
                self._lam_mod = lam
                self.laminar_active = True
                self.laminar_lib = str(reg["info"].get("runtime_lib", "laminar"))
            except Exception as exc:
                print(f"[warn] Laminar unavailable ({exc}); falling back to PyTorch Inductor", flush=True)

        # Load checkpoint weights & tokenizer
        src_model, _ = load_checkpoint(ckpt_dir, device=self.device)
        src_model.eval()
        if self.use_cuda:
            src_model = src_model.to(dtype=self.dtype)
        self.cfg = src_model.cfg
        self.model = FastDecodeModel(src_model, use_laminar_rms=False).to(
            device=self.device, dtype=self.dtype
        )
        del src_model
        if self.use_cuda:
            torch.cuda.empty_cache()

        # Build zero-alloc Laminar FusedDecodePlan (Blackwell PDL + Split-KV/32w GQA + Skinny TC GEMM)
        self.fused_plan = None
        mlp_hidden = int(self.model.blocks[0].w_fc.shape[0])
        if (
            use_fused_decode
            and self.laminar_active
            and self._lam_mod is not None
            and hasattr(self._lam_mod, "FusedDecodePlan")
            and self.cfg.n_embd % 256 == 0
            and mlp_hidden % 256 == 0
            and self.model.head_dim in (64, 128)
            and self.cfg.mlp_act in ("relu2", "silu", "gelu", "none")
        ):
            try:
                self.fused_plan = self._lam_mod.FusedDecodePlan.from_module(self.model, quant=self.quant)
            except Exception as exc:
                print(f"[warn] Laminar FusedDecodePlan unavailable ({exc}); falling back to Inductor", flush=True)

        tok_dir = ckpt_dir if os.path.exists(os.path.join(ckpt_dir, "tokenizer.tiktoken")) else TOKENIZER_DIR
        self.tok = MultiDomainTokenizer.from_directory(tok_dir)

        self.use_cuda_graph = use_cuda_graph and self.use_cuda
        self.use_compile = use_compile and self.use_cuda and (self.fused_plan is None)
        if self.fused_plan is not None:
            self.compile_backend = f"laminar-fused-{self.quant}"
        else:
            self.compile_backend = "laminar-inductor" if self.laminar_active else "inductor"

        self.prefix_cache = BlockPrefixCache(
            n_layer=self.cfg.n_layer,
            n_kv_head=self.model.n_kv_head,
            head_dim=self.model.head_dim,
            block_size=block_size,
            max_blocks=prefix_cache_blocks,
            device=self.device,
            dtype=self.dtype,
        )
        self._slots: Dict[int, _CapturedBatch] = {}
        # Warm B=1 decode graph + masked prefix-hit prefill once so first interactive turns have 0 JIT lag
        slot1 = self._get_slot(1)
        if self.use_cuda:
            with torch.no_grad():
                dummy = torch.zeros((1, 4), dtype=torch.long, device=self.device)
                self.model.prefill(dummy, 0, slot1.k_cache, slot1.v_cache)
                self.model.prefill(dummy, 4, slot1.k_cache, slot1.v_cache)
            torch.cuda.synchronize()
        self.load_ms = round((time.perf_counter() - t0) * 1e3, 1)

    @torch.no_grad()
    def sync_weights_from(self, src: GPT) -> None:
        """Hot-sync policy weights from a live GPT into CUDA-Graph buffers & clear stale KV prefix blocks."""
        self.model.sync_from_gpt(src)
        if self.fused_plan is not None and self._lam_mod is not None:
            self.fused_plan = self._lam_mod.FusedDecodePlan.from_module(self.model, quant=self.quant)
            self._slots.clear()
        self.prefix_cache.clear()

    def _get_slot(self, batch_size: int) -> _CapturedBatch:
        if batch_size in self._slots:
            return self._slots[batch_size]

        L = self.cfg.n_layer
        H_kv = self.model.n_kv_head
        S = self.cfg.seq_len
        D = self.model.head_dim
        k_cache = torch.zeros((L, batch_size, H_kv, S, D), dtype=self.dtype, device=self.device)
        v_cache = torch.zeros((L, batch_size, H_kv, S, D), dtype=self.dtype, device=self.device)
        token_buf = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)

        if self.fused_plan is not None:
            plan = self.fused_plan

            def raw_step(tok_t: torch.Tensor, p_t: torch.Tensor) -> torch.Tensor:
                return plan.decode_step_op(tok_t, p_t, k_cache, v_cache)
        else:
            def raw_step(tok_t: torch.Tensor, p_t: torch.Tensor) -> torch.Tensor:
                return self.model.decode_step(tok_t, p_t, k_cache, v_cache)

        decode_fn = (
            torch.compile(raw_step, backend=self.compile_backend, fullgraph=False)
            if self.use_compile
            else raw_step
        )

        # Warmup runs (compiles Triton/Laminar kernels outside CUDA graph capture)
        with torch.no_grad():
            for _ in range(3):
                logits_buf = decode_fn(token_buf, pos_buf)
        if self.use_cuda:
            torch.cuda.synchronize()

        graph = None
        if self.use_cuda_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph):
                logits_buf = decode_fn(token_buf, pos_buf)
            torch.cuda.synchronize()

        slot = _CapturedBatch(
            batch_size=batch_size,
            k_cache=k_cache,
            v_cache=v_cache,
            token_buf=token_buf,
            pos_buf=pos_buf,
            logits_buf=logits_buf,
            graph=graph,
            decode_fn=decode_fn,
        )
        self._slots[batch_size] = slot
        return slot

    def _run_decode_step(self, slot: _CapturedBatch, next_tokens: torch.Tensor, pos: int) -> torch.Tensor:
        slot.token_buf.copy_(next_tokens)
        slot.pos_buf.fill_(pos)
        if slot.graph is not None:
            slot.graph.replay()
            return slot.logits_buf
        with torch.no_grad():
            return slot.decode_fn(slot.token_buf, slot.pos_buf)

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
        """Vectorized GPU sampling on `(B, V)` -> `(B, 1)` int64."""
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        l = logits.float() / temperature
        if top_k > 0 and top_k < l.size(-1):
            v, _ = torch.topk(l, top_k, dim=-1)
            l = l.masked_fill(l < v[:, -1:], float("-inf"))
        probs = F.softmax(l, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def stream_generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        stop_ids: Optional[set[int]] = None,
    ) -> Iterator[dict]:
        """
        Single-stream (B=1) prefix-cached prefill + CUDA-Graph Laminar decode.
        Yields `{"type": "token", ...}` and final `{"type": "done", ...}` with exact stats.
        """
        slot = self._get_slot(1)
        seq_len = self.cfg.seq_len
        if len(prompt_ids) >= seq_len:
            prompt_ids = prompt_ids[-(seq_len - 1) :]

        # 1. Prefix-cache lookup + incremental delta prefill
        t_pre = time.perf_counter()
        matched_tok, matched_slots = self.prefix_cache.match_prefix(prompt_ids)
        if matched_slots:
            self.prefix_cache.load_into_kv(matched_slots, slot.k_cache, slot.v_cache, batch_idx=0)

        delta_ids = prompt_ids[matched_tok:]
        delta_t = torch.tensor([delta_ids], dtype=torch.long, device=self.device)
        logits = self.model.prefill(delta_t, matched_tok, slot.k_cache, slot.v_cache)
        if self.use_cuda:
            torch.cuda.synchronize()
        prefill_ms = round((time.perf_counter() - t_pre) * 1e3, 2)

        # Insert newly computed prompt blocks into the prefix cache
        self.prefix_cache.insert_sequence(
            prompt_ids, slot.k_cache, slot.v_cache, batch_idx=0, start_block=len(matched_slots)
        )

        # 2. CUDA-Graph single-stream decode loop
        stop_set = stop_ids if stop_ids is not None else {self.tok.turn_end_id, self.tok.eos_id, self.tok.bos_id}
        full_ids = list(prompt_ids)
        pos = len(prompt_ids)
        generated = 0
        t_dec = time.perf_counter()
        next_tok_t = self._sample(logits, temperature, top_k)

        for _ in range(max_new_tokens):
            tok_id = int(next_tok_t.item())
            if tok_id in stop_set:
                if tok_id == self.tok.turn_end_id and pos < seq_len:
                    self._run_decode_step(slot, next_tok_t, pos)
                    full_ids.append(tok_id)
                    pos += 1
                break
            full_ids.append(tok_id)
            generated += 1
            yield {"type": "token", "id": tok_id, "text": self.tok.decode([tok_id])}
            if pos >= seq_len:
                break
            logits = self._run_decode_step(slot, next_tok_t, pos)
            pos += 1
            next_tok_t = self._sample(logits, temperature, top_k)

        if self.use_cuda:
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec

        # Cache completed blocks from the generated turn too (for next multi-turn follow-up!)
        self.prefix_cache.insert_sequence(
            full_ids, slot.k_cache, slot.v_cache, batch_idx=0, start_block=len(prompt_ids) // self.prefix_cache.block_size
        )

        yield {
            "type": "done",
            "prompt_tok": len(prompt_ids),
            "prefix_cached_tok": matched_tok,
            "prefill_delta_tok": len(delta_ids),
            "prefill_ms": prefill_ms,
            "decode_tok": generated,
            "decode_ms": round(dec_s * 1e3, 2),
            "tok_per_s": round(generated / max(dec_s, 1e-6), 1),
            "ctx_pos": pos,
            "ctx_max": seq_len,
            "full_ids": full_ids,
            "prefix_cache": self.prefix_cache.stats(),
        }

    @torch.no_grad()
    def generate_rollouts(
        self,
        prompt_ids: List[int],
        n_rollouts: int = 16,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        stop_ids: Optional[set[int]] = None,
    ) -> dict:
        """
        GRPO / RLVR batched rollout generator:
          - Prefills the shared prompt ONCE (with prefix cache hit if repeated).
          - Broadcasts prompt KV across `n_rollouts` slots on GPU.
          - Runs parallel CUDA-Graph decode across all `n_rollouts` simultaneously.
        """
        slot = self._get_slot(n_rollouts)
        seq_len = self.cfg.seq_len
        if len(prompt_ids) >= seq_len - 1:
            prompt_ids = prompt_ids[-(seq_len - 2) :]

        t_pre = time.perf_counter()
        matched_tok, matched_slots = self.prefix_cache.match_prefix(prompt_ids)
        if matched_slots:
            self.prefix_cache.load_into_kv(matched_slots, slot.k_cache, slot.v_cache, batch_idx=0)
        delta_ids = prompt_ids[matched_tok:]
        delta_t = torch.tensor([delta_ids], dtype=torch.long, device=self.device)
        # Prefill B=1 into batch slot 0, then broadcast KV[:, 0] -> KV[:, 1:G]
        logits_0 = self.model.prefill(delta_t, matched_tok, slot.k_cache[:, :1], slot.v_cache[:, :1])
        p_len = len(prompt_ids)
        if n_rollouts > 1:
            slot.k_cache[:, 1:n_rollouts, :, :p_len, :].copy_(slot.k_cache[:, :1, :, :p_len, :])
            slot.v_cache[:, 1:n_rollouts, :, :p_len, :].copy_(slot.v_cache[:, :1, :, :p_len, :])
        self.prefix_cache.insert_sequence(
            prompt_ids, slot.k_cache, slot.v_cache, batch_idx=0, start_block=len(matched_slots)
        )
        if self.use_cuda:
            torch.cuda.synchronize()
        prefill_ms = round((time.perf_counter() - t_pre) * 1e3, 2)

        stop_set = stop_ids if stop_ids is not None else {self.tok.turn_end_id, self.tok.eos_id, self.tok.bos_id}
        logits = logits_0.expand(n_rollouts, -1)
        finished = [False] * n_rollouts
        out_ids: List[List[int]] = [[] for _ in range(n_rollouts)]
        pos = p_len
        t_dec = time.perf_counter()
        next_tok_t = self._sample(logits, temperature, top_k)

        total_gen = 0
        for _ in range(max_new_tokens):
            toks_cpu = next_tok_t.squeeze(1).tolist()
            all_done = True
            for b, tid in enumerate(toks_cpu):
                if not finished[b]:
                    if tid in stop_set:
                        finished[b] = True
                    else:
                        out_ids[b].append(tid)
                        total_gen += 1
                        all_done = False
            if all_done or pos >= seq_len:
                break
            logits = self._run_decode_step(slot, next_tok_t, pos)
            pos += 1
            next_tok_t = self._sample(logits, temperature, top_k)

        if self.use_cuda:
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec
        return {
            "n_rollouts": n_rollouts,
            "prompt_tok": p_len,
            "prefix_cached_tok": matched_tok,
            "prefill_ms": prefill_ms,
            "total_gen_tok": total_gen,
            "decode_ms": round(dec_s * 1e3, 2),
            "agg_tok_per_s": round(total_gen / max(dec_s, 1e-6), 1),
            "per_stream_tok_per_s": round((total_gen / max(n_rollouts, 1)) / max(dec_s, 1e-6), 1),
            "completion_ids": out_ids,
            "completions": [self.tok.decode(ids) for ids in out_ids],
        }


def run_benchmark(ckpt_dir: str, quant: str = "bf16", use_fused_decode: bool = True) -> None:
    print(f"=== Laminar Inference Engine Benchmark: {ckpt_dir} (quant={quant}, fused_decode={use_fused_decode}) ===", flush=True)
    engine = LaminarInferenceEngine(
        ckpt_dir=ckpt_dir,
        use_laminar=True,
        use_cuda_graph=True,
        use_compile=True,
        quant=quant,
        use_fused_decode=use_fused_decode,
    )
    print(
        f"Engine ready in {engine.load_ms}ms | laminar={engine.laminar_active} "
        f"| backend={engine.compile_backend} | cuda_graph={engine.use_cuda_graph}",
        flush=True,
    )

    # 1. Numerical parity check (prefill + Laminar decode step vs reference model.py)
    ref_model, _ = load_checkpoint(ckpt_dir, device=engine.device)
    ref_model.eval()
    ref_model.cfg.use_doc_mask = False
    ref_model = ref_model.to(dtype=engine.dtype)
    test_prompt = (
        [engine.tok.bos_id, engine.tok.user_id]
        + engine.tok.encode("Write a short Python function to check if a string is a palindrome.")
        + [engine.tok.turn_end_id, engine.tok.assistant_id]
    )
    with torch.no_grad():
        ref_logits = ref_model(torch.tensor([test_prompt], dtype=torch.long, device=engine.device))[0, -1, :].float()
    slot1 = engine._get_slot(1)
    with torch.no_grad():
        fast_logits = engine.model.prefill(
            torch.tensor([test_prompt], dtype=torch.long, device=engine.device), 0, slot1.k_cache, slot1.v_cache
        )[0].float()
        next_t = fast_logits.argmax().view(1, 1)
        dec_logits = engine._run_decode_step(slot1, next_t, len(test_prompt))[0].float()
        ref_logits2 = ref_model(
            torch.tensor([test_prompt + [int(next_t.item())]], dtype=torch.long, device=engine.device)
        )[0, -1, :].float()
    max_diff = (ref_logits - fast_logits).abs().max().item()
    top1_match = int(ref_logits.argmax().item()) == int(fast_logits.argmax().item())
    dec_diff = (ref_logits2 - dec_logits).abs().max().item()
    dec_top1 = int(ref_logits2.argmax().item()) == int(dec_logits.argmax().item())
    dec_kl = F.kl_div(F.log_softmax(dec_logits, dim=-1), F.softmax(ref_logits2, dim=-1), reduction="sum").item()
    del ref_model
    torch.cuda.empty_cache()
    print(
        f"[parity] prefill max_diff={max_diff:.4f} top1={top1_match} | "
        f"decode_step max_diff={dec_diff:.4f} top1={dec_top1} KL={dec_kl:.6f}",
        flush=True,
    )

    # 1b. Pure CUDA-Graph MBU measurement at ctx=256 (B=1, 16, 32)
    if engine.use_cuda_graph:
        spec_bw = 1792.0
        memcpy_bw = 1518.5
        active_w_bytes = (
            engine.fused_plan.active_weight_bytes
            if engine.fused_plan is not None
            else 451_502_080 * 2
        )
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        for B in (1, 16, 32):
            sl = engine._get_slot(B)
            sl.token_buf.fill_(100)
            sl.pos_buf.fill_(255)
            for _ in range(15):
                sl.graph.replay()
            torch.cuda.synchronize()
            iters = 100
            s_ev.record()
            for _ in range(iters):
                sl.graph.replay()
            e_ev.record()
            torch.cuda.synchronize()
            ms = s_ev.elapsed_time(e_ev) / iters
            kv_bytes = B * engine.cfg.n_layer * 2 * engine.model.n_kv_head * 256 * engine.model.head_dim * 2
            tot_bytes = active_w_bytes + kv_bytes
            gb_s = tot_bytes / (ms * 1e-3) / 1e9
            tok_s = B / (ms * 1e-3)
            print(
                f"[Graph B={B:2d} ctx=256] {ms:.4f} ms/step | {tok_s:8.1f} agg tok/s ({tok_s/B:6.1f}/stream) | "
                f"{tot_bytes/1e6:5.1f} MB/step | {gb_s:6.1f} GB/s | "
                f"{100*gb_s/spec_bw:5.1f}% of 1792 spec | {100*gb_s/memcpy_bw:5.1f}% of memcpy",
                flush=True,
            )

    # 2. Single-stream B=1 cold vs warm prefix-cached multi-turn benchmark
    sys_msg = (
        "You are an expert systems and machine learning assistant. Answer clearly, "
        "concisely, and accurately with working code examples whenever appropriate. " * 6
    )
    turn1 = (
        [engine.tok.bos_id, engine.tok.system_id]
        + engine.tok.encode(sys_msg.strip())
        + [engine.tok.turn_end_id, engine.tok.user_id]
        + engine.tok.encode("Write a short Python function to check if a string is a palindrome.")
        + [engine.tok.turn_end_id, engine.tok.assistant_id]
    )
    ev1 = None
    out1 = []
    for ev in engine.stream_generate(turn1, max_new_tokens=128, temperature=0.0):
        if ev["type"] == "token":
            out1.append(ev["text"])
        elif ev["type"] == "done":
            ev1 = ev
    print(
        f"[B=1 Turn 1 (cold)] prompt={ev1['prompt_tok']} tok (cached={ev1['prefix_cached_tok']}) | "
        f"prefill={ev1['prefill_ms']}ms | decode={ev1['decode_tok']} tok @ {ev1['tok_per_s']} tok/s",
        flush=True,
    )

    turn2 = (
        ev1["full_ids"]
        + [engine.tok.user_id]
        + engine.tok.encode("Now make it also return the cleaned string.")
        + [engine.tok.turn_end_id, engine.tok.assistant_id]
    )
    ev2 = None
    for ev in engine.stream_generate(turn2, max_new_tokens=128, temperature=0.0):
        if ev["type"] == "done":
            ev2 = ev
    print(
        f"[B=1 Turn 2 (prefix hit)] prompt={ev2['prompt_tok']} tok (cached={ev2['prefix_cached_tok']}, "
        f"delta={ev2['prefill_delta_tok']}) | prefill={ev2['prefill_ms']}ms | "
        f"decode={ev2['decode_tok']} tok @ {ev2['tok_per_s']} tok/s",
        flush=True,
    )

    # 3. Batched GRPO rollout benchmarks (G=8, 16, 32)
    for G in (8, 16, 32):
        r = engine.generate_rollouts(turn1, n_rollouts=G, max_new_tokens=128, temperature=0.8, top_k=40)
        print(
            f"[GRPO G={G:2d}] prompt={r['prompt_tok']} (cached={r['prefix_cached_tok']}) | "
            f"prefill={r['prefill_ms']}ms | {r['total_gen_tok']} tok in {r['decode_ms']}ms "
            f"=> {r['agg_tok_per_s']:.1f} agg tok/s ({r['per_stream_tok_per_s']:.1f} tok/s/stream)",
            flush=True,
        )
    print(f"[prefix-cache stats] {engine.prefix_cache.stats()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Laminar Inference Engine Benchmark")
    p.add_argument("--ckpt", type=str, default="runs/v33_460m_vrx0_muonh_jepa_final_sft")
    p.add_argument("--quant", type=str, default="bf16", choices=["bf16", "mxfp8", "nvfp4"])
    p.add_argument("--no-fused-decode", "--no-v33-plan", dest="no_fused_decode", action="store_true")
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    run_benchmark(args.ckpt, quant=args.quant, use_fused_decode=not args.no_fused_decode)
