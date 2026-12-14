"""
Clean, modular Blackwell (sm_120) Triton kernels for fast GPT pretraining:

  1. MXFP8Linear:
       Drop-in nn.Linear replacement using 1x32 E8M0 blockwise FP8 (OCP MXFP8)
       with fused Triton quant / dual-quant + torch._scaled_mm.
       Falls back cleanly to standard F.linear on CPU or incompatible shapes.

  2. fused_linear_cross_entropy:
       Liger-style chunked linear + in-place Triton cross-entropy.
       Never materializes the full (B*T, vocab_size) fp32 logits tensor
       (cuts 4.3 GB -> ~256 MB peak VRAM at 32K vocab) while computing exact
       float32 log-sum-exp loss & gradients in a single chunked pass.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# MXFP8 Weight Quantization Cache (shared across grad_accum micro-batches)
# ----------------------------------------------------------------------

_WEIGHT_CACHE_ACTIVE: bool = False
_WEIGHT_CACHE: dict[int, tuple[int, tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ADA_WEIGHT_CACHE: dict[int, tuple[int, tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def clear_mxfp8_weight_cache() -> None:
    """Release all cached quantized FP8 weights (Blackwell MXFP8 & Ada FP8)."""
    _WEIGHT_CACHE.clear()
    _ADA_WEIGHT_CACHE.clear()


@contextmanager
def mxfp8_weight_cache(enabled: bool = True):
    """Cache FP8 dual-quantized weights across gradient accumulation micro-batches."""
    global _WEIGHT_CACHE_ACTIVE
    if not enabled:
        yield
        return
    prev = _WEIGHT_CACHE_ACTIVE
    _WEIGHT_CACHE_ACTIVE = True
    try:
        yield
    finally:
        _WEIGHT_CACHE_ACTIVE = prev
        if not prev:
            _WEIGHT_CACHE.clear()
            _ADA_WEIGHT_CACHE.clear()

try:
    import triton
    import triton.language as tl

    # ------------------------------------------------------------------
    # 1. Blackwell MXFP8 (1x32 E8M0) Triton Quantization Kernels
    # ------------------------------------------------------------------

    @triton.jit
    def _mxfp8_quant_32x128_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        num_k_tiles,
    ):
        pid_m32 = tl.program_id(0)
        pid_k = tl.program_id(1)
        rm = pid_m32 * 32 + tl.arange(0, 32)
        rk = pid_k * 128 + tl.arange(0, 128)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        x_bf = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk, mask=mask, other=0.0)
        x = tl.reshape(x_bf.to(tl.float32), (32, 4, 32))
        amax = tl.max(tl.abs(x), axis=2)

        raw = amax * (1.0 / 448.0)
        raw_i = raw.to(tl.int32, bitcast=True)
        exp = ((raw_i + 0x007FFFFF) & 0x7F800000) >> 23
        exp = tl.where(raw <= 1.17549435e-38, 1, tl.minimum(exp, 254))
        inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)

        q = tl.reshape(tl.clamp(x * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (32, 128))
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        # Write cuBLAS 128x4 swizzled E8M0 scale layout
        tile_m = pid_m32 >> 2
        sub_m4 = pid_m32 & 3
        kb_valid = (pid_k * 128 + tl.arange(0, 4) * 32)[None, :] < K
        s_u8 = tl.where((rm[:, None] < M) & kb_valid, exp.to(tl.uint8), 127)
        base = (tile_m * num_k_tiles + pid_k) * 512 + sub_m4 * 4
        s_off = base + tl.arange(0, 32)[:, None] * 16 + tl.arange(0, 4)[None, :]
        tl.store(s_ptr + s_off, s_u8)

    @triton.jit
    def _mxfp8_dual_64x64_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        qt_ptr,
        st_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_qtk,
        stride_qtm,
        num_k_tiles,
        num_m_tiles,
    ):
        """Quantize X and X^T simultaneously into MXFP8 + swizzled E8M0 scales in one read."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        x_bf = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk, mask=mask, other=0.0)

        # Row-wise 1x32 quant (for X)
        x = tl.reshape(x_bf.to(tl.float32), (64, 2, 32))
        amax = tl.max(tl.abs(x), axis=2)
        raw = amax * (1.0 / 448.0)
        raw_i = raw.to(tl.int32, bitcast=True)
        exp = ((raw_i + 0x007FFFFF) & 0x7F800000) >> 23
        exp = tl.where(raw <= 1.17549435e-38, 1, tl.minimum(exp, 254))
        inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(tl.clamp(x * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (64, 64))
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        tile_m = pid_m64 >> 1
        half_m = pid_m64 & 1
        tile_k = pid_k64 >> 1
        half_k = pid_k64 & 1
        r_idx = tl.arange(0, 64)
        kb_valid = (pid_k64 * 64 + tl.arange(0, 2) * 32)[None, :] < K
        s_u8 = tl.where((rm[:, None] < M) & kb_valid, exp.to(tl.uint8), 127)
        sub_m4 = half_m * 2 + (r_idx >> 5)
        sub_m32 = r_idx & 31
        sub_k4 = half_k * 2 + tl.arange(0, 2)
        s_off = (tile_m * num_k_tiles + tile_k) * 512 + sub_m32[:, None] * 16 + sub_m4[:, None] * 4 + sub_k4[None, :]
        tl.store(s_ptr + s_off, s_u8)

        # Transposed 1x32 quant (for X^T)
        xt_bf = tl.trans(x_bf)
        xt = tl.reshape(xt_bf.to(tl.float32), (64, 2, 32))
        amax_t = tl.max(tl.abs(xt), axis=2)
        raw_t = amax_t * (1.0 / 448.0)
        raw_ti = raw_t.to(tl.int32, bitcast=True)
        exp_t = ((raw_ti + 0x007FFFFF) & 0x7F800000) >> 23
        exp_t = tl.where(raw_t <= 1.17549435e-38, 1, tl.minimum(exp_t, 254))
        inv_scale_t = ((254 - exp_t) << 23).to(tl.float32, bitcast=True)
        qt = tl.reshape(tl.clamp(xt * inv_scale_t[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (64, 64))
        mask_t = (rk[:, None] < K) & (rm[None, :] < M)
        tl.store(qt_ptr + rk[:, None] * stride_qtk + rm[None, :] * stride_qtm, qt, mask=mask_t)

        mb_valid = (pid_m64 * 64 + tl.arange(0, 2) * 32)[None, :] < M
        st_u8 = tl.where((rk[:, None] < K) & mb_valid, exp_t.to(tl.uint8), 127)
        sub_k_m4 = half_k * 2 + (r_idx >> 5)
        sub_k_m32 = r_idx & 31
        sub_m_k4 = half_m * 2 + tl.arange(0, 2)
        st_off = (tile_k * num_m_tiles + tile_m) * 512 + sub_k_m32[:, None] * 16 + sub_k_m4[:, None] * 4 + sub_m_k4[None, :]
        tl.store(st_ptr + st_off, st_u8)

    @triton.jit
    def _mxfp8_relu2_bwd_dual_64x64_kernel(
        d_act_ptr,
        h_ptr,
        q_ptr,
        s_ptr,
        qt_ptr,
        st_ptr,
        M,
        K,
        stride_dm,
        stride_dk,
        stride_hm,
        stride_hk,
        stride_qm,
        stride_qk,
        stride_qtk,
        stride_qtm,
        num_k_tiles,
        num_m_tiles,
    ):
        """Fused ReLU^2 backward (d_act * 2 * relu(h)) + MXFP8 dual-quant (dH and dH^T) in one pass."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        d_bf = tl.load(d_act_ptr + rm[:, None] * stride_dm + rk[None, :] * stride_dk, mask=mask, other=0.0)
        h_bf = tl.load(h_ptr + rm[:, None] * stride_hm + rk[None, :] * stride_hk, mask=mask, other=0.0)
        dh_f = d_bf.to(tl.float32) * (2.0 * tl.maximum(h_bf.to(tl.float32), 0.0))
        x_bf = dh_f.to(tl.bfloat16)

        x = tl.reshape(x_bf.to(tl.float32), (64, 2, 32))
        amax = tl.max(tl.abs(x), axis=2)
        raw = amax * (1.0 / 448.0)
        raw_i = raw.to(tl.int32, bitcast=True)
        exp = ((raw_i + 0x007FFFFF) & 0x7F800000) >> 23
        exp = tl.where(raw <= 1.17549435e-38, 1, tl.minimum(exp, 254))
        inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(tl.clamp(x * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (64, 64))
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        tile_m = pid_m64 >> 1
        half_m = pid_m64 & 1
        tile_k = pid_k64 >> 1
        half_k = pid_k64 & 1
        r_idx = tl.arange(0, 64)
        kb_valid = (pid_k64 * 64 + tl.arange(0, 2) * 32)[None, :] < K
        s_u8 = tl.where((rm[:, None] < M) & kb_valid, exp.to(tl.uint8), 127)
        sub_m4 = half_m * 2 + (r_idx >> 5)
        sub_m32 = r_idx & 31
        sub_k4 = half_k * 2 + tl.arange(0, 2)
        s_off = (tile_m * num_k_tiles + tile_k) * 512 + sub_m32[:, None] * 16 + sub_m4[:, None] * 4 + sub_k4[None, :]
        tl.store(s_ptr + s_off, s_u8)

        xt_bf = tl.trans(x_bf)
        xt = tl.reshape(xt_bf.to(tl.float32), (64, 2, 32))
        amax_t = tl.max(tl.abs(xt), axis=2)
        raw_t = amax_t * (1.0 / 448.0)
        raw_ti = raw_t.to(tl.int32, bitcast=True)
        exp_t = ((raw_ti + 0x007FFFFF) & 0x7F800000) >> 23
        exp_t = tl.where(raw_t <= 1.17549435e-38, 1, tl.minimum(exp_t, 254))
        inv_scale_t = ((254 - exp_t) << 23).to(tl.float32, bitcast=True)
        qt = tl.reshape(tl.clamp(xt * inv_scale_t[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (64, 64))
        mask_t = (rk[:, None] < K) & (rm[None, :] < M)
        tl.store(qt_ptr + rk[:, None] * stride_qtk + rm[None, :] * stride_qtm, qt, mask=mask_t)

        mb_valid = (pid_m64 * 64 + tl.arange(0, 2) * 32)[None, :] < M
        st_u8 = tl.where((rk[:, None] < K) & mb_valid, exp_t.to(tl.uint8), 127)
        sub_k_m4 = half_k * 2 + (r_idx >> 5)
        sub_k_m32 = r_idx & 31
        sub_m_k4 = half_m * 2 + tl.arange(0, 2)
        st_off = (tile_k * num_m_tiles + tile_m) * 512 + sub_k_m32[:, None] * 16 + sub_k_m4[:, None] * 4 + sub_m_k4[None, :]
        tl.store(st_ptr + st_off, st_u8)

    @torch.library.custom_op("autoresearch::mxfp8_dual_quant_weight", mutates_args=())
    def _triton_mxfp8_dual_quant_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize a weight matrix (FP32 or BF16 directly, zero BF16 copy) with optional grad_accum caching."""
        if _WEIGHT_CACHE_ACTIVE:
            key = w.data_ptr()
            cached = _WEIGHT_CACHE.get(key)
            if cached is not None and cached[0] == w._version and cached[1] == tuple(w.shape):
                return cached[2], cached[3], cached[4], cached[5]
        M, K = w.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        q = torch.empty((M, K), device=w.device, dtype=torch.float8_e4m3fn)
        s = torch.empty(num_m_tiles * num_k_tiles * 512, device=w.device, dtype=torch.uint8)
        qt = torch.empty((K, M), device=w.device, dtype=torch.float8_e4m3fn)
        st = torch.empty(num_k_tiles * num_m_tiles * 512, device=w.device, dtype=torch.uint8)
        _mxfp8_dual_64x64_kernel[(num_m_tiles * 2, num_k_tiles * 2)](
            w, q, s, qt, st, M, K, w.stride(0), w.stride(1), q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_k_tiles, num_m_tiles, num_warps=4,
        )
        res = (q, s.view(torch.float8_e8m0fnu), qt, st.view(torch.float8_e8m0fnu))
        if _WEIGHT_CACHE_ACTIVE:
            _WEIGHT_CACHE[w.data_ptr()] = (w._version, tuple(w.shape), res[0], res[1], res[2], res[3])
        return res

    @_triton_mxfp8_dual_quant_weight.register_fake
    def _(w: torch.Tensor):
        M, K = w.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        return (
            torch.empty((M, K), device=w.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_m_tiles * num_k_tiles * 512, device=w.device, dtype=torch.float8_e8m0fnu),
            torch.empty((K, M), device=w.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_k_tiles * num_m_tiles * 512, device=w.device, dtype=torch.float8_e8m0fnu),
        )

    @torch.library.custom_op("autoresearch::mxfp8_relu2_bwd_dual_quant", mutates_args=())
    def _triton_mxfp8_relu2_bwd_dual_quant(
        d_act: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = d_act.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        q = torch.empty((M, K), device=d_act.device, dtype=torch.float8_e4m3fn)
        s = torch.empty(num_m_tiles * num_k_tiles * 512, device=d_act.device, dtype=torch.uint8)
        qt = torch.empty((K, M), device=d_act.device, dtype=torch.float8_e4m3fn)
        st = torch.empty(num_k_tiles * num_m_tiles * 512, device=d_act.device, dtype=torch.uint8)
        _mxfp8_relu2_bwd_dual_64x64_kernel[(num_m_tiles * 2, num_k_tiles * 2)](
            d_act, h, q, s, qt, st, M, K,
            d_act.stride(0), d_act.stride(1), h.stride(0), h.stride(1),
            q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_k_tiles, num_m_tiles, num_warps=4,
        )
        return q, s.view(torch.float8_e8m0fnu), qt, st.view(torch.float8_e8m0fnu)

    @_triton_mxfp8_relu2_bwd_dual_quant.register_fake
    def _(d_act: torch.Tensor, h: torch.Tensor):
        M, K = d_act.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        return (
            torch.empty((M, K), device=d_act.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_m_tiles * num_k_tiles * 512, device=d_act.device, dtype=torch.float8_e8m0fnu),
            torch.empty((K, M), device=d_act.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_k_tiles * num_m_tiles * 512, device=d_act.device, dtype=torch.float8_e8m0fnu),
        )

    @torch.library.custom_op("autoresearch::mxfp8_quant", mutates_args=())
    def _triton_mxfp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        M, K = x.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
        s = torch.empty(num_m_tiles * num_k_tiles * 512, device=x.device, dtype=torch.uint8)
        _mxfp8_quant_32x128_kernel[(num_m_tiles * 4, num_k_tiles)](
            x, q, s, M, K, x.stride(0), x.stride(1), q.stride(0), q.stride(1), num_k_tiles, num_warps=4,
        )
        return q, s.view(torch.float8_e8m0fnu)

    @_triton_mxfp8_quant.register_fake
    def _(x: torch.Tensor):
        M, K = x.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        return (
            torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_m_tiles * num_k_tiles * 512, device=x.device, dtype=torch.float8_e8m0fnu),
        )

    @torch.library.custom_op("autoresearch::mxfp8_dual_quant", mutates_args=())
    def _triton_mxfp8_dual_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = x.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
        s = torch.empty(num_m_tiles * num_k_tiles * 512, device=x.device, dtype=torch.uint8)
        qt = torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn)
        st = torch.empty(num_k_tiles * num_m_tiles * 512, device=x.device, dtype=torch.uint8)
        _mxfp8_dual_64x64_kernel[(num_m_tiles * 2, num_k_tiles * 2)](
            x, q, s, qt, st, M, K, x.stride(0), x.stride(1), q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_k_tiles, num_m_tiles, num_warps=4,
        )
        return q, s.view(torch.float8_e8m0fnu), qt, st.view(torch.float8_e8m0fnu)

    @_triton_mxfp8_dual_quant.register_fake
    def _(x: torch.Tensor):
        M, K = x.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        return (
            torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_m_tiles * num_k_tiles * 512, device=x.device, dtype=torch.float8_e8m0fnu),
            torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_k_tiles * num_m_tiles * 512, device=x.device, dtype=torch.float8_e8m0fnu),
        )

    @triton.jit
    def _mxfp8_relu2_dual_64x64_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        qt_ptr,
        st_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_qtk,
        stride_qtm,
        num_k_tiles,
        num_m_tiles,
    ):
        """Fused ReLU^2 activation + MXFP8 dual-quant (X and X^T) in a single HBM read."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        h_bf = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk, mask=mask, other=0.0)
        r_f = tl.maximum(h_bf.to(tl.float32), 0.0)
        x_bf = (r_f * r_f).to(tl.bfloat16)

        x = tl.reshape(x_bf.to(tl.float32), (64, 2, 32))
        amax = tl.max(tl.abs(x), axis=2)
        raw = amax * (1.0 / 448.0)
        raw_i = raw.to(tl.int32, bitcast=True)
        exp = ((raw_i + 0x007FFFFF) & 0x7F800000) >> 23
        exp = tl.where(raw <= 1.17549435e-38, 1, tl.minimum(exp, 254))
        inv_scale = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(tl.clamp(x * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (64, 64))
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        tile_m = pid_m64 >> 1
        half_m = pid_m64 & 1
        tile_k = pid_k64 >> 1
        half_k = pid_k64 & 1
        r_idx = tl.arange(0, 64)
        kb_valid = (pid_k64 * 64 + tl.arange(0, 2) * 32)[None, :] < K
        s_u8 = tl.where((rm[:, None] < M) & kb_valid, exp.to(tl.uint8), 127)
        sub_m4 = half_m * 2 + (r_idx >> 5)
        sub_m32 = r_idx & 31
        sub_k4 = half_k * 2 + tl.arange(0, 2)
        s_off = (tile_m * num_k_tiles + tile_k) * 512 + sub_m32[:, None] * 16 + sub_m4[:, None] * 4 + sub_k4[None, :]
        tl.store(s_ptr + s_off, s_u8)

        xt_bf = tl.trans(x_bf)
        xt = tl.reshape(xt_bf.to(tl.float32), (64, 2, 32))
        amax_t = tl.max(tl.abs(xt), axis=2)
        raw_t = amax_t * (1.0 / 448.0)
        raw_ti = raw_t.to(tl.int32, bitcast=True)
        exp_t = ((raw_ti + 0x007FFFFF) & 0x7F800000) >> 23
        exp_t = tl.where(raw_t <= 1.17549435e-38, 1, tl.minimum(exp_t, 254))
        inv_scale_t = ((254 - exp_t) << 23).to(tl.float32, bitcast=True)
        qt = tl.reshape(tl.clamp(xt * inv_scale_t[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (64, 64))
        mask_t = (rk[:, None] < K) & (rm[None, :] < M)
        tl.store(qt_ptr + rk[:, None] * stride_qtk + rm[None, :] * stride_qtm, qt, mask=mask_t)

        mb_valid = (pid_m64 * 64 + tl.arange(0, 2) * 32)[None, :] < M
        st_u8 = tl.where((rk[:, None] < K) & mb_valid, exp_t.to(tl.uint8), 127)
        sub_k_m4 = half_k * 2 + (r_idx >> 5)
        sub_k_m32 = r_idx & 31
        sub_m_k4 = half_m * 2 + tl.arange(0, 2)
        st_off = (tile_k * num_m_tiles + tile_m) * 512 + sub_k_m32[:, None] * 16 + sub_k_m4[:, None] * 4 + sub_m_k4[None, :]
        tl.store(st_ptr + st_off, st_u8)

    @torch.library.custom_op("autoresearch::mxfp8_relu2_dual_quant", mutates_args=())
    def _triton_mxfp8_relu2_dual_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = x.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
        s = torch.empty(num_m_tiles * num_k_tiles * 512, device=x.device, dtype=torch.uint8)
        qt = torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn)
        st = torch.empty(num_k_tiles * num_m_tiles * 512, device=x.device, dtype=torch.uint8)
        _mxfp8_relu2_dual_64x64_kernel[(num_m_tiles * 2, num_k_tiles * 2)](
            x, q, s, qt, st, M, K, x.stride(0), x.stride(1), q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_k_tiles, num_m_tiles, num_warps=4,
        )
        return q, s.view(torch.float8_e8m0fnu), qt, st.view(torch.float8_e8m0fnu)

    @_triton_mxfp8_relu2_dual_quant.register_fake
    def _(x: torch.Tensor):
        M, K = x.shape
        num_m_tiles = (M + 127) // 128
        num_k_tiles = (K + 127) // 128
        return (
            torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_m_tiles * num_k_tiles * 512, device=x.device, dtype=torch.float8_e8m0fnu),
            torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty(num_k_tiles * num_m_tiles * 512, device=x.device, dtype=torch.float8_e8m0fnu),
        )

    # ------------------------------------------------------------------
    # 1b. Ada/Hopper (sm_89 / sm_90) Dynamic TensorWise FP8 Triton Kernels
    # ------------------------------------------------------------------

    @triton.jit
    def _ada_fp8_dual_64x64_kernel(
        x_ptr,
        scale_ptr,
        q_ptr,
        qt_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_qtk,
        stride_qtm,
    ):
        """Quantize X and X^T into E4M3FN using a scalar GPU scale in one HBM read."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        inv_scale = 1.0 / tl.load(scale_ptr)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk, mask=mask, other=0.0).to(tl.float32)
        scaled_bf = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.bfloat16)
        q = scaled_bf.to(tl.float32).to(tl.float8e4nv)
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        sct = tl.trans(scaled_bf)
        qt = tl.clamp(sct.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv)
        mask_t = (rk[:, None] < K) & (rm[None, :] < M)
        tl.store(qt_ptr + rk[:, None] * stride_qtk + rm[None, :] * stride_qtm, qt, mask=mask_t)

    @triton.jit
    def _ada_fp8_relu2_dual_64x64_kernel(
        x_ptr,
        scale_ptr,
        q_ptr,
        qt_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_qtk,
        stride_qtm,
    ):
        """Fused ReLU^2 + Ada E4M3FN dual-quant (X and X^T) in one HBM read."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        inv_scale = 1.0 / tl.load(scale_ptr)
        h = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(h, 0.0)
        a = r * r
        scaled_bf = tl.clamp(a * inv_scale, -448.0, 448.0).to(tl.bfloat16)
        q = scaled_bf.to(tl.float32).to(tl.float8e4nv)
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        sct = tl.trans(scaled_bf)
        qt = tl.clamp(sct.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv)
        mask_t = (rk[:, None] < K) & (rm[None, :] < M)
        tl.store(qt_ptr + rk[:, None] * stride_qtk + rm[None, :] * stride_qtm, qt, mask=mask_t)

    @triton.jit
    def _ada_fp8_relu2_bwd_amax_64x64_kernel(
        dact_ptr,
        h_ptr,
        amax_i32_ptr,
        M,
        K,
        stride_dm,
        stride_dk,
        stride_hm,
        stride_hk,
    ):
        """Compute exact scalar amax(|d_act * 2 * relu(h)|) without materializing [M, K]."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        dact = tl.load(dact_ptr + rm[:, None] * stride_dm + rk[None, :] * stride_dk, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + rm[:, None] * stride_hm + rk[None, :] * stride_hk, mask=mask, other=0.0).to(tl.float32)
        dh = dact * (2.0 * tl.maximum(h, 0.0))
        tile_amax = tl.max(tl.where(mask, tl.abs(dh), 0.0))
        # Non-negative IEEE-754 float32 bit patterns are monotonically ordered as int32
        tl.atomic_max(amax_i32_ptr, tile_amax.to(tl.int32, bitcast=True))

    @triton.jit
    def _ada_fp8_relu2_bwd_dual_64x64_kernel(
        dact_ptr,
        h_ptr,
        scale_ptr,
        q_ptr,
        qt_ptr,
        M,
        K,
        stride_dm,
        stride_dk,
        stride_hm,
        stride_hk,
        stride_qm,
        stride_qk,
        stride_qtk,
        stride_qtm,
    ):
        """Fused ReLU^2 backward (d_act * 2 * relu(h)) + Ada E4M3FN dual-quant (dH and dH^T)."""
        pid_m64 = tl.program_id(0)
        pid_k64 = tl.program_id(1)
        rm = pid_m64 * 64 + tl.arange(0, 64)
        rk = pid_k64 * 64 + tl.arange(0, 64)
        mask = (rm[:, None] < M) & (rk[None, :] < K)

        inv_scale = 1.0 / tl.load(scale_ptr)
        dact = tl.load(dact_ptr + rm[:, None] * stride_dm + rk[None, :] * stride_dk, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + rm[:, None] * stride_hm + rk[None, :] * stride_hk, mask=mask, other=0.0).to(tl.float32)
        dh = dact * (2.0 * tl.maximum(h, 0.0))
        scaled_bf = tl.clamp(dh * inv_scale, -448.0, 448.0).to(tl.bfloat16)
        q = scaled_bf.to(tl.float32).to(tl.float8e4nv)
        tl.store(q_ptr + rm[:, None] * stride_qm + rk[None, :] * stride_qk, q, mask=mask)

        sct = tl.trans(scaled_bf)
        qt = tl.clamp(sct.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv)
        mask_t = (rk[:, None] < K) & (rm[None, :] < M)
        tl.store(qt_ptr + rk[:, None] * stride_qtk + rm[None, :] * stride_qtm, qt, mask=mask_t)

    @torch.library.custom_op("autoresearch::ada_fp8_dual_quant", mutates_args=())
    def _triton_ada_fp8_dual_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = x.shape
        scale = (x.abs().amax().to(torch.float32).clamp(min=1e-12) * (1.0 / 448.0)).reshape(1)
        q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
        qt = torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn)
        _ada_fp8_dual_64x64_kernel[((M + 63) // 64, (K + 63) // 64)](
            x, scale, q, qt, M, K,
            x.stride(0), x.stride(1), q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_warps=4,
        )
        return q, scale, qt

    @_triton_ada_fp8_dual_quant.register_fake
    def _(x: torch.Tensor):
        M, K = x.shape
        return (
            torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=x.device, dtype=torch.float32),
            torch.empty((K, M), device=x.device, dtype=torch.float8_e4m3fn),
        )

    @torch.library.custom_op("autoresearch::ada_fp8_dual_quant_weight", mutates_args=())
    def _triton_ada_fp8_dual_quant_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if _WEIGHT_CACHE_ACTIVE:
            key = w.data_ptr()
            cached = _ADA_WEIGHT_CACHE.get(key)
            if cached is not None and cached[0] == w._version and cached[1] == tuple(w.shape):
                return cached[2], cached[3], cached[4]
        M, K = w.shape
        scale = (w.abs().amax().to(torch.float32).clamp(min=1e-12) * (1.0 / 448.0)).reshape(1)
        q = torch.empty((M, K), device=w.device, dtype=torch.float8_e4m3fn)
        qt = torch.empty((K, M), device=w.device, dtype=torch.float8_e4m3fn)
        _ada_fp8_dual_64x64_kernel[((M + 63) // 64, (K + 63) // 64)](
            w, scale, q, qt, M, K,
            w.stride(0), w.stride(1), q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_warps=4,
        )
        if _WEIGHT_CACHE_ACTIVE:
            _ADA_WEIGHT_CACHE[w.data_ptr()] = (w._version, tuple(w.shape), q, scale, qt)
        return q, scale, qt

    @_triton_ada_fp8_dual_quant_weight.register_fake
    def _(w: torch.Tensor):
        M, K = w.shape
        return (
            torch.empty((M, K), device=w.device, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=w.device, dtype=torch.float32),
            torch.empty((K, M), device=w.device, dtype=torch.float8_e4m3fn),
        )

    @torch.library.custom_op("autoresearch::ada_fp8_relu2_dual_quant", mutates_args=())
    def _triton_ada_fp8_relu2_dual_quant(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = h.shape
        # Exact amax(relu(h)^2) = max(h, 0).amax()^2 without materializing [M, K]
        amax_pos = h.amax().to(torch.float32).clamp(min=0.0)
        scale = ((amax_pos * amax_pos).clamp(min=1e-12) * (1.0 / 448.0)).reshape(1)
        q = torch.empty((M, K), device=h.device, dtype=torch.float8_e4m3fn)
        qt = torch.empty((K, M), device=h.device, dtype=torch.float8_e4m3fn)
        _ada_fp8_relu2_dual_64x64_kernel[((M + 63) // 64, (K + 63) // 64)](
            h, scale, q, qt, M, K,
            h.stride(0), h.stride(1), q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_warps=4,
        )
        return q, scale, qt

    @_triton_ada_fp8_relu2_dual_quant.register_fake
    def _(h: torch.Tensor):
        M, K = h.shape
        return (
            torch.empty((M, K), device=h.device, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=h.device, dtype=torch.float32),
            torch.empty((K, M), device=h.device, dtype=torch.float8_e4m3fn),
        )

    @torch.library.custom_op("autoresearch::ada_fp8_relu2_bwd_dual_quant", mutates_args=())
    def _triton_ada_fp8_relu2_bwd_dual_quant(
        d_act: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M, K = d_act.shape
        grid = ((M + 63) // 64, (K + 63) // 64)
        amax_i32 = torch.zeros((1,), device=d_act.device, dtype=torch.int32)
        _ada_fp8_relu2_bwd_amax_64x64_kernel[grid](
            d_act, h, amax_i32, M, K,
            d_act.stride(0), d_act.stride(1), h.stride(0), h.stride(1),
            num_warps=4,
        )
        scale = (amax_i32.view(torch.float32).clamp(min=1e-12) * (1.0 / 448.0)).reshape(1)
        q = torch.empty((M, K), device=d_act.device, dtype=torch.float8_e4m3fn)
        qt = torch.empty((K, M), device=d_act.device, dtype=torch.float8_e4m3fn)
        _ada_fp8_relu2_bwd_dual_64x64_kernel[grid](
            d_act, h, scale, q, qt, M, K,
            d_act.stride(0), d_act.stride(1), h.stride(0), h.stride(1),
            q.stride(0), q.stride(1), qt.stride(0), qt.stride(1),
            num_warps=4,
        )
        return q, scale, qt

    @_triton_ada_fp8_relu2_bwd_dual_quant.register_fake
    def _(d_act: torch.Tensor, h: torch.Tensor):
        M, K = d_act.shape
        return (
            torch.empty((M, K), device=d_act.device, dtype=torch.float8_e4m3fn),
            torch.empty((1,), device=d_act.device, dtype=torch.float32),
            torch.empty((K, M), device=d_act.device, dtype=torch.float8_e4m3fn),
        )

    # ------------------------------------------------------------------
    # 2. In-Place Fused Triton Cross-Entropy (Exact FP32 Online Softmax)
    # ------------------------------------------------------------------

    @triton.jit
    def _ce_fwd_bwd_inplace_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        V,
        stride_n,
        grad_scale,
        WRITE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """
        Compute exact float32 cross-entropy loss for row `row`.
        When WRITE_GRAD=True, overwrites `logits_ptr[row]` IN-PLACE with
        grad_scale * (softmax(logits) - one_hot(target)) in logits_ptr's dtype.
        """
        row = tl.program_id(0)
        y = tl.load(targets_ptr + row)
        row_ptr = logits_ptr + row.to(tl.int64) * stride_n

        if y < 0 or y >= V:
            tl.store(loss_ptr + row, 0.0)
            if WRITE_GRAD:
                zeros = tl.zeros([BLOCK_V], dtype=logits_ptr.dtype.element_ty)
                for v0 in range(0, V, BLOCK_V):
                    offs = v0 + tl.arange(0, BLOCK_V)
                    tl.store(row_ptr + offs, zeros, mask=offs < V)
            return

        # Pass 1: online log-sum-exp in fp32
        m = -float("inf")
        s = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            z = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            tile_m = tl.max(z, axis=0)
            new_m = tl.maximum(m, tile_m)
            s = s * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(z - new_m), 0.0), axis=0)
            m = new_m

        lse = m + tl.log(s)
        z_y = tl.load(row_ptr + y).to(tl.float32)
        tl.store(loss_ptr + row, lse - z_y)

        # Pass 2 (training only): write exact dlogits in-place into the same buffer
        if WRITE_GRAD:
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < V
                z = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                p = tl.exp(z - lse)
                dz = grad_scale * (p - tl.where(offs == y, 1.0, 0.0))
                tl.store(row_ptr + offs, dz.to(logits_ptr.dtype.element_ty), mask=mask)

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_FP8_MODE_CACHE: dict[int, str] = {}
_DEFAULT_FP8_MODE: str | None = None


def fp8_mode(device: torch.device | str = "cuda") -> str:
    """Return active hardware FP8 path: 'mxfp8' (Blackwell sm_100+), 'ada_fp8' (sm_89/sm_90), or 'none'."""
    global _DEFAULT_FP8_MODE
    if not HAS_TRITON or not torch.cuda.is_available():
        return "none"
    dev = torch.device(device) if isinstance(device, str) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cached = _FP8_MODE_CACHE.get(idx)
    if cached is None:
        major, minor = torch.cuda.get_device_capability(idx)
        if major >= 10:
            cached = "mxfp8"  # Blackwell (sm_100 / sm_120) 1x32 E8M0 blockwise
        elif (major, minor) >= (8, 9):
            cached = "ada_fp8"  # Ada / Hopper (sm_89 / sm_90) TensorWise E4M3FN
        else:
            cached = "none"
        _FP8_MODE_CACHE[idx] = cached
    if _DEFAULT_FP8_MODE is None:
        _DEFAULT_FP8_MODE = cached
    return cached


def has_mxfp8_support(device: torch.device | str = "cuda") -> bool:
    return fp8_mode(device) == "mxfp8"


def has_fp8_support(device: torch.device | str = "cuda") -> bool:
    return fp8_mode(device) != "none"


# ----------------------------------------------------------------------
# MXFP8Linear: Drop-in nn.Linear for Blackwell MXFP8 & Ada/Hopper FP8
# ----------------------------------------------------------------------

class _MXFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x8, sx, xt8, sxt = _triton_mxfp8_dual_quant(x_2d)
        w8, sw, wt8, swt = _triton_mxfp8_dual_quant_weight(w)
        y = torch._scaled_mm(
            x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        ctx.save_for_backward(xt8, sxt, wt8, swt)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return y.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xt8, sxt, wt8, swt = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy8, sdy, dyt8, sdyt = _triton_mxfp8_dual_quant(dy_2d)
        dx = torch._scaled_mm(
            dy8, wt8.t(), scale_a=sdy, scale_b=swt, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        dw = torch._scaled_mm(
            dyt8, xt8.t(), scale_a=sdyt, scale_b=sxt, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        return dx.view(ctx.x_shape).to(ctx.x_dtype), dw.to(ctx.w_dtype)


class _AdaFP8LinearFn(torch.autograd.Function):
    """Ada/Hopper (sm_89/sm_90) TensorWise E4M3FN Linear: fast-accum fwd (660 TF), FP32-accum bwd (330 TF)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x8, sx, xt8 = _triton_ada_fp8_dual_quant(x_2d)
        w8, sw, wt8 = _triton_ada_fp8_dual_quant_weight(w)
        y = torch._scaled_mm(
            x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        ctx.save_for_backward(xt8, sx, wt8, sw)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return y.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xt8, sx, wt8, sw = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy8, sdy, dyt8 = _triton_ada_fp8_dual_quant(dy_2d)
        dx = torch._scaled_mm(
            dy8, wt8.t(), scale_a=sdy, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        dw = torch._scaled_mm(
            dyt8, xt8.t(), scale_a=sdy, scale_b=sx, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        return dx.view(ctx.x_shape).to(ctx.x_dtype), dw.to(ctx.w_dtype)


class MXFP8Linear(nn.Linear):
    """Drop-in nn.Linear that uses Blackwell MXFP8 or Ada/Hopper FP8 during CUDA training."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and HAS_TRITON and x.is_cuda and self.bias is None:
            mode = _DEFAULT_FP8_MODE or fp8_mode(x.device)
            if (
                mode == "mxfp8"
                and self.in_features % 128 == 0
                and self.out_features % 128 == 0
                and (x.numel() // x.shape[-1]) % 128 == 0
            ):
                return _MXFP8LinearFn.apply(x, self.weight)
            if (
                mode == "ada_fp8"
                and self.in_features % 16 == 0
                and self.out_features % 16 == 0
                and (x.numel() // x.shape[-1]) % 16 == 0
            ):
                return _AdaFP8LinearFn.apply(x, self.weight)
        return F.linear(x, self.weight, self.bias)


class _FusedReLU2MXFP8LinearFn(torch.autograd.Function):
    """Fused ReLU^2(h) @ W^T in Blackwell MXFP8 (eliminates BF16 act HBM round-trip)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, w: torch.Tensor):
        h_2d = h.reshape(-1, h.shape[-1])
        if h_2d.dtype != torch.bfloat16:
            h_2d = h_2d.to(torch.bfloat16)
        act8, sact, actt8, sactt = _triton_mxfp8_relu2_dual_quant(h_2d)
        w8, sw, wt8, swt = _triton_mxfp8_dual_quant_weight(w)
        y = torch._scaled_mm(
            act8, w8.t(), scale_a=sact, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        ctx.save_for_backward(h_2d, actt8, sactt, wt8, swt)
        ctx.h_shape = h.shape
        ctx.h_dtype = h.dtype
        ctx.w_dtype = w.dtype
        return y.view(*h.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, actt8, sactt, wt8, swt = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy8, sdy, dyt8, sdyt = _triton_mxfp8_dual_quant(dy_2d)
        d_act = torch._scaled_mm(
            dy8, wt8.t(), scale_a=sdy, scale_b=swt, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        dw = torch._scaled_mm(
            dyt8, actt8.t(), scale_a=sdyt, scale_b=sactt, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        # d/dh [relu(h)^2] = 2 * relu(h)
        dh = d_act * (2.0 * F.relu(h_2d))
        return dh.view(ctx.h_shape).to(ctx.h_dtype), dw.to(ctx.w_dtype)


class _FusedReLU2MLPMXFP8Fn(torch.autograd.Function):
    """
    Full 2-layer ReLU^2 MLP (c_fc -> ReLU^2 -> c_proj) in Blackwell MXFP8.

    Fuses ReLU^2 forward into MXFP8 dual-quant AND fuses ReLU^2 backward
    (`d_act * 2 * relu(h)`) directly into `c_fc`'s MXFP8 dual-quant, eliminating
    both `[M, 4D]` BF16 activation/gradient HBM round-trips per layer.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x8, sx, xt8, sxt = _triton_mxfp8_dual_quant(x_2d)
        w1_8, sw1, w1t_8, sw1t = _triton_mxfp8_dual_quant_weight(w1)
        h = torch._scaled_mm(
            x8, w1_8.t(), scale_a=sx, scale_b=sw1, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        a8, sa, at8, sat = _triton_mxfp8_relu2_dual_quant(h)
        w2_8, sw2, w2t_8, sw2t = _triton_mxfp8_dual_quant_weight(w2)
        y = torch._scaled_mm(
            a8, w2_8.t(), scale_a=sa, scale_b=sw2, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        ctx.save_for_backward(h, xt8, sxt, at8, sat, w1t_8, sw1t, w2t_8, sw2t)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        return y.view(*x.shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, xt8, sxt, at8, sat, w1t_8, sw1t, w2t_8, sw2t = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy8, sdy, dyt8, sdyt = _triton_mxfp8_dual_quant(dy_2d)
        d_act = torch._scaled_mm(
            dy8, w2t_8.t(), scale_a=sdy, scale_b=sw2t, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        dw2 = torch._scaled_mm(
            dyt8, at8.t(), scale_a=sdyt, scale_b=sat, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        dh8, sdh, dht8, sdht = _triton_mxfp8_relu2_bwd_dual_quant(d_act, h)
        dx = torch._scaled_mm(
            dh8, w1t_8.t(), scale_a=sdh, scale_b=sw1t, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        dw1 = torch._scaled_mm(
            dht8, xt8.t(), scale_a=sdht, scale_b=sxt, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        return dx.view(ctx.x_shape).to(ctx.x_dtype), dw1.to(ctx.w1_dtype), dw2.to(ctx.w2_dtype)


class _FusedReLU2AdaFP8LinearFn(torch.autograd.Function):
    """Fused ReLU^2(h) @ W^T in Ada/Hopper TensorWise E4M3FN."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, w: torch.Tensor):
        h_2d = h.reshape(-1, h.shape[-1])
        if h_2d.dtype != torch.bfloat16:
            h_2d = h_2d.to(torch.bfloat16)
        act8, sact, actt8 = _triton_ada_fp8_relu2_dual_quant(h_2d)
        w8, sw, wt8 = _triton_ada_fp8_dual_quant_weight(w)
        y = torch._scaled_mm(
            act8, w8.t(), scale_a=sact, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        ctx.save_for_backward(h_2d, actt8, sact, wt8, sw)
        ctx.h_shape = h.shape
        ctx.h_dtype = h.dtype
        ctx.w_dtype = w.dtype
        return y.view(*h.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, actt8, sact, wt8, sw = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy8, sdy, dyt8 = _triton_ada_fp8_dual_quant(dy_2d)
        d_act = torch._scaled_mm(
            dy8, wt8.t(), scale_a=sdy, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        dw = torch._scaled_mm(
            dyt8, actt8.t(), scale_a=sdy, scale_b=sact, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        dh = d_act * (2.0 * F.relu(h_2d))
        return dh.view(ctx.h_shape).to(ctx.h_dtype), dw.to(ctx.w_dtype)


class _FusedReLU2MLPAdaFP8Fn(torch.autograd.Function):
    """Full 2-layer ReLU^2 MLP (c_fc -> ReLU^2 -> c_proj) in Ada/Hopper TensorWise E4M3FN."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x8, sx, xt8 = _triton_ada_fp8_dual_quant(x_2d)
        w1_8, sw1, w1t_8 = _triton_ada_fp8_dual_quant_weight(w1)
        h = torch._scaled_mm(
            x8, w1_8.t(), scale_a=sx, scale_b=sw1, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        a8, sa, at8 = _triton_ada_fp8_relu2_dual_quant(h)
        w2_8, sw2, w2t_8 = _triton_ada_fp8_dual_quant_weight(w2)
        y = torch._scaled_mm(
            a8, w2_8.t(), scale_a=sa, scale_b=sw2, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        ctx.save_for_backward(h, xt8, sx, at8, sa, w1t_8, sw1, w2t_8, sw2)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        return y.view(*x.shape[:-1], w2.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, xt8, sx, at8, sa, w1t_8, sw1, w2t_8, sw2 = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != torch.bfloat16:
            dy_2d = dy_2d.to(torch.bfloat16)
        dy8, sdy, dyt8 = _triton_ada_fp8_dual_quant(dy_2d)
        d_act = torch._scaled_mm(
            dy8, w2t_8.t(), scale_a=sdy, scale_b=sw2, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        dw2 = torch._scaled_mm(
            dyt8, at8.t(), scale_a=sdy, scale_b=sa, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        dh8, sdh, dht8 = _triton_ada_fp8_relu2_bwd_dual_quant(d_act, h)
        dx = torch._scaled_mm(
            dh8, w1t_8.t(), scale_a=sdh, scale_b=sw1, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        dw1 = torch._scaled_mm(
            dht8, xt8.t(), scale_a=sdh, scale_b=sx, out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        return dx.view(ctx.x_shape).to(ctx.x_dtype), dw1.to(ctx.w1_dtype), dw2.to(ctx.w2_dtype)


def fused_relu2_linear(h: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
    """Apply ReLU^2(h) followed by proj, using fused Triton MXFP8 (Blackwell) or Ada FP8."""
    if proj.training and isinstance(proj, MXFP8Linear) and HAS_TRITON and h.is_cuda and proj.bias is None:
        mode = _DEFAULT_FP8_MODE or fp8_mode(h.device)
        m_dim = h.numel() // h.shape[-1]
        if mode == "mxfp8" and proj.in_features % 128 == 0 and proj.out_features % 128 == 0 and m_dim % 128 == 0:
            return _FusedReLU2MXFP8LinearFn.apply(h, proj.weight)
        if mode == "ada_fp8" and proj.in_features % 16 == 0 and proj.out_features % 16 == 0 and m_dim % 16 == 0:
            return _FusedReLU2AdaFP8LinearFn.apply(h, proj.weight)
    return proj(F.relu(h).square())


def fused_relu2_mlp(x: torch.Tensor, fc: nn.Linear, proj: nn.Linear) -> torch.Tensor:
    """Apply full 2-layer ReLU^2 MLP (fc -> ReLU^2 -> proj) with fused fwd+bwd FP8 dual-quant."""
    if (
        fc.training
        and proj.training
        and isinstance(fc, MXFP8Linear)
        and isinstance(proj, MXFP8Linear)
        and HAS_TRITON
        and x.is_cuda
        and fc.bias is None
        and proj.bias is None
    ):
        mode = _DEFAULT_FP8_MODE or fp8_mode(x.device)
        m_dim = x.numel() // x.shape[-1]
        if (
            mode == "mxfp8"
            and fc.in_features % 128 == 0
            and fc.out_features % 128 == 0
            and proj.out_features % 128 == 0
            and m_dim % 128 == 0
        ):
            return _FusedReLU2MLPMXFP8Fn.apply(x, fc.weight, proj.weight)
        if (
            mode == "ada_fp8"
            and fc.in_features % 16 == 0
            and fc.out_features % 16 == 0
            and proj.out_features % 16 == 0
            and m_dim % 16 == 0
        ):
            return _FusedReLU2MLPAdaFP8Fn.apply(x, fc.weight, proj.weight)
    return fused_relu2_linear(fc(x), proj)


# ----------------------------------------------------------------------
# Chunked Fused Linear + Cross-Entropy (Zero Full-Logits Allocation)
# ----------------------------------------------------------------------

class _ChunkedFusedLinearCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        chunk_size: int,
        use_fp8: bool,
    ):
        N, D = x_2d.shape
        V = weight.shape[0]
        x_bf = x_2d if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous()) else x_2d.to(torch.bfloat16).contiguous()
        t_i64 = targets_1d.contiguous()

        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        single_chunk = N <= chunk_size
        dx = None if (single_chunk or not ctx.needs_input_grad[0]) else torch.empty_like(x_bf)
        dw = None if (single_chunk or not ctx.needs_input_grad[1]) else torch.zeros((V, D), device=x_2d.device, dtype=torch.float32)
        total_loss = torch.zeros((), device=x_2d.device, dtype=torch.float32)

        fp8_ok = (
            use_fp8
            and HAS_TRITON
            and x_2d.is_cuda
            and has_mxfp8_support(x_2d.device)
            and D % 128 == 0
            and V % 128 == 0
            and chunk_size % 128 == 0
        )
        w_bf = None
        if fp8_ok:
            w8, sw, wt8, swt = _triton_mxfp8_dual_quant_weight(weight)
        else:
            w_bf = weight.to(torch.bfloat16).contiguous()

        grad_scale = 1.0 / float(N)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            c_n = end - start
            xc = x_bf[start:end]
            tc = t_i64[start:end]

            # 1. Compute chunk logits: (c_n, V) in BF16 (~256-512 MB, overwritten in-place)
            if fp8_ok and c_n % 128 == 0:
                if need_grad and ctx.needs_input_grad[1]:
                    xc8, sxc, xct8, sxct = _triton_mxfp8_dual_quant(xc)
                else:
                    xc8, sxc = _triton_mxfp8_quant(xc)
                logits_c = torch._scaled_mm(
                    xc8, w8.t(), scale_a=sxc, scale_b=sw, out_dtype=torch.bfloat16, use_fast_accum=True,
                )
            else:
                if w_bf is None:
                    w_bf = weight.to(torch.bfloat16).contiguous()
                logits_c = xc @ w_bf.t()

            # 2. Exact fp32 cross-entropy + dlogits_c (Laminar 2-pass online CUDA or Triton in-place)
            from laminar_backend import laminar_ce_chunk, laminar_ce_enabled

            if laminar_ce_enabled():
                losses_c, dlogits_c = laminar_ce_chunk(logits_c, tc, grad_scale, write_grad=need_grad)
            else:
                losses_c = torch.empty(c_n, device=x_2d.device, dtype=torch.float32)
                _ce_fwd_bwd_inplace_kernel[(c_n,)](
                    logits_c,
                    tc,
                    losses_c,
                    V,
                    logits_c.stride(0),
                    grad_scale,
                    WRITE_GRAD=need_grad,
                    BLOCK_V=2048,
                    num_warps=8,
                )
                dlogits_c = logits_c
            total_loss = losses_c.sum() if single_chunk else (total_loss + losses_c.sum())

            # 3. Accumulate dx_c and dw directly from dlogits_c (zero full logits saved!)
            if need_grad:
                if fp8_ok and c_n % 128 == 0:
                    if ctx.needs_input_grad[1]:
                        dy8, sdy, dyt8, sdyt = _triton_mxfp8_dual_quant(dlogits_c)
                    else:
                        dy8, sdy = _triton_mxfp8_quant(dlogits_c)
                    if ctx.needs_input_grad[0]:
                        dx_c = torch._scaled_mm(
                            dy8, wt8.t(), scale_a=sdy, scale_b=swt, out_dtype=torch.bfloat16, use_fast_accum=True,
                        )
                        if single_chunk:
                            dx = dx_c
                        else:
                            dx[start:end] = dx_c
                    if ctx.needs_input_grad[1]:
                        dw_c = torch._scaled_mm(
                            dyt8, xct8.t(), scale_a=sdyt, scale_b=sxct, out_dtype=torch.bfloat16, use_fast_accum=True,
                        )
                        if single_chunk:
                            dw = dw_c
                        else:
                            dw += dw_c
                else:
                    if w_bf is None:
                        w_bf = weight.to(torch.bfloat16).contiguous()
                    if ctx.needs_input_grad[0]:
                        dx_c = dlogits_c @ w_bf
                        if single_chunk:
                            dx = dx_c
                        else:
                            dx[start:end] = dx_c
                    if ctx.needs_input_grad[1]:
                        dw_c = dlogits_c.t() @ xc
                        if single_chunk:
                            dw = dw_c
                        else:
                            dw += dw_c

        ctx.save_for_backward(dx, dw)
        ctx.x_dtype = x_2d.dtype
        ctx.w_dtype = weight.dtype
        return total_loss * grad_scale

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dx, dw = ctx.saved_tensors
        g = grad_out.to(torch.float32)
        gx = (dx.to(torch.float32) * g).to(ctx.x_dtype) if dx is not None else None
        gw = (dw.to(torch.float32) * g).to(ctx.w_dtype) if dw is not None else None
        return gx, gw, None, None, None


@torch.compiler.disable
def fused_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
    chunk_size: int = 8192,
    use_fp8: bool = False,
) -> torch.Tensor:
    """
    Memory-efficient exact cross-entropy fused with lm_head projection.
    Supports both training (reduction="mean") and eval (reduction="none").
    """
    x_2d = x.reshape(-1, x.shape[-1])
    t_1d = targets.reshape(-1)
    N = x_2d.shape[0]
    V = weight.shape[0]

    from laminar_backend import laminar_ce_chunk, laminar_ce_enabled

    use_laminar_ce = laminar_ce_enabled()
    if not ((HAS_TRITON or use_laminar_ce) and x.is_cuda):
        logits = F.linear(x_2d, weight)
        return F.cross_entropy(logits.float(), t_1d, reduction=reduction)

    if reduction == "mean":
        return _ChunkedFusedLinearCEFn.apply(x_2d, weight, t_1d, chunk_size, use_fp8)

    if reduction == "none":
        # Fast chunked eval path (no grad, exact fp32 per-token nats)
        x_bf = x_2d.to(torch.bfloat16).contiguous()
        w_bf = weight.to(torch.bfloat16).contiguous()
        t_i64 = t_1d.contiguous()
        losses = torch.empty(N, device=x.device, dtype=torch.float32)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            c_n = end - start
            logits_c = x_bf[start:end] @ w_bf.t()
            if use_laminar_ce:
                losses_c, _ = laminar_ce_chunk(logits_c, t_i64[start:end], 0.0, write_grad=False)
                losses[start:end] = losses_c
            else:
                _ce_fwd_bwd_inplace_kernel[(c_n,)](
                    logits_c,
                    t_i64[start:end],
                    losses[start:end],
                    V,
                    logits_c.stride(0),
                    0.0,
                    WRITE_GRAD=False,
                    BLOCK_V=2048,
                    num_warps=8,
                )
        return losses

    raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean' or 'none'.")


# ----------------------------------------------------------------------
# FlashAttention-2/3 Varlen Document Boundary Masking
# ----------------------------------------------------------------------

_FLASH_ATTN = None


def get_flash_attn():
    """Lazily load FlashAttention-3 (Hopper) or FlashAttention-2 (Blackwell/Ampere) via kernels."""
    global _FLASH_ATTN
    if _FLASH_ATTN is None:
        from kernels import get_kernel

        cap = torch.cuda.get_device_capability()
        repo = "varunneal/flash-attention-3" if cap == (9, 0) else "kernels-community/flash-attn2"
        _FLASH_ATTN = get_kernel(repo).flash_attn_interface
    return _FLASH_ATTN


@torch.compiler.disable
def build_doc_mask_inputs(idx: torch.Tensor, bos_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build FlashAttention varlen cumulative sequence lengths and document-local RoPE positions
    from packed token IDs (B, T) where each document starts at <|bos|> (or col 0).

    Returns:
        cu_seqlens: (num_docs + 1,) int32 cumulative offsets into flattened (B * T,) tokens
        doc_pos:    (B, T) int64 document-local positions resetting to 0 at every <|bos|>
    """
    B, T = idx.shape
    starts = idx.eq(bos_token_id)
    starts[:, 0] = True

    pos_idx = torch.arange(T, device=idx.device, dtype=torch.long).unsqueeze(0).expand(B, T)
    doc_start_pos = torch.where(starts, pos_idx, torch.zeros_like(pos_idx)).cummax(dim=1).values
    doc_pos = pos_idx - doc_start_pos

    flat_starts = starts.reshape(-1).nonzero(as_tuple=False).squeeze(-1).to(torch.int32)
    total = torch.tensor([B * T], dtype=torch.int32, device=idx.device)
    cu_seqlens = torch.cat([flat_starts, total], dim=0).contiguous()
    return cu_seqlens, doc_pos


def flash_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """
    Run FlashAttention varlen causal self-attention with strict intra-document isolation.
    Zero-graph-break under `torch.compile` when `get_flash_attn()` is pre-warmed.
    Args:
        q, k, v: (B, T, n_head, head_dim) bfloat16/float16 CUDA tensors
    Returns:
        y: (B, T, n_head, head_dim)
    """
    B, T, H, D = q.shape
    fa = _FLASH_ATTN if _FLASH_ATTN is not None else get_flash_attn()
    q_f = q.reshape(B * T, H, D).to(torch.bfloat16)
    k_f = k.reshape(B * T, k.shape[2], D).to(torch.bfloat16)
    v_f = v.reshape(B * T, v.shape[2], D).to(torch.bfloat16)
    out = fa.flash_attn_varlen_func(
        q_f,
        k_f,
        v_f,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=dropout_p,
        causal=True,
    )
    return out.view(B, T, H, D).to(q.dtype)
