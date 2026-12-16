"""
Custom Blackwell/Ada CUDA Kernels compiled & launched in-process via Laminar's
`liblaminar_runtime` (`rt.compile_cubin` + `CudaKernelRunner`) and wrapped as
zero-graph-break `@torch.library.custom_op` operators for `torch.compile`.

Zero modifications to the upstream `hxyulin/laminar` repo are required: kernels
compile once per GPU arch (`sm_120a` / `sm_89`) into `~/.cache/laminar/` and
execute directly on PyTorch's active CUDA stream via raw `data_ptr()`.

Implemented kernels:
  1. `laminar_block_attnres`:
       1-pass register-resident Kimi Block AttnRes Fwd + persistent-CTA Bwd.
       Fuses `dot(RMSNorm(v), q) = inv_rms(v) * dot(v, q)` in registers,
       eliminating `k_hist` and the `(S, B, T, D)` intermediate activation!
  2. `laminar_mhc_pre_mix` & `laminar_mhc_post_mix`:
       Fused register-resident Sinkhorn-Knopp (n=2, 4) + vectorized BF16x8
       multi-stream residual pre-mix and post-mix Fwd + exact Bwd.
  3. `laminar_moe_permute`, `laminar_moe_combine`, `laminar_relu2`:
       Zero-atomic vectorized gather-permute, fused ReLU^2, and zero-atomic
       gather-combine (with fused shared-expert residual add) Fwd + Bwd.
  4. `laminar_engram_hash_gather` & `laminar_gated_ple_gate`:
       Single-pass BOS-aware multi-head 2/3-gram hash + embedding gather and
       single-pass register-resident RMSNorm-dot-sigmoid context gate Fwd + Bwd.
"""

from __future__ import annotations

import ctypes
import hashlib
from typing import Any

import torch
import torch.nn.functional as F

from laminar_backend import import_laminar

# ----------------------------------------------------------------------
# Laminar In-Process Cubin Compiler & Launcher Cache
# ----------------------------------------------------------------------

_KERNEL_CACHE: dict[tuple[str, str, str], Any] = {}
_CUBIN_CACHE: dict[tuple[str, str], Any] = {}


def _cuda_arch() -> str:
    major, _minor = torch.cuda.get_device_capability()
    return "sm_120a" if major >= 12 else "sm_89"


def _get_laminar_fn(source: str, symbol: str) -> tuple[Any, Any]:
    """Compile (once, disk-cached via liblaminar_runtime) and load a CUDA kernel."""
    arch = _cuda_arch()
    src_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    k_key = (src_hash, symbol, arch)
    lam = import_laminar()
    runner = lam.torch_backend._HUB.runner()
    fn = _KERNEL_CACHE.get(k_key)
    if fn is not None:
        return runner, fn

    c_key = (src_hash, arch)
    cubin_path = _CUBIN_CACHE.get(c_key)
    if cubin_path is None:
        rt = lam.runtime.get_runtime()
        cubin_path = rt.compile_cubin(source, arch)
        _CUBIN_CACHE[c_key] = cubin_path

    fn = runner.load_cubin(cubin_path, symbol)
    _KERNEL_CACHE[k_key] = fn
    return runner, fn


# ======================================================================
# 1. FUSED 1-PASS REGISTER-RESIDENT BLOCK ATTNRES (FWD + BWD)
# ======================================================================

_BLOCK_ATTNRES_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ void unpack_bf16x8(uint4 raw, float out[8]) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

// ----------------------------------------------------------------------
// Forward: 1 CTA (128 threads = 4 warps) per token n.
// Supports D multiple of 8, D <= 1024 (1 vector8/thread) and S_tot <= 10
// in a single HBM read of v_hist + partial (ZERO k_hist!).
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_block_attnres_fwd_bf16(
    const __nv_bfloat16* __restrict__ v_hist,     // [S, N, D]
    const __nv_bfloat16* __restrict__ partial,    // [N, D] or nullptr
    const __nv_bfloat16* __restrict__ query,      // [D]
    __nv_bfloat16* __restrict__ out,              // [N, D]
    float* __restrict__ w_out,                    // [S_tot, N]
    float* __restrict__ inv_rms_out,              // [S_tot, N]
    float* __restrict__ dot_vq_out,               // [S_tot, N]
    int S,
    int has_partial,
    int N,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;        // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;          // 0..3
    const int S_tot = S + has_partial;
    const int col = tid * 8;
    const bool valid = (col < D);

    // Load query vector (8 BF16 -> 8 FP32)
    float qf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        uint4 q_raw = *reinterpret_cast<const uint4*>(query + col);
        unpack_bf16x8(q_raw, qf);
    }

    __shared__ float smem_sq[4][12];
    __shared__ float smem_dot[4][12];
    __shared__ float smem_w[12];

    // Hold up to 10 history+partial slots in registers (40 regs total -> 0 spills!)
    uint4 v_reg[10];
    const size_t stride_s = (size_t)N * (size_t)D;
    const size_t tok_off  = (size_t)n * (size_t)D;

    for (int s = 0; s < S_tot; ++s) {
        const __nv_bfloat16* src = (s < S) ? (v_hist + (size_t)s * stride_s + tok_off) : (partial + tok_off);
        uint4 vr = make_uint4(0, 0, 0, 0);
        float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            vr = *reinterpret_cast<const uint4*>(src + col);
            unpack_bf16x8(vr, vf);
        }
        v_reg[s] = vr;

        float l_sq = 0.0f;
        float l_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            l_sq  += vf[j] * vf[j];
            l_dot += vf[j] * qf[j];
        }
        l_sq  = warp_reduce_sum(l_sq);
        l_dot = warp_reduce_sum(l_dot);
        if (lane == 0) {
            smem_sq[warp][s]  = l_sq;
            smem_dot[warp][s] = l_dot;
        }
    }

    __syncthreads();

    // Thread 0 computes inv_rms, logits, and softmax over S_tot (S_tot <= 10)
    if (tid == 0) {
        float logits[10];
        float max_l = -1e30f;
        const float inv_D = 1.0f / (float)D;
        for (int s = 0; s < S_tot; ++s) {
            float sq  = smem_sq[0][s] + smem_sq[1][s] + smem_sq[2][s] + smem_sq[3][s];
            float dt  = smem_dot[0][s] + smem_dot[1][s] + smem_dot[2][s] + smem_dot[3][s];
            float ir  = rsqrtf(sq * inv_D + 1e-6f);
            float lg  = ir * dt;
            inv_rms_out[(size_t)s * N + n] = ir;
            dot_vq_out[(size_t)s * N + n]  = dt;
            logits[s] = lg;
            if (lg > max_l) max_l = lg;
        }
        float sum_e = 0.0f;
        for (int s = 0; s < S_tot; ++s) {
            float e = __expf(logits[s] - max_l);
            logits[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (int s = 0; s < S_tot; ++s) {
            float ws = logits[s] * inv_e;
            smem_w[s] = ws;
            w_out[(size_t)s * N + n] = ws;
        }
    }

    __syncthreads();

    // Pure-register weighted sum -> single coalesced uint4 store
    if (valid) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < S_tot; ++s) {
            float ws = smem_w[s];
            float vf[8];
            unpack_bf16x8(v_reg[s], vf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(ws, vf[j], acc[j]);
            }
        }
        *reinterpret_cast<uint4*>(out + tok_off + col) = pack_bf16x8(acc);
    }
}

// ----------------------------------------------------------------------
// Backward: Persistent CTA grid (gridDim.x <= 512) accumulating dq in
// registers across tokens, doing ONLY 1 atomicAdd per CTA at exit!
// Reads v_hist + partial ONCE; computes exact dv_hist, dpartial, dq.
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_block_attnres_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_out,   // [N, D]
    const __nv_bfloat16* __restrict__ v_hist,     // [S, N, D]
    const __nv_bfloat16* __restrict__ partial,    // [N, D] or nullptr
    const __nv_bfloat16* __restrict__ query,      // [D]
    const float* __restrict__ w_saved,            // [S_tot, N]
    const float* __restrict__ inv_rms_saved,      // [S_tot, N]
    const float* __restrict__ dot_vq_saved,       // [S_tot, N]
    __nv_bfloat16* __restrict__ dv_hist,          // [S, N, D]
    __nv_bfloat16* __restrict__ dpartial,         // [N, D] or nullptr
    float* __restrict__ dq_fp32,                  // [D] zero-initialized
    int S,
    int has_partial,
    int N,
    int D
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int S_tot = S + has_partial;
    const int col = tid * 8;
    const bool valid = (col < D);
    const float inv_D = 1.0f / (float)D;
    const size_t stride_s = (size_t)N * (size_t)D;

    // Load q once for the entire persistent CTA loop
    float qf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(query + col), qf);
    }
    float dq_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    __shared__ float smem_dw[4][12];
    __shared__ float smem_w[12];
    __shared__ float smem_dlogit[12];
    __shared__ float smem_ir[12];
    __shared__ float smem_u[12];

    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const size_t tok_off = (size_t)n * (size_t)D;
        float gof[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_out + tok_off + col), gof);
        }

        uint4 v_reg[10];
        for (int s = 0; s < S_tot; ++s) {
            const __nv_bfloat16* src = (s < S) ? (v_hist + (size_t)s * stride_s + tok_off) : (partial + tok_off);
            uint4 vr = make_uint4(0, 0, 0, 0);
            float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid) {
                vr = *reinterpret_cast<const uint4*>(src + col);
                unpack_bf16x8(vr, vf);
            }
            v_reg[s] = vr;
            float l_dw = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                l_dw += gof[j] * vf[j];
            }
            l_dw = warp_reduce_sum(l_dw);
            if (lane == 0) smem_dw[warp][s] = l_dw;
        }

        __syncthreads();

        if (tid == 0) {
            float dw[10];
            float dot_w_dw = 0.0f;
            for (int s = 0; s < S_tot; ++s) {
                float ws = w_saved[(size_t)s * N + n];
                float dws = smem_dw[0][s] + smem_dw[1][s] + smem_dw[2][s] + smem_dw[3][s];
                smem_w[s]  = ws;
                smem_ir[s] = inv_rms_saved[(size_t)s * N + n];
                smem_u[s]  = dot_vq_saved[(size_t)s * N + n];
                dw[s] = dws;
                dot_w_dw += ws * dws;
            }
            for (int s = 0; s < S_tot; ++s) {
                smem_dlogit[s] = smem_w[s] * (dw[s] - dot_w_dw);
            }
        }

        __syncthreads();

        if (valid) {
            for (int s = 0; s < S_tot; ++s) {
                float ws = smem_w[s];
                float dl = smem_dlogit[s];
                float ir = smem_ir[s];
                float u  = smem_u[s];
                float dl_ir = dl * ir;
                float coeff_v = -(dl_ir * u * ir * ir * inv_D);

                float vf[8];
                unpack_bf16x8(v_reg[s], vf);
                float dvf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dq_acc[j] = fmaf(dl_ir, vf[j], dq_acc[j]);
                    dvf[j] = fmaf(ws, gof[j], fmaf(dl_ir, qf[j], coeff_v * vf[j]));
                }
                __nv_bfloat16* dst = (s < S) ? (dv_hist + (size_t)s * stride_s + tok_off) : (dpartial + tok_off);
                *reinterpret_cast<uint4*>(dst + col) = pack_bf16x8(dvf);
            }
        }

        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            atomicAdd(dq_fp32 + col + j, dq_acc[j]);
        }
    }
}
"""


@torch.library.custom_op("autoresearch::laminar_block_attnres_fwd", mutates_args=())
def _laminar_block_attnres_fwd(
    v_hist: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    has_partial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    S = int(v_hist.shape[0])
    D = int(v_hist.shape[-1])
    N = int(v_hist.numel() // (S * D))
    S_tot = S + (1 if has_partial else 0)

    vh_c = v_hist.contiguous().to(torch.bfloat16)
    p_c = partial.contiguous().to(torch.bfloat16) if has_partial else vh_c
    q_c = query.contiguous().to(torch.bfloat16)

    out = torch.empty((N, D), device=v_hist.device, dtype=torch.bfloat16)
    w_out = torch.empty((S_tot, N), device=v_hist.device, dtype=torch.float32)
    ir_out = torch.empty((S_tot, N), device=v_hist.device, dtype=torch.float32)
    dot_out = torch.empty((S_tot, N), device=v_hist.device, dtype=torch.float32)

    runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_CUDA, "laminar_block_attnres_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(vh_c.data_ptr())),
        ctypes.c_uint64(int(p_c.data_ptr()) if has_partial else 0),
        ctypes.c_uint64(int(q_c.data_ptr())),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_uint64(int(w_out.data_ptr())),
        ctypes.c_uint64(int(ir_out.data_ptr())),
        ctypes.c_uint64(int(dot_out.data_ptr())),
        ctypes.c_int32(S),
        ctypes.c_int32(1 if has_partial else 0),
        ctypes.c_int32(N),
        ctypes.c_int32(D),
    ]
    stream = int(torch.cuda.current_stream(v_hist.device).cuda_stream)
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=stream)
    return out.view(*v_hist.shape[1:]), w_out, ir_out, dot_out


@_laminar_block_attnres_fwd.register_fake
def _(v_hist: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, has_partial: bool):
    S = int(v_hist.shape[0])
    D = int(v_hist.shape[-1])
    N = int(v_hist.numel() // (S * D))
    S_tot = S + (1 if has_partial else 0)
    return (
        torch.empty(v_hist.shape[1:], device=v_hist.device, dtype=torch.bfloat16),
        torch.empty((S_tot, N), device=v_hist.device, dtype=torch.float32),
        torch.empty((S_tot, N), device=v_hist.device, dtype=torch.float32),
        torch.empty((S_tot, N), device=v_hist.device, dtype=torch.float32),
    )


@torch.library.custom_op("autoresearch::laminar_block_attnres_bwd", mutates_args=())
def _laminar_block_attnres_bwd(
    grad_out: torch.Tensor,
    v_hist: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    w_saved: torch.Tensor,
    ir_saved: torch.Tensor,
    dot_saved: torch.Tensor,
    has_partial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    S = int(v_hist.shape[0])
    D = int(v_hist.shape[-1])
    N = int(v_hist.numel() // (S * D))

    go_c = grad_out.contiguous().to(torch.bfloat16)
    vh_c = v_hist.contiguous().to(torch.bfloat16)
    p_c = partial.contiguous().to(torch.bfloat16) if has_partial else vh_c
    q_c = query.contiguous().to(torch.bfloat16)

    dv_hist = torch.empty_like(vh_c)
    dpartial = torch.empty_like(p_c) if has_partial else torch.empty((1,), device=v_hist.device, dtype=torch.bfloat16)
    dq_fp32 = torch.zeros((D,), device=v_hist.device, dtype=torch.float32)

    runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_CUDA, "laminar_block_attnres_bwd_bf16")
    grid_x = min(N, 512)
    c_args = [
        ctypes.c_uint64(int(go_c.data_ptr())),
        ctypes.c_uint64(int(vh_c.data_ptr())),
        ctypes.c_uint64(int(p_c.data_ptr()) if has_partial else 0),
        ctypes.c_uint64(int(q_c.data_ptr())),
        ctypes.c_uint64(int(w_saved.data_ptr())),
        ctypes.c_uint64(int(ir_saved.data_ptr())),
        ctypes.c_uint64(int(dot_saved.data_ptr())),
        ctypes.c_uint64(int(dv_hist.data_ptr())),
        ctypes.c_uint64(int(dpartial.data_ptr()) if has_partial else 0),
        ctypes.c_uint64(int(dq_fp32.data_ptr())),
        ctypes.c_int32(S),
        ctypes.c_int32(1 if has_partial else 0),
        ctypes.c_int32(N),
        ctypes.c_int32(D),
    ]
    stream = int(torch.cuda.current_stream(v_hist.device).cuda_stream)
    runner.launch(fn, (grid_x, 1, 1), (128, 1, 1), c_args, stream=stream)
    return dv_hist, dpartial, dq_fp32.to(query.dtype)


@_laminar_block_attnres_bwd.register_fake
def _(
    grad_out: torch.Tensor,
    v_hist: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    w_saved: torch.Tensor,
    ir_saved: torch.Tensor,
    dot_saved: torch.Tensor,
    has_partial: bool,
):
    dp = torch.empty_like(partial, dtype=torch.bfloat16) if has_partial else torch.empty((1,), device=v_hist.device, dtype=torch.bfloat16)
    return (
        torch.empty_like(v_hist, dtype=torch.bfloat16),
        dp,
        torch.empty_like(query),
    )


def _block_attnres_setup(ctx, inputs, output):
    v_hist, partial, query, has_partial = inputs
    _out, w_out, ir_out, dot_out = output
    ctx.has_partial = bool(has_partial)
    ctx.v_dtype = v_hist.dtype
    ctx.p_dtype = partial.dtype
    ctx.save_for_backward(v_hist, partial if has_partial else v_hist.new_empty(0), query, w_out, ir_out, dot_out)


def _block_attnres_backward(ctx, grad_out, _gw, _gir, _gdot):
    v_hist, partial, query, w_out, ir_out, dot_out = ctx.saved_tensors
    dv_hist, dpartial, dq = _laminar_block_attnres_bwd(
        grad_out, v_hist, partial, query, w_out, ir_out, dot_out, ctx.has_partial
    )
    return (
        dv_hist.to(ctx.v_dtype),
        dpartial.to(ctx.p_dtype) if ctx.has_partial else None,
        dq,
        None,
    )


_laminar_block_attnres_fwd.register_autograd(_block_attnres_backward, setup_context=_block_attnres_setup)


def laminar_block_attnres(
    v_hist: torch.Tensor,
    partial: torch.Tensor | None,
    query: torch.Tensor,
) -> torch.Tensor:
    """
    1-pass register-resident Kimi Block AttnRes mixer (BF16 CUDA, S_tot <= 10, D <= 1024, D % 8 == 0).
    Falls back cleanly to standard PyTorch on CPU or unsupported shapes.
    """
    S = int(v_hist.shape[0])
    D = int(v_hist.shape[-1])
    has_partial = partial is not None
    if not has_partial and S == 1:
        return v_hist[0]
    S_tot = S + (1 if has_partial else 0)
    if (
        v_hist.is_cuda
        and v_hist.dtype == torch.bfloat16
        and S_tot <= 10
        and D <= 1024
        and (D % 8 == 0)
    ):
        p_arg = partial if has_partial else v_hist.new_empty(0)
        out, _, _, _ = _laminar_block_attnres_fwd(v_hist, p_arg, query, has_partial)
        return out
    # Reference fallback
    q = query.to(v_hist.dtype)
    k_hist = F.rms_norm(v_hist, (D,))
    logits_h = torch.matmul(k_hist, q)
    if not has_partial:
        w = F.softmax(logits_h.float(), dim=0).to(v_hist.dtype)
        return (w.unsqueeze(-1) * v_hist).sum(dim=0)
    assert partial is not None
    logit_p = torch.matmul(F.rms_norm(partial, (D,)), q).unsqueeze(0)
    w = F.softmax(torch.cat((logits_h, logit_p), dim=0).float(), dim=0).to(v_hist.dtype)
    return (w[:-1].unsqueeze(-1) * v_hist).sum(dim=0) + w[-1].unsqueeze(-1) * partial


# ======================================================================
# 2. FUSED DEEPSEEK mHC (REGISTER SINKHORN + PRE-MIX + POST-MIX, n=2, 4)
# ======================================================================

_MHC_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ void unpack_bf16x8(uint4 raw, float out[8]) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

// ----------------------------------------------------------------------
// 2a. Fused Mean-Across-Streams + RMSNorm (eliminates (N, D) mean buffer)
//     Input:  x_streams [N, n_streams, D] BF16
//     Output: u [N, D] BF16, inv_rms [N] FP32
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_mhc_mean_rmsnorm_fwd_bf16(
    const __nv_bfloat16* __restrict__ x_streams,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ inv_rms_out,
    int N,
    int n_streams,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);
    const float inv_s = 1.0f / (float)n_streams;
    const size_t base = (size_t)n * (size_t)n_streams * (size_t)D;

    float mf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        for (int s = 0; s < n_streams; ++s) {
            float vf[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(x_streams + base + (size_t)s * D + col), vf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) mf[j] += vf[j];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) mf[j] *= inv_s;
    }

    float l_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) l_sq += mf[j] * mf[j];
    l_sq = warp_reduce_sum(l_sq);

    __shared__ float smem_sq[4];
    __shared__ float smem_ir;
    if (lane == 0) smem_sq[warp] = l_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = smem_sq[0] + smem_sq[1] + smem_sq[2] + smem_sq[3];
        float ir = rsqrtf(tot / (float)D + 1e-6f);
        smem_ir = ir;
        inv_rms_out[n] = ir;
    }
    __syncthreads();

    if (valid) {
        float ir = smem_ir;
        float uf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) uf[j] = mf[j] * ir;
        *reinterpret_cast<uint4*>(u_out + (size_t)n * D + col) = pack_bf16x8(uf);
    }
}

extern "C" __global__ void laminar_mhc_mean_rmsnorm_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_u,
    const __nv_bfloat16* __restrict__ u_saved,
    const float* __restrict__ inv_rms_saved,
    __nv_bfloat16* __restrict__ dx_streams,
    int N,
    int n_streams,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);

    float guf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float uf[8]  = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_u  + (size_t)n * D + col), guf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(u_saved + (size_t)n * D + col), uf);
    }
    float l_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) l_dot += guf[j] * uf[j];
    l_dot = warp_reduce_sum(l_dot);

    __shared__ float smem_dot[4];
    __shared__ float smem_mean_dot;
    if (lane == 0) smem_dot[warp] = l_dot;
    __syncthreads();
    if (tid == 0) {
        smem_mean_dot = (smem_dot[0] + smem_dot[1] + smem_dot[2] + smem_dot[3]) / (float)D;
    }
    __syncthreads();

    if (valid) {
        float scale = inv_rms_saved[n] / (float)n_streams;
        float mdot = smem_mean_dot;
        float dxf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dxf[j] = scale * (guf[j] - uf[j] * mdot);
        }
        uint4 packed = pack_bf16x8(dxf);
        const size_t base = (size_t)n * (size_t)n_streams * (size_t)D;
        for (int s = 0; s < n_streams; ++s) {
            *reinterpret_cast<uint4*>(dx_streams + base + (size_t)s * D + col) = packed;
        }
    }
}

// ----------------------------------------------------------------------
// 2b. Fused mHC Pre-Mix Fwd:
//     Computes softmax(r_pre+b_pre), 2*sigmoid(r_post+b_post),
//     K-iter Sinkhorn-Knopp(r_res+b_res) in registers (n <= 4),
//     AND x_in[n, d] = sum_i h_pre[n, i] * x_streams[n, i, d].
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_mhc_pre_mix_fwd_bf16(
    const __nv_bfloat16* __restrict__ x_streams,  // [N, n_s, D]
    const __nv_bfloat16* __restrict__ raw,        // [N, 2*n_s + n_s*n_s]
    const float* __restrict__ b_pre,              // [n_s]
    const float* __restrict__ b_post,             // [n_s]
    const float* __restrict__ b_res,              // [n_s, n_s]
    __nv_bfloat16* __restrict__ x_in_out,         // [N, D]
    float* __restrict__ h_pre_out,                // [N, n_s]
    float* __restrict__ h_post_out,               // [N, n_s]
    float* __restrict__ h_res_out,                // [N, n_s, n_s]
    int N,
    int n_s,
    int D,
    int sinkhorn_iters
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int col = tid * 8;
    const int raw_dim = 2 * n_s + n_s * n_s;

    __shared__ float s_hpre[4];

    if (tid == 0) {
        const __nv_bfloat16* r = raw + (size_t)n * raw_dim;
        // 1. h_pre = softmax(r_pre + b_pre)
        float lp[4];
        float mx = -1e30f;
        for (int i = 0; i < n_s; ++i) {
            lp[i] = __bfloat162float(r[i]) + b_pre[i];
            if (lp[i] > mx) mx = lp[i];
        }
        float se = 0.0f;
        for (int i = 0; i < n_s; ++i) {
            lp[i] = __expf(lp[i] - mx);
            se += lp[i];
        }
        float inv_se = 1.0f / se;
        for (int i = 0; i < n_s; ++i) {
            float hp = lp[i] * inv_se;
            s_hpre[i] = hp;
            h_pre_out[(size_t)n * n_s + i] = hp;
        }

        // 2. h_post = 2 * sigmoid(r_post + b_post)
        for (int i = 0; i < n_s; ++i) {
            float z = __bfloat162float(r[n_s + i]) + b_post[i];
            float sig = 1.0f / (1.0f + __expf(-z));
            h_post_out[(size_t)n * n_s + i] = 2.0f * sig;
        }

        // 3. Sinkhorn-Knopp in registers (max 4x4 = 16 floats)
        float M[16];
        for (int ij = 0; ij < n_s * n_s; ++ij) {
            float z = __bfloat162float(r[2 * n_s + ij]) + b_res[ij];
            z = fminf(fmaxf(z, -10.0f), 10.0f);
            M[ij] = __expf(z);
        }
        for (int it = 0; it < sinkhorn_iters; ++it) {
            // Row norm
            for (int i = 0; i < n_s; ++i) {
                float rs = 0.0f;
                for (int j = 0; j < n_s; ++j) rs += M[i * n_s + j];
                float inv_r = 1.0f / fmaxf(rs, 1e-6f);
                for (int j = 0; j < n_s; ++j) M[i * n_s + j] *= inv_r;
            }
            // Col norm
            for (int j = 0; j < n_s; ++j) {
                float cs = 0.0f;
                for (int i = 0; i < n_s; ++i) cs += M[i * n_s + j];
                float inv_c = 1.0f / fmaxf(cs, 1e-6f);
                for (int i = 0; i < n_s; ++i) M[i * n_s + j] *= inv_c;
            }
        }
        for (int ij = 0; ij < n_s * n_s; ++ij) {
            h_res_out[(size_t)n * (n_s * n_s) + ij] = M[ij];
        }
    }

    __syncthreads();

    if (col < D) {
        const size_t base = (size_t)n * (size_t)n_s * (size_t)D;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < n_s; ++i) {
            float w = s_hpre[i];
            float vf[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(x_streams + base + (size_t)i * D + col), vf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, vf[j], acc[j]);
        }
        *reinterpret_cast<uint4*>(x_in_out + (size_t)n * D + col) = pack_bf16x8(acc);
    }
}

// ----------------------------------------------------------------------
// 2c. Fused mHC Pre-Mix Bwd (persistent CTA, ZERO register spills:
//     Sinkhorn replay history lives in __shared__, not per-thread local mem!)
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_mhc_pre_mix_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_x_in,   // [N, D]
    const float* __restrict__ grad_h_post,         // [N, n_s]
    const float* __restrict__ grad_h_res,          // [N, n_s, n_s]
    const __nv_bfloat16* __restrict__ x_streams,   // [N, n_s, D]
    const __nv_bfloat16* __restrict__ raw,         // [N, raw_dim]
    const float* __restrict__ b_res,               // [n_s, n_s]
    const float* __restrict__ h_pre_saved,         // [N, n_s]
    const float* __restrict__ h_post_saved,        // [N, n_s]
    __nv_bfloat16* __restrict__ dx_streams,        // [N, n_s, D]
    __nv_bfloat16* __restrict__ d_raw,             // [N, raw_dim]
    float* __restrict__ db_pre,                    // [n_s] zeroed
    float* __restrict__ db_post,                   // [n_s] zeroed
    float* __restrict__ db_res,                    // [n_s*n_s] zeroed
    int N,
    int n_s,
    int D,
    int sinkhorn_iters
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);
    const int raw_dim = 2 * n_s + n_s * n_s;

    __shared__ float smem_dhpre[4][4];
    __shared__ float s_lb_pre[4];
    __shared__ float s_lb_post[4];
    __shared__ float s_lb_res[16];
    __shared__ float s_A_hist[8][16];
    __shared__ float s_B_hist[8][16];
    __shared__ float s_R_inv[8][4];
    __shared__ float s_C_inv[8][4];

    if (tid == 0) {
        for (int i = 0; i < 4; ++i) { s_lb_pre[i] = 0.0f; s_lb_post[i] = 0.0f; }
        for (int i = 0; i < 16; ++i) s_lb_res[i] = 0.0f;
    }

    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const size_t base = (size_t)n * (size_t)n_s * (size_t)D;
        float gxf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_x_in + (size_t)n * D + col), gxf);
        }

        for (int i = 0; i < n_s; ++i) {
            float hp = h_pre_saved[(size_t)n * n_s + i];
            float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid) {
                unpack_bf16x8(*reinterpret_cast<const uint4*>(x_streams + base + (size_t)i * D + col), vf);
                float dxf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) dxf[j] = hp * gxf[j];
                *reinterpret_cast<uint4*>(dx_streams + base + (size_t)i * D + col) = pack_bf16x8(dxf);
            }
            float l_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) l_dot += gxf[j] * vf[j];
            l_dot = warp_reduce_sum(l_dot);
            if (lane == 0) smem_dhpre[warp][i] = l_dot;
        }

        __syncthreads();

        if (tid == 0) {
            __nv_bfloat16* dr = d_raw + (size_t)n * raw_dim;
            float dhp[4];
            float dot_hp = 0.0f;
            for (int i = 0; i < n_s; ++i) {
                dhp[i] = smem_dhpre[0][i] + smem_dhpre[1][i] + smem_dhpre[2][i] + smem_dhpre[3][i];
                dot_hp += h_pre_saved[(size_t)n * n_s + i] * dhp[i];
            }
            for (int i = 0; i < n_s; ++i) {
                float g = h_pre_saved[(size_t)n * n_s + i] * (dhp[i] - dot_hp);
                dr[i] = __float2bfloat16_rn(g);
                s_lb_pre[i] += g;
            }

            for (int i = 0; i < n_s; ++i) {
                float hp = h_post_saved[(size_t)n * n_s + i];
                float g = grad_h_post[(size_t)n * n_s + i] * hp * (1.0f - 0.5f * hp);
                dr[n_s + i] = __float2bfloat16_rn(g);
                s_lb_post[i] += g;
            }

            const __nv_bfloat16* r = raw + (size_t)n * raw_dim;
            float M0[16];
            float clamped_mask[16];
            float cur[16];
            for (int ij = 0; ij < n_s * n_s; ++ij) {
                float z = __bfloat162float(r[2 * n_s + ij]) + b_res[ij];
                clamped_mask[ij] = (z > -10.0f && z < 10.0f) ? 1.0f : 0.0f;
                z = fminf(fmaxf(z, -10.0f), 10.0f);
                M0[ij] = __expf(z);
                cur[ij] = M0[ij];
            }
            int iters = sinkhorn_iters < 8 ? sinkhorn_iters : 8;
            for (int it = 0; it < iters; ++it) {
                for (int i = 0; i < n_s; ++i) {
                    float rs = 0.0f;
                    for (int j = 0; j < n_s; ++j) rs += cur[i * n_s + j];
                    float ir = 1.0f / fmaxf(rs, 1e-6f);
                    s_R_inv[it][i] = (rs > 1e-6f) ? ir : 0.0f;
                    for (int j = 0; j < n_s; ++j) {
                        cur[i * n_s + j] *= ir;
                        s_A_hist[it][i * n_s + j] = cur[i * n_s + j];
                    }
                }
                for (int j = 0; j < n_s; ++j) {
                    float cs = 0.0f;
                    for (int i = 0; i < n_s; ++i) cs += cur[i * n_s + j];
                    float ic = 1.0f / fmaxf(cs, 1e-6f);
                    s_C_inv[it][j] = (cs > 1e-6f) ? ic : 0.0f;
                    for (int i = 0; i < n_s; ++i) {
                        cur[i * n_s + j] *= ic;
                        s_B_hist[it][i * n_s + j] = cur[i * n_s + j];
                    }
                }
            }
            float dM[16];
            for (int ij = 0; ij < n_s * n_s; ++ij) dM[ij] = grad_h_res[(size_t)n * (n_s * n_s) + ij];
            for (int it = iters - 1; it >= 0; --it) {
                for (int j = 0; j < n_s; ++j) {
                    float dot_c = 0.0f;
                    for (int i = 0; i < n_s; ++i) dot_c += dM[i * n_s + j] * s_B_hist[it][i * n_s + j];
                    float ic = s_C_inv[it][j];
                    for (int i = 0; i < n_s; ++i) dM[i * n_s + j] = (dM[i * n_s + j] - dot_c) * ic;
                }
                for (int i = 0; i < n_s; ++i) {
                    float dot_r = 0.0f;
                    for (int j = 0; j < n_s; ++j) dot_r += dM[i * n_s + j] * s_A_hist[it][i * n_s + j];
                    float ir = s_R_inv[it][i];
                    for (int j = 0; j < n_s; ++j) dM[i * n_s + j] = (dM[i * n_s + j] - dot_r) * ir;
                }
            }
            for (int ij = 0; ij < n_s * n_s; ++ij) {
                float g = dM[ij] * M0[ij] * clamped_mask[ij];
                dr[2 * n_s + ij] = __float2bfloat16_rn(g);
                s_lb_res[ij] += g;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int i = 0; i < n_s; ++i) {
            atomicAdd(db_pre + i, s_lb_pre[i]);
            atomicAdd(db_post + i, s_lb_post[i]);
        }
        for (int ij = 0; ij < n_s * n_s; ++ij) {
            atomicAdd(db_res + ij, s_lb_res[ij]);
        }
    }
}

// ----------------------------------------------------------------------
// 2d. Fused mHC Post-Mix Fwd + Bwd (templated on N_S=2,4 for 0-spill occupancy!)
// ----------------------------------------------------------------------
template<int N_S>
static __device__ __forceinline__ void mhc_post_mix_fwd_impl(
    const __nv_bfloat16* __restrict__ x_streams,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    __nv_bfloat16* __restrict__ out,
    int N,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int col = threadIdx.x * 8;
    if (col >= D) return;

    const size_t base = (size_t)n * (size_t)N_S * (size_t)D;
    float xs[N_S][8];
    #pragma unroll
    for (int j = 0; j < N_S; ++j) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x_streams + base + (size_t)j * D + col), xs[j]);
    }
    float yf[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(y + (size_t)n * D + col), yf);

    const float* hr = h_res + (size_t)n * (N_S * N_S);
    const float* hp = h_post + (size_t)n * N_S;

    #pragma unroll
    for (int i = 0; i < N_S; ++i) {
        float hpi = hp[i];
        float acc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = hpi * yf[k];
        #pragma unroll
        for (int j = 0; j < N_S; ++j) {
            float hij = hr[i * N_S + j];
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(hij, xs[j][k], acc[k]);
        }
        *reinterpret_cast<uint4*>(out + base + (size_t)i * D + col) = pack_bf16x8(acc);
    }
}

template<int N_S>
static __device__ __forceinline__ void mhc_post_mix_bwd_impl(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ x_streams,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    __nv_bfloat16* __restrict__ dx_streams,
    __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dh_res,
    float* __restrict__ dh_post,
    int N,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);
    const size_t base = (size_t)n * (size_t)N_S * (size_t)D;

    float go[N_S][8];
    float xs[N_S][8];
    float yf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        #pragma unroll
        for (int i = 0; i < N_S; ++i) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_out  + base + (size_t)i * D + col), go[i]);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(x_streams + base + (size_t)i * D + col), xs[i]);
        }
        unpack_bf16x8(*reinterpret_cast<const uint4*>(y + (size_t)n * D + col), yf);
    } else {
        #pragma unroll
        for (int i = 0; i < N_S; ++i) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) { go[i][k] = 0.0f; xs[i][k] = 0.0f; }
        }
    }

    const float* hr = h_res + (size_t)n * (N_S * N_S);
    const float* hp = h_post + (size_t)n * N_S;

    if (valid) {
        float dyf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < N_S; ++i) {
            float hpi = hp[i];
            #pragma unroll
            for (int k = 0; k < 8; ++k) dyf[k] = fmaf(hpi, go[i][k], dyf[k]);
        }
        *reinterpret_cast<uint4*>(dy + (size_t)n * D + col) = pack_bf16x8(dyf);

        #pragma unroll
        for (int j = 0; j < N_S; ++j) {
            float dxf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < N_S; ++i) {
                float hij = hr[i * N_S + j];
                #pragma unroll
                for (int k = 0; k < 8; ++k) dxf[k] = fmaf(hij, go[i][k], dxf[k]);
            }
            *reinterpret_cast<uint4*>(dx_streams + base + (size_t)j * D + col) = pack_bf16x8(dxf);
        }
    }

    __shared__ float smem_dhp[4][N_S];
    __shared__ float smem_dhr[4][N_S * N_S];

    #pragma unroll
    for (int i = 0; i < N_S; ++i) {
        float dp = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dp += go[i][k] * yf[k];
        dp = warp_reduce_sum(dp);
        if (lane == 0) smem_dhp[warp][i] = dp;

        #pragma unroll
        for (int j = 0; j < N_S; ++j) {
            float dr = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dr += go[i][k] * xs[j][k];
            dr = warp_reduce_sum(dr);
            if (lane == 0) smem_dhr[warp][i * N_S + j] = dr;
        }
    }

    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < N_S; ++i) {
            dh_post[(size_t)n * N_S + i] =
                smem_dhp[0][i] + smem_dhp[1][i] + smem_dhp[2][i] + smem_dhp[3][i];
        }
        #pragma unroll
        for (int ij = 0; ij < N_S * N_S; ++ij) {
            dh_res[(size_t)n * (N_S * N_S) + ij] =
                smem_dhr[0][ij] + smem_dhr[1][ij] + smem_dhr[2][ij] + smem_dhr[3][ij];
        }
    }
}

extern "C" __global__ void laminar_mhc_post_mix_fwd_bf16(
    const __nv_bfloat16* __restrict__ x_streams,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    __nv_bfloat16* __restrict__ out,
    int N,
    int n_s,
    int D
) {
    if (n_s == 2) mhc_post_mix_fwd_impl<2>(x_streams, y, h_res, h_post, out, N, D);
    else          mhc_post_mix_fwd_impl<4>(x_streams, y, h_res, h_post, out, N, D);
}

extern "C" __global__ void laminar_mhc_post_mix_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ x_streams,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    __nv_bfloat16* __restrict__ dx_streams,
    __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dh_res,
    float* __restrict__ dh_post,
    int N,
    int n_s,
    int D
) {
    if (n_s == 2) mhc_post_mix_bwd_impl<2>(grad_out, x_streams, y, h_res, h_post, dx_streams, dy, dh_res, dh_post, N, D);
    else          mhc_post_mix_bwd_impl<4>(grad_out, x_streams, y, h_res, h_post, dx_streams, dy, dh_res, dh_post, N, D);
}
"""


# -- 2a. mHC Mean + RMSNorm custom op --

@torch.library.custom_op("autoresearch::laminar_mhc_mean_rmsnorm_fwd", mutates_args=())
def _laminar_mhc_mean_rmsnorm_fwd(x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    N = int(x_streams.numel() // (n_s * D))
    xc = x_streams.contiguous().to(torch.bfloat16)
    u = torch.empty((N, D), device=xc.device, dtype=torch.bfloat16)
    ir = torch.empty((N,), device=xc.device, dtype=torch.float32)
    runner, fn = _get_laminar_fn(_MHC_CUDA, "laminar_mhc_mean_rmsnorm_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(u.data_ptr())),
        ctypes.c_uint64(int(ir.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(n_s),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return u.view(*x_streams.shape[:-2], D), ir


@_laminar_mhc_mean_rmsnorm_fwd.register_fake
def _(x_streams: torch.Tensor):
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    N = int(x_streams.numel() // (n_s * D))
    return (
        torch.empty((*x_streams.shape[:-2], D), device=x_streams.device, dtype=torch.bfloat16),
        torch.empty((N,), device=x_streams.device, dtype=torch.float32),
    )


@torch.library.custom_op("autoresearch::laminar_mhc_mean_rmsnorm_bwd", mutates_args=())
def _laminar_mhc_mean_rmsnorm_bwd(
    grad_u: torch.Tensor, u_saved: torch.Tensor, ir_saved: torch.Tensor, n_streams: int
) -> torch.Tensor:
    D = int(u_saved.shape[-1])
    N = int(u_saved.numel() // D)
    gu_c = grad_u.contiguous().to(torch.bfloat16)
    u_c = u_saved.contiguous().to(torch.bfloat16)
    dx = torch.empty((*u_saved.shape[:-1], n_streams, D), device=u_c.device, dtype=torch.bfloat16)
    runner, fn = _get_laminar_fn(_MHC_CUDA, "laminar_mhc_mean_rmsnorm_bwd_bf16")
    c_args = [
        ctypes.c_uint64(int(gu_c.data_ptr())),
        ctypes.c_uint64(int(u_c.data_ptr())),
        ctypes.c_uint64(int(ir_saved.data_ptr())),
        ctypes.c_uint64(int(dx.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(n_streams),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(u_c.device).cuda_stream))
    return dx


@_laminar_mhc_mean_rmsnorm_bwd.register_fake
def _(grad_u: torch.Tensor, u_saved: torch.Tensor, ir_saved: torch.Tensor, n_streams: int):
    D = int(u_saved.shape[-1])
    return torch.empty((*u_saved.shape[:-1], n_streams, D), device=u_saved.device, dtype=torch.bfloat16)


def _mhc_mr_setup(ctx, inputs, output):
    (x_streams,) = inputs
    u, ir = output
    ctx.n_streams = int(x_streams.shape[-2])
    ctx.x_dtype = x_streams.dtype
    ctx.save_for_backward(u, ir)


def _mhc_mr_bwd(ctx, grad_u, _gir):
    u, ir = ctx.saved_tensors
    return _laminar_mhc_mean_rmsnorm_bwd(grad_u, u, ir, ctx.n_streams).to(ctx.x_dtype)


_laminar_mhc_mean_rmsnorm_fwd.register_autograd(_mhc_mr_bwd, setup_context=_mhc_mr_setup)


def laminar_mhc_mean_rmsnorm(x_streams: torch.Tensor) -> torch.Tensor:
    D = int(x_streams.shape[-1])
    n_s = int(x_streams.shape[-2])
    if x_streams.is_cuda and x_streams.dtype == torch.bfloat16 and n_s <= 4 and D <= 1024 and (D % 8 == 0):
        u, _ = _laminar_mhc_mean_rmsnorm_fwd(x_streams)
        return u
    return F.rms_norm(x_streams.mean(dim=-2), (D,))


# -- 2b. mHC Pre-Mix custom op --

@torch.library.custom_op("autoresearch::laminar_mhc_pre_mix_fwd", mutates_args=())
def _laminar_mhc_pre_mix_fwd(
    x_streams: torch.Tensor,
    raw: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    N = int(x_streams.numel() // (n_s * D))

    xc = x_streams.contiguous().to(torch.bfloat16)
    rc = raw.contiguous().to(torch.bfloat16)
    bp = b_pre.contiguous().float()
    bpo = b_post.contiguous().float()
    br = b_res.contiguous().float()

    x_in = torch.empty((N, D), device=xc.device, dtype=torch.bfloat16)
    h_pre = torch.empty((N, n_s), device=xc.device, dtype=torch.float32)
    h_post = torch.empty((N, n_s), device=xc.device, dtype=torch.float32)
    h_res = torch.empty((N, n_s, n_s), device=xc.device, dtype=torch.float32)

    runner, fn = _get_laminar_fn(_MHC_CUDA, "laminar_mhc_pre_mix_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(rc.data_ptr())),
        ctypes.c_uint64(int(bp.data_ptr())),
        ctypes.c_uint64(int(bpo.data_ptr())),
        ctypes.c_uint64(int(br.data_ptr())),
        ctypes.c_uint64(int(x_in.data_ptr())),
        ctypes.c_uint64(int(h_pre.data_ptr())),
        ctypes.c_uint64(int(h_post.data_ptr())),
        ctypes.c_uint64(int(h_res.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(n_s),
        ctypes.c_int32(D),
        ctypes.c_int32(sinkhorn_iters),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    prefix = x_streams.shape[:-2]
    return x_in.view(*prefix, D), h_res.view(*prefix, n_s, n_s), h_post.view(*prefix, n_s), h_pre.view(*prefix, n_s)


@_laminar_mhc_pre_mix_fwd.register_fake
def _(x_streams, raw, b_pre, b_post, b_res, sinkhorn_iters):
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    prefix = x_streams.shape[:-2]
    return (
        torch.empty((*prefix, D), device=x_streams.device, dtype=torch.bfloat16),
        torch.empty((*prefix, n_s, n_s), device=x_streams.device, dtype=torch.float32),
        torch.empty((*prefix, n_s), device=x_streams.device, dtype=torch.float32),
        torch.empty((*prefix, n_s), device=x_streams.device, dtype=torch.float32),
    )


@torch.library.custom_op("autoresearch::laminar_mhc_pre_mix_bwd", mutates_args=())
def _laminar_mhc_pre_mix_bwd(
    grad_x_in: torch.Tensor,
    grad_h_res: torch.Tensor,
    grad_h_post: torch.Tensor,
    x_streams: torch.Tensor,
    raw: torch.Tensor,
    b_res: torch.Tensor,
    h_pre: torch.Tensor,
    h_post: torch.Tensor,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    N = int(x_streams.numel() // (n_s * D))

    gx = grad_x_in.contiguous().to(torch.bfloat16)
    ghr = grad_h_res.contiguous().float()
    ghp = grad_h_post.contiguous().float()
    xc = x_streams.contiguous().to(torch.bfloat16)
    rc = raw.contiguous().to(torch.bfloat16)
    br = b_res.contiguous().float()
    hpre_c = h_pre.contiguous().float()
    hpost_c = h_post.contiguous().float()

    dx = torch.empty_like(xc)
    dr = torch.empty_like(rc)
    db_pre = torch.zeros((n_s,), device=xc.device, dtype=torch.float32)
    db_post = torch.zeros((n_s,), device=xc.device, dtype=torch.float32)
    db_res = torch.zeros((n_s, n_s), device=xc.device, dtype=torch.float32)

    runner, fn = _get_laminar_fn(_MHC_CUDA, "laminar_mhc_pre_mix_bwd_bf16")
    grid_x = min(N, 512)
    c_args = [
        ctypes.c_uint64(int(gx.data_ptr())),
        ctypes.c_uint64(int(ghp.data_ptr())),
        ctypes.c_uint64(int(ghr.data_ptr())),
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(rc.data_ptr())),
        ctypes.c_uint64(int(br.data_ptr())),
        ctypes.c_uint64(int(hpre_c.data_ptr())),
        ctypes.c_uint64(int(hpost_c.data_ptr())),
        ctypes.c_uint64(int(dx.data_ptr())),
        ctypes.c_uint64(int(dr.data_ptr())),
        ctypes.c_uint64(int(db_pre.data_ptr())),
        ctypes.c_uint64(int(db_post.data_ptr())),
        ctypes.c_uint64(int(db_res.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(n_s),
        ctypes.c_int32(D),
        ctypes.c_int32(sinkhorn_iters),
    ]
    runner.launch(fn, (grid_x, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return dx, dr, db_pre, db_post, db_res


@_laminar_mhc_pre_mix_bwd.register_fake
def _(grad_x_in, grad_h_res, grad_h_post, x_streams, raw, b_res, h_pre, h_post, sinkhorn_iters):
    n_s = int(x_streams.shape[-2])
    return (
        torch.empty_like(x_streams, dtype=torch.bfloat16),
        torch.empty_like(raw, dtype=torch.bfloat16),
        torch.empty((n_s,), device=x_streams.device, dtype=torch.float32),
        torch.empty((n_s,), device=x_streams.device, dtype=torch.float32),
        torch.empty((n_s, n_s), device=x_streams.device, dtype=torch.float32),
    )


def _mhc_pre_setup(ctx, inputs, output):
    x_streams, raw, b_pre, b_post, b_res, sinkhorn_iters = inputs
    _x_in, _h_res, h_post, h_pre = output
    ctx.sinkhorn_iters = int(sinkhorn_iters)
    ctx.x_dtype = x_streams.dtype
    ctx.r_dtype = raw.dtype
    ctx.b_dtypes = (b_pre.dtype, b_post.dtype, b_res.dtype)
    ctx.save_for_backward(x_streams, raw, b_res, h_pre, h_post)


def _mhc_pre_bwd(ctx, grad_x_in, grad_h_res, grad_h_post, _ghpre):
    x_streams, raw, b_res, h_pre, h_post = ctx.saved_tensors
    dx, dr, dbp, dbpo, dbr = _laminar_mhc_pre_mix_bwd(
        grad_x_in, grad_h_res, grad_h_post, x_streams, raw, b_res, h_pre, h_post, ctx.sinkhorn_iters
    )
    return (
        dx.to(ctx.x_dtype),
        dr.to(ctx.r_dtype),
        dbp.to(ctx.b_dtypes[0]),
        dbpo.to(ctx.b_dtypes[1]),
        dbr.to(ctx.b_dtypes[2]),
        None,
    )


_laminar_mhc_pre_mix_fwd.register_autograd(_mhc_pre_bwd, setup_context=_mhc_pre_setup)


# -- 2c. mHC Post-Mix custom op --

@torch.library.custom_op("autoresearch::laminar_mhc_post_mix_fwd", mutates_args=())
def _laminar_mhc_post_mix_fwd(
    x_streams: torch.Tensor,
    y: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
) -> torch.Tensor:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    N = int(x_streams.numel() // (n_s * D))

    xc = x_streams.contiguous().to(torch.bfloat16)
    yc = y.contiguous().to(torch.bfloat16)
    hrc = h_res.contiguous().float()
    hpc = h_post.contiguous().float()
    out = torch.empty_like(xc)

    runner, fn = _get_laminar_fn(_MHC_CUDA, "laminar_mhc_post_mix_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(yc.data_ptr())),
        ctypes.c_uint64(int(hrc.data_ptr())),
        ctypes.c_uint64(int(hpc.data_ptr())),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(n_s),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return out


@_laminar_mhc_post_mix_fwd.register_fake
def _(x_streams, y, h_res, h_post):
    return torch.empty_like(x_streams, dtype=torch.bfloat16)


@torch.library.custom_op("autoresearch::laminar_mhc_post_mix_bwd", mutates_args=())
def _laminar_mhc_post_mix_bwd(
    grad_out: torch.Tensor,
    x_streams: torch.Tensor,
    y: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    N = int(x_streams.numel() // (n_s * D))

    goc = grad_out.contiguous().to(torch.bfloat16)
    xc = x_streams.contiguous().to(torch.bfloat16)
    yc = y.contiguous().to(torch.bfloat16)
    hrc = h_res.contiguous().float()
    hpc = h_post.contiguous().float()

    dx = torch.empty_like(xc)
    dy = torch.empty_like(yc)
    dhr = torch.empty_like(hrc)
    dhp = torch.empty_like(hpc)

    runner, fn = _get_laminar_fn(_MHC_CUDA, "laminar_mhc_post_mix_bwd_bf16")
    c_args = [
        ctypes.c_uint64(int(goc.data_ptr())),
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(yc.data_ptr())),
        ctypes.c_uint64(int(hrc.data_ptr())),
        ctypes.c_uint64(int(hpc.data_ptr())),
        ctypes.c_uint64(int(dx.data_ptr())),
        ctypes.c_uint64(int(dy.data_ptr())),
        ctypes.c_uint64(int(dhr.data_ptr())),
        ctypes.c_uint64(int(dhp.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(n_s),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return dx, dy, dhr, dhp


@_laminar_mhc_post_mix_bwd.register_fake
def _(grad_out, x_streams, y, h_res, h_post):
    return (
        torch.empty_like(x_streams, dtype=torch.bfloat16),
        torch.empty_like(y, dtype=torch.bfloat16),
        torch.empty_like(h_res, dtype=torch.float32),
        torch.empty_like(h_post, dtype=torch.float32),
    )


def _mhc_post_setup(ctx, inputs, output):
    x_streams, y, h_res, h_post = inputs
    ctx.dtypes = (x_streams.dtype, y.dtype, h_res.dtype, h_post.dtype)
    ctx.save_for_backward(x_streams, y, h_res, h_post)


def _mhc_post_bwd(ctx, grad_out):
    x_streams, y, h_res, h_post = ctx.saved_tensors
    dx, dy, dhr, dhp = _laminar_mhc_post_mix_bwd(grad_out, x_streams, y, h_res, h_post)
    return (
        dx.to(ctx.dtypes[0]),
        dy.to(ctx.dtypes[1]),
        dhr.to(ctx.dtypes[2]),
        dhp.to(ctx.dtypes[3]),
    )


_laminar_mhc_post_mix_fwd.register_autograd(_mhc_post_bwd, setup_context=_mhc_post_setup)


def laminar_mhc_pre_mix(
    x_streams: torch.Tensor,
    raw: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    sinkhorn_iters: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    if (
        x_streams.is_cuda
        and x_streams.dtype == torch.bfloat16
        and n_s in (2, 4)
        and D <= 1024
        and (D % 8 == 0)
        and sinkhorn_iters <= 8
    ):
        x_in, h_res, h_post, _ = _laminar_mhc_pre_mix_fwd(x_streams, raw, b_pre, b_post, b_res, sinkhorn_iters)
        return x_in, h_res, h_post
    # Reference fallback
    r_pre, r_post, r_res = raw.split([n_s, n_s, n_s * n_s], dim=-1)
    h_pre = F.softmax((r_pre + b_pre).float(), dim=-1).to(x_streams.dtype)
    h_post = (2.0 * torch.sigmoid((r_post + b_post).float())).to(x_streams.dtype)
    M = torch.exp((r_res.view(*x_streams.shape[:-2], n_s, n_s) + b_res).float().clamp(-10.0, 10.0))
    for _ in range(sinkhorn_iters):
        M = M / M.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        M = M / M.sum(dim=-2, keepdim=True).clamp_min(1e-6)
    h_res = M.to(x_streams.dtype)
    x_in = torch.einsum("btn,btnd->btd", h_pre, x_streams)
    return x_in, h_res, h_post


def laminar_mhc_post_mix(
    x_streams: torch.Tensor,
    y: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
) -> torch.Tensor:
    n_s = int(x_streams.shape[-2])
    D = int(x_streams.shape[-1])
    if x_streams.is_cuda and x_streams.dtype == torch.bfloat16 and n_s in (2, 4) and D <= 1024 and (D % 8 == 0):
        return _laminar_mhc_post_mix_fwd(x_streams, y, h_res, h_post)
    mixed = torch.einsum("btnm,btmd->btnd", h_res.to(x_streams.dtype), x_streams)
    return mixed + h_post.to(x_streams.dtype).unsqueeze(-1) * y.unsqueeze(-2)


# ======================================================================
# 3. FUSED ZERO-ATOMIC MoE KERNELS (PERMUTE, RELU^2, GATHER-COMBINE)
# ======================================================================

_MOE_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ void unpack_bf16x8(uint4 raw, float out[8]) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

// 3a. Permute Fwd: x_sorted[p, :] = x[tok_idx[p], :]
extern "C" __global__ void laminar_moe_permute_fwd_bf16(
    const __nv_bfloat16* __restrict__ x,        // [N, D]
    const int32_t* __restrict__ tok_idx,        // [NK]
    __nv_bfloat16* __restrict__ x_sorted,       // [NK, D]
    int NK,
    int D
) {
    const int p = blockIdx.x;
    if (p >= NK) return;
    const int col = threadIdx.x * 8;
    if (col >= D) return;
    const int t = tok_idx[p];
    *reinterpret_cast<uint4*>(x_sorted + (size_t)p * D + col) =
        *reinterpret_cast<const uint4*>(x + (size_t)t * D + col);
}

// 3b. Permute Bwd (ZERO ATOMICS!): dx[t, :] = sum_k dx_sorted[inv_order[t*K + k], :]
extern "C" __global__ void laminar_moe_permute_bwd_bf16(
    const __nv_bfloat16* __restrict__ dx_sorted, // [NK, D]
    const int32_t* __restrict__ inv_order,       // [N, K]
    __nv_bfloat16* __restrict__ dx,              // [N, D]
    int N,
    int K,
    int D
) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const int col = threadIdx.x * 8;
    if (col >= D) return;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < K; ++k) {
        int p = inv_order[t * K + k];
        float vf[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(dx_sorted + (size_t)p * D + col), vf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += vf[j];
    }
    *reinterpret_cast<uint4*>(dx + (size_t)t * D + col) = pack_bf16x8(acc);
}

// 3c. Fused ReLU^2 Fwd & Bwd (vectorized uint4 = 8 BF16 per thread)
extern "C" __global__ void laminar_relu2_fwd_bf16(
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ h,
    size_t num_vec8
) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < num_vec8;
         idx += (size_t)gridDim.x * blockDim.x) {
        float vf[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(z)[idx], vf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float r = fmaxf(vf[j], 0.0f);
            vf[j] = r * r;
        }
        reinterpret_cast<uint4*>(h)[idx] = pack_bf16x8(vf);
    }
}

extern "C" __global__ void laminar_relu2_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_h,
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ grad_z,
    size_t num_vec8
) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < num_vec8;
         idx += (size_t)gridDim.x * blockDim.x) {
        float gf[8], zf[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(grad_h)[idx], gf);
        unpack_bf16x8(reinterpret_cast<const uint4*>(z)[idx], zf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float r = fmaxf(zf[j], 0.0f);
            gf[j] = gf[j] * (2.0f * r);
        }
        reinterpret_cast<uint4*>(grad_z)[idx] = pack_bf16x8(gf);
    }
}

// 3d. Zero-Atomic Gather-Combine Fwd:
//     out[t, :] = (has_shared ? y_shared[t, :] : 0) + sum_k top_w[t, k] * y_sorted[inv_order[t*K + k], :]
extern "C" __global__ void laminar_moe_combine_fwd_bf16(
    const __nv_bfloat16* __restrict__ y_sorted,  // [NK, D]
    const float* __restrict__ top_w,             // [N, K]
    const int32_t* __restrict__ inv_order,       // [N, K]
    const __nv_bfloat16* __restrict__ y_shared,  // [N, D] or nullptr
    __nv_bfloat16* __restrict__ out,             // [N, D]
    int N,
    int K,
    int D,
    int has_shared
) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const int col = threadIdx.x * 8;
    if (col >= D) return;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (has_shared) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(y_shared + (size_t)t * D + col), acc);
    }
    for (int k = 0; k < K; ++k) {
        int p = inv_order[t * K + k];
        float w = top_w[t * K + k];
        float yf[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(y_sorted + (size_t)p * D + col), yf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, yf[j], acc[j]);
    }
    *reinterpret_cast<uint4*>(out + (size_t)t * D + col) = pack_bf16x8(acc);
}

// 3e. Zero-Atomic Gather-Combine Bwd:
//     d_y_sorted[p, :] = top_w[t, k] * grad_out[t, :]  (unique p per (t,k) -> ZERO atomics!)
//     d_top_w[t, k]    = dot(grad_out[t, :], y_sorted[p, :])
extern "C" __global__ void laminar_moe_combine_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_out,  // [N, D]
    const __nv_bfloat16* __restrict__ y_sorted,  // [NK, D]
    const float* __restrict__ top_w,             // [N, K]
    const int32_t* __restrict__ inv_order,       // [N, K]
    __nv_bfloat16* __restrict__ dy_sorted,       // [NK, D]
    float* __restrict__ d_top_w,                 // [N, K]
    int N,
    int K,
    int D
) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);

    float gof[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_out + (size_t)t * D + col), gof);
    }

    __shared__ float smem_dw[4][8];
    for (int k = 0; k < K; ++k) {
        int p = inv_order[t * K + k];
        float w = top_w[t * K + k];
        float yf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(y_sorted + (size_t)p * D + col), yf);
            float dyf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dyf[j] = w * gof[j];
            *reinterpret_cast<uint4*>(dy_sorted + (size_t)p * D + col) = pack_bf16x8(dyf);
        }
        float l_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) l_dot += gof[j] * yf[j];
        l_dot = warp_reduce_sum(l_dot);
        if (lane == 0) smem_dw[warp][k] = l_dot;
    }

    __syncthreads();
    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            d_top_w[t * K + k] = smem_dw[0][k] + smem_dw[1][k] + smem_dw[2][k] + smem_dw[3][k];
        }
    }
}
"""


@torch.library.custom_op("autoresearch::laminar_moe_permute_fwd", mutates_args=())
def _laminar_moe_permute_fwd(x: torch.Tensor, tok_idx: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    NK = int(tok_idx.shape[0])
    D = int(x.shape[-1])
    xc = x.contiguous().to(torch.bfloat16)
    ti = tok_idx.contiguous().to(torch.int32)
    out = torch.empty((NK, D), device=xc.device, dtype=torch.bfloat16)
    runner, fn = _get_laminar_fn(_MOE_CUDA, "laminar_moe_permute_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(ti.data_ptr())),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_int32(NK),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (NK, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return out


@_laminar_moe_permute_fwd.register_fake
def _(x, tok_idx, inv_order):
    return torch.empty((int(tok_idx.shape[0]), int(x.shape[-1])), device=x.device, dtype=torch.bfloat16)


@torch.library.custom_op("autoresearch::laminar_moe_permute_bwd", mutates_args=())
def _laminar_moe_permute_bwd(dx_sorted: torch.Tensor, inv_order: torch.Tensor, N: int, K: int) -> torch.Tensor:
    D = int(dx_sorted.shape[-1])
    dxs = dx_sorted.contiguous().to(torch.bfloat16)
    io = inv_order.contiguous().to(torch.int32)
    dx = torch.empty((N, D), device=dxs.device, dtype=torch.bfloat16)
    runner, fn = _get_laminar_fn(_MOE_CUDA, "laminar_moe_permute_bwd_bf16")
    c_args = [
        ctypes.c_uint64(int(dxs.data_ptr())),
        ctypes.c_uint64(int(io.data_ptr())),
        ctypes.c_uint64(int(dx.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(K),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(dxs.device).cuda_stream))
    return dx


@_laminar_moe_permute_bwd.register_fake
def _(dx_sorted, inv_order, N, K):
    return torch.empty((N, int(dx_sorted.shape[-1])), device=dx_sorted.device, dtype=torch.bfloat16)


def _moe_perm_setup(ctx, inputs, output):
    x, _tok_idx, inv_order = inputs
    ctx.N = int(x.shape[0])
    ctx.K = int(inv_order.shape[1])
    ctx.x_dtype = x.dtype
    ctx.save_for_backward(inv_order)


def _moe_perm_bwd(ctx, grad_out):
    (inv_order,) = ctx.saved_tensors
    return _laminar_moe_permute_bwd(grad_out, inv_order, ctx.N, ctx.K).to(ctx.x_dtype), None, None


_laminar_moe_permute_fwd.register_autograd(_moe_perm_bwd, setup_context=_moe_perm_setup)


@torch.library.custom_op("autoresearch::laminar_relu2_fwd", mutates_args=())
def _laminar_relu2_fwd(z: torch.Tensor) -> torch.Tensor:
    zc = z.contiguous().to(torch.bfloat16)
    h = torch.empty_like(zc)
    num_vec8 = zc.numel() // 8
    runner, fn = _get_laminar_fn(_MOE_CUDA, "laminar_relu2_fwd_bf16")
    grid = min((num_vec8 + 255) // 256, 2048)
    c_args = [
        ctypes.c_uint64(int(zc.data_ptr())),
        ctypes.c_uint64(int(h.data_ptr())),
        ctypes.c_uint64(int(num_vec8)),
    ]
    runner.launch(fn, (grid, 1, 1), (256, 1, 1), c_args, stream=int(torch.cuda.current_stream(zc.device).cuda_stream))
    return h


@_laminar_relu2_fwd.register_fake
def _(z):
    return torch.empty_like(z, dtype=torch.bfloat16)


@torch.library.custom_op("autoresearch::laminar_relu2_bwd", mutates_args=())
def _laminar_relu2_bwd(grad_h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    gh = grad_h.contiguous().to(torch.bfloat16)
    zc = z.contiguous().to(torch.bfloat16)
    gz = torch.empty_like(zc)
    num_vec8 = zc.numel() // 8
    runner, fn = _get_laminar_fn(_MOE_CUDA, "laminar_relu2_bwd_bf16")
    grid = min((num_vec8 + 255) // 256, 2048)
    c_args = [
        ctypes.c_uint64(int(gh.data_ptr())),
        ctypes.c_uint64(int(zc.data_ptr())),
        ctypes.c_uint64(int(gz.data_ptr())),
        ctypes.c_uint64(int(num_vec8)),
    ]
    runner.launch(fn, (grid, 1, 1), (256, 1, 1), c_args, stream=int(torch.cuda.current_stream(zc.device).cuda_stream))
    return gz


@_laminar_relu2_bwd.register_fake
def _(grad_h, z):
    return torch.empty_like(z, dtype=torch.bfloat16)


def _relu2_setup(ctx, inputs, output):
    (z,) = inputs
    ctx.z_dtype = z.dtype
    ctx.save_for_backward(z)


def _relu2_bwd(ctx, grad_h):
    (z,) = ctx.saved_tensors
    return _laminar_relu2_bwd(grad_h, z).to(ctx.z_dtype)


_laminar_relu2_fwd.register_autograd(_relu2_bwd, setup_context=_relu2_setup)


@torch.library.custom_op("autoresearch::laminar_moe_combine_fwd", mutates_args=())
def _laminar_moe_combine_fwd(
    y_sorted: torch.Tensor,
    top_w: torch.Tensor,
    inv_order: torch.Tensor,
    y_shared: torch.Tensor,
    has_shared: bool,
) -> torch.Tensor:
    N = int(top_w.shape[0])
    K = int(top_w.shape[1])
    D = int(y_sorted.shape[-1])
    ys = y_sorted.contiguous().to(torch.bfloat16)
    tw = top_w.contiguous().float()
    io = inv_order.contiguous().to(torch.int32)
    ysh = y_shared.contiguous().to(torch.bfloat16) if has_shared else ys
    out = torch.empty((N, D), device=ys.device, dtype=torch.bfloat16)
    runner, fn = _get_laminar_fn(_MOE_CUDA, "laminar_moe_combine_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(ys.data_ptr())),
        ctypes.c_uint64(int(tw.data_ptr())),
        ctypes.c_uint64(int(io.data_ptr())),
        ctypes.c_uint64(int(ysh.data_ptr()) if has_shared else 0),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(K),
        ctypes.c_int32(D),
        ctypes.c_int32(1 if has_shared else 0),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(ys.device).cuda_stream))
    return out


@_laminar_moe_combine_fwd.register_fake
def _(y_sorted, top_w, inv_order, y_shared, has_shared):
    return torch.empty((int(top_w.shape[0]), int(y_sorted.shape[-1])), device=y_sorted.device, dtype=torch.bfloat16)


@torch.library.custom_op("autoresearch::laminar_moe_combine_bwd", mutates_args=())
def _laminar_moe_combine_bwd(
    grad_out: torch.Tensor,
    y_sorted: torch.Tensor,
    top_w: torch.Tensor,
    inv_order: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = int(top_w.shape[0])
    K = int(top_w.shape[1])
    D = int(y_sorted.shape[-1])
    go = grad_out.contiguous().to(torch.bfloat16)
    ys = y_sorted.contiguous().to(torch.bfloat16)
    tw = top_w.contiguous().float()
    io = inv_order.contiguous().to(torch.int32)
    dys = torch.empty_like(ys)
    dtw = torch.empty_like(tw)
    runner, fn = _get_laminar_fn(_MOE_CUDA, "laminar_moe_combine_bwd_bf16")
    c_args = [
        ctypes.c_uint64(int(go.data_ptr())),
        ctypes.c_uint64(int(ys.data_ptr())),
        ctypes.c_uint64(int(tw.data_ptr())),
        ctypes.c_uint64(int(io.data_ptr())),
        ctypes.c_uint64(int(dys.data_ptr())),
        ctypes.c_uint64(int(dtw.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(K),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(ys.device).cuda_stream))
    return dys, dtw


@_laminar_moe_combine_bwd.register_fake
def _(grad_out, y_sorted, top_w, inv_order):
    return (
        torch.empty_like(y_sorted, dtype=torch.bfloat16),
        torch.empty_like(top_w, dtype=torch.float32),
    )


def _moe_comb_setup(ctx, inputs, output):
    y_sorted, top_w, inv_order, y_shared, has_shared = inputs
    ctx.has_shared = bool(has_shared)
    ctx.ys_dtype = y_sorted.dtype
    ctx.tw_dtype = top_w.dtype
    ctx.ysh_dtype = y_shared.dtype
    ctx.save_for_backward(y_sorted, top_w, inv_order)


def _moe_comb_bwd(ctx, grad_out):
    y_sorted, top_w, inv_order = ctx.saved_tensors
    dys, dtw = _laminar_moe_combine_bwd(grad_out, y_sorted, top_w, inv_order)
    dy_shared = grad_out.to(ctx.ysh_dtype) if ctx.has_shared else None
    return dys.to(ctx.ys_dtype), dtw.to(ctx.tw_dtype), None, dy_shared, None


_laminar_moe_combine_fwd.register_autograd(_moe_comb_bwd, setup_context=_moe_comb_setup)


def laminar_moe_permute(x: torch.Tensor, tok_idx: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    D = int(x.shape[-1])
    if x.is_cuda and x.dtype == torch.bfloat16 and D <= 1024 and (D % 8 == 0):
        return _laminar_moe_permute_fwd(x, tok_idx, inv_order)
    return x.index_select(0, tok_idx)


def laminar_relu2(z: torch.Tensor) -> torch.Tensor:
    if z.is_cuda and z.dtype == torch.bfloat16 and (z.numel() % 8 == 0):
        return _laminar_relu2_fwd(z)
    return F.relu(z).square().to(z.dtype)


def laminar_moe_combine(
    y_sorted: torch.Tensor,
    top_w: torch.Tensor,
    inv_order: torch.Tensor,
    y_shared: torch.Tensor | None = None,
) -> torch.Tensor:
    D = int(y_sorted.shape[-1])
    K = int(top_w.shape[1])
    has_shared = y_shared is not None
    if y_sorted.is_cuda and y_sorted.dtype == torch.bfloat16 and K <= 8 and D <= 1024 and (D % 8 == 0):
        ysh_arg = y_shared if has_shared else y_sorted.new_empty(0)
        return _laminar_moe_combine_fwd(y_sorted, top_w, inv_order, ysh_arg, has_shared)
    # Fallback
    N = int(top_w.shape[0])
    out = y_shared.clone() if has_shared else torch.zeros((N, D), device=y_sorted.device, dtype=y_sorted.dtype)
    for k in range(K):
        out = out + top_w[:, k : k + 1].to(y_sorted.dtype) * y_sorted[inv_order[:, k]]
    return out


# ======================================================================
# 4. FUSED MINI-ENGRAM / GATED-PLE KERNELS (ZERO-TRANSPOSE CONV1D + GATE)
# ======================================================================

_ENGRAM_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ void unpack_bf16x8(uint4 raw, float out[8]) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

// 4a. Fused Context Gate + V RMSNorm:
//     g = sigmoid( dot(RMSNorm(x), RMSNorm(wk)) / sqrt(D) )
//     v = g * wv
//     v_norm = RMSNorm(v)   (computed in the EXACT same register pass!)
extern "C" __global__ void laminar_gated_ple_gate_fwd_bf16(
    const __nv_bfloat16* __restrict__ x,      // [N, D]
    const __nv_bfloat16* __restrict__ wk,     // [N, D]
    const __nv_bfloat16* __restrict__ wv,     // [N, D]
    __nv_bfloat16* __restrict__ v_out,        // [N, D]
    __nv_bfloat16* __restrict__ v_norm_out,   // [N, D]
    float* __restrict__ saved_stats,          // [N, 5]: (g, ir_x, ir_k, dot_xk, ir_v)
    int N,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);

    float xf[8]  = {0,0,0,0,0,0,0,0};
    float kf[8]  = {0,0,0,0,0,0,0,0};
    float wvf[8] = {0,0,0,0,0,0,0,0};
    if (valid) {
        const size_t off = (size_t)n * D + col;
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x  + off), xf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(wk + off), kf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(wv + off), wvf);
    }

    float l_sqx = 0.0f, l_sqk = 0.0f, l_dot = 0.0f, l_sqwv = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        l_sqx  += xf[j] * xf[j];
        l_sqk  += kf[j] * kf[j];
        l_dot  += xf[j] * kf[j];
        l_sqwv += wvf[j] * wvf[j];
    }
    l_sqx  = warp_reduce_sum(l_sqx);
    l_sqk  = warp_reduce_sum(l_sqk);
    l_dot  = warp_reduce_sum(l_dot);
    l_sqwv = warp_reduce_sum(l_sqwv);

    __shared__ float s_red[4][4];
    __shared__ float s_g, s_irv;
    if (lane == 0) {
        s_red[warp][0] = l_sqx;
        s_red[warp][1] = l_sqk;
        s_red[warp][2] = l_dot;
        s_red[warp][3] = l_sqwv;
    }
    __syncthreads();

    if (tid == 0) {
        const float inv_D = 1.0f / (float)D;
        float sqx  = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
        float sqk  = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
        float dot  = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2];
        float sqwv = s_red[0][3] + s_red[1][3] + s_red[2][3] + s_red[3][3];

        float ir_x = rsqrtf(sqx * inv_D + 1e-6f);
        float ir_k = rsqrtf(sqk * inv_D + 1e-6f);
        float z = (ir_x * ir_k * dot) * rsqrtf((float)D);
        float g = 1.0f / (1.0f + __expf(-z));
        float ir_v = rsqrtf((g * g * sqwv) * inv_D + 1e-6f);
        s_g = g;
        s_irv = ir_v;
        float* st = saved_stats + (size_t)n * 5;
        st[0] = g;
        st[1] = ir_x;
        st[2] = ir_k;
        st[3] = dot;
        st[4] = ir_v;
    }
    __syncthreads();

    if (valid) {
        float g = s_g;
        float g_irv = g * s_irv;
        float vf[8], vnf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vf[j]  = g * wvf[j];
            vnf[j] = g_irv * wvf[j];
        }
        const size_t off = (size_t)n * D + col;
        *reinterpret_cast<uint4*>(v_out      + off) = pack_bf16x8(vf);
        *reinterpret_cast<uint4*>(v_norm_out + off) = pack_bf16x8(vnf);
    }
}

extern "C" __global__ void laminar_gated_ple_gate_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_v,      // [N, D]
    const __nv_bfloat16* __restrict__ grad_v_norm, // [N, D]
    const __nv_bfloat16* __restrict__ x,           // [N, D]
    const __nv_bfloat16* __restrict__ wk,          // [N, D]
    const __nv_bfloat16* __restrict__ wv,          // [N, D]
    const float* __restrict__ saved_stats,         // [N, 5]
    __nv_bfloat16* __restrict__ dx,                // [N, D]
    __nv_bfloat16* __restrict__ dwk,               // [N, D]
    __nv_bfloat16* __restrict__ dwv,               // [N, D]
    int N,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);

    const float* st = saved_stats + (size_t)n * 5;
    const float g      = st[0];
    const float ir_x   = st[1];
    const float ir_k   = st[2];
    const float dot_xk = st[3];
    const float ir_v   = st[4];

    float gvf[8]  = {0,0,0,0,0,0,0,0};
    float gvnf[8] = {0,0,0,0,0,0,0,0};
    float xf[8]   = {0,0,0,0,0,0,0,0};
    float kf[8]   = {0,0,0,0,0,0,0,0};
    float wvf[8]  = {0,0,0,0,0,0,0,0};
    if (valid) {
        const size_t off = (size_t)n * D + col;
        unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_v      + off), gvf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_v_norm + off), gvnf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(x           + off), xf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(wk          + off), kf);
        unpack_bf16x8(*reinterpret_cast<const uint4*>(wv          + off), wvf);
    }

    // Backprop through v_norm = RMSNorm(v) into total grad wrt v:
    // v = g * wv, v_norm = g * ir_v * wv
    // dv_from_vn = ir_v * (gvn - v_norm * mean(gvn * v_norm))
    float l_dot_gvn_vn = 0.0f;
    float l_dot_gv_wv  = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vn = (g * ir_v) * wvf[j];
        l_dot_gvn_vn += gvnf[j] * vn;
        l_dot_gv_wv  += gvf[j] * wvf[j];
    }
    l_dot_gvn_vn = warp_reduce_sum(l_dot_gvn_vn);
    l_dot_gv_wv  = warp_reduce_sum(l_dot_gv_wv);

    __shared__ float s_red[4][2];
    __shared__ float s_mdot_vn;
    if (lane == 0) {
        s_red[warp][0] = l_dot_gvn_vn;
        s_red[warp][1] = l_dot_gv_wv;
    }
    __syncthreads();
    if (tid == 0) {
        s_mdot_vn = (s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]) / (float)D;
    }
    __syncthreads();

    // Combine total dv = grad_v + dv_from_vn, and reduce dg = dot(dv_tot, wv)
    float mdot_vn = s_mdot_vn;
    float l_dg = 0.0f;
    float dv_tot[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vn = (g * ir_v) * wvf[j];
        float dvt = gvf[j] + ir_v * (gvnf[j] - vn * mdot_vn);
        dv_tot[j] = dvt;
        l_dg += dvt * wvf[j];
    }
    l_dg = warp_reduce_sum(l_dg);

    __shared__ float s_dg_w[4];
    __shared__ float s_dz;
    if (lane == 0) s_dg_w[warp] = l_dg;
    __syncthreads();
    if (tid == 0) {
        float dg = s_dg_w[0] + s_dg_w[1] + s_dg_w[2] + s_dg_w[3];
        s_dz = dg * g * (1.0f - g) * rsqrtf((float)D);
    }
    __syncthreads();

    if (valid) {
        const float inv_D = 1.0f / (float)D;
        const float dz = s_dz;
        const float s = ir_x * ir_k * dot_xk;
        const float c_xk = dz * ir_x * ir_k;
        const float c_xx = -(dz * s * ir_x * ir_x * inv_D);
        const float c_kk = -(dz * s * ir_k * ir_k * inv_D);

        float dxf[8], dk_f[8], dwvf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dwvf[j] = g * dv_tot[j];
            dxf[j]  = fmaf(c_xk, kf[j], c_xx * xf[j]);
            dk_f[j] = fmaf(c_xk, xf[j], c_kk * kf[j]);
        }
        const size_t off = (size_t)n * D + col;
        *reinterpret_cast<uint4*>(dx  + off) = pack_bf16x8(dxf);
        *reinterpret_cast<uint4*>(dwk + off) = pack_bf16x8(dk_f);
        *reinterpret_cast<uint4*>(dwv + off) = pack_bf16x8(dwvf);
    }
}

// 4b. Zero-Transpose Causal Depthwise Conv1d + SiLU + Alpha Residual (directly on [B, T, D]!)
//     out[b, t, d] = x[b, t, d] + alpha * (v[b, t, d] + silu(sum_{k=0}^{K-1} w[d, k] * v_norm[b, t - (K-1-k), d]))
//     NOTE: Conv1d weight in PyTorch has shape [D, 1, K] where k=0 is oldest (t-(K-1)) and k=K-1 is current (t).
extern "C" __global__ void laminar_causal_dwconv1d_res_fwd_bf16(
    const __nv_bfloat16* __restrict__ x,        // [B, T, D]
    const __nv_bfloat16* __restrict__ v,        // [B, T, D]
    const __nv_bfloat16* __restrict__ v_norm,   // [B, T, D]
    const __nv_bfloat16* __restrict__ w_conv,   // [D, K]
    const float* __restrict__ alpha_ptr,        // [1]
    __nv_bfloat16* __restrict__ out,            // [B, T, D]
    __nv_bfloat16* __restrict__ conv_pre_silu,  // [B, T, D]
    int B,
    int T,
    int D,
    int K
) {
    const int bt = blockIdx.x;
    if (bt >= B * T) return;
    const int b = bt / T;
    const int t = bt - b * T;
    const int col = threadIdx.x * 8;
    if (col >= D) return;

    const float alpha = alpha_ptr[0];
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k = 0; k < K; ++k) {
        int src_t = t - (K - 1 - k);
        if (src_t >= 0) {
            float vnf[8];
            const size_t vn_off = ((size_t)b * T + src_t) * D + col;
            unpack_bf16x8(*reinterpret_cast<const uint4*>(v_norm + vn_off), vnf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float w = __bfloat162float(w_conv[(col + j) * K + k]);
                acc[j] = fmaf(w, vnf[j], acc[j]);
            }
        }
    }

    const size_t off = (size_t)bt * D + col;
    *reinterpret_cast<uint4*>(conv_pre_silu + off) = pack_bf16x8(acc);

    float xf[8], vf[8], outf[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(x + off), xf);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(v + off), vf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float c = acc[j];
        float sc = c / (1.0f + __expf(-c));
        outf[j] = fmaf(alpha, vf[j] + sc, xf[j]);
    }
    *reinterpret_cast<uint4*>(out + off) = pack_bf16x8(outf);
}

// Pass 1 of Bwd: compute dc = alpha * go * silu'(c), dv = alpha * go, and reduce d_alpha
extern "C" __global__ void laminar_causal_dwconv1d_res_bwd1_bf16(
    const __nv_bfloat16* __restrict__ grad_out,      // [B, T, D]
    const __nv_bfloat16* __restrict__ v,             // [B, T, D]
    const __nv_bfloat16* __restrict__ conv_pre_silu, // [B, T, D]
    const float* __restrict__ alpha_ptr,             // [1]
    __nv_bfloat16* __restrict__ dv_out,              // [B, T, D]
    __nv_bfloat16* __restrict__ dc_out,              // [B, T, D]
    float* __restrict__ d_alpha_fp32,                // [1] zeroed
    int BT,
    int D
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;
    const bool valid = (col < D);
    const float alpha = alpha_ptr[0];

    float l_dalpha = 0.0f;
    for (int bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        if (valid) {
            const size_t off = (size_t)bt * D + col;
            float gof[8], vf[8], cf[8], dvf[8], dcf[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(grad_out      + off), gof);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(v             + off), vf);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(conv_pre_silu + off), cf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float c = cf[j];
                float sig = 1.0f / (1.0f + __expf(-c));
                float sc = c * sig;
                float dsilu = sig * (1.0f + c * (1.0f - sig));
                l_dalpha += gof[j] * (vf[j] + sc);
                dvf[j] = alpha * gof[j];
                dcf[j] = alpha * gof[j] * dsilu;
            }
            *reinterpret_cast<uint4*>(dv_out + off) = pack_bf16x8(dvf);
            *reinterpret_cast<uint4*>(dc_out + off) = pack_bf16x8(dcf);
        }
    }
    l_dalpha = warp_reduce_sum(l_dalpha);
    __shared__ float s_da[4];
    if (lane == 0) s_da[warp] = l_dalpha;
    __syncthreads();
    if (tid == 0) {
        atomicAdd(d_alpha_fp32, s_da[0] + s_da[1] + s_da[2] + s_da[3]);
    }
}

// Pass 2 of Bwd: ZERO-ATOMIC transpose causal conv for dv_norm + persistent-CTA register accumulation for dw_conv!
extern "C" __global__ void laminar_causal_dwconv1d_res_bwd2_bf16(
    const __nv_bfloat16* __restrict__ dc,       // [B, T, D]
    const __nv_bfloat16* __restrict__ v_norm,   // [B, T, D]
    const __nv_bfloat16* __restrict__ w_conv,   // [D, K]
    __nv_bfloat16* __restrict__ dv_norm,        // [B, T, D]
    float* __restrict__ dw_conv_fp32,           // [D, K] zeroed
    int B,
    int T,
    int D,
    int K
) {
    const int col = threadIdx.x * 8;
    if (col >= D) return;
    const int BT = B * T;

    // Cache w_conv[col..col+7, 0..K-1] in registers (max K=8)
    float wreg[8][8];
    float dw_acc[8][8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        for (int k = 0; k < K; ++k) {
            wreg[j][k] = __bfloat162float(w_conv[(col + j) * K + k]);
            dw_acc[j][k] = 0.0f;
        }
    }

    for (int bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        const int b = bt / T;
        const int t = bt - b * T;
        const size_t off = (size_t)bt * D + col;

        float vnf[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(v_norm + off), vnf);

        float dvn_acc[8] = {0,0,0,0,0,0,0,0};
        for (int k = 0; k < K; ++k) {
            // In fwd: out(t_out) used v_norm(t_out - (K-1-k)) * w[k]
            // So v_norm(t) contributes to t_out = t + (K - 1 - k)
            int dst_t = t + (K - 1 - k);
            if (dst_t < T) {
                float dcf[8];
                const size_t dc_off = ((size_t)b * T + dst_t) * D + col;
                unpack_bf16x8(*reinterpret_cast<const uint4*>(dc + dc_off), dcf);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dvn_acc[j] = fmaf(wreg[j][k], dcf[j], dvn_acc[j]);
                    dw_acc[j][k] = fmaf(vnf[j], dcf[j], dw_acc[j][k]);
                }
            }
        }
        *reinterpret_cast<uint4*>(dv_norm + off) = pack_bf16x8(dvn_acc);
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        for (int k = 0; k < K; ++k) {
            atomicAdd(dw_conv_fp32 + (col + j) * K + k, dw_acc[j][k]);
        }
    }
}
"""


# -- 4a. GatedPLE Gate + V RMSNorm custom op --

@torch.library.custom_op("autoresearch::laminar_gated_ple_gate_fwd", mutates_args=())
def _laminar_gated_ple_gate_fwd(
    x: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = int(x.shape[-1])
    N = int(x.numel() // D)
    xc = x.contiguous().to(torch.bfloat16)
    wkc = wk.contiguous().to(torch.bfloat16)
    wvc = wv.contiguous().to(torch.bfloat16)
    v = torch.empty_like(xc)
    vn = torch.empty_like(xc)
    stats = torch.empty((N, 5), device=xc.device, dtype=torch.float32)

    runner, fn = _get_laminar_fn(_ENGRAM_CUDA, "laminar_gated_ple_gate_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(wkc.data_ptr())),
        ctypes.c_uint64(int(wvc.data_ptr())),
        ctypes.c_uint64(int(v.data_ptr())),
        ctypes.c_uint64(int(vn.data_ptr())),
        ctypes.c_uint64(int(stats.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return v, vn, stats


@_laminar_gated_ple_gate_fwd.register_fake
def _(x, wk, wv):
    D = int(x.shape[-1])
    N = int(x.numel() // D)
    return (
        torch.empty_like(x, dtype=torch.bfloat16),
        torch.empty_like(x, dtype=torch.bfloat16),
        torch.empty((N, 5), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("autoresearch::laminar_gated_ple_gate_bwd", mutates_args=())
def _laminar_gated_ple_gate_bwd(
    grad_v: torch.Tensor,
    grad_vn: torch.Tensor,
    x: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = int(x.shape[-1])
    N = int(x.numel() // D)
    gv = grad_v.contiguous().to(torch.bfloat16)
    gvn = grad_vn.contiguous().to(torch.bfloat16)
    xc = x.contiguous().to(torch.bfloat16)
    wkc = wk.contiguous().to(torch.bfloat16)
    wvc = wv.contiguous().to(torch.bfloat16)
    dx = torch.empty_like(xc)
    dwk = torch.empty_like(wkc)
    dwv = torch.empty_like(wvc)

    runner, fn = _get_laminar_fn(_ENGRAM_CUDA, "laminar_gated_ple_gate_bwd_bf16")
    c_args = [
        ctypes.c_uint64(int(gv.data_ptr())),
        ctypes.c_uint64(int(gvn.data_ptr())),
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(wkc.data_ptr())),
        ctypes.c_uint64(int(wvc.data_ptr())),
        ctypes.c_uint64(int(stats.data_ptr())),
        ctypes.c_uint64(int(dx.data_ptr())),
        ctypes.c_uint64(int(dwk.data_ptr())),
        ctypes.c_uint64(int(dwv.data_ptr())),
        ctypes.c_int32(N),
        ctypes.c_int32(D),
    ]
    runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return dx, dwk, dwv


@_laminar_gated_ple_gate_bwd.register_fake
def _(grad_v, grad_vn, x, wk, wv, stats):
    return (
        torch.empty_like(x, dtype=torch.bfloat16),
        torch.empty_like(wk, dtype=torch.bfloat16),
        torch.empty_like(wv, dtype=torch.bfloat16),
    )


def _ple_gate_setup(ctx, inputs, output):
    x, wk, wv = inputs
    _v, _vn, stats = output
    ctx.dtypes = (x.dtype, wk.dtype, wv.dtype)
    ctx.save_for_backward(x, wk, wv, stats)


def _ple_gate_bwd(ctx, grad_v, grad_vn, _gstats):
    x, wk, wv, stats = ctx.saved_tensors
    if grad_vn is None:
        grad_vn = torch.zeros_like(grad_v)
    if grad_v is None:
        grad_v = torch.zeros_like(grad_vn)
    dx, dwk, dwv = _laminar_gated_ple_gate_bwd(grad_v, grad_vn, x, wk, wv, stats)
    return dx.to(ctx.dtypes[0]), dwk.to(ctx.dtypes[1]), dwv.to(ctx.dtypes[2])


_laminar_gated_ple_gate_fwd.register_autograd(_ple_gate_bwd, setup_context=_ple_gate_setup)


# -- 4b. Zero-Transpose Causal Depthwise Conv1d + SiLU + Alpha Residual custom op --

@torch.library.custom_op("autoresearch::laminar_causal_dwconv1d_res_fwd", mutates_args=())
def _laminar_causal_dwconv1d_res_fwd(
    x: torch.Tensor,
    v: torch.Tensor,
    v_norm: torch.Tensor,
    w_conv: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    K = int(w_conv.shape[-1])
    xc = x.contiguous().to(torch.bfloat16)
    vc = v.contiguous().to(torch.bfloat16)
    vnc = v_norm.contiguous().to(torch.bfloat16)
    wc = w_conv.reshape(D, K).contiguous().to(torch.bfloat16)
    ac = alpha.contiguous().float().reshape(1)
    out = torch.empty_like(xc)
    pre_c = torch.empty_like(xc)

    runner, fn = _get_laminar_fn(_ENGRAM_CUDA, "laminar_causal_dwconv1d_res_fwd_bf16")
    c_args = [
        ctypes.c_uint64(int(xc.data_ptr())),
        ctypes.c_uint64(int(vc.data_ptr())),
        ctypes.c_uint64(int(vnc.data_ptr())),
        ctypes.c_uint64(int(wc.data_ptr())),
        ctypes.c_uint64(int(ac.data_ptr())),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_uint64(int(pre_c.data_ptr())),
        ctypes.c_int32(B),
        ctypes.c_int32(T),
        ctypes.c_int32(D),
        ctypes.c_int32(K),
    ]
    runner.launch(fn, (B * T, 1, 1), (128, 1, 1), c_args, stream=int(torch.cuda.current_stream(xc.device).cuda_stream))
    return out, pre_c


@_laminar_causal_dwconv1d_res_fwd.register_fake
def _(x, v, v_norm, w_conv, alpha):
    return (
        torch.empty_like(x, dtype=torch.bfloat16),
        torch.empty_like(x, dtype=torch.bfloat16),
    )


@torch.library.custom_op("autoresearch::laminar_causal_dwconv1d_res_bwd", mutates_args=())
def _laminar_causal_dwconv1d_res_bwd(
    grad_out: torch.Tensor,
    v: torch.Tensor,
    v_norm: torch.Tensor,
    pre_c: torch.Tensor,
    w_conv: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = int(v.shape[0]), int(v.shape[1]), int(v.shape[2])
    K = int(w_conv.shape[-1])
    BT = B * T
    goc = grad_out.contiguous().to(torch.bfloat16)
    vc = v.contiguous().to(torch.bfloat16)
    vnc = v_norm.contiguous().to(torch.bfloat16)
    pc = pre_c.contiguous().to(torch.bfloat16)
    wc = w_conv.reshape(D, K).contiguous().to(torch.bfloat16)
    ac = alpha.contiguous().float().reshape(1)

    dv = torch.empty_like(vc)
    dc = torch.empty_like(vc)
    d_alpha = torch.zeros((1,), device=vc.device, dtype=torch.float32)

    stream = int(torch.cuda.current_stream(vc.device).cuda_stream)
    grid_p = min(BT, 512)
    runner1, fn1 = _get_laminar_fn(_ENGRAM_CUDA, "laminar_causal_dwconv1d_res_bwd1_bf16")
    c_args1 = [
        ctypes.c_uint64(int(goc.data_ptr())),
        ctypes.c_uint64(int(vc.data_ptr())),
        ctypes.c_uint64(int(pc.data_ptr())),
        ctypes.c_uint64(int(ac.data_ptr())),
        ctypes.c_uint64(int(dv.data_ptr())),
        ctypes.c_uint64(int(dc.data_ptr())),
        ctypes.c_uint64(int(d_alpha.data_ptr())),
        ctypes.c_int32(BT),
        ctypes.c_int32(D),
    ]
    runner1.launch(fn1, (grid_p, 1, 1), (128, 1, 1), c_args1, stream=stream)

    dvn = torch.empty_like(vnc)
    dw = torch.zeros((D, K), device=vc.device, dtype=torch.float32)
    runner2, fn2 = _get_laminar_fn(_ENGRAM_CUDA, "laminar_causal_dwconv1d_res_bwd2_bf16")
    c_args2 = [
        ctypes.c_uint64(int(dc.data_ptr())),
        ctypes.c_uint64(int(vnc.data_ptr())),
        ctypes.c_uint64(int(wc.data_ptr())),
        ctypes.c_uint64(int(dvn.data_ptr())),
        ctypes.c_uint64(int(dw.data_ptr())),
        ctypes.c_int32(B),
        ctypes.c_int32(T),
        ctypes.c_int32(D),
        ctypes.c_int32(K),
    ]
    runner2.launch(fn2, (grid_p, 1, 1), (128, 1, 1), c_args2, stream=stream)
    return dv, dvn, dw.view_as(w_conv).to(w_conv.dtype), d_alpha.view_as(alpha).to(alpha.dtype)


@_laminar_causal_dwconv1d_res_bwd.register_fake
def _(grad_out, v, v_norm, pre_c, w_conv, alpha):
    return (
        torch.empty_like(v, dtype=torch.bfloat16),
        torch.empty_like(v_norm, dtype=torch.bfloat16),
        torch.empty_like(w_conv),
        torch.empty_like(alpha),
    )


def _dwconv_setup(ctx, inputs, output):
    x, v, v_norm, w_conv, alpha = inputs
    _out, pre_c = output
    ctx.dtypes = (x.dtype, v.dtype, v_norm.dtype)
    ctx.save_for_backward(v, v_norm, pre_c, w_conv, alpha)


def _dwconv_bwd(ctx, grad_out, _gpc):
    v, v_norm, pre_c, w_conv, alpha = ctx.saved_tensors
    dv, dvn, dw, da = _laminar_causal_dwconv1d_res_bwd(grad_out, v, v_norm, pre_c, w_conv, alpha)
    return grad_out.to(ctx.dtypes[0]), dv.to(ctx.dtypes[1]), dvn.to(ctx.dtypes[2]), dw, da


_laminar_causal_dwconv1d_res_fwd.register_autograd(_dwconv_bwd, setup_context=_dwconv_setup)


def laminar_gated_ple_forward(
    x: torch.Tensor,
    wk_e: torch.Tensor,
    wv_e: torch.Tensor,
    conv_weight: torch.Tensor | None,
    alpha_ple: torch.Tensor,
) -> torch.Tensor:
    """
    Fused GatedPLELayer body (BF16 CUDA, D <= 1024, D % 8 == 0, conv_k <= 8):
      1. `laminar_gated_ple_gate_fwd`: computes v = sigmoid(dot(RMSNorm(x), RMSNorm(wk))/sqrt(D)) * wv
         AND v_norm = RMSNorm(v) in ONE register pass (zero intermediate k/q/gate tensors).
      2. `laminar_causal_dwconv1d_res_fwd`: zero-transpose causal depthwise conv1d + SiLU + alpha residual
         directly on `(B, T, D)` layout.
    """
    D = int(x.shape[-1])
    use_cuda = x.is_cuda and x.dtype == torch.bfloat16 and D <= 1024 and (D % 8 == 0)
    if use_cuda and conv_weight is not None and int(conv_weight.shape[-1]) <= 8:
        v, v_norm, _ = _laminar_gated_ple_gate_fwd(x, wk_e, wv_e)
        out, _ = _laminar_causal_dwconv1d_res_fwd(x, v, v_norm, conv_weight, alpha_ple)
        return out
    # Clean reference fallback
    k = F.rms_norm(wk_e, (D,))
    q = F.rms_norm(x, (D,))
    gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * (D ** -0.5))
    v = gate * wv_e
    if conv_weight is not None:
        conv_k = int(conv_weight.shape[-1])
        v_norm = F.rms_norm(v, (D,)).transpose(1, 2)
        v_pad = F.pad(v_norm, (conv_k - 1, 0))
        v = v + F.silu(F.conv1d(v_pad, conv_weight.to(v.dtype), groups=D)).transpose(1, 2)
    return x + alpha_ple.to(dtype=x.dtype) * v


# ======================================================================
# 5. ZERO-CAT BLOCK ATTNRES TAPE (+ FUSED ITER_EMB + RMSNORM + INPLACE DV)
#    & FUSED SCALED RESIDUAL ADD (partial + alpha * out)
# ======================================================================

_BLOCK_ATTNRES_TAPE_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_reduce_sum_t(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

static __device__ __forceinline__ void unpack_bf16x8_t(uint4 raw, float out[8]) {
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

static __device__ __forceinline__ uint4 pack_bf16x8_t(const float in[8]) {
    uint4 raw;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return raw;
}

// ----------------------------------------------------------------------
// Forward: 1-pass register-resident Block AttnRes + optional iter_emb + optional RMSNorm
// Reads v_buf[0..S-1] + optional partial ONCE into registers, computes weighted mix,
// optionally adds iter_emb[D], optionally applies parameterless RMSNorm in-register.
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_block_attnres_rmsnorm_fwd_bf16(
    const __nv_bfloat16* __restrict__ v_buf,      // [S_max, N, D]
    const __nv_bfloat16* __restrict__ partial,    // [N, D] or nullptr
    const __nv_bfloat16* __restrict__ query,      // [D]
    const __nv_bfloat16* __restrict__ iter_emb,   // [D] or nullptr
    __nv_bfloat16* __restrict__ out,              // [N, D]
    float* __restrict__ w_out,                    // [S_tot, N]
    float* __restrict__ inv_rms_out,              // [S_tot, N]
    float* __restrict__ dot_vq_out,               // [S_tot, N]
    float* __restrict__ inv_rms_h_out,            // [N] or nullptr
    int S,
    int has_partial,
    int has_iter_emb,
    int do_rmsnorm,
    int N,
    int D
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;        // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;          // 0..3
    const int S_tot = S + has_partial;
    const int col = tid * 8;
    const bool valid = (col < D);
    const float inv_D = 1.0f / (float)D;

    float qf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        unpack_bf16x8_t(*reinterpret_cast<const uint4*>(query + col), qf);
    }

    __shared__ float smem_sq[4][12];
    __shared__ float smem_dot[4][12];
    __shared__ float smem_w[12];
    __shared__ float smem_hsq[4];
    __shared__ float smem_ir_h;

    uint4 v_reg[10];
    const size_t stride_s = (size_t)N * (size_t)D;
    const size_t tok_off  = (size_t)n * (size_t)D;

    for (int s = 0; s < S_tot; ++s) {
        const __nv_bfloat16* src = (s < S) ? (v_buf + (size_t)s * stride_s + tok_off) : (partial + tok_off);
        uint4 vr = make_uint4(0, 0, 0, 0);
        float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            vr = *reinterpret_cast<const uint4*>(src + col);
            unpack_bf16x8_t(vr, vf);
        }
        v_reg[s] = vr;

        float l_sq = 0.0f;
        float l_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            l_sq  += vf[j] * vf[j];
            l_dot += vf[j] * qf[j];
        }
        l_sq  = warp_reduce_sum_t(l_sq);
        l_dot = warp_reduce_sum_t(l_dot);
        if (lane == 0) {
            smem_sq[warp][s]  = l_sq;
            smem_dot[warp][s] = l_dot;
        }
    }

    __syncthreads();

    if (tid == 0) {
        float logits[10];
        float max_l = -1e30f;
        for (int s = 0; s < S_tot; ++s) {
            float sq = smem_sq[0][s] + smem_sq[1][s] + smem_sq[2][s] + smem_sq[3][s];
            float dt = smem_dot[0][s] + smem_dot[1][s] + smem_dot[2][s] + smem_dot[3][s];
            float ir = rsqrtf(sq * inv_D + 1e-6f);
            float lg = ir * dt;
            inv_rms_out[(size_t)s * N + n] = ir;
            dot_vq_out[(size_t)s * N + n]  = dt;
            logits[s] = lg;
            if (lg > max_l) max_l = lg;
        }
        float sum_e = 0.0f;
        for (int s = 0; s < S_tot; ++s) {
            float e = __expf(logits[s] - max_l);
            logits[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (int s = 0; s < S_tot; ++s) {
            float ws = logits[s] * inv_e;
            smem_w[s] = ws;
            w_out[(size_t)s * N + n] = ws;
        }
    }

    __syncthreads();

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        for (int s = 0; s < S_tot; ++s) {
            float ws = smem_w[s];
            float vf[8];
            unpack_bf16x8_t(v_reg[s], vf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(ws, vf[j], acc[j]);
            }
        }
        if (has_iter_emb) {
            float ef[8];
            unpack_bf16x8_t(*reinterpret_cast<const uint4*>(iter_emb + col), ef);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] += ef[j];
            }
        }
    }

    if (do_rmsnorm) {
        float l_hsq = 0.0f;
        if (valid) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                l_hsq += acc[j] * acc[j];
            }
        }
        l_hsq = warp_reduce_sum_t(l_hsq);
        if (lane == 0) smem_hsq[warp] = l_hsq;
        __syncthreads();
        if (tid == 0) {
            float tot_hsq = smem_hsq[0] + smem_hsq[1] + smem_hsq[2] + smem_hsq[3];
            float ir_h = rsqrtf(tot_hsq * inv_D + 1e-6f);
            smem_ir_h = ir_h;
            inv_rms_h_out[n] = ir_h;
        }
        __syncthreads();
        if (valid) {
            float ir_h = smem_ir_h;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] *= ir_h;
            }
        }
    }

    if (valid) {
        *reinterpret_cast<uint4*>(out + tok_off + col) = pack_bf16x8_t(acc);
    }
}

// ----------------------------------------------------------------------
// Backward: Templated persistent CTA kernel (0 local spills!) fusing
// RMSNorm bwd + optional iter_emb bwd + Block AttnRes bwd + IN-PLACE dv_buf.
// ----------------------------------------------------------------------
template <bool DO_RMS, bool HAS_ITER, bool ACCUM_DV>
static __device__ __forceinline__ void laminar_block_attnres_rmsnorm_bwd_impl(
    const __nv_bfloat16* __restrict__ grad_out,    // [N, D]
    const __nv_bfloat16* __restrict__ v_buf,       // [S_max, N, D]
    const __nv_bfloat16* __restrict__ partial,     // [N, D] or nullptr
    const __nv_bfloat16* __restrict__ query,       // [D]
    const __nv_bfloat16* __restrict__ iter_emb,    // [D] or nullptr
    const float* __restrict__ w_saved,             // [S_tot, N]
    const float* __restrict__ inv_rms_saved,       // [S_tot, N]
    const float* __restrict__ dot_vq_saved,        // [S_tot, N]
    const float* __restrict__ inv_rms_h_saved,     // [N] or nullptr
    __nv_bfloat16* __restrict__ dv_buf,            // [S_max, N, D]
    __nv_bfloat16* __restrict__ dpartial,          // [N, D] or nullptr
    float* __restrict__ dq_fp32,                   // [D] zero-initialized
    float* __restrict__ diter_fp32,                // [D] zero-initialized or nullptr
    int S,
    int has_partial,
    int N,
    int D
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int S_tot = S + has_partial;
    const int col = tid * 8;
    const bool valid = (col < D);
    const float inv_D = 1.0f / (float)D;
    const size_t stride_s = (size_t)N * (size_t)D;

    float qf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid) {
        unpack_bf16x8_t(*reinterpret_cast<const uint4*>(query + col), qf);
    }
    float dq_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float diter_acc[8];
    if constexpr (HAS_ITER) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) diter_acc[j] = 0.0f;
    }

    __shared__ float smem_dw[4][12];
    __shared__ float smem_w[12];
    __shared__ float smem_dlogit[12];
    __shared__ float smem_ir[12];
    __shared__ float smem_u[12];
    __shared__ float smem_dot_gy[4];
    __shared__ float smem_c_rms;
    __shared__ float smem_ir_h;

    for (int n = blockIdx.x; n < N; n += gridDim.x) {
        const size_t tok_off = (size_t)n * (size_t)D;

        if (tid < S_tot) {
            smem_w[tid]  = w_saved[(size_t)tid * N + n];
            smem_ir[tid] = inv_rms_saved[(size_t)tid * N + n];
            smem_u[tid]  = dot_vq_saved[(size_t)tid * N + n];
        }
        if constexpr (DO_RMS) {
            if (tid == 0) smem_ir_h = inv_rms_h_saved[n];
        }
        __syncthreads();

        float gof[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            unpack_bf16x8_t(*reinterpret_cast<const uint4*>(grad_out + tok_off + col), gof);
        }

        uint4 v_reg[10];
        if constexpr (DO_RMS) {
            float hf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int s = 0; s < S_tot; ++s) {
                const __nv_bfloat16* src = (s < S) ? (v_buf + (size_t)s * stride_s + tok_off) : (partial + tok_off);
                uint4 vr = make_uint4(0, 0, 0, 0);
                if (valid) {
                    vr = *reinterpret_cast<const uint4*>(src + col);
                    float vf[8];
                    unpack_bf16x8_t(vr, vf);
                    float ws = smem_w[s];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        hf[j] = fmaf(ws, vf[j], hf[j]);
                    }
                }
                v_reg[s] = vr;
            }
            if constexpr (HAS_ITER) {
                if (valid) {
                    float ef[8];
                    unpack_bf16x8_t(*reinterpret_cast<const uint4*>(iter_emb + col), ef);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) hf[j] += ef[j];
                }
            }
            float l_dot = 0.0f;
            if (valid) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) l_dot += gof[j] * hf[j];
            }
            l_dot = warp_reduce_sum_t(l_dot);
            if (lane == 0) smem_dot_gy[warp] = l_dot;
            __syncthreads();
            if (tid == 0) {
                float tot = smem_dot_gy[0] + smem_dot_gy[1] + smem_dot_gy[2] + smem_dot_gy[3];
                float ir_h = smem_ir_h;
                smem_c_rms = ir_h * ir_h * ir_h * tot * inv_D;
            }
            __syncthreads();
            if (valid) {
                float ir_h = smem_ir_h;
                float c_rms = smem_c_rms;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    gof[j] = fmaf(ir_h, gof[j], -c_rms * hf[j]);
                }
            }
            for (int s = 0; s < S_tot; ++s) {
                float l_dw = 0.0f;
                if (valid) {
                    float vf[8];
                    unpack_bf16x8_t(v_reg[s], vf);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) l_dw += gof[j] * vf[j];
                }
                l_dw = warp_reduce_sum_t(l_dw);
                if (lane == 0) smem_dw[warp][s] = l_dw;
            }
        } else {
            for (int s = 0; s < S_tot; ++s) {
                const __nv_bfloat16* src = (s < S) ? (v_buf + (size_t)s * stride_s + tok_off) : (partial + tok_off);
                uint4 vr = make_uint4(0, 0, 0, 0);
                float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (valid) {
                    vr = *reinterpret_cast<const uint4*>(src + col);
                    unpack_bf16x8_t(vr, vf);
                }
                v_reg[s] = vr;
                float l_dw = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) l_dw += gof[j] * vf[j];
                l_dw = warp_reduce_sum_t(l_dw);
                if (lane == 0) smem_dw[warp][s] = l_dw;
            }
        }

        if constexpr (HAS_ITER) {
            if (valid) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) diter_acc[j] += gof[j];
            }
        }

        __syncthreads();

        if (tid == 0) {
            float dw[10];
            float dot_w_dw = 0.0f;
            for (int s = 0; s < S_tot; ++s) {
                float dws = smem_dw[0][s] + smem_dw[1][s] + smem_dw[2][s] + smem_dw[3][s];
                dw[s] = dws;
                dot_w_dw += smem_w[s] * dws;
            }
            for (int s = 0; s < S_tot; ++s) {
                smem_dlogit[s] = smem_w[s] * (dw[s] - dot_w_dw);
            }
        }

        __syncthreads();

        if (valid) {
            for (int s = 0; s < S_tot; ++s) {
                float ws = smem_w[s];
                float dl = smem_dlogit[s];
                float ir = smem_ir[s];
                float u  = smem_u[s];
                float dl_ir = dl * ir;
                float coeff_v = -(dl_ir * u * ir * ir * inv_D);

                float vf[8];
                unpack_bf16x8_t(v_reg[s], vf);
                float dvf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dq_acc[j] = fmaf(dl_ir, vf[j], dq_acc[j]);
                    dvf[j] = fmaf(ws, gof[j], fmaf(dl_ir, qf[j], coeff_v * vf[j]));
                }
                if (s < S) {
                    __nv_bfloat16* dst = dv_buf + (size_t)s * stride_s + tok_off + col;
                    if constexpr (ACCUM_DV) {
                        float prev[8];
                        unpack_bf16x8_t(*reinterpret_cast<const uint4*>(dst), prev);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dvf[j] += prev[j];
                    }
                    *reinterpret_cast<uint4*>(dst) = pack_bf16x8_t(dvf);
                } else {
                    *reinterpret_cast<uint4*>(dpartial + tok_off + col) = pack_bf16x8_t(dvf);
                }
            }
        }

        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(dq_fp32 + col + j, dq_acc[j]);
        if constexpr (HAS_ITER) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(diter_fp32 + col + j, diter_acc[j]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void laminar_block_attnres_rmsnorm_bwd_fast_bf16(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ v_buf,
    const __nv_bfloat16* __restrict__ partial,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ iter_emb,
    const float* __restrict__ w_saved,
    const float* __restrict__ inv_rms_saved,
    const float* __restrict__ dot_vq_saved,
    const float* __restrict__ inv_rms_h_saved,
    __nv_bfloat16* __restrict__ dv_buf,
    __nv_bfloat16* __restrict__ dpartial,
    float* __restrict__ dq_fp32,
    float* __restrict__ diter_fp32,
    int S,
    int has_partial,
    int N,
    int D
) {
    laminar_block_attnres_rmsnorm_bwd_impl<true, false, true>(
        grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved,
        inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void laminar_block_attnres_rmsnorm_bwd_gen_bf16(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ v_buf,
    const __nv_bfloat16* __restrict__ partial,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ iter_emb,
    const float* __restrict__ w_saved,
    const float* __restrict__ inv_rms_saved,
    const float* __restrict__ dot_vq_saved,
    const float* __restrict__ inv_rms_h_saved,
    __nv_bfloat16* __restrict__ dv_buf,
    __nv_bfloat16* __restrict__ dpartial,
    float* __restrict__ dq_fp32,
    float* __restrict__ diter_fp32,
    int S,
    int has_partial,
    int has_iter_emb,
    int do_rmsnorm,
    int accum_dv,
    int N,
    int D
) {
    if (do_rmsnorm) {
        if (has_iter_emb) {
            if (accum_dv) laminar_block_attnres_rmsnorm_bwd_impl<true, true, true>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
            else          laminar_block_attnres_rmsnorm_bwd_impl<true, true, false>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
        } else {
            laminar_block_attnres_rmsnorm_bwd_impl<true, false, false>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
        }
    } else {
        if (has_iter_emb) {
            if (accum_dv) laminar_block_attnres_rmsnorm_bwd_impl<false, true, true>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
            else          laminar_block_attnres_rmsnorm_bwd_impl<false, true, false>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
        } else {
            if (accum_dv) laminar_block_attnres_rmsnorm_bwd_impl<false, false, true>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
            else          laminar_block_attnres_rmsnorm_bwd_impl<false, false, false>(grad_out, v_buf, partial, query, iter_emb, w_saved, inv_rms_saved, dot_vq_saved, inv_rms_h_saved, dv_buf, dpartial, dq_fp32, diter_fp32, S, has_partial, N, D);
        }
    }
}

// ----------------------------------------------------------------------
// Fused scaled residual add: out = (has_partial ? partial : 0) + alpha * y
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_scale_add_fwd_bf16(
    const __nv_bfloat16* __restrict__ partial,    // [numel] or nullptr
    const __nv_bfloat16* __restrict__ y,          // [numel]
    const float* __restrict__ alpha_ptr,          // [1] FP32
    __nv_bfloat16* __restrict__ out,              // [numel]
    int has_partial,
    int n_vec8
) {
    const float a = alpha_ptr[0];
    const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx0; i < n_vec8; i += stride) {
        float yf[8];
        unpack_bf16x8_t(reinterpret_cast<const uint4*>(y)[i], yf);
        if (has_partial) {
            float pf[8];
            unpack_bf16x8_t(reinterpret_cast<const uint4*>(partial)[i], pf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                pf[j] = fmaf(a, yf[j], pf[j]);
            }
            reinterpret_cast<uint4*>(out)[i] = pack_bf16x8_t(pf);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                yf[j] *= a;
            }
            reinterpret_cast<uint4*>(out)[i] = pack_bf16x8_t(yf);
        }
    }
}

// ----------------------------------------------------------------------
// Fused scaled residual add backward:
//   dy = alpha * grad_out
//   d_alpha = sum(grad_out * y)   (persistent CTA -> 1 atomicAdd per CTA!)
//   (d_partial = grad_out passthrough in Python, zero HBM traffic!)
// ----------------------------------------------------------------------
extern "C" __global__ void laminar_scale_add_bwd_bf16(
    const __nv_bfloat16* __restrict__ grad_out,   // [numel]
    const __nv_bfloat16* __restrict__ y,          // [numel]
    const float* __restrict__ alpha_ptr,          // [1] FP32
    __nv_bfloat16* __restrict__ dy,               // [numel]
    float* __restrict__ dalpha_fp32,              // [1] zero-initialized FP32
    int n_vec8
) {
    const float a = alpha_ptr[0];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int idx0 = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float local_da = 0.0f;
    for (int i = idx0; i < n_vec8; i += stride) {
        float gof[8];
        float yf[8];
        unpack_bf16x8_t(reinterpret_cast<const uint4*>(grad_out)[i], gof);
        unpack_bf16x8_t(reinterpret_cast<const uint4*>(y)[i], yf);
        float dyf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            local_da = fmaf(gof[j], yf[j], local_da);
            dyf[j] = a * gof[j];
        }
        reinterpret_cast<uint4*>(dy)[i] = pack_bf16x8_t(dyf);
    }

    local_da = warp_reduce_sum_t(local_da);
    __shared__ float smem_da[8];
    if (lane == 0) smem_da[warp] = local_da;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int n_warps = blockDim.x >> 5;
        for (int w = 0; w < n_warps; ++w) tot += smem_da[w];
        atomicAdd(dalpha_fp32, tot);
    }
}
"""


@torch.library.custom_op("autoresearch::laminar_scale_add_fwd", mutates_args=())
def _laminar_scale_add_fwd(
    partial: torch.Tensor,
    y: torch.Tensor,
    alpha: torch.Tensor,
    has_partial: bool,
) -> torch.Tensor:
    y_c = y.contiguous().to(torch.bfloat16)
    p_c = partial.contiguous().to(torch.bfloat16) if has_partial else y_c
    a_c = alpha.contiguous().to(torch.float32)
    out = torch.empty_like(y_c)
    n_vec8 = int(y_c.numel() // 8)
    runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_TAPE_CUDA, "laminar_scale_add_fwd_bf16")
    grid_x = min((n_vec8 + 255) // 256, 2048)
    c_args = [
        ctypes.c_uint64(int(p_c.data_ptr()) if has_partial else 0),
        ctypes.c_uint64(int(y_c.data_ptr())),
        ctypes.c_uint64(int(a_c.data_ptr())),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_int32(1 if has_partial else 0),
        ctypes.c_int32(n_vec8),
    ]
    stream = int(torch.cuda.current_stream(y.device).cuda_stream)
    runner.launch(fn, (grid_x, 1, 1), (256, 1, 1), c_args, stream=stream)
    return out


@_laminar_scale_add_fwd.register_fake
def _(partial: torch.Tensor, y: torch.Tensor, alpha: torch.Tensor, has_partial: bool):
    return torch.empty_like(y, dtype=torch.bfloat16)


@torch.library.custom_op("autoresearch::laminar_scale_add_bwd", mutates_args=())
def _laminar_scale_add_bwd(
    grad_out: torch.Tensor,
    y: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    go_c = grad_out.contiguous().to(torch.bfloat16)
    y_c = y.contiguous().to(torch.bfloat16)
    a_c = alpha.contiguous().to(torch.float32)
    dy = torch.empty_like(y_c)
    da_fp32 = torch.zeros((1,), device=y.device, dtype=torch.float32)
    n_vec8 = int(y_c.numel() // 8)
    runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_TAPE_CUDA, "laminar_scale_add_bwd_bf16")
    grid_x = min((n_vec8 + 255) // 256, 1024)
    c_args = [
        ctypes.c_uint64(int(go_c.data_ptr())),
        ctypes.c_uint64(int(y_c.data_ptr())),
        ctypes.c_uint64(int(a_c.data_ptr())),
        ctypes.c_uint64(int(dy.data_ptr())),
        ctypes.c_uint64(int(da_fp32.data_ptr())),
        ctypes.c_int32(n_vec8),
    ]
    stream = int(torch.cuda.current_stream(y.device).cuda_stream)
    runner.launch(fn, (grid_x, 1, 1), (256, 1, 1), c_args, stream=stream)
    return dy, da_fp32.view_as(alpha).to(alpha.dtype)


@_laminar_scale_add_bwd.register_fake
def _(grad_out: torch.Tensor, y: torch.Tensor, alpha: torch.Tensor):
    return torch.empty_like(y, dtype=torch.bfloat16), torch.empty_like(alpha)


def _scale_add_setup(ctx, inputs, output):
    partial, y, alpha, has_partial = inputs
    ctx.has_partial = bool(has_partial)
    ctx.p_dtype = partial.dtype
    ctx.y_dtype = y.dtype
    ctx.save_for_backward(y, alpha)


def _scale_add_bwd(ctx, grad_out):
    y, alpha = ctx.saved_tensors
    dy, da = _laminar_scale_add_bwd(grad_out, y, alpha)
    return (
        grad_out.to(ctx.p_dtype) if ctx.has_partial else None,
        dy.to(ctx.y_dtype),
        da,
        None,
    )


_laminar_scale_add_fwd.register_autograd(_scale_add_bwd, setup_context=_scale_add_setup)


def laminar_scale_add(
    partial: torch.Tensor | None,
    y: torch.Tensor,
    alpha: torch.Tensor | None,
) -> torch.Tensor:
    """Fused `partial + alpha * y` (or `alpha * y` when partial is None) with zero-copy d_partial."""
    if alpha is None:
        return y if partial is None else (partial + y)
    if (
        y.is_cuda
        and y.dtype == torch.bfloat16
        and (y.numel() % 8 == 0)
        and (partial is None or partial.dtype == torch.bfloat16)
    ):
        has_p = partial is not None
        p_arg = partial if has_p else y.new_empty(0)
        return _laminar_scale_add_fwd(p_arg, y, alpha, has_p)
    scaled = alpha.to(y.dtype) * y
    return scaled if partial is None else (partial + scaled)


class _AttnResCommitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, slab: torch.Tensor, chain: torch.Tensor, tape: "AttnResTape", slot: int):
        s_c = slab.contiguous().to(torch.bfloat16).view(tape.N, tape.D)
        tape.v_buf[slot].copy_(s_c)
        ctx.tape = tape
        ctx.slot = slot
        ctx.orig_shape = slab.shape
        ctx.orig_dtype = slab.dtype
        return torch.empty((1,), device=slab.device, dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, _grad_chain: torch.Tensor):
        tape: AttnResTape = ctx.tape
        slot: int = ctx.slot
        assert tape.dv_buf is not None
        if slot == 0:
            d_slab = tape.dv_buf[0].view(ctx.orig_shape).to(ctx.orig_dtype)
            # Release tape buffers immediately once the root slab gradient is emitted
            tape.dv_buf = None
            tape.v_buf = None
            return d_slab, None, None, None
        d_slab = tape.dv_buf[slot].clone().view(ctx.orig_shape).to(ctx.orig_dtype)
        return d_slab, torch.empty((1,), device=d_slab.device, dtype=torch.bfloat16), None, None


class _AttnResMixFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        chain: torch.Tensor,
        partial: torch.Tensor | None,
        query: torch.Tensor,
        iter_emb: torch.Tensor | None,
        tape: "AttnResTape",
        start: int,
        S: int,
        do_rmsnorm: bool,
    ):
        has_partial = partial is not None
        has_iter_emb = iter_emb is not None
        N, D = tape.N, tape.D
        S_tot = S + (1 if has_partial else 0)

        p_c = partial.contiguous().to(torch.bfloat16) if has_partial else None
        q_c = query.contiguous().to(torch.bfloat16)
        e_c = iter_emb.contiguous().to(torch.bfloat16) if has_iter_emb else None

        out = torch.empty((N, D), device=tape.device, dtype=torch.bfloat16)
        w_out = torch.empty((S_tot, N), device=tape.device, dtype=torch.float32)
        ir_out = torch.empty((S_tot, N), device=tape.device, dtype=torch.float32)
        dot_out = torch.empty((S_tot, N), device=tape.device, dtype=torch.float32)
        ir_h_out = torch.empty((N,), device=tape.device, dtype=torch.float32) if do_rmsnorm else None

        runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_TAPE_CUDA, "laminar_block_attnres_rmsnorm_fwd_bf16")
        c_args = [
            ctypes.c_uint64(int(tape.v_buf[start].data_ptr())),
            ctypes.c_uint64(int(p_c.data_ptr()) if p_c is not None else 0),
            ctypes.c_uint64(int(q_c.data_ptr())),
            ctypes.c_uint64(int(e_c.data_ptr()) if e_c is not None else 0),
            ctypes.c_uint64(int(out.data_ptr())),
            ctypes.c_uint64(int(w_out.data_ptr())),
            ctypes.c_uint64(int(ir_out.data_ptr())),
            ctypes.c_uint64(int(dot_out.data_ptr())),
            ctypes.c_uint64(int(ir_h_out.data_ptr()) if ir_h_out is not None else 0),
            ctypes.c_int32(S),
            ctypes.c_int32(1 if has_partial else 0),
            ctypes.c_int32(1 if has_iter_emb else 0),
            ctypes.c_int32(1 if do_rmsnorm else 0),
            ctypes.c_int32(N),
            ctypes.c_int32(D),
        ]
        stream = int(torch.cuda.current_stream(tape.device).cuda_stream)
        runner.launch(fn, (N, 1, 1), (128, 1, 1), c_args, stream=stream)

        ctx.tape = tape
        ctx.start = start
        ctx.S = S
        ctx.has_partial = has_partial
        ctx.has_iter_emb = has_iter_emb
        ctx.do_rmsnorm = do_rmsnorm
        ctx.p_dtype = partial.dtype if has_partial else torch.bfloat16
        ctx.q_dtype = query.dtype
        ctx.e_dtype = iter_emb.dtype if has_iter_emb else torch.float32
        ctx.save_for_backward(
            p_c if has_partial else torch.empty(0, device=tape.device),
            q_c,
            e_c if has_iter_emb else torch.empty(0, device=tape.device),
            w_out,
            ir_out,
            dot_out,
            ir_h_out if do_rmsnorm else torch.empty(0, device=tape.device),
        )
        new_chain = torch.empty((1,), device=tape.device, dtype=torch.bfloat16)
        return out.view(tape.orig_shape), new_chain

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_chain: torch.Tensor):
        p_c, q_c, e_c, w_out, ir_out, dot_out, ir_h_out = ctx.saved_tensors
        tape: AttnResTape = ctx.tape
        start: int = ctx.start
        S: int = ctx.S
        has_partial: bool = ctx.has_partial
        has_iter_emb: bool = ctx.has_iter_emb
        do_rmsnorm: bool = ctx.do_rmsnorm
        N, D = tape.N, tape.D

        go_c = grad_out.contiguous().to(torch.bfloat16)
        if tape.dv_buf is None:
            # First backward call (attnres_final): zero-init when windowed (start > 0) so earlier slots start at 0
            if start > 0:
                tape.dv_buf = torch.zeros((tape.max_slabs, N, D), device=tape.device, dtype=torch.bfloat16)
            else:
                tape.dv_buf = torch.empty((tape.max_slabs, N, D), device=tape.device, dtype=torch.bfloat16)
            accum_dv = 0
        else:
            accum_dv = 1

        dpartial = torch.empty((N, D), device=tape.device, dtype=torch.bfloat16) if has_partial else None
        dq_fp32 = torch.zeros((D,), device=tape.device, dtype=torch.float32)
        diter_fp32 = torch.zeros((D,), device=tape.device, dtype=torch.float32) if has_iter_emb else None

        grid_x = min(N, 1024)
        stream = int(torch.cuda.current_stream(tape.device).cuda_stream)
        if do_rmsnorm and (not has_iter_emb) and accum_dv == 1:
            runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_TAPE_CUDA, "laminar_block_attnres_rmsnorm_bwd_fast_bf16")
            c_args = [
                ctypes.c_uint64(int(go_c.data_ptr())),
                ctypes.c_uint64(int(tape.v_buf[start].data_ptr())),
                ctypes.c_uint64(int(p_c.data_ptr()) if has_partial else 0),
                ctypes.c_uint64(int(q_c.data_ptr())),
                ctypes.c_uint64(0),
                ctypes.c_uint64(int(w_out.data_ptr())),
                ctypes.c_uint64(int(ir_out.data_ptr())),
                ctypes.c_uint64(int(dot_out.data_ptr())),
                ctypes.c_uint64(int(ir_h_out.data_ptr())),
                ctypes.c_uint64(int(tape.dv_buf[start].data_ptr())),
                ctypes.c_uint64(int(dpartial.data_ptr()) if dpartial is not None else 0),
                ctypes.c_uint64(int(dq_fp32.data_ptr())),
                ctypes.c_uint64(0),
                ctypes.c_int32(S),
                ctypes.c_int32(1 if has_partial else 0),
                ctypes.c_int32(N),
                ctypes.c_int32(D),
            ]
            runner.launch(fn, (grid_x, 1, 1), (128, 1, 1), c_args, stream=stream)
        else:
            runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_TAPE_CUDA, "laminar_block_attnres_rmsnorm_bwd_gen_bf16")
            c_args = [
                ctypes.c_uint64(int(go_c.data_ptr())),
                ctypes.c_uint64(int(tape.v_buf[start].data_ptr())),
                ctypes.c_uint64(int(p_c.data_ptr()) if has_partial else 0),
                ctypes.c_uint64(int(q_c.data_ptr())),
                ctypes.c_uint64(int(e_c.data_ptr()) if has_iter_emb else 0),
                ctypes.c_uint64(int(w_out.data_ptr())),
                ctypes.c_uint64(int(ir_out.data_ptr())),
                ctypes.c_uint64(int(dot_out.data_ptr())),
                ctypes.c_uint64(int(ir_h_out.data_ptr()) if do_rmsnorm else 0),
                ctypes.c_uint64(int(tape.dv_buf[start].data_ptr())),
                ctypes.c_uint64(int(dpartial.data_ptr()) if dpartial is not None else 0),
                ctypes.c_uint64(int(dq_fp32.data_ptr())),
                ctypes.c_uint64(int(diter_fp32.data_ptr()) if diter_fp32 is not None else 0),
                ctypes.c_int32(S),
                ctypes.c_int32(1 if has_partial else 0),
                ctypes.c_int32(1 if has_iter_emb else 0),
                ctypes.c_int32(1 if do_rmsnorm else 0),
                ctypes.c_int32(accum_dv),
                ctypes.c_int32(N),
                ctypes.c_int32(D),
            ]
            runner.launch(fn, (grid_x, 1, 1), (128, 1, 1), c_args, stream=stream)

        d_chain = torch.empty((1,), device=tape.device, dtype=torch.bfloat16)
        dp_ret = dpartial.view(tape.orig_shape).to(ctx.p_dtype) if dpartial is not None else None
        dq_ret = dq_fp32.to(ctx.q_dtype)
        de_ret = diter_fp32.to(ctx.e_dtype) if diter_fp32 is not None else None
        return d_chain, dp_ret, dq_ret, de_ret, None, None, None, None


class AttnResTape:
    """
    Zero-Cat, In-Place Backward Accumulation Tape for Kimi Block AttnRes (BF16 CUDA, S_max <= 10, D <= 1024).

    Eliminates:
      1. All `torch.cat` copies of `v_hist` in forward (single preallocated `[S_max, N, D]` buffer).
      2. All 48+ autograd `dv_hist` allocations & `add_` accumulation kernels in backward (linear chain
         accumulates `dv` directly into a single `[S_max, N, D]` buffer inside the fused CUDA bwd kernel).
      3. All 48+ separate `ln_1` / `ln_2` RMSNorm & `v_iter_emb` HBM round-trips (fused in-register).
    """

    def __init__(self, x0: torch.Tensor, max_slabs: int, window: int = 0):
        self.orig_shape = x0.shape
        self.D = int(x0.shape[-1])
        self.N = int(x0.numel() // self.D)
        self.max_slabs = int(max_slabs)
        self.window = int(window)
        self.device = x0.device
        self.v_buf: torch.Tensor | None = torch.empty(
            (self.max_slabs, self.N, self.D), device=self.device, dtype=torch.bfloat16
        )
        self.dv_buf: torch.Tensor | None = None
        self.cur_S: int = 0
        self._chain: torch.Tensor = torch.empty((1,), device=self.device, dtype=torch.bfloat16)
        self.commit(x0)

    @torch._dynamo.disable
    def commit(self, slab: torch.Tensor) -> None:
        slot = self.cur_S
        self.cur_S += 1
        if torch.is_grad_enabled() and slab.requires_grad:
            self._chain = _AttnResCommitFn.apply(slab, self._chain, self, slot)
        else:
            assert self.v_buf is not None
            self.v_buf[slot].copy_(slab.contiguous().to(torch.bfloat16).view(self.N, self.D))

    @torch._dynamo.disable
    def mix(
        self,
        partial: torch.Tensor | None,
        query: torch.Tensor,
        iter_emb: torch.Tensor | None = None,
        do_rmsnorm: bool = False,
    ) -> torch.Tensor:
        start = max(0, self.cur_S - self.window) if self.window > 0 else 0
        S = self.cur_S - start
        if torch.is_grad_enabled() and (
            self._chain.requires_grad
            or query.requires_grad
            or (partial is not None and partial.requires_grad)
            or (iter_emb is not None and iter_emb.requires_grad)
        ):
            out, self._chain = _AttnResMixFn.apply(
                self._chain, partial, query, iter_emb, self, start, S, do_rmsnorm
            )
            return out
        # Inference / no_grad fast path (zero autograd overhead)
        has_partial = partial is not None
        has_iter_emb = iter_emb is not None
        S_tot = S + (1 if has_partial else 0)
        p_c = partial.contiguous().to(torch.bfloat16) if has_partial else None
        q_c = query.contiguous().to(torch.bfloat16)
        e_c = iter_emb.contiguous().to(torch.bfloat16) if has_iter_emb else None
        out = torch.empty((self.N, self.D), device=self.device, dtype=torch.bfloat16)
        w_out = torch.empty((S_tot, self.N), device=self.device, dtype=torch.float32)
        ir_out = torch.empty((S_tot, self.N), device=self.device, dtype=torch.float32)
        dot_out = torch.empty((S_tot, self.N), device=self.device, dtype=torch.float32)
        ir_h_out = torch.empty((self.N,), device=self.device, dtype=torch.float32) if do_rmsnorm else None
        runner, fn = _get_laminar_fn(_BLOCK_ATTNRES_TAPE_CUDA, "laminar_block_attnres_rmsnorm_fwd_bf16")
        assert self.v_buf is not None
        c_args = [
            ctypes.c_uint64(int(self.v_buf[start].data_ptr())),
            ctypes.c_uint64(int(p_c.data_ptr()) if p_c is not None else 0),
            ctypes.c_uint64(int(q_c.data_ptr())),
            ctypes.c_uint64(int(e_c.data_ptr()) if e_c is not None else 0),
            ctypes.c_uint64(int(out.data_ptr())),
            ctypes.c_uint64(int(w_out.data_ptr())),
            ctypes.c_uint64(int(ir_out.data_ptr())),
            ctypes.c_uint64(int(dot_out.data_ptr())),
            ctypes.c_uint64(int(ir_h_out.data_ptr()) if ir_h_out is not None else 0),
            ctypes.c_int32(S),
            ctypes.c_int32(1 if has_partial else 0),
            ctypes.c_int32(1 if has_iter_emb else 0),
            ctypes.c_int32(1 if do_rmsnorm else 0),
            ctypes.c_int32(self.N),
            ctypes.c_int32(self.D),
        ]
        stream = int(torch.cuda.current_stream(self.device).cuda_stream)
        runner.launch(fn, (self.N, 1, 1), (128, 1, 1), c_args, stream=stream)
        return out.view(self.orig_shape)
