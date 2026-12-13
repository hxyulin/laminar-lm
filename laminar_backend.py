"""
PyTorch training & inference backend bridge to Laminar (https://github.com/hxyulin/laminar).

Provides two complementary ways to accelerate `autoresearch-lab` with Laminar:
  1. `backend="laminar"` — Autograd-safe `torch.compile` backend wrapping Laminar's
     FX fused-pointwise + softmax CUDA compiler inside `aot_autograd` so both forward
     and backward graphs execute cleanly on PyTorch's active CUDA stream.
  2. `backend="laminar-inductor"` — Keeps PyTorch Inductor for general graph fusion
     (RoPE, AttnGate, MXFP8, NorMuon) while injecting Laminar's fastest specialized
     CUDA training kernels via zero-graph-break `torch.library.custom_op`s:
       - 2-pass online Cross-Entropy Fwd+Bwd (`CrossEntropyLoss`, ~2.44x vs PyTorch)
       - Register-resident Tensor Core FA2 Fwd + KV-Outer Bwd (`AttentionPrefill` + `AttentionBwd`)
       - Vectorized register-cached RMSNorm Fwd + persistent multi-row Bwd (`RmsNorm` + `RmsNormBwd`)

Automatic discovery order for Laminar:
  1. Already installed `laminar` package on `sys.path`
  2. `LAMINAR_ROOT` environment variable (adds `<LAMINAR_ROOT>/python`)
  3. Sibling checkout `../laminar/python` relative to this repo
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Global runtime feature toggles (configured by train.py / bench_laminar.py)
# ----------------------------------------------------------------------

_STATE: dict[str, Any] = {
    "laminar_root": None,
    "use_ce": False,
    "use_fa2": False,
    "use_rmsnorm": False,
    "registered": False,
}


def configure_laminar_ops(
    *,
    use_ce: bool = False,
    use_fa2: bool = False,
    use_rmsnorm: bool = False,
    laminar_root: str | None = None,
) -> None:
    """Enable/disable specialized Laminar CUDA custom ops for ops.py & model.py."""
    if laminar_root:
        _STATE["laminar_root"] = laminar_root
    _STATE["use_ce"] = bool(use_ce)
    _STATE["use_fa2"] = bool(use_fa2)
    _STATE["use_rmsnorm"] = bool(use_rmsnorm)


def laminar_ce_enabled() -> bool:
    return bool(_STATE["use_ce"])


def laminar_fa2_enabled() -> bool:
    return bool(_STATE["use_fa2"])


def laminar_rmsnorm_enabled() -> bool:
    return bool(_STATE["use_rmsnorm"])


# ----------------------------------------------------------------------
# Laminar SDK & liblaminar_runtime discovery
# ----------------------------------------------------------------------


def _candidate_laminar_roots(explicit: str | None = None) -> list[Path]:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    if _STATE["laminar_root"]:
        cands.append(Path(_STATE["laminar_root"]).expanduser())
    env_root = os.environ.get("LAMINAR_ROOT")
    if env_root:
        cands.append(Path(env_root).expanduser())
    repo_root = Path(__file__).resolve().parent
    cands.append(repo_root.parent / "laminar")
    cands.append(Path.home() / "dev" / "projects" / "laminar")
    return cands


def import_laminar(laminar_root: str | None = None):
    """Import `laminar`, adding `LAMINAR_ROOT/python` or sibling `../laminar/python` if needed."""
    try:
        import laminar  # type: ignore

        return laminar
    except ImportError:
        pass

    for root in _candidate_laminar_roots(laminar_root):
        py_dir = root / "python"
        if (py_dir / "laminar" / "__init__.py").is_file():
            s = str(py_dir)
            if s not in sys.path:
                sys.path.insert(0, s)
            import laminar  # type: ignore

            return laminar

    raise ImportError(
        "Could not import `laminar`. Clone https://github.com/hxyulin/laminar next to "
        "this repo (`../laminar`), set LAMINAR_ROOT=/path/to/laminar, and build "
        "`cargo build --release -p laminar-runtime`."
    )


def laminar_runtime_info(laminar_root: str | None = None) -> dict[str, Any]:
    """Return runtime library path and capabilities without requiring CUDA."""
    lam = import_laminar(laminar_root)
    rt = lam.runtime.get_runtime()
    return {
        "module_path": str(Path(lam.__file__).resolve()),
        "runtime_lib": str(rt.path),
        "capabilities": rt.capabilities(),
    }


# ----------------------------------------------------------------------
# CUDA kernel compiler & cache (zero-copy CUdeviceptr launch on PyTorch stream)
# ----------------------------------------------------------------------


def _detect_cuda_arch() -> str:
    major, _minor = torch.cuda.get_device_capability()
    return "sm_120a" if major >= 12 else "sm_89"


def _make_schedule(
    *,
    threads: int = 256,
    tile_m: int = 64,
    tile_n: int = 64,
    tile_k: int = 32,
    mma: str = "none",
    min_blocks: int = 2,
) -> dict[str, Any]:
    return {
        "block_threads": threads,
        "rows_per_warp": 1,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "split_k": 1,
        "stages": 1,
        "preload_stages": 0,
        "vec_bytes": 16,
        "unroll": 1,
        "load_policy": "cached_ca",
        "reduce_scope": "warp",
        "mma": mma,
        "pdl": {"enabled": False, "wait_after_preload": False, "trigger": "none"},
        "occupancy": {
            "min_blocks_per_sm": min_blocks,
            "max_registers": None,
            "max_dynamic_smem": 0,
            "max_spills": 0,
        },
    }


class _LaminarCudaKernels:
    """Lazy compiler + cubin loader for Laminar's specialized CUDA training kernels."""

    def __init__(self) -> None:
        self._runner = None
        self._funcs: dict[tuple[str, str], ctypes.c_void_p] = {}
        self._ones_cache: dict[tuple[torch.device, int], torch.Tensor] = {}

    def _get_runner(self):
        if self._runner is None:
            lam = import_laminar()
            self._runner = lam.runtime.CudaKernelRunner()
        return self._runner

    def _compile_symbols(
        self,
        cache_key: str,
        name: str,
        body: dict[str, Any],
        schedule: dict[str, Any],
        symbols: tuple[str, ...],
        arch: str,
    ) -> tuple[ctypes.c_void_p, ...]:
        if all((cache_key, sym) in self._funcs for sym in symbols):
            return tuple(self._funcs[(cache_key, sym)] for sym in symbols)

        lam = import_laminar()
        rt = lam.runtime.get_runtime()
        prog = {
            "name": name,
            "body": body,
            "schedule": schedule,
            "epilogue": [],
            "tune_space": None,
            "description": f"autoresearch-lab {name}",
        }
        emitted = rt.emit_kernel(prog, arch)
        cubin = rt.compile_cubin(emitted["source"], arch)
        runner = self._get_runner()
        loaded = []
        for sym in symbols:
            fn = runner.load_cubin(cubin, sym)
            self._funcs[(cache_key, sym)] = fn
            loaded.append(fn)
        return tuple(loaded)

    def get_ce_fn(self, vocab_size: int, backward: bool, arch: str) -> ctypes.c_void_p:
        tag = "bwd" if backward else "fwd"
        name = f"ar_lam_ce_{tag}_v{vocab_size}"
        key = f"{arch}:{name}"
        (fn,) = self._compile_symbols(
            key,
            name,
            {
                "kind": "cross_entropy_loss",
                "vocab_size": int(vocab_size),
                "act_enc": "bf16",
                "backward": bool(backward),
            },
            _make_schedule(threads=256),
            (name,),
            arch,
        )
        return fn

    def get_rmsnorm_fwd_fn(self, hidden: int, eps: float, arch: str) -> ctypes.c_void_p:
        name = f"ar_lam_rmsnorm_fwd_h{hidden}"
        key = f"{arch}:{name}:{eps:.1e}"
        (fn,) = self._compile_symbols(
            key,
            name,
            {
                "kind": "rms_norm",
                "hidden": int(hidden),
                "eps": float(eps),
                "one_plus_weight": False,
                "residual_add": False,
                "act_enc": "bf16",
                "out_enc": "bf16",
            },
            _make_schedule(threads=256),
            (name,),
            arch,
        )
        return fn

    def get_rmsnorm_bwd_fn(self, hidden: int, eps: float, arch: str) -> ctypes.c_void_p:
        name = f"ar_lam_rmsnorm_bwd_h{hidden}"
        key = f"{arch}:{name}:{eps:.1e}"
        (fn,) = self._compile_symbols(
            key,
            name,
            {
                "kind": "rms_norm_bwd",
                "hidden": int(hidden),
                "eps": float(eps),
                "one_plus_weight": False,
                "act_enc": "bf16",
            },
            _make_schedule(threads=256),
            (name,),
            arch,
        )
        return fn

    def get_fa2_fwd_fn(self, head_dim: int, num_q_heads: int, num_kv_heads: int, arch: str) -> ctypes.c_void_p:
        name = f"ar_lam_fa2_fwd_d{head_dim}_q{num_q_heads}_kv{num_kv_heads}"
        key = f"{arch}:{name}"
        (fn,) = self._compile_symbols(
            key,
            name,
            {
                "kind": "attention_prefill",
                "head_dim": int(head_dim),
                "num_q_heads": int(num_q_heads),
                "num_kv_heads": int(num_kv_heads),
                "causal": True,
                "save_lse": True,
                "varlen": False,
            },
            _make_schedule(threads=128, tile_m=64, tile_n=64, mma="cuda_m16n8k16_bf16"),
            (name,),
            arch,
        )
        return fn

    def get_fa2_bwd_fns(
        self, head_dim: int, num_q_heads: int, num_kv_heads: int, arch: str
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
        name = f"ar_lam_fa2_bwd_d{head_dim}_q{num_q_heads}_kv{num_kv_heads}"
        key = f"{arch}:{name}"
        return self._compile_symbols(
            key,
            name,
            {
                "kind": "attention_bwd",
                "head_dim": int(head_dim),
                "num_q_heads": int(num_q_heads),
                "num_kv_heads": int(num_kv_heads),
                "causal": True,
                "act_enc": "bf16",
                "use_lse": True,
                "varlen": False,
            },
            _make_schedule(threads=128, tile_m=64, tile_n=64, mma="cuda_m16n8k16_bf16"),
            (f"{name}_prep", name, f"{name}_dq_cast"),
            arch,
        )

    def get_ones_weight(self, device: torch.device, hidden: int) -> torch.Tensor:
        key = (device, hidden)
        w = self._ones_cache.get(key)
        if w is None:
            w = torch.ones(hidden, device=device, dtype=torch.bfloat16)
            self._ones_cache[key] = w
        return w


_KERNELS = _LaminarCudaKernels()


# ----------------------------------------------------------------------
# 1. Laminar 2-Pass Online Cross-Entropy (used inside ops.py chunked CE)
# ----------------------------------------------------------------------


def laminar_ce_chunk(
    logits_bf16: torch.Tensor,
    targets_i64: torch.Tensor,
    grad_scale: float,
    write_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Run Laminar's 2-pass online Cross-Entropy kernel on a BF16 `(M, V)` logits chunk.

    Returns:
      losses:   `(M,)` float32 per-row NLL (0.0 on ignored/negative targets)
      d_logits: `(M, V)` bfloat16 scaled gradient if `write_grad=True`, else `None`
    """
    assert logits_bf16.is_cuda and logits_bf16.dtype == torch.bfloat16
    logits_c = logits_bf16.contiguous()
    M, V = logits_c.shape
    arch = _detect_cuda_arch()
    fn = _KERNELS.get_ce_fn(V, backward=write_grad, arch=arch)

    # Map negative targets (e.g. -100) to ignore_index = 0xFFFFFFFF (int32 -1 bit-identical to uint32 max)
    t_u32 = torch.where(targets_i64 < 0, -1, targets_i64).to(torch.int32).contiguous()
    losses = torch.empty(M, device=logits_c.device, dtype=torch.float32)
    # Allocate distinct d_logits buffer to satisfy CUDA __restrict__ on logits & d_logits
    d_logits = torch.empty_like(logits_c) if write_grad else logits_c

    c_args = [
        ctypes.c_uint64(int(logits_c.data_ptr())),
        ctypes.c_uint64(int(t_u32.data_ptr())),
        ctypes.c_uint64(int(losses.data_ptr())),
        ctypes.c_uint64(int(d_logits.data_ptr())),
        ctypes.c_int32(M),
        ctypes.c_int32(V),
        ctypes.c_uint32(0xFFFFFFFF),
        ctypes.c_float(float(grad_scale)),
    ]
    stream = int(torch.cuda.current_stream(logits_c.device).cuda_stream)
    _KERNELS._get_runner().launch(fn, (M, 1, 1), (256, 1, 1), c_args, stream=stream)
    return losses, (d_logits if write_grad else None)


# ----------------------------------------------------------------------
# 2. Laminar Vectorized RMSNorm Fwd + Persistent Multi-Row Bwd (custom_op)
# ----------------------------------------------------------------------


@torch.library.custom_op("laminar_ar::rms_norm_fwd", mutates_args=())
def _laminar_rms_norm_fwd_op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    orig_dtype = x.dtype
    hidden = orig_shape[-1]
    x_bf = x.reshape(-1, hidden).to(torch.bfloat16).contiguous()
    w_bf = weight.to(torch.bfloat16).contiguous()
    rows = x_bf.shape[0]
    out = torch.empty_like(x_bf)

    arch = _detect_cuda_arch()
    fn = _KERNELS.get_rmsnorm_fwd_fn(hidden, eps, arch)
    c_args = [
        ctypes.c_uint64(int(x_bf.data_ptr())),
        ctypes.c_uint64(int(w_bf.data_ptr())),
        ctypes.c_uint64(int(out.data_ptr())),
        ctypes.c_int32(rows),
        ctypes.c_int32(hidden),
        ctypes.c_int32(0),
    ]
    stream = int(torch.cuda.current_stream(x_bf.device).cuda_stream)
    _KERNELS._get_runner().launch(fn, (rows, 1, 1), (256, 1, 1), c_args, stream=stream)
    return out.view(orig_shape).to(orig_dtype)


@_laminar_rms_norm_fwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("laminar_ar::rms_norm_bwd", mutates_args=())
def _laminar_rms_norm_bwd_op(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    orig_dtype = x.dtype
    hidden = orig_shape[-1]
    dy_bf = grad_out.reshape(-1, hidden).to(torch.bfloat16).contiguous()
    x_bf = x.reshape(-1, hidden).to(torch.bfloat16).contiguous()
    w_bf = weight.to(torch.bfloat16).contiguous()
    rows = x_bf.shape[0]
    dx_bf = torch.empty_like(x_bf)
    dw_f32 = torch.zeros(hidden, device=x_bf.device, dtype=torch.float32)

    arch = _detect_cuda_arch()
    fn = _KERNELS.get_rmsnorm_bwd_fn(hidden, eps, arch)
    grid_x = min(rows, 512)
    c_args = [
        ctypes.c_uint64(int(dy_bf.data_ptr())),
        ctypes.c_uint64(int(x_bf.data_ptr())),
        ctypes.c_uint64(int(w_bf.data_ptr())),
        ctypes.c_uint64(int(dx_bf.data_ptr())),
        ctypes.c_uint64(int(dw_f32.data_ptr())),
        ctypes.c_int32(rows),
        ctypes.c_int32(hidden),
        ctypes.c_float(float(eps)),
    ]
    stream = int(torch.cuda.current_stream(x_bf.device).cuda_stream)
    _KERNELS._get_runner().launch(fn, (grid_x, 1, 1), (256, 1, 1), c_args, stream=stream)
    return dx_bf.view(orig_shape).to(orig_dtype), dw_f32.to(weight.dtype)


@_laminar_rms_norm_bwd_op.register_fake
def _(grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float):
    return torch.empty_like(x), torch.empty_like(weight)


def _rms_setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    ctx.save_for_backward(x, weight)
    ctx.eps = eps


def _rms_backward(ctx, grad_out):
    x, weight = ctx.saved_tensors
    dx, dw = _laminar_rms_norm_bwd_op(grad_out, x, weight, ctx.eps)
    return dx, (dw if ctx.needs_input_grad[1] else None), None


_laminar_rms_norm_fwd_op.register_autograd(_rms_backward, setup_context=_rms_setup_context)


def laminar_rms_norm(x: torch.Tensor, dim: int, eps: float = 1e-6, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Drop-in RMSNorm backed by Laminar CUDA kernels when enabled & eligible."""
    if x.is_cuda and x.dtype == torch.bfloat16 and (dim % 8 == 0) and dim <= 2048:
        w = weight if weight is not None else _KERNELS.get_ones_weight(x.device, dim)
        return _laminar_rms_norm_fwd_op(x, w, float(eps))
    return F.rms_norm(x, (dim,), weight=weight, eps=eps)


# ----------------------------------------------------------------------
# 3. Laminar Tensor Core FA2 Fwd + KV-Outer Bwd (custom_op, zero transpose)
# ----------------------------------------------------------------------


@torch.library.custom_op("laminar_ar::fa2_causal_fwd", mutates_args=())
def _laminar_fa2_fwd_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, Hq, D = q.shape
    Hkv = k.shape[2]
    q_bf = q.to(torch.bfloat16).contiguous()
    k_bf = k.to(torch.bfloat16).contiguous()
    v_bf = v.to(torch.bfloat16).contiguous()

    out_f32 = torch.empty((B, S, Hq, D), device=q.device, dtype=torch.float32)
    lse = torch.empty((B, Hq, S), device=q.device, dtype=torch.float32)

    arch = _detect_cuda_arch()
    fn = _KERNELS.get_fa2_fwd_fn(D, Hq, Hkv, arch)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    grid = (Hq, (S + 63) // 64, B)
    c_args = [
        ctypes.c_uint64(int(q_bf.data_ptr())),
        ctypes.c_uint64(int(k_bf.data_ptr())),
        ctypes.c_uint64(int(v_bf.data_ptr())),
        ctypes.c_uint64(int(out_f32.data_ptr())),
        ctypes.c_uint64(int(lse.data_ptr())),
        ctypes.c_int32(S),
        ctypes.c_int32(S),
        ctypes.c_int32(0),
        ctypes.c_float(inv_sqrt_d),
        ctypes.c_int32(0),
    ]
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    _KERNELS._get_runner().launch(fn, grid, (128, 1, 1), c_args, stream=stream)
    return out_f32.to(q.dtype), lse


@_laminar_fa2_fwd_op.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    B, S, Hq, _D = q.shape
    return torch.empty_like(q), torch.empty((B, Hq, S), device=q.device, dtype=torch.float32)


@torch.library.custom_op("laminar_ar::fa2_causal_bwd", mutates_args=())
def _laminar_fa2_bwd_op(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, Hq, D = q.shape
    Hkv = k.shape[2]
    do_bf = grad_out.to(torch.bfloat16).contiguous()
    q_bf = q.to(torch.bfloat16).contiguous()
    k_bf = k.to(torch.bfloat16).contiguous()
    v_bf = v.to(torch.bfloat16).contiguous()
    o_bf = out.to(torch.bfloat16).contiguous()
    lse_c = lse.contiguous()

    d_delta = torch.empty((B, Hq, S), device=q.device, dtype=torch.float32)
    d_q_accum = torch.empty((B, Hq, S, D), device=q.device, dtype=torch.float32)
    d_k_f32 = torch.empty((B, S, Hkv, D), device=q.device, dtype=torch.float32)
    d_v_f32 = torch.empty((B, S, Hkv, D), device=q.device, dtype=torch.float32)
    d_q_bf = torch.empty((B, S, Hq, D), device=q.device, dtype=torch.bfloat16)

    arch = _detect_cuda_arch()
    fn_prep, fn_main, fn_cast = _KERNELS.get_fa2_bwd_fns(D, Hq, Hkv, arch)
    runner = _KERNELS._get_runner()
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)

    # 1. Prep: computes D_delta = dot(dO, O) and zeros d_q_accum
    grid_prep = ((S + 7) // 8, Hq, B)
    runner.launch(
        fn_prep,
        grid_prep,
        (256, 1, 1),
        [
            ctypes.c_uint64(int(do_bf.data_ptr())),
            ctypes.c_uint64(int(o_bf.data_ptr())),
            ctypes.c_uint64(int(d_delta.data_ptr())),
            ctypes.c_uint64(int(d_q_accum.data_ptr())),
            ctypes.c_int32(B),
            ctypes.c_int32(S),
            ctypes.c_int32(Hq),
            ctypes.c_int32(D),
        ],
        stream=stream,
    )

    # 2. KV-outer Tensor Core FA2 Backward (zero dK/dV atomics)
    grid_bwd = (Hkv, (S + 63) // 64, B)
    runner.launch(
        fn_main,
        grid_bwd,
        (256, 1, 1),
        [
            ctypes.c_uint64(int(do_bf.data_ptr())),
            ctypes.c_uint64(int(q_bf.data_ptr())),
            ctypes.c_uint64(int(k_bf.data_ptr())),
            ctypes.c_uint64(int(v_bf.data_ptr())),
            ctypes.c_uint64(int(lse_c.data_ptr())),
            ctypes.c_uint64(int(d_delta.data_ptr())),
            ctypes.c_uint64(int(d_q_accum.data_ptr())),
            ctypes.c_uint64(int(d_k_f32.data_ptr())),
            ctypes.c_uint64(int(d_v_f32.data_ptr())),
            ctypes.c_int32(B),
            ctypes.c_int32(S),
            ctypes.c_int32(Hq),
            ctypes.c_int32(Hkv),
            ctypes.c_int32(D),
            ctypes.c_int32(0),
        ],
        stream=stream,
    )

    # 3. Cast [B, Hq, S, D] FP32 d_q_accum -> [B, S, Hq, D] BF16 d_q
    runner.launch(
        fn_cast,
        grid_prep,
        (256, 1, 1),
        [
            ctypes.c_uint64(int(d_q_accum.data_ptr())),
            ctypes.c_uint64(int(d_q_bf.data_ptr())),
            ctypes.c_int32(B),
            ctypes.c_int32(S),
            ctypes.c_int32(Hq),
            ctypes.c_int32(D),
        ],
        stream=stream,
    )
    return d_q_bf.to(q.dtype), d_k_f32.to(k.dtype), d_v_f32.to(v.dtype)


@_laminar_fa2_bwd_op.register_fake
def _(grad_out, q, k, v, out, lse):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa2_setup_context(ctx, inputs, output):
    q, k, v = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)


def _fa2_backward(ctx, grad_out, _grad_lse):
    q, k, v, out, lse = ctx.saved_tensors
    return _laminar_fa2_bwd_op(grad_out, q, k, v, out, lse)


_laminar_fa2_fwd_op.register_autograd(_fa2_backward, setup_context=_fa2_setup_context)


def laminar_fa2_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """
    Causal GQA/MHA self-attention backed by Laminar Tensor Core FA2 Fwd+Bwd.
    Expects `(B, S, H, D)` layout (zero transpose). Falls back cleanly to PyTorch SDPA
    for unsupported shapes/dtypes/dropout.
    """
    B, S, Hq, D = q.shape
    Hkv = k.shape[2]
    eligible = (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and dropout_p == 0.0
        and k.shape[1] == S
        and D in (64, 128)
        and (Hq % Hkv == 0)
    )
    if eligible:
        out, _lse = _laminar_fa2_fwd_op(q, k, v)
        return out
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=True,
        enable_gqa=(Hkv != Hq),
    ).transpose(1, 2)


# ----------------------------------------------------------------------
# 4. Autograd-safe `torch.compile` backend registration ("laminar" & "laminar-inductor")
# ----------------------------------------------------------------------


def register_laminar_torch_backend(laminar_root: str | None = None) -> dict[str, Any]:
    """
    Register autograd-safe `laminar` and `laminar-inductor` backends in `torch._dynamo`.

    Upstream `laminar.torch_backend.LaminarTorchCompiler` replaces FX nodes directly
    without `aot_autograd`, which works for inference but breaks backward pass in training.
    Here we wrap it in `aot_autograd(fw_compiler=..., bw_compiler=...)` so BOTH forward
    and backward graphs fuse pointwise chains & softmax into Laminar CUDA kernels.
    """
    lam = import_laminar(laminar_root)
    compiler = lam.torch_backend.LaminarTorchCompiler()

    if not _STATE["registered"]:
        import torch._dynamo as dynamo
        from torch._dynamo.backends.common import aot_autograd

        def _laminar_subcompiler(gm: torch.fx.GraphModule, example_inputs: list[Any]):
            return compiler(gm, example_inputs)

        aot_laminar = aot_autograd(
            fw_compiler=_laminar_subcompiler,
            bw_compiler=_laminar_subcompiler,
        )

        existing = set(dynamo.list_backends(exclude_tags=()))
        if "laminar" not in existing:
            dynamo.register_backend(compiler_fn=aot_laminar, name="laminar")
        if "laminar-inductor" not in existing:
            from torch._inductor import compile_fx

            dynamo.register_backend(compiler_fn=compile_fx, name="laminar-inductor")
        _STATE["registered"] = True

    return {
        "compiler": compiler,
        "info": laminar_runtime_info(laminar_root),
    }
