"""
PyTorch training & inference backend bridge to Laminar (https://github.com/hxyulin/laminar).

Delegates directly to upstream `hxyulin/laminar` (>= 1ffe92c) autograd-safe CUDA training
primitives and `torch.compile` backends:
  1. `backend="laminar"` — Autograd-safe `torch.compile` backend (`aot_autograd` Fwd+Bwd
     FX lowering into Laminar fused pointwise / ReLU² / Softmax / RMSNorm / FA2 / CE).
  2. `backend="laminar-inductor"` — Hybrid backend combining Laminar's opaque
     `torch.library.custom_op` kernels with PyTorch Inductor passthrough for maximum MFU.
  3. Specialized zero-graph-break training ops integrated into `ops.py` & `model.py`:
     - `laminar_varlen_causal_attn` -> Tensor Core MMA varlen (`cu_seqlens`) FA2 Fwd + KV-Outer Bwd (direct BF16)
     - `laminar_fa2_causal_attn`    -> Tensor Core MMA padded FA2 Fwd + KV-Outer Bwd (direct BF16)
     - `laminar_ce_chunk`           -> 2-pass online Cross-Entropy Fwd+Bwd inside chunked linear+CE
     - `laminar_rms_norm`           -> Register-cached BF16 RMSNorm Fwd + persistent multi-row Bwd

Automatic discovery order for Laminar:
  1. Already installed `laminar` package on `sys.path`
  2. `LAMINAR_ROOT` environment variable
  3. Sibling `../laminar`, `~/dev/laminar`, or `~/dev/projects/laminar`
"""

from __future__ import annotations

import ctypes
import os
import shutil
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

_ONES_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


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
    cands.append(Path.home() / "dev" / "laminar")
    cands.append(Path.home() / "dev" / "projects" / "laminar")
    return cands


def _ensure_nvcc_on_path() -> None:
    """Prepend known pixi/CUDA nvcc bin dirs to PATH if nvcc is not already discoverable."""
    if shutil.which("nvcc") is not None:
        return
    home = Path.home()
    candidates = [
        home / "dev" / "inkling-engine" / ".pixi" / "envs" / "default" / "bin",
        home / "siphon-engine" / ".pixi" / "envs" / "default" / "bin",
        Path("/usr/local/cuda/bin"),
    ]
    for bindir in candidates:
        if (bindir / "nvcc").is_file():
            os.environ["PATH"] = f"{bindir}:{os.environ.get('PATH', '')}"
            return


def import_laminar(laminar_root: str | None = None):
    """Import `laminar`, adding `LAMINAR_ROOT/python` or local checkout paths if needed."""
    _ensure_nvcc_on_path()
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
        "Could not import `laminar`. Clone https://github.com/hxyulin/laminar to "
        "`~/dev/laminar` or `../laminar`, set LAMINAR_ROOT, and build "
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


def _get_ones_weight(device: torch.device, hidden: int) -> torch.Tensor:
    key = (device, hidden)
    w = _ONES_CACHE.get(key)
    if w is None:
        w = torch.ones(hidden, device=device, dtype=torch.bfloat16)
        _ONES_CACHE[key] = w
    return w


# ----------------------------------------------------------------------
# 1. Laminar 2-Pass Online Cross-Entropy (used inside ops.py chunked CE)
# ----------------------------------------------------------------------


def laminar_ce_chunk(
    logits_bf16: torch.Tensor,
    targets_i64: torch.Tensor,
    grad_scale: float,
    write_grad: bool = True,
    inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Run Laminar's 2-pass online Cross-Entropy kernel on a BF16 `(M, V)` logits chunk,
    sharing upstream `laminar.torch_backend._HUB` cubin cache & `CudaKernelRunner`.

    When `inplace=True` (default), overwrites `logits_bf16` in-place with `d_logits`
    (matching upstream `bc89040` and avoiding the `[M, V]` BF16 gradient allocation).

    Returns:
      losses:   `(M,)` float32 per-row NLL (0.0 on ignored/negative targets)
      d_logits: `(M, V)` bfloat16 scaled gradient if `write_grad=True`, else `None`
    """
    assert logits_bf16.is_cuda and logits_bf16.dtype == torch.bfloat16
    lam = import_laminar()
    tb = lam.torch_backend
    logits_c = logits_bf16.contiguous()
    M, V = int(logits_c.shape[0]), int(logits_c.shape[1])
    arch = tb._torch_arch_name(torch)
    tag = "bwd" if write_grad else "fwd"
    fn = tb._HUB.get_func(
        f"lam_ce_{tag}_{V}_bf16",
        {
            "kind": "cross_entropy_loss",
            "vocab_size": V,
            "act_enc": "bf16",
            "backward": bool(write_grad),
        },
        arch,
    )

    t_u32 = torch.where(targets_i64 < 0, -1, targets_i64).to(torch.int32).contiguous()
    losses = torch.empty((M,), device=logits_c.device, dtype=torch.float32)
    d_logits = logits_c if (inplace or not write_grad) else torch.empty_like(logits_c)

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
    tb._HUB.runner().launch(fn, (M, 1, 1), (256, 1, 1), c_args, stream=stream)
    return losses, (d_logits if write_grad else None)


# ----------------------------------------------------------------------
# 2. Laminar Vectorized RMSNorm Fwd + Persistent Multi-Row Bwd
# ----------------------------------------------------------------------


def laminar_rms_norm(
    x: torch.Tensor, dim: int, eps: float = 1e-6, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Drop-in autograd-safe RMSNorm backed by upstream `laminar.laminar_rms_norm`."""
    if x.is_cuda and x.dtype == torch.bfloat16 and (dim % 8 == 0) and dim <= 2048:
        lam = import_laminar()
        w = weight if weight is not None else _get_ones_weight(x.device, dim)
        return lam.laminar_rms_norm(x, w, eps=float(eps), one_plus_weight=False)
    return F.rms_norm(x, (dim,), weight=weight, eps=eps)


# ----------------------------------------------------------------------
# 3. Laminar Tensor Core FA2 Fwd + KV-Outer Bwd (Padded & Varlen, direct BF16)
# ----------------------------------------------------------------------


def laminar_fa2_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """
    Causal padded GQA/MHA self-attention backed by upstream `laminar.laminar_attention`
    (`out_bf16=True`, zero transpose `[B, S, H, D]`).
    """
    _B, S, Hq, D = q.shape
    Hkv = k.shape[2]
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and dropout_p == 0.0
        and k.shape[1] == S
        and D in (64, 128)
        and (Hq % Hkv == 0)
    ):
        lam = import_laminar()
        return lam.laminar_attention(q, k, v, causal=True, out_bf16=True)
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=dropout_p,
        is_causal=True,
        enable_gqa=(Hkv != Hq),
    ).transpose(1, 2)


def laminar_varlen_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """
    Packed multi-document varlen (`cu_seqlens`) causal GQA/MHA self-attention backed by
    upstream `laminar.laminar_varlen_attention` (Tensor Core `m16n8k16` Fwd + KV-Outer
    Bwd with direct BF16 `out`/`d_k`/`d_v` stores).

    Args:
      q, k, v: `(B, T, H, D)` BF16 CUDA tensors
      cu_seqlens: `(num_docs + 1,)` int32 cumulative token offsets
    """
    B, T, Hq, D = q.shape
    Hkv = k.shape[2]
    if (
        q.is_cuda
        and dropout_p == 0.0
        and D in (64, 128)
        and (Hq % Hkv == 0)
    ):
        lam = import_laminar()
        q_f = q.reshape(B * T, Hq, D).to(torch.bfloat16)
        k_f = k.reshape(B * T, Hkv, D).to(torch.bfloat16)
        v_f = v.reshape(B * T, Hkv, D).to(torch.bfloat16)
        out = lam.laminar_varlen_attention(
            q_f,
            k_f,
            v_f,
            cu_seqlens,
            int(max_seqlen),
            causal=True,
            out_bf16=True,
        )
        return out.view(B, T, Hq, D).to(q.dtype)

    from ops import flash_varlen_attn

    return flash_varlen_attn(q, k, v, cu_seqlens, max_seqlen=max_seqlen, dropout_p=dropout_p)


# ----------------------------------------------------------------------
# 4. Upstream `torch.compile` backend registration ("laminar" & "laminar-inductor")
# ----------------------------------------------------------------------


def register_laminar_torch_backend(laminar_root: str | None = None) -> dict[str, Any]:
    """Register upstream autograd-safe `laminar` and hybrid `laminar-inductor` backends.

    Requires `hxyulin/laminar >= bc89040` where `laminar-inductor` hands off directly to
    `torch._inductor.compile_fx` after Laminar high-level op rewrites.
    """
    lam = import_laminar(laminar_root)
    compiler = lam.register_torch_backend("laminar", register_inductor_hybrid=True)
    _STATE["registered"] = True

    return {
        "compiler": compiler,
        "info": laminar_runtime_info(laminar_root),
    }
