#!/usr/bin/env python3
"""
Parity & MFU benchmark comparing PyTorch Inductor vs Laminar (`hxyulin/laminar`)
on `autoresearch-lab` GPT pretraining workloads.

Modes:
  1. Dry-run kernel emission audit (runs on macOS/CPU without CUDA or PyTorch):
       python3 bench_laminar.py --dry-run-emit --arch sm_120a
       python3 bench_laminar.py --dry-run-emit --arch sm_89

  2. Live CUDA micro-kernel parity + end-to-end MFU comparison (wrap in gpu-lock!):
       gpu-lock -t talos -x laminar-bench --check-remote -- \\
         ssh hxyulin_talos "bash -lc 'cd ~/dev/projects/autoresearch-v2 && \\
         ~/dev/projects/autoresearch-lab/.venv/bin/python bench_laminar.py --preset 100m'"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _add_laminar_to_path(laminar_root: str | None) -> Path:
    cands = []
    if laminar_root:
        cands.append(Path(laminar_root).expanduser())
    if os.environ.get("LAMINAR_ROOT"):
        cands.append(Path(os.environ["LAMINAR_ROOT"]).expanduser())
    cands.append(Path(__file__).resolve().parent.parent / "laminar")
    cands.append(Path.home() / "dev" / "projects" / "laminar")
    for root in cands:
        py = root / "python"
        if (py / "laminar" / "__init__.py").is_file():
            if str(py) not in sys.path:
                sys.path.insert(0, str(py))
            return root
    raise ImportError("Could not locate hxyulin/laminar checkout (set --laminar-root or LAMINAR_ROOT)")


def dry_run_emit(arch: str, laminar_root: str | None) -> None:
    """Verify Laminar in-process runtime loads and emits all autoresearch-lab CUDA kernels cleanly."""
    root = _add_laminar_to_path(laminar_root)
    import laminar

    rt = laminar.runtime.get_runtime()
    caps = rt.capabilities()
    print(f"=== Laminar Dry-Run Kernel Emission Audit ({arch}) ===")
    print(f"Laminar root : {root}")
    print(f"Runtime lib  : {rt.path}")
    print(f"Capabilities : version={caps.get('version')} cuda={caps.get('cuda_available')} metal={caps.get('metal_available')}")

    base_sched = {
        "block_threads": 256,
        "rows_per_warp": 1,
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": 32,
        "split_k": 1,
        "stages": 1,
        "preload_stages": 0,
        "vec_bytes": 16,
        "unroll": 1,
        "load_policy": "cached_ca",
        "reduce_scope": "warp",
        "mma": "none",
        "pdl": {"enabled": False, "wait_after_preload": False, "trigger": "none"},
        "occupancy": {"min_blocks_per_sm": 2, "max_registers": None, "max_dynamic_smem": 0, "max_spills": 0},
    }
    tc_sched = {**base_sched, "block_threads": 128, "mma": "cuda_m16n8k16_bf16"}

    kernels = [
        ("ar_lam_ce_bwd_v32768", {"kind": "cross_entropy_loss", "vocab_size": 32768, "act_enc": "bf16", "backward": True}, base_sched),
        ("ar_lam_rmsnorm_fwd_h768", {"kind": "rms_norm", "hidden": 768, "eps": 1e-6, "one_plus_weight": False, "residual_add": False, "act_enc": "bf16", "out_enc": "bf16"}, base_sched),
        ("ar_lam_rmsnorm_bwd_h768", {"kind": "rms_norm_bwd", "hidden": 768, "eps": 1e-6, "one_plus_weight": False, "act_enc": "bf16"}, base_sched),
        ("ar_lam_rmsnorm_fwd_h1024", {"kind": "rms_norm", "hidden": 1024, "eps": 1e-6, "one_plus_weight": False, "residual_add": False, "act_enc": "bf16", "out_enc": "bf16"}, base_sched),
        ("ar_lam_fa2_fwd_d64_q12_kv4", {"kind": "attention_prefill", "head_dim": 64, "num_q_heads": 12, "num_kv_heads": 4, "causal": True, "save_lse": True, "varlen": False}, tc_sched),
        ("ar_lam_fa2_bwd_d64_q12_kv4", {"kind": "attention_bwd", "head_dim": 64, "num_q_heads": 12, "num_kv_heads": 4, "causal": True, "act_enc": "bf16", "use_lse": True, "varlen": False}, tc_sched),
        ("ar_lam_fa2_fwd_d64_q16_kv4", {"kind": "attention_prefill", "head_dim": 64, "num_q_heads": 16, "num_kv_heads": 4, "causal": True, "save_lse": True, "varlen": False}, tc_sched),
        ("ar_lam_fa2_bwd_d64_q16_kv4", {"kind": "attention_bwd", "head_dim": 64, "num_q_heads": 16, "num_kv_heads": 4, "causal": True, "act_enc": "bf16", "use_lse": True, "varlen": False}, tc_sched),
        ("ar_lam_pw_silu_mul", {"kind": "fused_elementwise", "num_inputs": 2, "steps": [{"op": {"op": "silu"}, "args": [0]}, {"op": {"op": "mul"}, "args": [2, 1]}], "output_steps": [1], "act_enc": "bf16"}, base_sched),
    ]
    for name, body, sched in kernels:
        res = rt.emit_kernel(
            {"name": name, "body": body, "schedule": sched, "epilogue": [], "tune_space": None, "description": name},
            arch,
        )
        src = res["source"]
        assert f"void {name}(" in src, f"Missing symbol {name}"
        print(f"  [PASS] {name:30s} -> {len(src):6d} bytes CUDA C++ (flags: {' '.join(res.get('compile_flags', [])[:2])})")
    print("All 9 Laminar CUDA training kernels emitted cleanly!")


def run_cuda_bench(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for live MFU benchmark (use --dry-run-emit on CPU/macOS).")

    from laminar_backend import (
        configure_laminar_ops,
        laminar_ce_chunk,
        laminar_fa2_causal_attn,
        laminar_rms_norm,
        register_laminar_torch_backend,
    )
    from model import GPT, GPTConfig
    from ops import fp8_mode, get_flash_attn, mxfp8_weight_cache

    # Pre-warm FlashAttention before torch.compile so varlen attention runs with 0 graph breaks
    get_flash_attn()

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    peak_tflops = args.gpu_peak_tflops
    if peak_tflops <= 0:
        cap = torch.cuda.get_device_capability(0)
        peak_tflops = 419.0 if cap[0] >= 12 else 165.2  # RTX 5090 vs RTX 4090 BF16 TC peak

    print(f"=== Laminar vs Inductor Parity & MFU Benchmark ===")
    print(f"GPU: {gpu_name} | Peak BF16 TC: {peak_tflops:.1f} TFLOP/s")
    reg = register_laminar_torch_backend(args.laminar_root or None)
    print(f"Laminar lib: {reg['info']['runtime_lib']}\n")

    # --- Part 1: Micro-kernel numerical parity + latency ---
    print("--- [1] Micro-Kernel Parity & Latency ---")

    def bench_ms(fn, warmup=5, iters=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    # 1a. Cross-Entropy (4096 x 32768 BF16 Fwd+Bwd vs PyTorch, plus 8192 x 32768 vs Triton in-place CE)
    M, V = 4096, 32768
    logits = torch.randn(M, V, device=device, dtype=torch.bfloat16)
    targets = torch.randint(0, V, (M,), device=device, dtype=torch.long)
    ref_logits = logits.detach().float().requires_grad_(True)
    ref_loss = F.cross_entropy(ref_logits, targets, reduction="mean")
    ref_loss.backward()
    lam_losses, lam_dlogits = laminar_ce_chunk(logits.clone(), targets, 1.0 / M, write_grad=True, inplace=True)
    ce_loss_err = abs(lam_losses.mean().item() - ref_loss.item())
    ce_grad_err = (lam_dlogits.float() - ref_logits.grad).abs().max().item()
    logits_req = logits.detach().requires_grad_(True)
    def _pt_ce_fb():
        logits_req.grad = None
        F.cross_entropy(logits_req, targets, reduction="mean").backward()
    ms_ce_pt = bench_ms(_pt_ce_fb)
    ce_buf = logits.clone()
    ms_ce_lam_inp = bench_ms(lambda: laminar_ce_chunk(ce_buf, targets, 1.0 / M, write_grad=True, inplace=True))
    ms_ce_lam_oop = bench_ms(lambda: laminar_ce_chunk(logits, targets, 1.0 / M, write_grad=True, inplace=False))
    print(
        f"  CE (4096x32K BF16 Fwd+Bwd): loss_err={ce_loss_err:.2e} grad_err={ce_grad_err:.2e} "
        f"| PyTorch={ms_ce_pt:.3f}ms vs Laminar(inplace)={ms_ce_lam_inp:.3f}ms ({ms_ce_pt/ms_ce_lam_inp:.2f}x) "
        f"[oop={ms_ce_lam_oop:.3f}ms]"
    )

    from ops import HAS_TRITON, _ce_fwd_bwd_inplace_kernel
    if HAS_TRITON:
        M8 = 8192
        l8 = torch.randn(M8, V, device=device, dtype=torch.bfloat16)
        t8 = torch.randint(0, V, (M8,), device=device, dtype=torch.long)
        losses_tr = torch.empty(M8, device=device, dtype=torch.float32)
        def _triton_ce():
            _ce_fwd_bwd_inplace_kernel[(M8,)](
                l8, t8, losses_tr, V, l8.stride(0), 1.0 / M8, WRITE_GRAD=True, BLOCK_V=2048, num_warps=8
            )
        ms_tr_ce = bench_ms(_triton_ce)
        ms_lam_ce8 = bench_ms(lambda: laminar_ce_chunk(l8, t8, 1.0 / M8, write_grad=True, inplace=True))
        print(
            f"  CE (8192x32K In-Place)    : Triton={ms_tr_ce:.3f}ms vs Laminar(inplace)={ms_lam_ce8:.3f}ms ({ms_tr_ce/ms_lam_ce8:.2f}x)"
        )

    # 1b. RMSNorm (32768 x 768 BF16 Fwd+Bwd)
    x_rms = torch.randn(32768, 768, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy_rms = torch.randn_like(x_rms)
    y_ref = F.rms_norm(x_rms, (768,), eps=1e-6)
    g_ref = torch.autograd.grad(y_ref, x_rms, dy_rms)[0]
    y_lam = laminar_rms_norm(x_rms, 768, eps=1e-6)
    g_lam = torch.autograd.grad(y_lam, x_rms, dy_rms)[0]
    rms_fwd_err = (y_lam.float() - y_ref.float()).abs().max().item()
    rms_bwd_err = (g_lam.float() - g_ref.float()).abs().max().item()
    ms_rms_pt = bench_ms(lambda: torch.autograd.grad(F.rms_norm(x_rms, (768,), eps=1e-6), x_rms, dy_rms))
    ms_rms_lam = bench_ms(lambda: torch.autograd.grad(laminar_rms_norm(x_rms, 768, eps=1e-6), x_rms, dy_rms))
    print(f"  RMSNorm (32Kx768 BF16)    : fwd_err={rms_fwd_err:.2e} bwd_err={rms_bwd_err:.2e} | PyTorch={ms_rms_pt:.3f}ms vs Laminar={ms_rms_lam:.3f}ms ({ms_rms_pt/ms_rms_lam:.2f}x)")

    # 1c. FA2 Causal GQA — Padded & Varlen (B=4, S=2048, 12H/4KV, D=64 BF16 Fwd+Bwd)
    from laminar_backend import laminar_varlen_causal_attn
    from ops import flash_varlen_attn

    q = torch.randn(4, 2048, 12, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(4, 2048, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(4, 2048, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn_like(q)
    o_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
    ).transpose(1, 2)
    dq_r, dk_r, dv_r = torch.autograd.grad(o_ref, (q, k, v), do)
    o_lam = laminar_fa2_causal_attn(q, k, v)
    dq_l, dk_l, dv_l = torch.autograd.grad(o_lam, (q, k, v), do)
    ms_sdpa = bench_ms(
        lambda: torch.autograd.grad(
            F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
            ).transpose(1, 2),
            (q, k, v),
            do,
        )
    )
    ms_lam_fa2 = bench_ms(lambda: torch.autograd.grad(laminar_fa2_causal_attn(q, k, v), (q, k, v), do))
    print(
        f"  FA2 Padded (4x2Kx12/4x64) : fwd={((o_lam - o_ref).abs().max().item()):.2e} "
        f"dq={((dq_l - dq_r).abs().max().item()):.2e} dk={((dk_l - dk_r).abs().max().item()):.2e} dv={((dv_l - dv_r).abs().max().item()):.2e} "
        f"| SDPA={ms_sdpa:.3f}ms vs Laminar={ms_lam_fa2:.3f}ms ({ms_sdpa/ms_lam_fa2:.2f}x)"
    )

    # 1d. Varlen FA2 Causal GQA (packed multi-doc cu_seqlens)
    cu = torch.tensor([0, 512, 1280, 2048, 3072, 4096, 4608, 6144, 8192], device=device, dtype=torch.int32)
    o_vref = flash_varlen_attn(q, k, v, cu, max_seqlen=2048)
    dq_vr, dk_vr, dv_vr = torch.autograd.grad(o_vref, (q, k, v), do)
    o_vlam = laminar_varlen_causal_attn(q, k, v, cu, max_seqlen=2048)
    dq_vl, dk_vl, dv_vl = torch.autograd.grad(o_vlam, (q, k, v), do)
    ms_fa_varlen = bench_ms(lambda: torch.autograd.grad(flash_varlen_attn(q, k, v, cu, max_seqlen=2048), (q, k, v), do))
    ms_lam_varlen = bench_ms(lambda: torch.autograd.grad(laminar_varlen_causal_attn(q, k, v, cu, max_seqlen=2048), (q, k, v), do))
    print(
        f"  FA2 Varlen (8 docs, 8192) : fwd={((o_vlam - o_vref).abs().max().item()):.2e} "
        f"dq={((dq_vl - dq_vr).abs().max().item()):.2e} dk={((dk_vl - dk_vr).abs().max().item()):.2e} dv={((dv_vl - dv_vr).abs().max().item()):.2e} "
        f"| FA2={ms_fa_varlen:.3f}ms vs Laminar={ms_lam_varlen:.3f}ms ({ms_fa_varlen/ms_lam_varlen:.2f}x)\n"
    )

    # --- Part 2: End-to-End GPT Training Step MFU ---
    if args.preset == "300m":
        n_layer, n_embd, n_head, n_kv_head, mb = 24, 1024, 16, 4, (args.micro_batch_size if args.micro_batch_size > 0 else 8)
    else:
        n_layer, n_embd, n_head, n_kv_head, mb = 12, 768, 12, 4, (args.micro_batch_size if args.micro_batch_size > 0 else 16)

    seq_len = args.seq_len
    fp8_kind = fp8_mode(device) if not args.no_fp8 else "none"
    use_fp8 = fp8_kind != "none"
    print(f"--- [2] End-to-End GPT ({args.preset}: {n_layer}L/{n_embd}d/{n_head}H/{n_kv_head}KV, mb={mb}, S={seq_len}, fp8={fp8_kind}, doc_mask={not args.no_doc_mask}) ---")

    idx = torch.randint(0, 32768, (mb, seq_len), device=device, dtype=torch.long)
    tgt = torch.randint(0, 32768, (mb, seq_len), device=device, dtype=torch.long)

    modes = [
        ("inductor (baseline)", "inductor", False, False, False),
        ("laminar-inductor (CE+RMS+FA2)", "laminar-inductor", True, True, True),
        ("laminar-inductor (FA2 only)", "laminar-inductor", False, True, False),
        ("laminar-inductor (CE only)", "laminar-inductor", True, False, False),
        ("laminar-inductor (RMS only)", "laminar-inductor", False, False, True),
        ("laminar (aot_autograd)", "laminar", True, True, True),
    ]
    for label, backend, use_ce, use_fa2, use_rms in modes:
        torch.manual_seed(42)
        configure_laminar_ops(use_ce=use_ce, use_fa2=use_fa2, use_rmsnorm=use_rms)
        cfg = GPTConfig(
            n_layer=n_layer,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_embd=n_embd,
            seq_len=seq_len,
            use_doc_mask=not args.no_doc_mask,
            use_fp8=use_fp8,
            use_fused_ce=True,
        )
        raw = GPT(cfg).to(device)
        non_emb = raw.active_parameters(non_embedding=True)
        flops_per_tok = 6.0 * non_emb + 6.0 * 32768 * n_embd + 12.0 * n_layer * n_embd * seq_len
        torch._dynamo.reset()
        model = torch.compile(raw, backend=backend)

        def step():
            raw.zero_grad(set_to_none=True)
            with mxfp8_weight_cache(enabled=use_fp8 and args.grad_accum > 1):
                for _ in range(args.grad_accum):
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = model(idx, tgt, reduction="mean")
                    (loss / args.grad_accum).backward()
            return loss

        # Warmup (includes compile)
        loss_val = step().item()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = args.iters
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / (iters * args.grad_accum)
        tok_s = (mb * seq_len) / dt
        mfu = 100.0 * (flops_per_tok * tok_s) / (peak_tflops * 1e12)
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        print(f"  {label:32s} | {dt*1e3:6.2f} ms/mb | {tok_s/1e3:6.1f}k tok/s | MFU {mfu:5.1f}% | VRAM {vram_gb:4.1f}GB | loss={loss_val:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Laminar PyTorch backend parity & MFU benchmark")
    p.add_argument("--dry-run-emit", action="store_true", help="Emit all Laminar CUDA kernels on CPU (no CUDA needed)")
    p.add_argument("--arch", type=str, default="sm_120a", choices=["sm_120a", "sm_89"])
    p.add_argument("--laminar-root", type=str, default="")
    p.add_argument("--preset", type=str, default="100m", choices=["100m", "300m"])
    p.add_argument("--micro-batch-size", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--no-fp8", action="store_true")
    p.add_argument("--no-doc-mask", action="store_true")
    p.add_argument("--gpu-peak-tflops", type=float, default=0.0)
    args = p.parse_args()

    if args.dry_run_emit:
        dry_run_emit(args.arch, args.laminar_root or None)
    else:
        run_cuda_bench(args)


if __name__ == "__main__":
    main()
