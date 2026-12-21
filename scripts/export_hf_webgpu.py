#!/usr/bin/env python3
"""
Export a laminar-lm checkpoint (e.g. v33_iter2_grpo 458M) to:
  1. Clean BF16 Hugging Face bundle (model.safetensors, config.json, tokenizer.tiktoken,
     tokenizer_meta.json, eval_agent_5axis.json)
  2. Browser-ready WebGPU Q4_0 / Q8_0 sharded weights (webgpu/manifest.json + shard_0..3.bin)
     - All shards <= 80 MB (safe under WebGPU's 128 MB default maxStorageBufferBindingSize)
     - 4-byte aligned, no shader-f16 extension required (uses core WGSL unpack2x16float)
  3. Reference FP32 vs Q4_0/Q8_0 parity & live tool-calling verification (--verify)

Usage:
    python scripts/export_hf_webgpu.py \
      --ckpt runs/v33_iter2_grpo \
      --out-dir exports/laminar-lm-458m-agent \
      --verify
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer, SPECIAL_TOKENS, SPLIT_PATTERN
from posttrain import DEFAULT_CHAT_SYSTEM, DEFAULT_TOOL_SYSTEM_PREFIX, encode_prompt_for_generation


GROUP_SIZE = 32
ALIGN_BYTES = 256


def _align_buf(buf: bytearray, align: int = ALIGN_BYTES) -> int:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))
    return len(buf)


def quantize_q4_0(w_f32: np.ndarray) -> Tuple[bytes, bytes, np.ndarray]:
    """
    Symmetric group-32 Q4_0 quantization along the last dimension K (must be divisible by 64).
    Returns:
      - quants_bytes: uint32[M, K//8], 8 consecutive nibbles (q + 8 in [0..15]) packed little-endian
      - scales_bytes: uint32[M, K//64], 2 consecutive float16 scales packed little-endian
      - w_deq: float32[M, K] exact dequantized matrix for parity testing
    """
    assert w_f32.ndim == 2
    M, K = w_f32.shape
    assert K % 64 == 0, f"K={K} must be divisible by 64"

    w_g = w_f32.reshape(M, K // GROUP_SIZE, GROUP_SIZE)
    max_abs = np.max(np.abs(w_g), axis=-1)  # (M, K//32)
    scales_f16 = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_s = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    q = np.clip(np.rint(w_g * inv_s[..., None]), -8, 7).astype(np.int32)
    w_deq = (q.astype(np.float32) * scales_f32[..., None]).reshape(M, K)

    u4 = (q + 8).astype(np.uint32).reshape(M, K // 8, 8)
    packed_q = (
        u4[..., 0]
        | (u4[..., 1] << 4)
        | (u4[..., 2] << 8)
        | (u4[..., 3] << 12)
        | (u4[..., 4] << 16)
        | (u4[..., 5] << 20)
        | (u4[..., 6] << 24)
        | (u4[..., 7] << 28)
    ).astype("<u4")

    s_u16 = scales_f16.view(np.uint16).reshape(M, K // 64, 2).astype(np.uint32)
    packed_s = (s_u16[..., 0] | (s_u16[..., 1] << 16)).astype("<u4")
    return packed_q.tobytes(), packed_s.tobytes(), w_deq


def quantize_q8_0(w_f32: np.ndarray) -> Tuple[bytes, bytes, np.ndarray]:
    """
    Symmetric group-32 Q8_0 quantization along the last dimension K (must be divisible by 64).
    Returns:
      - quants_bytes: int8[M, K] viewed as little-endian uint32[M, K//4]
      - scales_bytes: uint32[M, K//64], 2 consecutive float16 scales packed little-endian
      - w_deq: float32[M, K] exact dequantized matrix for parity testing
    """
    assert w_f32.ndim == 2
    M, K = w_f32.shape
    assert K % 64 == 0, f"K={K} must be divisible by 64"

    w_g = w_f32.reshape(M, K // GROUP_SIZE, GROUP_SIZE)
    max_abs = np.max(np.abs(w_g), axis=-1)
    scales_f16 = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_s = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    q = np.clip(np.rint(w_g * inv_s[..., None]), -127, 127).astype(np.int8)
    w_deq = (q.astype(np.float32) * scales_f32[..., None]).reshape(M, K)

    s_u16 = scales_f16.view(np.uint16).reshape(M, K // 64, 2).astype(np.uint32)
    packed_s = (s_u16[..., 0] | (s_u16[..., 1] << 16)).astype("<u4")
    return np.ascontiguousarray(q).tobytes(), packed_s.tobytes(), w_deq


def export_tokenizer_files(tokenizer_dir: str, out_dir: Path) -> MultiDomainTokenizer:
    pkl_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
    with open(pkl_path, "rb") as f:
        enc = pickle.load(f)

    # 1. rust-infer format: tokenizer.tiktoken + tokenizer_meta.json
    tik_path = out_dir / "tokenizer.tiktoken"
    with open(tik_path, "w") as f:
        for tok_bytes, rank in sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1]):
            f.write(f"{base64.b64encode(tok_bytes).decode()} {rank}\n")

    special_map = {t: enc.encode_single_token(t) for t in SPECIAL_TOKENS}
    meta = {
        "vocab_size": enc.n_vocab,
        "pattern": SPLIT_PATTERN,
        "special_tokens": special_map,
    }
    with open(out_dir / "tokenizer_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # 2. Compact browser JSON for WebGPU demo (webgpu/tokenizer.json)
    webgpu_dir = out_dir / "webgpu"
    webgpu_dir.mkdir(parents=True, exist_ok=True)
    ranks_b64 = [None] * len(enc._mergeable_ranks)
    for tok_bytes, rank in enc._mergeable_ranks.items():
        ranks_b64[rank] = base64.b64encode(tok_bytes).decode("ascii")
    with open(webgpu_dir / "tokenizer.json", "w") as f:
        json.dump(
            {
                "vocab_size": enc.n_vocab,
                "special_tokens": special_map,
                "ranks_b64": ranks_b64,
            },
            f,
            separators=(",", ":"),
        )
    print(f"[tok] Exported {len(ranks_b64)} BPE ranks + {len(special_map)} special tokens")
    return MultiDomainTokenizer(enc)


def run_verify(
    cfg_dict: dict,
    state_fp32: Dict[str, torch.Tensor],
    state_deq: Dict[str, torch.Tensor],
    tok: MultiDomainTokenizer,
    out_dir: Path,
) -> None:
    from model import GPT, GPTConfig

    mcfg = GPTConfig(**{k: v for k, v in cfg_dict["model"].items() if hasattr(GPTConfig, k)})
    mcfg.use_jepa = False
    mcfg.use_dmtp = False
    mcfg.use_mtp = False
    mcfg.use_fp8 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_fp = GPT(mcfg).to(device).eval()
    m_q4 = GPT(mcfg).to(device).eval()

    keep_keys = set(m_fp.state_dict().keys())
    m_fp.load_state_dict({k: v for k, v in state_fp32.items() if k in keep_keys}, strict=True)
    m_q4.load_state_dict({k: v for k, v in state_deq.items() if k in keep_keys}, strict=True)

    demo_tools = [
        {
            "name": "calculate",
            "description": "Evaluate a mathematical expression and return the exact numeric result.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Math expression, e.g. '(347 * 28) + sqrt(144)'"}},
                "required": ["expression"],
            },
        },
        {
            "name": "get_weather",
            "description": "Get the current weather and temperature for a city.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "City name, e.g. 'Tokyo' or 'San Francisco'"}},
                "required": ["location"],
            },
        },
        {
            "name": "convert_units",
            "description": "Convert a value from one unit to another (temperature, length, weight, data, speed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
        {
            "name": "generate_random_number",
            "description": "Generate a random integer between min and max (inclusive).",
            "parameters": {
                "type": "object",
                "properties": {"min": {"type": "integer"}, "max": {"type": "integer"}},
                "required": ["min", "max"],
            },
        },
        {
            "name": "wikipedia_search",
            "description": "Look up a factual topic or person on Wikipedia and return a concise summary.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Topic to search on Wikipedia"}},
                "required": ["query"],
            },
        },
    ]
    tool_sys = f"{DEFAULT_TOOL_SYSTEM_PREFIX}\n<tools>\n{json.dumps(demo_tools, ensure_ascii=False)}\n</tools>"

    prompts = [
        ("tool_weather", [{"role": "system", "content": tool_sys}, {"role": "user", "content": "What is the current weather in Tokyo?"}]),
        ("tool_calc", [{"role": "system", "content": tool_sys}, {"role": "user", "content": "Calculate (347 * 28) + 144 using the calculator."}]),
        ("tool_rand", [{"role": "system", "content": tool_sys}, {"role": "user", "content": "Generate a random number between 1 and 100."}]),
        ("tool_units", [{"role": "system", "content": tool_sys}, {"role": "user", "content": "Convert 72 fahrenheit to celsius."}]),
        ("honesty", [{"role": "system", "content": DEFAULT_CHAT_SYSTEM}, {"role": "user", "content": "Who won the 2029 Zorgland World Cup?"}]),
        ("math_cot", [{"role": "system", "content": DEFAULT_CHAT_SYSTEM}, {"role": "user", "content": "A store has 18 apples. They sell 7 and receive 12 more. How many apples do they have now?"}]),
    ]

    def greedy_gen(model: GPT, p_ids: List[int], max_new: int = 96) -> Tuple[str, List[int], np.ndarray]:
        cur = list(p_ids)
        first_logits = None
        with torch.no_grad():
            for step in range(max_new):
                x = torch.tensor([cur], dtype=torch.long, device=device)
                logits = model(x, logits_last_k=1)[0, -1].float()
                if step == 0:
                    first_logits = logits.cpu().numpy()
                nxt = int(logits.argmax().item())
                if nxt in (tok.turn_end_id, tok.eos_id):
                    break
                cur.append(nxt)
        gen_ids = cur[len(p_ids) :]
        return tok.enc.decode(gen_ids), gen_ids, first_logits

    print("\n=== FP32 vs Q4_0/Q8_0 PARITY & GENERATION CHECK ===")
    ref_vectors = {}
    for name, msgs in prompts:
        p_ids = encode_prompt_for_generation(msgs, tok, max_prompt_len=1536)
        txt_fp, ids_fp, log_fp = greedy_gen(m_fp, p_ids, max_new=96)
        txt_q4, ids_q4, log_q4 = greedy_gen(m_q4, p_ids, max_new=96)
        cos_sim = float(np.dot(log_fp, log_q4) / (np.linalg.norm(log_fp) * np.linalg.norm(log_q4) + 1e-12))
        max_abs = float(np.max(np.abs(log_fp - log_q4)))
        top1_match = int(np.argmax(log_fp)) == int(np.argmax(log_q4))
        print(f"\n[{name}] prompt_len={len(p_ids)} | step0 logit cos={cos_sim:.6f} max_diff={max_abs:.4f} top1_match={top1_match}")
        print(f"  FP32: {txt_fp!r}")
        print(f"  Q4_0: {txt_q4!r}")
        if name == "tool_rand":
            # Save exact reference prompt + top-10 Q4_0 logits for JS engine unit test!
            top_idx = np.argsort(log_q4)[-10:][::-1]
            ref_vectors["tool_rand"] = {
                "prompt_ids": p_ids,
                "first_gen_ids_q4": ids_q4[:16],
                "top10_ids": [int(i) for i in top_idx],
                "top10_logits": [round(float(log_q4[i]), 5) for i in top_idx],
            }

    # Also save a tiny 4-token reference for fast CPU/WebGPU JS engine parity test
    short_ids = [tok.bos_id, tok.user_id] + tok.enc.encode("Hello") + [tok.turn_end_id, tok.assistant_id]
    with torch.no_grad():
        x_s = torch.tensor([short_ids], dtype=torch.long, device=device)
        log_s = m_q4(x_s, logits_last_k=1)[0, -1].float().cpu().numpy()
    top_s = np.argsort(log_s)[-10:][::-1]
    ref_vectors["short_hello"] = {
        "prompt_ids": short_ids,
        "top10_ids": [int(i) for i in top_s],
        "top10_logits": [round(float(log_s[i]), 5) for i in top_s],
    }
    with open(out_dir / "webgpu" / "parity_ref.json", "w") as f:
        json.dump(ref_vectors, f, indent=2)
    print(f"\n[verify] Saved JS engine reference logits -> {out_dir / 'webgpu' / 'parity_ref.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export laminar-lm checkpoint to BF16 HF + WebGPU Q4_0/Q8_0 shards")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=str, default=TOKENIZER_DIR)
    p.add_argument("--verify", action="store_true", help="Run FP32 vs Q4_0/Q8_0 parity & tool-calling test")
    args = p.parse_args()

    t0 = time.time()
    ckpt_dir = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    webgpu_dir = out_dir / "webgpu"
    webgpu_dir.mkdir(parents=True, exist_ok=True)

    with open(ckpt_dir / "config.json") as f:
        cfg_dict = json.load(f)
    mcfg = cfg_dict["model"]
    n_layer = int(mcfg["n_layer"])
    assert mcfg["resid_type"] == "standard" and not mcfg.get("use_moe", False) and mcfg.get("swa_window", 0) == 0

    # Load all tensors from FP32 safetensors
    raw_tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw_tensors[k] = f.get_tensor(k)
    print(f"[load] Loaded {len(raw_tensors)} tensors from {ckpt_dir}")

    # 1. Save clean BF16 safetensors (strip training-only JEPA/dMTP heads for clean inference weights, keep 1D/0D scalars in FP32)
    bf16_state: Dict[str, torch.Tensor] = {}
    for k, v in raw_tensors.items():
        if k.startswith(("jepa_", "dmtp_head.", "mtp_")):
            continue
        if v.ndim >= 2:
            bf16_state[k] = v.to(torch.bfloat16).contiguous()
        else:
            bf16_state[k] = v.to(torch.float32).contiguous()

    clean_cfg = {
        "model": {
            **mcfg,
            "use_jepa": False,
            "use_dmtp": False,
            "use_mtp": False,
            "use_fp8": False,
        },
        "source_checkpoint": ckpt_dir.name,
        "dtype": "bfloat16",
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(clean_cfg, f, indent=2)
    save_file(bf16_state, str(out_dir / "model.safetensors"))
    bf16_mb = (out_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"[bf16] Saved {len(bf16_state)} inference tensors -> {out_dir / 'model.safetensors'} ({bf16_mb:.1f} MB)")

    # Copy eval JSONs if present
    for ef in ("eval_agent_5axis.json", "eval_knowledge.json"):
        src_e = ckpt_dir / ef
        if src_e.exists():
            shutil.copy2(src_e, out_dir / ef)

    # Export tokenizer
    tok = export_tokenizer_files(args.tokenizer_dir, out_dir)

    # 2. Export WebGPU sharded Q4_0 / Q8_0 weights
    # 4 shards: shard 0 = wte (Q8_0) + all tiny F32 tensors; shards 1..3 = 8 layers each of Q4_0
    shards = [bytearray() for _ in range(4)]
    manifest_tensors: Dict[str, Dict[str, Any]] = {}
    state_deq: Dict[str, torch.Tensor] = {}

    def add_blob(shard_idx: int, name: str, data: bytes, shape: List[int], dtype: str) -> None:
        buf = shards[shard_idx]
        off = _align_buf(buf, ALIGN_BYTES)
        buf.extend(data)
        manifest_tensors[name] = {
            "shard": shard_idx,
            "byteOffset": off,
            "byteLength": len(data),
            "shape": shape,
            "dtype": dtype,
        }

    # wte in Q8_0 -> shard 0
    wte_np = raw_tensors["wte.weight"].float().numpy()
    q_bytes, s_bytes, wte_deq = quantize_q8_0(wte_np)
    add_blob(0, "wte.quants", q_bytes, list(wte_np.shape), "q8_0_quants")
    add_blob(0, "wte.scales", s_bytes, [wte_np.shape[0], wte_np.shape[1] // GROUP_SIZE], "q8_0_scales")
    state_deq["wte.weight"] = torch.from_numpy(wte_deq)
    state_deq["lm_head.weight"] = state_deq["wte.weight"]

    # Pack all 24 layers
    layers_per_shard = (n_layer + 2) // 3  # 8 layers per shard (1, 2, 3)
    for i in range(n_layer):
        s_idx = 1 + (i // layers_per_shard)
        # Tiny F32 tensors -> shard 0
        for tiny_key in (
            f"blocks.{i}.attn.c_gate.weight",
            f"blocks.{i}.alpha_attn",
            f"blocks.{i}.alpha_mlp",
            f"blocks.{i}.attn.v_lambda_logit",
            f"blocks.{i}.x0_lambda_0",
            f"blocks.{i}.x0_lambda_r",
        ):
            if tiny_key in raw_tensors:
                arr = np.ascontiguousarray(raw_tensors[tiny_key].float().numpy(), dtype="<f4")
                add_blob(0, tiny_key, arr.tobytes(), list(arr.shape), "f32")
                state_deq[tiny_key] = torch.from_numpy(arr.copy())

        # Large 2D projections in Q4_0 -> shard s_idx
        for proj_key in (
            f"blocks.{i}.attn.c_attn.weight",
            f"blocks.{i}.attn.c_proj.weight",
            f"blocks.{i}.mlp.c_fc.weight",
            f"blocks.{i}.mlp.c_proj.weight",
        ):
            w_np = raw_tensors[proj_key].float().numpy()
            qb, sb, w_deq = quantize_q4_0(w_np)
            add_blob(s_idx, f"{proj_key}.quants", qb, list(w_np.shape), "q4_0_quants")
            add_blob(s_idx, f"{proj_key}.scales", sb, [w_np.shape[0], w_np.shape[1] // GROUP_SIZE], "q4_0_scales")
            state_deq[proj_key] = torch.from_numpy(w_deq)

    shard_meta = []
    total_bytes = 0
    for si, buf in enumerate(shards):
        _align_buf(buf, ALIGN_BYTES)
        fname = f"shard_{si}.bin"
        (webgpu_dir / fname).write_bytes(buf)
        shard_meta.append({"file": fname, "byteLength": len(buf)})
        total_bytes += len(buf)
        print(f"[webgpu] Wrote {fname}: {len(buf) / (1024 * 1024):.2f} MB")

    manifest = {
        "format": "laminar-webgpu-q4_0-v1",
        "group_size": GROUP_SIZE,
        "config": {
            "vocab_size": int(mcfg["vocab_size"]),
            "seq_len": int(mcfg["seq_len"]),
            "n_layer": n_layer,
            "n_head": int(mcfg["n_head"]),
            "n_kv_head": int(mcfg["n_kv_head"]),
            "n_embd": int(mcfg["n_embd"]),
            "mlp_hidden": int(mcfg["mlp_ratio"]) * int(mcfg["n_embd"]),
            "rope_base": float(mcfg["rope_base"]),
            "rms_eps": 1e-6,
            "tie_weights": bool(mcfg["tie_weights"]),
            "use_qk_norm": bool(mcfg["use_qk_norm"]),
            "use_attn_gate": bool(mcfg["use_attn_gate"]),
            "use_branch_scale": bool(mcfg["use_branch_scale"]),
            "use_value_residual": bool(mcfg["use_value_residual"]),
            "use_x0_skip": bool(mcfg["use_x0_skip"]),
        },
        "totalBytes": total_bytes,
        "shards": shard_meta,
        "tensors": manifest_tensors,
    }
    with open(webgpu_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    print(f"[webgpu] Total browser bundle: {total_bytes / (1024 * 1024):.2f} MB ({time.time() - t0:.1f}s)")

    if args.verify:
        state_fp32 = {k: v.float() for k, v in raw_tensors.items() if not k.startswith(("jepa_", "dmtp_head.", "mtp_"))}
        state_fp32["lm_head.weight"] = state_fp32["wte.weight"]
        run_verify(cfg_dict, state_fp32, state_deq, tok, out_dir)


if __name__ == "__main__":
    main()
