"""
32k / 64k Long-Context Evaluation & Architecture Scaling Suite.

Three integrated capabilities:
  1. Position-Bucketed Long-Context BPB across [0-2k], [2k-4k], [4k-8k], [8k-16k], [16k-32k], [32k-64k]
     on strictly held-out single-document sequences (`TOKENS_DIR/longctx/val_unpacked_{16k,32k,64k}.bin`).
  2. RULER-Lite Retrieval & Reasoning across 4k / 8k / 16k / 32k / 64k:
       - Single-Key NIAH (5-digit passkey across 5 haystack depths)
       - Multi-Key NIAH (4 distinct keys in haystack, query asks for 1 specific key)
       - Variable Tracking (2-hop alias chain separated across haystack)
     Reports both exact greedy accuracy AND continuous digit NLL.
  3. Compute & Memory Scaling Matrix (`--bench-scaling`):
     Measures exact forward+backward `tok/s` and peak VRAM (GB) across 2k -> 64k for
     Full GQA, 3:1 SWA-512, 5:1 SWA-512, 3:1 Gated DeltaNet, 3:1 KDA, and MLA.

Usage:
    python -m eval.longctx_suite --ckpt runs/v33_460m_vrx0_muonh_jepa_final --lengths 4096,8192,16384,32768 --rope-yarn --rope-base 1000000
    python -m eval.longctx_suite --bench-scaling --lengths 2048,8192,16384,32768,65536
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data.mix_config import TOKENS_DIR
from data.tokenizer import MultiDomainTokenizer, get_token_bytes
from eval.downstream import load_checkpoint
from model import GPT, GPTConfig

LONG_BUCKETS: List[Tuple[str, int, int]] = [
    ("pos_0_2k", 0, 2048),
    ("pos_2k_4k", 2048, 4096),
    ("pos_4k_8k", 4096, 8192),
    ("pos_8k_16k", 8192, 16384),
    ("pos_16k_32k", 16384, 32768),
    ("pos_32k_64k", 32768, 65536),
]


def _load_haystack_tokens(min_tokens: int = 131072, max_reg_id: int = 32752) -> List[int]:
    """Load real held-out longdoc prose tokens as natural distractor haystack."""
    for rel in ("longctx/val_0000.bin", "longdoc/val_0000.bin"):
        p = os.path.join(TOKENS_DIR, rel)
        if os.path.exists(p):
            arr = np.memmap(p, dtype=np.uint16, mode="r")
            # Strip special tokens so single-document attention mask never resets inside the haystack
            clean = arr[: min(len(arr), min_tokens * 2)]
            clean = clean[clean < max_reg_id]
            if len(clean) >= 4096:
                return [int(t) for t in clean[:min_tokens]]
    raise FileNotFoundError(f"No held-out longdoc val shard found under {TOKENS_DIR}")


@torch.no_grad()
def _score_continuation_nll(
    model: GPT,
    prompt_ids: List[int],
    cont_ids: List[int],
    device: torch.device,
) -> Tuple[float, bool]:
    """Return (mean NLL over cont_ids, exact greedy match on cont_ids)."""
    full = prompt_ids + cont_ids
    idx = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    k = len(cont_ids)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        # Compute lm_head ONLY on final k positions to avoid materializing (T, V) logits at 32k/64k!
        logits_tail = model(idx, targets=None, logits_last_k=k).float()
    tgt_tail = tgt[:, -k:]
    nll = F.cross_entropy(logits_tail.reshape(-1, logits_tail.size(-1)), tgt_tail.reshape(-1)).item()
    pred = logits_tail.argmax(dim=-1)[0].tolist()
    return nll, (pred == cont_ids)


@torch.no_grad()
def eval_long_position_bpb(
    model: GPT,
    max_len: int,
    device: torch.device,
    max_seqs: int = 8,
) -> Dict[str, float]:
    """Evaluate position-bucketed BPB up to `max_len` (16k / 32k / 64k) on held-out single docs."""
    d_dir = os.path.join(TOKENS_DIR, "longctx")
    tag = "64k" if max_len >= 65536 else ("32k" if max_len >= 32768 else "16k")
    eval_len = 65536 if tag == "64k" else (32768 if tag == "32k" else 16384)
    fpath = os.path.join(d_dir, f"val_unpacked_{tag}.bin")
    if not os.path.exists(fpath):
        # Fall back to contiguous val_0000.bin if fewer single-doc rows exist at 64k
        fallback = os.path.join(d_dir, "val_0000.bin")
        if not os.path.exists(fallback):
            return {}
        raw = np.memmap(fallback, dtype=np.uint16, mode="r")
        n_rows = min(max_seqs, len(raw) // (eval_len + 1))
        if n_rows <= 0:
            return {}
        arr = raw[: n_rows * (eval_len + 1)].reshape(n_rows, eval_len + 1)
    else:
        raw = np.fromfile(fpath, dtype=np.uint16)
        arr = raw.reshape(-1, eval_len + 1)[:max_seqs]

    token_bytes = get_token_bytes(device=device)
    bucket_nats = {name: 0.0 for name, lo, _ in LONG_BUCKETS if lo < eval_len}
    bucket_bytes = {name: 0 for name, lo, _ in LONG_BUCKETS if lo < eval_len}
    use_amp = device.type == "cuda"

    for row in arr:
        seq = torch.from_numpy(row.astype("int64")).unsqueeze(0).to(device)
        x = seq[:, :-1].contiguous()
        y = seq[:, 1:].contiguous()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss_t = model(x, y, reduction="none").reshape(1, eval_len).float()
        nbytes = token_bytes[y]
        mask = nbytes > 0
        for name, lo, hi in LONG_BUCKETS:
            if name not in bucket_nats:
                continue
            hi_c = min(hi, eval_len)
            bucket_nats[name] += (loss_t[:, lo:hi_c] * mask[:, lo:hi_c]).sum().item()
            bucket_bytes[name] += nbytes[:, lo:hi_c].sum().item()

    out: Dict[str, float] = {"eval_len": float(eval_len), "n_seqs": float(len(arr))}
    for name in bucket_nats:
        if bucket_bytes[name] > 0:
            out[name] = round(bucket_nats[name] / (math.log(2.0) * bucket_bytes[name]), 6)
    return out


@torch.no_grad()
def eval_ruler_lite(
    model: GPT,
    tok: MultiDomainTokenizer,
    lengths: List[int],
    device: torch.device,
    trials_per_len: int = 10,
    seed: int = 123,
) -> Dict[str, dict]:
    """Run Single-Key NIAH, Multi-Key NIAH (4 keys), and 2-hop Variable Tracking across lengths."""
    rng = random.Random(seed)
    hay = _load_haystack_tokens(min_tokens=max(lengths) + 4096, max_reg_id=tok.bos_id)
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    results: Dict[str, dict] = {}

    for L in lengths:
        sk_hits, sk_nlls = 0, []
        mk_hits, mk_nlls = 0, []
        vt_hits, vt_nlls = 0, []

        for t_idx in range(trials_per_len):
            depth = depths[t_idx % len(depths)]
            start = rng.randint(0, max(0, len(hay) - L - 256))

            # 1. Single-Key NIAH
            code = f"{rng.randint(10000, 99999)}"
            needle = tok.encode(f"\nThe secret passkey is {code}. Remember {code}.\n")
            query = tok.encode("\nQuestion: What is the secret passkey? Answer: The secret passkey is ")
            ans = tok.encode(code)
            hay_budget = L - 1 - len(needle) - len(query) - len(ans)
            ins = int(hay_budget * depth)
            prompt = [tok.bos_id] + hay[start : start + ins] + needle + hay[start + ins : start + hay_budget] + query
            nll, ok = _score_continuation_nll(model, prompt, ans, device)
            sk_hits += int(ok)
            sk_nlls.append(nll)

            # 2. Multi-Key NIAH (4 distinct named keys spread across haystack)
            names = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]
            vals = [f"{rng.randint(10000, 99999)}" for _ in names]
            target_i = t_idx % len(names)
            needles = [tok.encode(f"\nCode for {nm} is {vl}.\n") for nm, vl in zip(names, vals)]
            q_mk = tok.encode(f"\nQuestion: What is the code for {names[target_i]}? Answer: Code for {names[target_i]} is ")
            a_mk = tok.encode(vals[target_i])
            hb = L - 1 - sum(len(n) for n in needles) - len(q_mk) - len(a_mk)
            seg = max(1, hb // 5)
            chunks = [hay[start + k * seg : start + (k + 1) * seg] for k in range(5)]
            p_mk = [tok.bos_id] + chunks[0] + needles[0] + chunks[1] + needles[1] + chunks[2] + needles[2] + chunks[3] + needles[3] + chunks[4] + q_mk
            p_mk = p_mk[: L - len(a_mk)]
            nll_m, ok_m = _score_continuation_nll(model, p_mk, a_mk, device)
            mk_hits += int(ok_m)
            mk_nlls.append(nll_m)

            # 3. 2-Hop Variable Tracking: VAR_A = <code> ... VAR_B = VAR_A ... What is VAR_B?
            vcode = f"{rng.randint(10000, 99999)}"
            n1 = tok.encode(f"\nAssign VAR_A = {vcode}.\n")
            n2 = tok.encode("\nAssign VAR_B = VAR_A.\n")
            q_vt = tok.encode("\nQuestion: What is the value of VAR_B? Answer: VAR_B = ")
            a_vt = tok.encode(vcode)
            hb_v = L - 1 - len(n1) - len(n2) - len(q_vt) - len(a_vt)
            p1 = int(hb_v * 0.2)
            p2 = int(hb_v * 0.65)
            p_vt = [tok.bos_id] + hay[start : start + p1] + n1 + hay[start + p1 : start + p2] + n2 + hay[start + p2 : start + hb_v] + q_vt
            nll_v, ok_v = _score_continuation_nll(model, p_vt, a_vt, device)
            vt_hits += int(ok_v)
            vt_nlls.append(nll_v)

        results[f"len_{L}"] = {
            "single_key_acc": round(sk_hits / trials_per_len, 4),
            "single_key_nll": round(sum(sk_nlls) / len(sk_nlls), 4),
            "multi_key_acc": round(mk_hits / trials_per_len, 4),
            "multi_key_nll": round(sum(mk_nlls) / len(mk_nlls), 4),
            "var_track_acc": round(vt_hits / trials_per_len, 4),
            "var_track_nll": round(sum(vt_nlls) / len(vt_nlls), 4),
        }
    return results


def bench_architecture_scaling(
    lengths: List[int],
    device: torch.device,
    n_layer: int = 12,
    n_embd: int = 768,
    n_head: int = 12,
    n_kv_head: int = 4,
    grad_checkpoint: bool = True,
    steps: int = 3,
) -> Dict[str, dict]:
    """Benchmark train (fwd+bwd) tok/s & peak VRAM across architectures from 2k -> 64k."""
    arch_specs = {
        "full_gqa": dict(attn_type="gqa", layer_pattern="A", swa_window=0, swa_global_every=4),
        "swa512_3to1": dict(attn_type="gqa", layer_pattern="A", swa_window=512, swa_global_every=4),
        "swa512_5to1": dict(attn_type="gqa", layer_pattern="A", swa_window=512, swa_global_every=6),
        "deltanet_3to1": dict(attn_type="gqa", layer_pattern="DDDA", swa_window=0, swa_global_every=4),
        "kda_3to1": dict(attn_type="gqa", layer_pattern="KKKA", swa_window=0, swa_global_every=4),
        "mla_256": dict(attn_type="mla", layer_pattern="A", swa_window=0, swa_global_every=4, kv_lora_rank=256),
    }
    report: Dict[str, dict] = {}
    use_cuda = device.type == "cuda"

    for name, spec in arch_specs.items():
        report[name] = {}
        for L in lengths:
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            try:
                cfg = GPTConfig(
                    seq_len=L,
                    n_layer=n_layer,
                    n_head=n_head,
                    n_kv_head=n_kv_head,
                    n_embd=n_embd,
                    use_branch_scale=True,
                    use_value_residual=(spec["layer_pattern"] == "A" and spec["attn_type"] == "gqa"),
                    use_x0_skip=True,
                    use_grad_checkpoint=grad_checkpoint,
                    use_doc_mask=use_cuda,
                    use_fp8=False,
                    use_fused_ce=use_cuda,
                    **spec,
                )
                model = GPT(cfg).to(device)
                model.train()
                # Use bs=1 at >=16k, bs=2 at 8k, bs=4 at 2k to keep token count reasonable
                bs = 1 if L >= 16384 else (2 if L >= 8192 else 4)
                x = torch.randint(0, 32000, (bs, L), device=device)
                y = torch.randint(0, 32000, (bs, L), device=device)
                x[:, 0] = 32752

                # 1 warmup + `steps` timed fwd+bwd passes
                for s_i in range(steps + 1):
                    if s_i == 1 and use_cuda:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                    elif s_i == 1:
                        t0 = time.perf_counter()
                    model.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                        loss = model(x, y, reduction="mean")
                    loss.backward()
                if use_cuda:
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / steps
                tok_s = (bs * L) / max(dt, 1e-6)
                vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if use_cuda else 0.0
                report[name][f"len_{L}"] = {
                    "tok_per_s": round(tok_s, 1),
                    "step_ms": round(dt * 1000.0, 2),
                    "peak_vram_gb": round(vram_gb, 2),
                    "bs": bs,
                    "oom": False,
                }
                del model, x, y, loss
            except torch.cuda.OutOfMemoryError:
                report[name][f"len_{L}"] = {"oom": True}
            except Exception as exc:
                report[name][f"len_{L}"] = {"error": str(exc)}
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="32k/64k Long-Context Eval & Scaling Benchmark Suite")
    p.add_argument("--ckpt", type=str, default="", help="Checkpoint directory to evaluate")
    p.add_argument("--lengths", type=str, default="4096,8192,16384,32768")
    p.add_argument("--trials", type=int, default=10, help="Trials per context length for RULER-Lite")
    p.add_argument("--max-bpb-seqs", type=int, default=8, help="Max single-doc sequences for position-bucket BPB")
    p.add_argument("--rope-base", type=float, default=0.0, help="Override RoPE base (e.g. 1000000 for ABF)")
    p.add_argument("--rope-yarn", action="store_true", help="Enable YaRN NTK-by-parts RoPE scaling")
    p.add_argument("--rope-orig-seq-len", type=int, default=2048)
    p.add_argument("--bench-scaling", action="store_true", help="Run architecture compute/VRAM scaling matrix")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    dev = torch.device(args.device)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    out: dict = {"lengths": lengths}

    if args.ckpt:
        model, _ = load_checkpoint(args.ckpt, device=dev)
        max_L = max(lengths)
        if max_L > model.cfg.seq_len or args.rope_base > 0 or args.rope_yarn:
            model.extend_rope_cache(
                max(max_L, model.cfg.seq_len),
                rope_base=(args.rope_base if args.rope_base > 0 else None),
                use_yarn=args.rope_yarn,
                orig_seq_len=args.rope_orig_seq_len,
            )
        tok = MultiDomainTokenizer.from_directory()
        pos_bpb = eval_long_position_bpb(model, max_len=max_L, device=dev, max_seqs=args.max_bpb_seqs)
        ruler = eval_ruler_lite(model, tok, lengths=lengths, device=dev, trials_per_len=args.trials)
        out["ckpt"] = args.ckpt
        out["pos_bpb"] = pos_bpb
        out["ruler_lite"] = ruler

        print(f"=== Long-Context Eval ({args.ckpt}, max_len={max_L}, yarn={args.rope_yarn}, base={model.cfg.rope_base:.0f}) ===")
        if pos_bpb:
            print("  Position-Bucket BPB:", " | ".join(f"{k}={v}" for k, v in pos_bpb.items()))
        for k, v in ruler.items():
            print(
                f"  {k:9s} | SK-NIAH: {v['single_key_acc']*100:5.1f}% (nll {v['single_key_nll']:.3f}) "
                f"| MK-NIAH: {v['multi_key_acc']*100:5.1f}% (nll {v['multi_key_nll']:.3f}) "
                f"| VarTrack: {v['var_track_acc']*100:5.1f}% (nll {v['var_track_nll']:.3f})"
            )

    if args.bench_scaling:
        scaling = bench_architecture_scaling(lengths=lengths, device=dev)
        out["scaling"] = scaling
        print("\n=== Architecture Compute & Memory Scaling (Fwd+Bwd w/ Grad-Checkpoint) ===")
        for arch, m in scaling.items():
            parts = []
            for k, v in m.items():
                if v.get("oom"):
                    parts.append(f"{k}=OOM")
                elif "error" in v:
                    parts.append(f"{k}=ERR")
                else:
                    parts.append(f"{k}={v['tok_per_s']/1e3:.1f}k/{v['peak_vram_gb']:.1f}GB")
            print(f"  {arch:14s} | " + " | ".join(parts))

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
