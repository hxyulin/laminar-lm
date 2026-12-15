"""
Zero-Init Grafting of Frozen RAM-Resident Qwen4-35B-A3B 20.5B FP8 N-gram PLE
onto an existing pretrained / post-trained checkpoint (e.g., v33_iter2_grpo 458M).

Two-stage safe graft:
  - Stage A (Adapter-Only, 100% Frozen Backbone):
      Attaches `qwen4_ple_adapter` (zero-init `alpha_ple=0.0`) at Layer `ple_layer` (default 1),
      freezes all 458M backbone weights, and trains ONLY the ~5.2M adapter on high-quality
      Stage-2 pretraining data (Wiki / Edu / FineWeb / Code / Math). Impossible to corrupt
      existing backbone weights while learning to read Qwen4's 20.5B n-gram memory!
  - Stage B (Optional Gentle Co-Adaptation):
      Unfreezes the backbone with a tiny LR (`backbone_lr=1.5e-5`) on a 50/50 mix of Stage-2
      knowledge shards + agent SFT sequences so Layers 2..L smoothly leverage the new PLE
      memory without forgetting Tool Calling / CoT / IFEval / Honesty.

Usage:
    python -m ple.graft_qwen4_ple \
      --ckpt runs/v33_iter2_grpo \
      --qwen4-ple-dir /home/hxyulin/models/qwen4-35b-a3b-nvfp4 \
      --out-dir runs/v33_qwen4_ple_graft \
      --stage-a-steps 300 --stage-b-steps 120
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from data.loader import MixedTokenLoader
from data.mix_config import STAGE2_WEIGHTS, TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.bpb_suite import evaluate_bpb_suite
from eval.downstream import load_checkpoint
from model import GPT, GPTConfig
from posttrain import encode_agent_conversation
from train import save_checkpoint


def _load_sft_token_seqs(data_dir: str, tok: MultiDomainTokenizer, max_len: int, max_rows: int = 8000):
    path = os.path.join(data_dir, "sft_train.jsonl")
    seqs = []
    if not os.path.exists(path):
        return seqs
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            enc = encode_agent_conversation(r["messages"], tok, max_len=max_len)
            if enc is None:
                continue
            ids, labels, _ = enc
            if len(ids) >= 16:
                seqs.append((ids, labels))
            if len(seqs) >= max_rows:
                break
    return seqs


def _sample_sft_batch(seqs, batch_size: int, seq_len: int, pad_id: int, device: torch.device, rng: random.Random):
    xs, ys = [], []
    for _ in range(batch_size):
        ids, labels = rng.choice(seqs)
        # Truncate or pad to a clean multiple of 128 (up to seq_len)
        x = ids[:seq_len]
        y = labels[:seq_len]
        xs.append(x)
        ys.append(y)
    max_t = min(seq_len, max(len(x) for x in xs))
    max_t = max(64, ((max_t + 63) // 64) * 64)
    x_t = torch.full((batch_size, max_t), pad_id, dtype=torch.long)
    y_t = torch.full((batch_size, max_t), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        L = min(len(x), max_t)
        x_t[i, :L] = torch.tensor(x[:L], dtype=torch.long)
        y_t[i, :L] = torch.tensor(y[:L], dtype=torch.long)
    return x_t.to(device), y_t.to(device)


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-init graft of Qwen4 20.5B FP8 PLE onto existing checkpoint")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--qwen4-ple-dir", type=str, default="/home/hxyulin/models/qwen4-35b-a3b-nvfp4")
    p.add_argument("--qwen4-ple-layer", type=int, default=1)
    p.add_argument("--data-dir", type=str, default="data_posttrain_v2")
    p.add_argument("--out-dir", type=str, default="runs/v33_qwen4_ple_graft")
    p.add_argument("--stage-a-steps", type=int, default=300)
    p.add_argument("--stage-b-steps", type=int, default=120)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--adapter-lr", type=float, default=1.5e-3)
    p.add_argument("--alpha-lr", type=float, default=5e-3)
    p.add_argument("--backbone-lr", type=float, default=1.5e-5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    # 1. Load original checkpoint config + weights, then instantiate upgraded GPT with Qwen4 PLE!
    with open(os.path.join(args.ckpt, "config.json")) as f:
        cfg_blob = json.load(f)
    m_dict = dict(cfg_blob["model"])
    m_dict["use_fp8"] = False
    m_dict["use_jepa"] = False
    m_dict["qwen4_ple_dir"] = args.qwen4_ple_dir
    m_dict["qwen4_ple_layer"] = args.qwen4_ple_layer
    m_dict["ple_conv_k"] = 4
    m_dict["ple_zero_init"] = True
    valid_fields = {f.name for f in GPTConfig.__dataclass_fields__.values()}
    m_cfg = GPTConfig(**{k: v for k, v in m_dict.items() if k in valid_fields})

    model = GPT(m_cfg).to(dev)
    st_path = os.path.join(args.ckpt, "model.safetensors")
    pt_path = os.path.join(args.ckpt, "model.pt")
    if os.path.exists(st_path):
        from safetensors.torch import load_file

        state = load_file(st_path, device=str(dev))
    else:
        state = torch.load(pt_path, map_location=dev, weights_only=True)
    if m_cfg.tie_weights and "lm_head.weight" not in state and "wte.weight" in state:
        state["lm_head.weight"] = state["wte.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Graft] Loaded {args.ckpt} | new PLE params={len(missing)} | unexpected={len(unexpected)}", flush=True)
    assert all("qwen4_ple_adapter" in k for k in missing), f"Unexpected missing keys: {missing}"
    assert model.qwen4_ple_adapter is not None

    # Measure pre-graft BPB
    model.eval()
    pre_bpb = evaluate_bpb_suite(model, batch_size=8, eval_tokens_per_domain=524_288, device=dev)
    db0 = pre_bpb["domain_bpb"]
    a0 = float(model.qwen4_ple_adapter.alpha_ple.item())
    print(
        f"[Graft] Start (alpha={a0:.4f}) composite_bpb={pre_bpb['composite_bpb']:.6f} | "
        f"web={db0['web']:.4f} edu={db0['edu']:.4f} code={db0['code']:.4f} math={db0['math']:.4f}",
        flush=True,
    )

    loader = MixedTokenLoader(
        batch_size=args.micro_batch_size,
        seq_len=m_cfg.seq_len,
        weights=STAGE2_WEIGHTS,
        device=dev,
        seed=args.seed,
    )
    data_iter = iter(loader)

    adapter_params = [p for n, p in model.qwen4_ple_adapter.named_parameters() if n != "alpha_ple"]
    alpha_params = [model.qwen4_ple_adapter.alpha_ple]
    stage_a_bpb = pre_bpb

    # ---------------- Stage A: 100% Frozen Backbone, Train ONLY Qwen4 PLE Adapter ----------------
    if args.stage_a_steps > 0:
        for name, prm in model.named_parameters():
            prm.requires_grad_("qwen4_ple_adapter" in name)
        n_train = sum(p.numel() for p in adapter_params + alpha_params)
        print(
            f"=== Stage A: Frozen Backbone + Qwen4 20.5B PLE Adapter ({n_train/1e6:.2f}M trainable, "
            f"{args.stage_a_steps} steps x {args.micro_batch_size*args.grad_accum*m_cfg.seq_len/1e3:.1f}k tok) ===",
            flush=True,
        )
        opt_a = torch.optim.AdamW(
            [
                {"params": adapter_params, "lr": args.adapter_lr, "base_lr": args.adapter_lr, "weight_decay": 0.01},
                {"params": alpha_params, "lr": args.alpha_lr, "base_lr": args.alpha_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            fused=(dev.type == "cuda"),
        )

        t0 = time.time()
        model.train()
        for step in range(1, args.stage_a_steps + 1):
            prog = step / args.stage_a_steps
            lr_mult = min(1.0, step / 20.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_a.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            opt_a.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(args.grad_accum):
                x, y, _ = next(data_iter)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss = model(x, y, reduction="mean")
                (loss / args.grad_accum).backward()
                loss_acc += float(loss.item()) / args.grad_accum
            torch.nn.utils.clip_grad_norm_(adapter_params + alpha_params, 1.0)
            opt_a.step()

            if step == 1 or step % 25 == 0 or step == args.stage_a_steps:
                a_val = float(model.qwen4_ple_adapter.alpha_ple.item())
                tok_m = step * args.micro_batch_size * args.grad_accum * m_cfg.seq_len / 1e6
                print(
                    f"  [Stage A {step:4d}/{args.stage_a_steps}] loss={loss_acc:.4f} | "
                    f"alpha_ple={a_val:.4f} | {tok_m:.1f}M tok ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        model.eval()
        stage_a_bpb = evaluate_bpb_suite(model, batch_size=8, eval_tokens_per_domain=524_288, device=dev)
        dba = stage_a_bpb["domain_bpb"]
        print(
            f"[Graft] Post-Stage-A (frozen backbone) composite_bpb={stage_a_bpb['composite_bpb']:.6f} "
            f"(delta={stage_a_bpb['composite_bpb'] - pre_bpb['composite_bpb']:+.6f}) | "
            f"web={dba['web']:.4f} edu={dba['edu']:.4f} code={dba['code']:.4f} math={dba['math']:.4f}",
            flush=True,
        )
        dir_a = os.path.join(args.out_dir, "stageA_frozen")
        save_checkpoint(
            model,
            {"graft": vars(args), "stage": "A"},
            dir_a,
            {"pre_bpb": pre_bpb, "stage_a_bpb": stage_a_bpb, "alpha_ple": float(model.qwen4_ple_adapter.alpha_ple.item())},
        )
        print(f"Saved Stage A checkpoint to {dir_a}", flush=True)

    # ---------------- Stage B: Gentle 50/50 Knowledge + Agent-SFT Co-Adaptation ----------------
    if args.stage_b_steps > 0:
        tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
        sft_seqs = _load_sft_token_seqs(args.data_dir, tok, max_len=min(1024, m_cfg.seq_len))
        rng = random.Random(args.seed + 7)
        for prm in model.parameters():
            prm.requires_grad_(True)
        bb_params = [p for n, p in model.named_parameters() if "qwen4_ple_adapter" not in n]
        opt_b = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": args.backbone_lr, "base_lr": args.backbone_lr, "weight_decay": 0.01},
                {"params": adapter_params, "lr": args.adapter_lr * 0.3, "base_lr": args.adapter_lr * 0.3, "weight_decay": 0.01},
                {"params": alpha_params, "lr": args.alpha_lr * 0.2, "base_lr": args.alpha_lr * 0.2, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            fused=(dev.type == "cuda"),
        )
        print(
            f"=== Stage B: Gentle Co-Adapt ({args.stage_b_steps} steps, backbone_lr={args.backbone_lr}, "
            f"sft_pool={len(sft_seqs)}) ===",
            flush=True,
        )
        t1 = time.time()
        model.train()
        for step in range(1, args.stage_b_steps + 1):
            prog = step / args.stage_b_steps
            lr_mult = min(1.0, step / 15.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_b.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            opt_b.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for ga in range(args.grad_accum):
                if sft_seqs and (ga % 2 == 1):
                    x, y = _sample_sft_batch(sft_seqs, args.micro_batch_size, 1024, tok.pad_id, dev, rng)
                    # SFT batch has -100 masked prompt labels; disable doc_mask on padded SFT sequences
                    orig_dm = model.cfg.use_doc_mask
                    model.cfg.use_doc_mask = False
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        logits = model(x)
                        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                    model.cfg.use_doc_mask = orig_dm
                else:
                    x, y, _ = next(data_iter)
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        loss = model(x, y, reduction="mean")
                (loss / args.grad_accum).backward()
                loss_acc += float(loss.item()) / args.grad_accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_b.step()

            if step == 1 or step % 20 == 0 or step == args.stage_b_steps:
                a_val = float(model.qwen4_ple_adapter.alpha_ple.item())
                print(
                    f"  [Stage B {step:4d}/{args.stage_b_steps}] loss={loss_acc:.4f} | "
                    f"alpha_ple={a_val:.4f} ({time.time()-t1:.1f}s)",
                    flush=True,
                )

        model.eval()
        stage_b_bpb = evaluate_bpb_suite(model, batch_size=8, eval_tokens_per_domain=524_288, device=dev)
        dbb = stage_b_bpb["domain_bpb"]
        print(
            f"[Graft] Post-Stage-B (co-adapted) composite_bpb={stage_b_bpb['composite_bpb']:.6f} "
            f"(delta={stage_b_bpb['composite_bpb'] - pre_bpb['composite_bpb']:+.6f}) | "
            f"web={dbb['web']:.4f} edu={dbb['edu']:.4f} code={dbb['code']:.4f} math={dbb['math']:.4f}",
            flush=True,
        )
        dir_b = os.path.join(args.out_dir, "stageB_coadapt")
        save_checkpoint(
            model,
            {"graft": vars(args), "stage": "B"},
            dir_b,
            {
                "pre_bpb": pre_bpb,
                "stage_a_bpb": stage_a_bpb,
                "stage_b_bpb": stage_b_bpb,
                "alpha_ple": float(model.qwen4_ple_adapter.alpha_ple.item()),
            },
        )
        print(f"Saved Stage B checkpoint to {dir_b}", flush=True)


if __name__ == "__main__":
    main()
