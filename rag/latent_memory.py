"""
Phase 18B: Frontier Beyond-RAG — 16x Compressed Continuous Latent Memory (CLaRa / Perceiver Soft-Tokens).

Replaces 200-256 raw retrieved Wikipedia/reference text tokens with just `K = 16` continuous
soft-memory vectors `[K, n_embd]` injected directly into `v33_460m`'s `inputs_embeds` (identical
interface to `multimodal/vlm.py`!).

How it works:
  1. OFFLINE (once per passage on NVMe): Encode passage tokens through frozen `v33` up to mid-layer
     `L12` (50% depth — the semantic Platonic bottleneck) -> `H_doc (L, D)`.
  2. COMPRESS: A compact 2-layer Cross-Attention Perceiver (`K=16` learnable latent slots) distills
     `H_doc` into `M_doc (16, D)` (~20 KB in FP8 = 16x smaller context & 16x less query prefill!).
  3. QUERY TIME: Feed `[BOS_emb, M_doc (16 soft tokens), wte(Question + Answer)]` into `v33`!

Evaluates apples-to-apples on held-out `SciQ test (500)` against:
  - Closed-Book (`0` tokens)
  - Compressed Latent Memory `K=16` (Stage 1: 100% frozen LLM; Stage 2: + light LoRA reader)
  - Full Raw Text Reference (`~150-220` tokens, `1x` upper bound)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import CACHE_ROOT, TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from model import GPT


class PerceiverMemoryCompressor(nn.Module):
    """2-layer Cross-Attention Perceiver compressing (B, L_doc, D) -> (B, K, D) soft memory tokens."""

    def __init__(self, dim: int, num_slots: int = 16, n_head: int = 8, mlp_ratio: int = 2):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.n_head = n_head
        self.head_dim = dim // n_head

        self.latents = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "q_proj": nn.Linear(dim, dim, bias=False),
                "kv_proj": nn.Linear(dim, 2 * dim, bias=False),
                "o_proj": nn.Linear(dim, dim, bias=False),
                "fc1": nn.Linear(dim, dim * mlp_ratio, bias=False),
                "fc2": nn.Linear(dim * mlp_ratio, dim, bias=False),
            })
            for _ in range(2)
        ])
        self.out_proj = nn.Linear(dim, dim, bias=False)
        # Learnable scale initialized to match wte embedding RMS (~0.05-0.15)
        self.out_scale = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    def forward(self, doc_h: torch.Tensor, doc_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            doc_h:    (B, L, D) frozen mid-layer hidden states of the document
            doc_mask: (B, L) bool mask, True for valid doc tokens
        Returns:
            mem:      (B, K, D) continuous memory embeddings ready for GPT `inputs_embeds`
        """
        B, L, D = doc_h.shape
        x = self.latents.expand(B, -1, -1).to(doc_h.dtype)
        kv_in = F.rms_norm(doc_h, (D,))

        attn_mask = None
        if doc_mask is not None:
            # (B, 1, 1, L) broadcast over heads and K latent queries
            attn_mask = doc_mask.view(B, 1, 1, L)

        for blk in self.layers:
            q = blk["q_proj"](F.rms_norm(x, (D,))).view(B, self.num_slots, self.n_head, self.head_dim).transpose(1, 2)
            k, v = blk["kv_proj"](kv_in).chunk(2, dim=-1)
            k = k.view(B, L, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(B, L, self.n_head, self.head_dim).transpose(1, 2)
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            y = y.transpose(1, 2).contiguous().view(B, self.num_slots, D)
            x = x + blk["o_proj"](y)
            h_m = F.relu(blk["fc1"](F.rms_norm(x, (D,)))).square()
            x = x + blk["fc2"](h_m)

        mem = F.rms_norm(self.out_proj(F.rms_norm(x, (D,))), (D,))
        return mem * self.out_scale.to(mem.dtype)


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper for Stage-2 reader adaptation."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / float(rank)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features, device=dev) * (1.0 / math.sqrt(base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not getattr(self, "enabled", True):
            return out
        delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def attach_reader_lora(model: GPT, rank: int = 16, start_layer: int = 0) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for i, blk in enumerate(model.blocks):
        if i < start_layer:
            continue
        for attr in ("c_attn", "c_proj"):
            if hasattr(blk.attn, attr) and isinstance(getattr(blk.attn, attr), nn.Linear):
                wrapped = LoRALinear(getattr(blk.attn, attr), rank=rank)
                setattr(blk.attn, attr, wrapped)
                params.extend([wrapped.lora_a, wrapped.lora_b])
    return params


def _set_lora_enabled(model: GPT, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


@torch.no_grad()
def encode_doc_midlayer(
    model: GPT,
    doc_ids_list: List[List[int]],
    pad_id: int,
    tap_layer: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of reference passages through frozen base `model` up to `tap_layer`."""
    _set_lora_enabled(model, False)
    B = len(doc_ids_list)
    max_l = max(len(d) for d in doc_ids_list)
    x = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
    for b, d in enumerate(doc_ids_list):
        x[b, : len(d)] = torch.tensor(d, dtype=torch.long, device=device)
        mask[b, : len(d)] = True

    # Run through blocks 0..tap_layer-1 directly (fast, zero lm_head/loss overhead!)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h = model.wte(x)
        T = x.size(1)
        cos = model.rope_cos[:T].unsqueeze(0).to(dtype=h.dtype) if model.rope_cos is not None else None
        sin = model.rope_sin[:T].unsqueeze(0).to(dtype=h.dtype) if model.rope_sin is not None else None
        x0 = h if model.cfg.use_x0_skip else None
        v0 = None
        for i in range(min(tap_layer, len(model.blocks))):
            blk = model.blocks[i]
            if model.cfg.use_value_residual and i == 0:
                h, v0 = blk(h, cos=cos, sin=sin, x0=x0, return_v=True)
            else:
                h = blk(h, cos=cos, sin=sin, x0=x0, v0=v0)
    _set_lora_enabled(model, True)
    return h.detach(), mask


def build_sciq_examples(split: str, tok: MultiDomainTokenizer, max_items: int = 0) -> List[dict]:
    p = os.path.join(CACHE_ROOT, "benchmarks", "allenai__sciq", "data", f"{split}-00000-of-00001.parquet")
    tbl = pq.read_table(p)
    rows = []
    for q, ans, d1, d2, d3, sup in zip(
        tbl["question"].to_pylist(),
        tbl["correct_answer"].to_pylist(),
        tbl["distractor1"].to_pylist(),
        tbl["distractor2"].to_pylist(),
        tbl["distractor3"].to_pylist(),
        tbl["support"].to_pylist(),
    ):
        if not sup or len(sup.strip()) < 20:
            continue
        doc_ids = [tok.bos_id] + tok.encode(f"Reference: {sup.strip()}\n")[:220]
        q_ids = tok.encode(f"Question: {q.strip()}\nAnswer:")
        opt_ids = [tok.encode(" " + o.strip()) for o in (ans, d1, d2, d3)]
        rows.append({"doc_ids": doc_ids, "q_ids": q_ids, "opt_ids": opt_ids, "sup_len": len(doc_ids)})
        if max_items > 0 and len(rows) >= max_items:
            break
    return rows


def forward_autoencode_loss(
    model: GPT,
    compressor: PerceiverMemoryCompressor,
    batch: List[dict],
    tok: MultiDomainTokenizer,
    tap_layer: int,
    device: torch.device,
) -> torch.Tensor:
    """Autoencoding pretraining: compress passage -> K soft tokens -> reconstruct passage tokens verbatim!"""
    doc_ids_list = [ex["doc_ids"] for ex in batch]
    doc_h, doc_mask = encode_doc_midlayer(model, doc_ids_list, tok.pad_id, tap_layer, device)
    prompt_rec = tok.encode("Repeat reference: ")

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        mem = compressor(doc_h, doc_mask)  # (B, K, D)
        bos_emb = model.wte(torch.tensor([tok.bos_id], dtype=torch.long, device=device))
        pr_emb = model.wte(torch.tensor(prompt_rec, dtype=torch.long, device=device))

        seqs_e, seqs_y = [], []
        for b, ex in enumerate(batch):
            # Reconstruct up to 96 content tokens (excluding leading BOS)
            tgt_ids = ex["doc_ids"][1:97]
            tgt_t = torch.tensor(tgt_ids, dtype=torch.long, device=device)
            tgt_emb = model.wte(tgt_t)
            e = torch.cat([bos_emb, mem[b].to(tgt_emb.dtype), pr_emb, tgt_emb], dim=0)
            n_pre = 1 + compressor.num_slots + len(prompt_rec)
            y = torch.full((e.size(0) - 1,), -100, dtype=torch.long, device=device)
            y[n_pre - 1 : n_pre - 1 + len(tgt_ids)] = tgt_t
            seqs_e.append(e[:-1])
            seqs_y.append(y)

        max_t = max(s.size(0) for s in seqs_e)
        D = model.cfg.n_embd
        B = len(batch)
        pad_emb = model.wte(torch.tensor([tok.pad_id], dtype=torch.long, device=device)).to(seqs_e[0].dtype)
        E_pad = pad_emb.view(1, 1, D).expand(B, max_t, D).clone()
        Y_pad = torch.full((B, max_t), -100, dtype=torch.long, device=device)
        for b in range(B):
            L = seqs_e[b].size(0)
            E_pad[b, :L] = seqs_e[b]
            Y_pad[b, :L] = seqs_y[b]

        logits = model(None, inputs_embeds=E_pad)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y_pad.view(-1), ignore_index=-100)
    return loss


def forward_mem_qa_loss(
    model: GPT,
    compressor: PerceiverMemoryCompressor,
    batch: List[dict],
    tok: MultiDomainTokenizer,
    tap_layer: int,
    device: torch.device,
    use_mem: bool = True,
) -> torch.Tensor:
    """Compute next-token CE on the correct answer + contrastive margin vs distractors given compressed memory."""
    doc_ids_list = [ex["doc_ids"] for ex in batch]
    if use_mem:
        doc_h, doc_mask = encode_doc_midlayer(model, doc_ids_list, tok.pad_id, tap_layer, device)
    else:
        doc_h, doc_mask = None, None

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        mem = compressor(doc_h, doc_mask) if use_mem else None  # (B, K, D)
        bos_emb = model.wte(torch.tensor([tok.bos_id], dtype=torch.long, device=device))  # (1, D)

        seqs_e = []
        seqs_y = []
        for b, ex in enumerate(batch):
            q_ids = ex["q_ids"]
            a_ids = ex["opt_ids"][0]  # ground-truth answer
            qa_ids = q_ids + a_ids
            qa_t = torch.tensor(qa_ids, dtype=torch.long, device=device)
            qa_emb = model.wte(qa_t)
            if use_mem:
                e = torch.cat([bos_emb, mem[b].to(qa_emb.dtype), qa_emb], dim=0)
                n_prefix = 1 + compressor.num_slots + len(q_ids)
            else:
                e = torch.cat([bos_emb, qa_emb], dim=0)
                n_prefix = 1 + len(q_ids)

            # Standard next-token target shifted by 1
            y = torch.full((e.size(0) - 1,), -100, dtype=torch.long, device=device)
            a_t = torch.tensor(a_ids, dtype=torch.long, device=device)
            y[n_prefix - 1 : n_prefix - 1 + len(a_ids)] = a_t
            seqs_e.append(e[:-1])
            seqs_y.append(y)

        max_t = max(s.size(0) for s in seqs_e)
        D = model.cfg.n_embd
        B = len(batch)
        pad_emb = model.wte(torch.tensor([tok.pad_id], dtype=torch.long, device=device)).to(seqs_e[0].dtype)
        E_pad = pad_emb.view(1, 1, D).expand(B, max_t, D).clone()
        Y_pad = torch.full((B, max_t), -100, dtype=torch.long, device=device)
        for b in range(B):
            L = seqs_e[b].size(0)
            E_pad[b, :L] = seqs_e[b]
            Y_pad[b, :L] = seqs_y[b]

        logits = model(None, inputs_embeds=E_pad)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y_pad.view(-1), ignore_index=-100)
    return loss


@torch.no_grad()
def eval_sciq_latent_mem(
    model: GPT,
    compressor: PerceiverMemoryCompressor,
    examples: List[dict],
    tok: MultiDomainTokenizer,
    tap_layer: int,
    device: torch.device,
    mode: str = "latent_mem",
) -> dict:
    model.eval()
    compressor.eval()
    correct = 0
    total_nll = 0.0
    total_toks = 0
    bos_emb = model.wte(torch.tensor([tok.bos_id], dtype=torch.long, device=device))

    for idx, ex in enumerate(examples):
        if mode in ("latent_mem", "shuffled_mem"):
            src_ex = examples[(idx + 7) % len(examples)] if mode == "shuffled_mem" else ex
            doc_h, doc_mask = encode_doc_midlayer(model, [src_ex["doc_ids"]], tok.pad_id, tap_layer, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mem = compressor(doc_h, doc_mask)[0]  # (K, D)
        else:
            mem = None

        best_i = 0
        best_nll = float("inf")
        for oi, oids in enumerate(ex["opt_ids"]):
            if mode in ("latent_mem", "shuffled_mem"):
                qa_t = torch.tensor(ex["q_ids"] + oids, dtype=torch.long, device=device)
                qa_emb = model.wte(qa_t)
                e = torch.cat([bos_emb, mem.to(qa_emb.dtype), qa_emb], dim=0)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(None, inputs_embeds=e[:-1].unsqueeze(0))
            elif mode in ("raw_text", "turborag_kv"):
                full = ex["doc_ids"] + ex["q_ids"] + oids
                x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                attn_mask = None
                if mode == "turborag_kv":
                    from rag.eval_rag_suite import _build_turborag_mask
                    attn_mask = _build_turborag_mask([len(ex["doc_ids"])], x.size(1) - len(ex["doc_ids"]), device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(x, attn_mask=attn_mask)
            else:
                full = [tok.bos_id] + ex["q_ids"] + oids
                x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(x)

            k = len(oids)
            t_logits = logits[0, -k:, :].float()
            t_ids = torch.tensor(oids, dtype=torch.long, device=device)
            nll_sum = F.cross_entropy(t_logits, t_ids, reduction="sum").item()
            mean_nll = nll_sum / max(k, 1)
            if oi == 0:
                total_nll += nll_sum
                total_toks += k
            if mean_nll < best_nll:
                best_nll = mean_nll
                best_i = oi
        if best_i == 0:
            correct += 1

    n = len(examples)
    return {
        "mode": mode,
        "acc": round(100.0 * correct / max(n, 1), 2),
        "gold_ans_nll": round(total_nll / max(total_toks, 1), 4),
        "n": n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v33_460m_vrx0_muonh_jepa_final")
    ap.add_argument("--num-slots", type=int, default=16)
    ap.add_argument("--tap-layer", type=int, default=12)
    ap.add_argument("--stage1-steps", type=int, default=400)
    ap.add_argument("--autoencode-steps", type=int, default=500)
    ap.add_argument("--stage2-steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-items", type=int, default=500)
    ap.add_argument("--out-json", default="runs/phase18b_latent_mem_v33.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    model, _ = load_checkpoint(args.ckpt, device=device)
    for p in model.parameters():
        p.requires_grad_(False)

    train_ex = build_sciq_examples("train", tok)
    test_ex = build_sciq_examples("test", tok, max_items=args.eval_items)
    avg_doc_toks = sum(e["sup_len"] for e in test_ex) / max(len(test_ex), 1)
    comp_ratio = avg_doc_toks / float(args.num_slots)
    print(
        f"=== Phase 18B: {comp_ratio:.1f}x Compressed Latent Memory (K={args.num_slots}, tap=L{args.tap_layer}) ===",
        flush=True,
    )
    print(f"SciQ train={len(train_ex):,} | test={len(test_ex):,} | avg_doc_toks={avg_doc_toks:.1f}", flush=True)

    compressor = PerceiverMemoryCompressor(model.cfg.n_embd, num_slots=args.num_slots, n_head=8).to(device)
    n_comp_params = sum(p.numel() for p in compressor.parameters())
    print(f"Compressor params: {n_comp_params/1e6:.2f}M", flush=True)

    # Baselines before any training
    res_cb = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="closed_book")
    res_raw = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="raw_text")
    print(f"[Baseline Closed-Book] {json.dumps(res_cb)}", flush=True)
    print(f"[Baseline Raw Text 1x] {json.dumps(res_raw)}", flush=True)

    # Stage 0: Autoencoding Pretraining (ICAE / CLaRa trick: force K=16 soft tokens to reconstruct full text!)
    rng = random.Random(42)
    if args.autoencode_steps > 0:
        opt0 = torch.optim.AdamW(compressor.parameters(), lr=4e-4, weight_decay=0.01)
        sched0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=args.autoencode_steps, eta_min=4e-5)
        t00 = time.perf_counter()
        compressor.train()
        ema0 = None
        for step in range(1, args.autoencode_steps + 1):
            batch = rng.sample(train_ex, args.batch_size)
            loss = forward_autoencode_loss(model, compressor, batch, tok, args.tap_layer, device)
            opt0.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(compressor.parameters(), 1.0)
            opt0.step()
            sched0.step()
            lv = float(loss.item())
            ema0 = lv if ema0 is None else 0.9 * ema0 + 0.1 * lv
            if step % 100 == 0 or step == 1:
                print(f"[AE step {step:4d}/{args.autoencode_steps}] rec_loss={lv:.4f} (ema={ema0:.4f}) | scale={compressor.out_scale.item():.3f} | {time.perf_counter()-t00:.1f}s", flush=True)

    # Stage 1: Train Compressor ONLY on QA + 50% Autoencoding retention (100% frozen LLM)
    opt1 = torch.optim.AdamW(compressor.parameters(), lr=2e-4, weight_decay=0.01)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_steps, eta_min=2e-5)
    t0 = time.perf_counter()
    compressor.train()
    ema = None
    for step in range(1, args.stage1_steps + 1):
        batch = rng.sample(train_ex, args.batch_size)
        loss = forward_mem_qa_loss(model, compressor, batch, tok, args.tap_layer, device, use_mem=True)
        if args.autoencode_steps > 0 and step % 2 == 0:
            loss = loss + 0.5 * forward_autoencode_loss(model, compressor, batch, tok, args.tap_layer, device)
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(compressor.parameters(), 1.0)
        opt1.step()
        sched1.step()
        lv = float(loss.item())
        ema = lv if ema is None else 0.9 * ema + 0.1 * lv
        if step % 100 == 0 or step == 1:
            print(f"[S1 step {step:4d}/{args.stage1_steps}] loss={lv:.4f} (ema={ema:.4f}) | scale={compressor.out_scale.item():.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    res_s1 = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="latent_mem")
    res_s1_shuf = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="shuffled_mem")
    print(f"[Stage-1 Frozen LLM + K={args.num_slots} Latent Mem]  {json.dumps(res_s1)}", flush=True)
    print(f"[Stage-1 Frozen LLM + SHUFFLED Control] {json.dumps(res_s1_shuf)}", flush=True)

    # Stage 2: Compressor + light r=16 LoRA on LLM reader (with 25% closed-book retention + AE retention)
    lora_params = attach_reader_lora(model, rank=16, start_layer=0)
    print(f"Attached reader LoRA: {sum(p.numel() for p in lora_params)/1e6:.2f}M params", flush=True)
    opt2 = torch.optim.AdamW([
        {"params": list(compressor.parameters()), "lr": 1e-4, "weight_decay": 0.01},
        {"params": lora_params, "lr": 1e-4, "weight_decay": 0.01},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_steps, eta_min=1e-5)
    t1 = time.perf_counter()
    compressor.train()
    ema2 = None
    for step in range(1, args.stage2_steps + 1):
        batch = rng.sample(train_ex, args.batch_size)
        use_mem = (step % 4 != 0)
        loss = forward_mem_qa_loss(model, compressor, batch, tok, args.tap_layer, device, use_mem=use_mem)
        if use_mem and args.autoencode_steps > 0 and step % 2 == 0:
            loss = loss + 0.5 * forward_autoencode_loss(model, compressor, batch, tok, args.tap_layer, device)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(compressor.parameters()) + lora_params, 1.0)
        opt2.step()
        sched2.step()
        lv = float(loss.item())
        ema2 = lv if ema2 is None else 0.9 * ema2 + 0.1 * lv
        if step % 100 == 0 or step == 1:
            print(f"[S2 step {step:4d}/{args.stage2_steps}] loss={lv:.4f} (ema={ema2:.4f}) | {time.perf_counter()-t1:.1f}s", flush=True)

    res_s2_mem = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="latent_mem")
    res_s2_shuf = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="shuffled_mem")
    res_s2_cb = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="closed_book")
    res_s2_raw = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="raw_text")
    res_s2_turbo = eval_sciq_latent_mem(model, compressor, test_ex, tok, args.tap_layer, device, mode="turborag_kv")
    print(f"[Stage-2 LoRA + K={args.num_slots} Latent Mem]  {json.dumps(res_s2_mem)}", flush=True)
    print(f"[Stage-2 LoRA + SHUFFLED Control]     {json.dumps(res_s2_shuf)}", flush=True)
    print(f"[Stage-2 Closed-Book Retention]       {json.dumps(res_s2_cb)}", flush=True)
    print(f"[Stage-2 Zero-Prefill TurboRAG KV]    {json.dumps(res_s2_turbo)}", flush=True)
    print(f"[Stage-2 Raw Text Reference]          {json.dumps(res_s2_raw)}", flush=True)

    out = {
        "ckpt": args.ckpt,
        "num_slots": args.num_slots,
        "avg_doc_toks": round(avg_doc_toks, 1),
        "compression_ratio": round(comp_ratio, 2),
        "baseline_closed_book": res_cb,
        "baseline_raw_text": res_raw,
        "stage1_frozen_latent_mem": res_s1,
        "stage1_frozen_shuffled_ctrl": res_s1_shuf,
        "stage2_lora_latent_mem": res_s2_mem,
        "stage2_lora_shuffled_ctrl": res_s2_shuf,
        "stage2_lora_closed_book": res_s2_cb,
        "stage2_lora_turborag_kv": res_s2_turbo,
        "stage2_lora_raw_text": res_s2_raw,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
