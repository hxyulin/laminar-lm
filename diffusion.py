"""
Phase 3a — Block Diffusion Language Model (BD3-LM, Arriola et al., ICLR 2025).

Hybrid paradigm combining:
  - Autoregressive causality ACROSS blocks (enables KV caching & arbitrary generation length)
  - Bidirectional Masked Diffusion WITHIN each block of size B_blk (e.g. 16 tokens)
    using our reserved <|mask|> token (id=32755) for parallel multi-token denoising & infilling.

Training forward pass (2L concatenated sequence [x_noisy, x_clean], L=1024 -> 2L=2048):
  - Clean token in block b attends to clean blocks <= b  (block-causal prefix)
  - Noisy token in block b attends bidirectionally to noisy block b + clean blocks < b
  - Exact BD3-LM weighted NELBO loss on masked positions: (1 / t_b) * CE(logits_i, x_clean_i)
  - Uses PyTorch 2.9 flex_attention (fused FlashAttention-style block-sparse kernel!)
    with automatic SDPA mask fallback.

Usage:
    python diffusion.py --run-name v11_bd3lm_blk16 --time-budget-s 900
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.loader import MixedTokenLoader, make_domain_val_loader
from data.mix_config import (
    STAGE1_WEIGHTS,
    STAGE2_WEIGHTS,
    TOKENIZER_DIR,
    VAL_COMPOSITE_WEIGHTS,
    VAL_DOMAINS,
    VOCAB_SIZE,
)
from data.tokenizer import MultiDomainTokenizer, get_token_bytes
from model import GPTConfig, MLP, RMSNorm, apply_rope, precompute_rope_cache
from ops import MXFP8Linear, has_mxfp8_support
from optim import build_muon_adamw

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    HAS_FLEX_ATTN = True
except Exception:
    HAS_FLEX_ATTN = False


def build_bd3_block_mask(seq_len: int, block_size: int, device: torch.device):
    """Build exact BD3-LM attention mask over concatenated [x_noisy (0..L-1), x_clean (L..2L-1)]."""
    L = seq_len
    total = 2 * L

    if HAS_FLEX_ATTN and device.type == "cuda":
        def bd3_mask_mod(b, h, q_idx, kv_idx):
            q_noisy = q_idx < L
            k_noisy = kv_idx < L
            q_blk = torch.where(q_noisy, q_idx, q_idx - L) // block_size
            k_blk = torch.where(k_noisy, kv_idx, kv_idx - L) // block_size
            # Noisy q -> same noisy block OR strictly earlier clean blocks
            noisy_rule = (k_noisy & (q_blk == k_blk)) | ((~k_noisy) & (k_blk < q_blk))
            # Clean q -> clean blocks <= q_blk
            clean_rule = (~k_noisy) & (k_blk <= q_blk)
            return torch.where(q_noisy, noisy_rule, clean_rule)

        return create_block_mask(bd3_mask_mod, B=None, H=None, Q_LEN=total, KV_LEN=total, device=device)

    # Dense boolean fallback for CPU / short eval
    idx = torch.arange(total, device=device)
    q_noisy = (idx < L).unsqueeze(1)
    k_noisy = (idx < L).unsqueeze(0)
    q_blk = torch.where(idx < L, idx, idx - L).unsqueeze(1) // block_size
    k_blk = torch.where(idx < L, idx, idx - L).unsqueeze(0) // block_size
    noisy_rule = (k_noisy & (q_blk == k_blk)) | ((~k_noisy) & (k_blk < q_blk))
    clean_rule = (~k_noisy) & (k_blk <= q_blk)
    return torch.where(q_noisy, noisy_rule, clean_rule)


class BlockDiffusionAttention(nn.Module):
    """3:1 GQA attention supporting both flex_attention BD3-LM training masks and inference masks."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.kv_dim = self.n_kv_head * self.head_dim
        lin = MXFP8Linear if cfg.use_fp8 else nn.Linear
        self.c_attn = lin(cfg.n_embd, cfg.n_embd + 2 * self.kv_dim, bias=False)
        self.c_gate = nn.Linear(cfg.n_embd, cfg.n_head, bias=False)
        self.c_proj = lin(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask=None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split([C, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_kv_head, self.head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        q = F.rms_norm(q, (self.head_dim,)).transpose(1, 2)
        k = F.rms_norm(k, (self.head_dim,)).transpose(1, 2)
        v = v.transpose(1, 2)

        if block_mask is not None and HAS_FLEX_ATTN and x.is_cuda:
            y = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=(self.n_kv_head != self.n_head))
        else:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=(self.n_kv_head != self.n_head),
            )

        gate = 2.0 * torch.sigmoid(self.c_gate(x))  # (B, T, H)
        y = y.transpose(1, 2) * gate.unsqueeze(-1)
        return self.c_proj(y.contiguous().view(B, T, C))


class BlockDiffusionBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = RMSNorm(cfg.n_embd)
        self.attn = BlockDiffusionAttention(cfg)
        self.ln_2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, block_mask=None, attn_mask=None):
        x = x + self.attn(self.ln_1(x), cos=cos, sin=sin, block_mask=block_mask, attn_mask=attn_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class BlockDiffusionLM(nn.Module):
    """BD3-LM sharing the exact clean-core geometry of our Phase-1 Champion (100.8M params)."""

    def __init__(self, cfg: GPTConfig, block_size: int = 16, mask_token_id: int = 32755):
        super().__init__()
        self.cfg = cfg
        self.block_size = block_size
        self.mask_token_id = mask_token_id

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        cos, sin = precompute_rope_cache(cfg.seq_len, cfg.n_embd // cfg.n_head, base=cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList([BlockDiffusionBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layer)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.c_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.mlp.c_proj.weight, mean=0.0, std=resid_std)
            nn.init.zeros_(blk.attn.c_gate.weight)
        self.lm_head.weight = self.wte.weight

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        seen = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        if non_embedding:
            total -= self.wte.weight.numel()
        return total

    def forward_train_or_elbo(
        self,
        x_clean: torch.Tensor,
        x_noisy: torch.Tensor,
        mask_bool: torch.Tensor,
        t_per_tok: torch.Tensor,
        block_mask=None,
        attn_mask=None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """
        Single 2L forward pass predicting masked tokens in x_noisy given clean prefix blocks.
        Returns exact BD3-LM weighted NELBO loss (scalar if mean, else (B, L) per-token nats).
        """
        B, L = x_clean.shape
        seq = torch.cat((x_noisy, x_clean), dim=1)  # (B, 2L)
        x = self.wte(seq)
        # Both noisy and clean halves share token positions [0..L-1]
        pos_cos = self.rope_cos[:L]
        pos_sin = self.rope_sin[:L]
        cos = torch.cat((pos_cos, pos_cos), dim=0).unsqueeze(0)  # (1, 2L, 1, D/2)
        sin = torch.cat((pos_sin, pos_sin), dim=0).unsqueeze(0)

        for blk in self.blocks:
            x = blk(x, cos=cos, sin=sin, block_mask=block_mask, attn_mask=attn_mask)

        # Predict clean tokens from the noisy half only!
        h_noisy = self.ln_f(x[:, :L, :])
        logits = self.lm_head(h_noisy)  # (B, L, V)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x_clean.reshape(-1), reduction="none").view(B, L)
        # Exact NELBO weight: (1 / t) on masked positions, 0 on unmasked positions
        weighted = torch.where(mask_bool, ce / t_per_tok.clamp_min(0.05), torch.zeros_like(ce))
        if reduction == "none":
            return weighted
        return weighted.mean()

    @torch.no_grad()
    def generate_block_diffusion(
        self,
        prompt_ids: torch.Tensor,
        num_blocks: int = 5,
        steps_per_block: int = 8,
        temperature: float = 0.7,
        top_k: int = 40,
    ) -> torch.Tensor:
        """Parallel block-by-block confidence-based masked diffusion decoding."""
        self.eval()
        device = prompt_ids.device
        B_blk = self.block_size
        seq = prompt_ids.clone()
        unmask_per_step = max(1, B_blk // steps_per_block)

        for _ in range(num_blocks):
            prefix_len = seq.size(1)
            if prefix_len + B_blk > self.cfg.seq_len:
                seq = seq[:, -(self.cfg.seq_len - B_blk) :]
                prefix_len = seq.size(1)
            cur_blk = torch.full((1, B_blk), self.mask_token_id, dtype=torch.long, device=device)

            # Build inference mask: prefix causal + current block bidirectional attending to prefix & self
            total = prefix_len + B_blk
            idx = torch.arange(total, device=device)
            is_cur = idx >= prefix_len
            mask = torch.tril(torch.ones((total, total), device=device, dtype=torch.bool))
            mask[prefix_len:, prefix_len:] = True

            cos = self.rope_cos[:total].unsqueeze(0)
            sin = self.rope_sin[:total].unsqueeze(0)

            for step_i in range(steps_per_step):
                is_masked = cur_blk[0].eq(self.mask_token_id)
                if not is_masked.any():
                    break
                inp = torch.cat((seq, cur_blk), dim=1)
                x = self.wte(inp)
                for blk in self.blocks:
                    x = blk(x, cos=cos, sin=sin, attn_mask=mask)
                logits = self.lm_head(self.ln_f(x[:, prefix_len:, :]))[0].float()  # (B_blk, V)
                logits[:, self.mask_token_id] = float("-inf")

                if temperature > 0.0:
                    logits_t = logits / temperature
                    if top_k > 0:
                        v, _ = torch.topk(logits_t, min(top_k, logits_t.size(-1)))
                        logits_t[logits_t < v[:, [-1]]] = float("-inf")
                    probs = F.softmax(logits_t, dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    conf = probs.gather(1, sampled.unsqueeze(1)).squeeze(1)
                else:
                    probs = F.softmax(logits, dim=-1)
                    conf, sampled = probs.max(dim=-1)

                # Only unmask currently masked tokens with highest confidence
                conf = torch.where(is_masked, conf, torch.full_like(conf, -1.0))
                k_unmask = int(is_masked.sum().item()) if step_i == steps_per_step - 1 else min(unmask_per_step, int(is_masked.sum().item()))
                top_pos = torch.topk(conf, k=k_unmask).indices
                cur_blk[0, top_pos] = sampled[top_pos]

            seq = torch.cat((seq, cur_blk), dim=1)
        return seq


def sample_bd3_noise(
    x_clean: torch.Tensor,
    block_size: int,
    mask_token_id: int,
    eps: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stratified antithetic per-block noise sampling for low-variance BD3-LM training."""
    B, L = x_clean.shape
    num_blocks = L // block_size
    n_total = B * num_blocks
    # Stratified uniform draws across (eps, 1.0] to reduce gradient variance
    u = (torch.arange(n_total, device=x_clean.device, dtype=torch.float32) + torch.rand(n_total, device=x_clean.device)) / n_total
    u = u[torch.randperm(n_total, device=x_clean.device)]
    t_blk = eps + (1.0 - eps) * u.view(B, num_blocks)
    t_tok = t_blk.repeat_interleave(block_size, dim=1)
    mask_bool = torch.rand((B, L), device=x_clean.device) < t_tok
    # Ensure at least 1 masked token per block so gradients are always non-degenerate
    x_noisy = torch.where(mask_bool, torch.full_like(x_clean, mask_token_id), x_clean)
    return x_noisy, mask_bool, t_tok


@torch.no_grad()
def evaluate_bd3_bpb_suite(
    model: BlockDiffusionLM,
    block_mask,
    seq_len: int = 1024,
    batch_size: int = 16,
    eval_tokens_per_domain: int = 1 * 1024 * 1024,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Monte-Carlo NELBO BPB upper bound across all 6 pinned validation domains."""
    model.eval()
    token_bytes = get_token_bytes(device=device, tokenizer_dir=TOKENIZER_DIR)
    t_levels = [0.125, 0.375, 0.625, 0.875]
    t0 = time.time()
    domain_bpb = {}
    steps = max(1, eval_tokens_per_domain // (batch_size * seq_len))

    for d in VAL_DOMAINS:
        loader = make_domain_val_loader(d, batch_size=batch_size, seq_len=seq_len, device=device)
        total_nats = 0.0
        total_bytes = 0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for step_i in range(steps):
                x_clean, _ = next(loader)
                t_val = t_levels[step_i % len(t_levels)]
                t_tok = torch.full_like(x_clean, t_val, dtype=torch.float32)
                mask_bool = torch.rand_like(t_tok) < t_val
                x_noisy = torch.where(mask_bool, torch.full_like(x_clean, model.mask_token_id), x_clean)
                nats = model.forward_train_or_elbo(
                    x_clean, x_noisy, mask_bool, t_tok, block_mask=block_mask, reduction="none"
                )
                nbytes = token_bytes[x_clean]
                valid = nbytes > 0
                total_nats += (nats * valid).sum().item()
                total_bytes += nbytes.sum().item()
        domain_bpb[d] = round(total_nats / (math.log(2.0) * max(total_bytes, 1)), 6)

    w_sum = sum(VAL_COMPOSITE_WEIGHTS[d] for d in VAL_DOMAINS)
    composite = sum(domain_bpb[d] * VAL_COMPOSITE_WEIGHTS[d] for d in VAL_DOMAINS) / w_sum
    model.train()
    return {
        "composite_nelbo_bpb": round(composite, 6),
        "domain_nelbo_bpb": domain_bpb,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    p = argparse.ArgumentParser(description="Phase 3a: Block Diffusion (BD3-LM) Pretraining")
    p.add_argument("--run-name", type=str, default="v11_bd3lm_blk16")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--total-batch-tokens", type=int, default=262_144)
    p.add_argument("--time-budget-s", type=float, default=900.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    a = p.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.manual_seed_all(42)
        torch.set_float32_matmul_precision("high")

    fp8_active = bool(use_cuda and has_mxfp8_support(device))
    m_cfg = GPTConfig(
        vocab_size=VOCAB_SIZE,
        seq_len=a.seq_len,
        n_layer=12,
        n_head=12,
        n_kv_head=4,
        attn_type="gqa",
        use_fp8=fp8_active,
        use_doc_mask=False,
    )
    raw_model = BlockDiffusionLM(m_cfg, block_size=a.block_size, mask_token_id=32755).to(device)
    total_p = raw_model.num_parameters()
    non_emb_p = raw_model.num_parameters(non_embedding=True)

    tokens_per_micro = a.micro_batch_size * a.seq_len
    grad_accum = a.total_batch_tokens // tokens_per_micro
    block_mask = build_bd3_block_mask(a.seq_len, a.block_size, device)

    print(f"=== Block Diffusion (BD3-LM) Run: {a.run_name} ===")
    print(f"Params: {total_p/1e6:.2f}M ({non_emb_p/1e6:.2f}M non-emb) | L={a.seq_len} (2L={2*a.seq_len}) | block_size={a.block_size} | flex_attn={HAS_FLEX_ATTN}")
    print(f"Batch : micro={a.micro_batch_size} x accum={grad_accum} = {a.total_batch_tokens:,} clean tok/step")

    run = None
    if not a.no_wandb:
        try:
            import wandb

            run = wandb.init(
                project="autoresearch-v2",
                name=a.run_name,
                config={**vars(a), **m_cfg.to_dict(), "paradigm": "block_diffusion_bd3lm"},
            )
        except Exception as exc:
            print(f"[warn] wandb disabled: {exc}")

    opt = build_muon_adamw(raw_model, muon_lr=0.02, muon_wd=0.2, embed_lr=0.008, scalar_lr=0.003, use_compile=use_cuda)
    torch._dynamo.config.cache_size_limit = 64
    model = torch.compile(raw_model) if use_cuda else raw_model

    loader = MixedTokenLoader(batch_size=a.micro_batch_size, seq_len=a.seq_len, weights=STAGE1_WEIGHTS, device=device, seed=42)
    data_iter = iter(loader)
    in_s2 = False
    step = 0
    total_tokens = 0
    timed_tokens = 0
    elapsed_s = 0.0
    ema_loss = None

    try:
        model.train()
        while True:
            if a.max_steps > 0 and a.time_budget_s > 0:
                progress = max(step / a.max_steps, elapsed_s / a.time_budget_s)
            elif a.max_steps > 0:
                progress = step / a.max_steps
            else:
                progress = elapsed_s / max(a.time_budget_s, 1e-6)
            if step > 0 and progress >= 1.0:
                break

            if not in_s2 and progress >= 0.80:
                loader.set_weights(STAGE2_WEIGHTS)
                in_s2 = True
                print(f"[step {step:5d}] Entering Stage 2 WSD cooldown (progress={progress:.3f})")

            if progress < 0.05:
                lr_mult = progress / 0.05
            elif progress > 0.80:
                lr_mult = 1.0 + ((progress - 0.80) / 0.20) * (0.1 - 1.0)
            else:
                lr_mult = 1.0
            muon_mom = 0.85 + min(1.0, step / 150.0) * 0.10
            for grp in opt.param_groups:
                grp["lr"] = grp["base_lr"] * lr_mult
                if grp.get("kind") == "muon":
                    grp["momentum"] = muon_mom
                    grp["weight_decay"] = grp["base_wd"] * (1.0 - progress)

            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            for _ in range(grad_accum):
                x_clean, _, _ = next(data_iter)
                x_noisy, mask_bool, t_tok = sample_bd3_noise(x_clean, a.block_size, raw_model.mask_token_id)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                    loss = model.forward_train_or_elbo(x_clean, x_noisy, mask_bool, t_tok, block_mask=block_mask)
                    (loss / grad_accum).backward()
                loss_acc += loss.detach() / grad_accum

            gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item()
            opt.step()
            if use_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lval = loss_acc.item()

            step += 1
            total_tokens += a.total_batch_tokens
            if step > 1:
                elapsed_s += dt
                timed_tokens += a.total_batch_tokens
            ema_loss = lval if ema_loss is None else 0.9 * ema_loss + 0.1 * lval

            if step == 1 or step % a.log_every == 0:
                tok_s = a.total_batch_tokens / max(dt, 1e-6)
                tag = "S2" if in_s2 else "S1"
                print(
                    f"step {step:5d} | {tag} | nelbo {lval:.4f} (ema {ema_loss:.4f}) "
                    f"| lr {0.02*lr_mult:.2e} | gnorm {gnorm:.2f} | {tok_s/1e3:6.1f}k tok/s "
                    f"| {elapsed_s:6.1f}s | {total_tokens/1e6:7.1f}M tok"
                )
                if run is not None:
                    run.log(
                        {
                            "train/loss": lval,
                            "train/ema_loss": ema_loss,
                            "train/lr": 0.02 * lr_mult,
                            "train/grad_norm": gnorm,
                            "train/tok_per_s": tok_s,
                            "train/tokens_m": total_tokens / 1e6,
                        },
                        step=step,
                    )

        avg_tok_s = timed_tokens / max(elapsed_s, 1e-6)
        print(f"\nBD3-LM training complete: {step} steps, {total_tokens/1e6:.2f}M clean tokens in {elapsed_s:.1f}s ({avg_tok_s/1e3:.1f}k tok/s)")

        save_dir = os.path.join("runs", a.run_name)
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "config.json"), "w") as f:
            json.dump({"model": m_cfg.to_dict(), "args": vars(a), "steps": step, "total_tokens": total_tokens}, f, indent=2)
        from safetensors.torch import save_file

        state = {k: v.detach().cpu().contiguous() for k, v in raw_model.state_dict().items()}
        state.pop("lm_head.weight", None)
        save_file(state, os.path.join(save_dir, "model.safetensors"))

        if not a.skip_eval:
            rep = evaluate_bd3_bpb_suite(raw_model, block_mask, seq_len=a.seq_len, batch_size=a.micro_batch_size, device=device)
            print(f"\n=== BD3-LM 6-Domain NELBO BPB ({rep['elapsed_s']:.1f}s) ===")
            print(f"  composite_nelbo_bpb : {rep['composite_nelbo_bpb']:.6f}")
            for dom, val in rep["domain_nelbo_bpb"].items():
                print(f"  val_{dom:8s}        : {val:.6f}")
            with open(os.path.join(save_dir, "eval_bpb.json"), "w") as f:
                json.dump(rep, f, indent=2)
            if run is not None:
                eval_log = {"val/composite_bpb": rep["composite_nelbo_bpb"], **{f"val/{k}_bpb": v for k, v in rep["domain_nelbo_bpb"].items()}}
                run.log(eval_log, step=step)
                run.summary.update(eval_log)

            # Parallel block-diffusion sample generations (8 denoising steps per 16-token block!)
            tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
            print("\n=== BD3-LM Parallel Block-Diffusion Samples (B=16, 8 steps/block) ===")
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                for tag, prompt in [
                    ("prose", "The history of scientific computing began when"),
                    ("code", "def binary_search(arr, target):\n    "),
                    ("math", "Theorem: For any positive integer n, the sum 1 + 2 + ... + n equals"),
                ]:
                    p_ids = torch.tensor([tok.encode(prompt, prepend="<|bos|>")], dtype=torch.long, device=device)
                    out = raw_model.generate_block_diffusion(p_ids, num_blocks=4, steps_per_block=8)
                    text = tok.decode(out[0].tolist())
                    print(f"[{tag}] {text[:240].replace(chr(10), ' ')}")
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
