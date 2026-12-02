"""
Vanilla GPT-2-style causal Transformer (clean Day-0 baseline).

Architecture at a glance:
    Token IDs (B, T)
      -> Token Embedding (wte) + Learned Positional Embedding (wpe)
      -> N x Transformer Block:
           x = x + CausalSelfAttention(LayerNorm(x))   # mixes across tokens (time)
           x = x + MLP(LayerNorm(x))                   # thinks within each token (channels)
      -> Final LayerNorm (ln_f)
      -> Linear LM Head (lm_head, weight-tied to wte) -> Logits (B, T, vocab_size)

Intentionally minimal and readable: every modern upgrade (RoPE, RMSNorm, QK-Norm,
ReLU^2 / SwiGLU, DocMask, AttnGate, Muon, MXFP8) will be layered on one controlled
experiment at a time from this clean baseline.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels import MXFP8Linear, fused_linear_cross_entropy


@dataclass
class GPTConfig:
    vocab_size: int = 32768   # 32K multi-domain BPE tokenizer (divisible by 128)
    seq_len: int = 2048       # Maximum context window (block size)
    n_layer: int = 12         # Number of Transformer blocks
    n_head: int = 12          # Number of attention heads (head_dim = n_embd // n_head = 64)
    n_embd: int = 768         # Residual stream width (d_model)
    mlp_ratio: int = 4        # MLP hidden width multiplier (4 * 768 = 3072)
    dropout: float = 0.0      # 0.0 for multi-billion-token pretraining
    bias: bool = False        # Bias-free linears (cleaner & slightly faster than original GPT-2)
    tie_weights: bool = True  # Share weights between input wte and output lm_head
    use_fp8: bool = False     # Use Blackwell 1x32 MXFP8 Linear kernels during CUDA training
    use_fused_ce: bool = True # Chunked in-place Triton CE (avoids 4.3 GB fp32 logits spike)

    def to_dict(self) -> dict:
        return asdict(self)


def _make_linear(in_features: int, out_features: int, cfg: GPTConfig) -> nn.Linear:
    cls = MXFP8Linear if cfg.use_fp8 else nn.Linear
    return cls(in_features, out_features, bias=cfg.bias)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch's fused SDPA (FlashAttention)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout

        # Single fused projection for Query, Key, Value: (n_embd -> 3 * n_embd)
        self.c_attn = _make_linear(cfg.n_embd, 3 * cfg.n_embd, cfg)
        # Output projection back into the residual stream
        self.c_proj = _make_linear(cfg.n_embd, cfg.n_embd, cfg)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # 1. Project x into Q, K, V and split into (B, n_head, T, head_dim)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 2. Scaled Dot-Product Attention with causal mask:
        #    softmax((Q @ K^T) / sqrt(head_dim) + causal_mask) @ V
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # 3. Reassemble all heads side-by-side: (B, T, C) and project out
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Position-wise 2-layer feed-forward network (expand 4x -> GELU -> project back)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.c_fc = _make_linear(cfg.n_embd, hidden, cfg)
        self.c_proj = _make_linear(hidden, cfg.n_embd, cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.gelu(x, approximate="tanh")
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """One Pre-Norm Transformer block: Attention sub-layer + MLP sub-layer with residual skips."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Vanilla GPT-2 language model."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.seq_len, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # GPT-2 initialization
        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer) so residual variance stays O(1)
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=resid_std)

        # Tie input token embeddings and output unembedding matrix
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        # Deduplicate tied parameters automatically via p.data_ptr()
        seen = set()
        total = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        if non_embedding:
            total -= self.wpe.weight.numel()
            if self.cfg.tie_weights:
                total -= self.wte.weight.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """
        Args:
            idx:     (B, T) int64 input token IDs
            targets: (B, T) int64 next-token targets (optional)
            reduction: "mean" for training scalar loss, "none" for (B*T,) per-token nats
                       (required by eval.bpb_suite.evaluate_bpb_suite).
        Returns:
            loss if targets is provided, otherwise logits of shape (B, T, vocab_size).
        """
        B, T = idx.shape
        assert T <= self.cfg.seq_len, f"Sequence length {T} exceeds model seq_len {self.cfg.seq_len}"

        # 1. Embed tokens + positions
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))

        # 2. Pass through all Transformer blocks
        for block in self.blocks:
            x = block(x)

        # 3. Final normalization + vocabulary head / fused cross-entropy
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x)

        if self.cfg.use_fused_ce:
            return fused_linear_cross_entropy(
                x,
                self.lm_head.weight,
                targets,
                reduction=reduction,
                use_fp8=self.cfg.use_fp8 and self.training,
            )

        logits = self.lm_head(x)
        return F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            targets.view(-1),
            reduction=reduction,
        )

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 50,
    ) -> torch.Tensor:
        """Simple autoregressive sampling loop (no KV-cache yet)."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.seq_len :]
            logits = self(idx_cond)[:, -1, :]
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx
