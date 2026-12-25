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
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from deltanet import GatedDeltaNetLayer, KimiDeltaAttentionLayer
from laminar_backend import (
    laminar_fa2_causal_attn,
    laminar_fa2_enabled,
    laminar_rms_norm,
    laminar_rmsnorm_enabled,
    laminar_varlen_causal_attn,
)
from laminar_kernels import (
    AttnResTape,
    laminar_block_attnres,
    laminar_gated_ple_forward,
    laminar_mhc_mean_rmsnorm,
    laminar_mhc_post_mix,
    laminar_mhc_pre_mix,
    laminar_moe_combine,
    laminar_moe_permute,
    laminar_relu2,
    laminar_scale_add,
)
from ops import (
    MXFP8Linear,
    build_doc_mask_inputs,
    flash_varlen_attn,
    fused_linear_cross_entropy,
    fused_relu2_linear,
    fused_relu2_mlp,
    get_flash_attn,
)


@dataclass
class GPTConfig:
    vocab_size: int = 32768   # 32K multi-domain BPE tokenizer (divisible by 128)
    seq_len: int = 2048       # Maximum context window (block size)
    n_layer: int = 12         # Number of Transformer blocks
    n_head: int = 12          # Number of query attention heads (head_dim = n_embd // n_head = 64)
    n_kv_head: int = 4        # KV heads for GQA (4 = 3:1 GQA winner; ignored for MHA/MLA)
    attn_type: str = "gqa"    # "gqa" (default winner), "mha", or "mla"
    layer_pattern: str = "A"  # Repeating mixer pattern: "A"=SoftmaxAttn, "D"=GatedDeltaNet (e.g. "DDDA")
    kv_lora_rank: int = 256   # MLA compressed KV latent dimension (multiple of 128 for MXFP8)
    mla_rope_dim: int = 32    # MLA decoupled RoPE head dimension (head_dim = nope_dim + rope_dim)
    n_embd: int = 768         # Residual stream width (d_model)
    mlp_ratio: int = 4        # MLP hidden width multiplier (4 * 768 = 3072)
    dropout: float = 0.0      # 0.0 for multi-billion-token pretraining
    bias: bool = False        # Bias-free linears (cleaner & slightly faster than original GPT-2)
    tie_weights: bool = True  # Share weights between input wte and output lm_head
    use_rope: bool = True     # Rotary positional embeddings (False = vanilla GPT-2 learned wpe)
    rope_base: float = 100000.0  # High RoPE base (100k) for clean long-context extrapolation
    rope_yarn: bool = False      # Enable YaRN NTK-by-parts RoPE frequency scaling for 32k/64k extension
    rope_orig_seq_len: int = 2048  # Original pretraining context length for YaRN scale factor
    use_grad_checkpoint: bool = False  # Activation checkpointing per block (enables 32k/64k on 32GB VRAM)
    norm_type: str = "rmsnorm"   # "rmsnorm" (parameterless F.rms_norm) or "layernorm"
    use_qk_norm: bool = True     # RMSNorm on Q and K after RoPE (stabilizes attention logits)
    use_value_norm: bool = False # Inkling-2-Mini parameterless RMSNorm on V per head
    mlp_act: str = "relu2"       # "relu2" (ReLU^2), "situglu" (Beam 2 SiTU-GLU), or "gelu"
    use_attn_gate: bool = True   # Per-head sigmoid attention gate (2 * sigmoid(gate), zero-init)
    use_doc_mask: bool = True    # Strict intra-document causal masking (FlashAttention varlen)
    bos_token_id: int = 32752    # <|bos|> token ID for document boundaries
    mask_token_id: int = 32755   # <|mask|> token ID for parallel dMTP / masked infilling
    resid_type: str = "standard" # "standard", "attnres", "mhc" (Sinkhorn), or "hyperball" (Beam 2 4-stream L2-pinned)
    attnres_blocks: int = 4      # Number of depth blocks for Block AttnRes (12L / 4 = 3L/block)
    attnres_mode: str = "all"    # "all" (pre-attn + pre-mlp), "pre_attn" (50% calls), or "boundary" (block/loop boundaries only)
    attnres_window: int = 0      # ARLoop sliding-window depth attention (0 = full history, >0 = last W slabs)
    canon_layers: str = ""       # Physics of LMs 4.1 Canon layers: "" (off), "a" (pre-attn), "ac" (pre-attn + pre-mlp)
    canon_k: int = 4             # Causal depthwise conv kernel width for Canon layers
    mhc_streams: int = 4         # Number of parallel residual streams for DeepSeek mHC
    mhc_sinkhorn_iters: int = 5  # Sinkhorn-Knopp iterations for doubly-stochastic H_res
    use_branch_scale: bool = False  # Learnable per-sublayer residual scalars (pairs with MuonH uniform spheres)
    use_logit_scale: bool = False   # Learnable final logit temperature scalar (pairs with embed_row_pin)
    use_value_residual: bool = False  # ResFormer / Modded-NanoGPT v0 value residual across attention layers
    use_x0_skip: bool = False         # Learnable x = lam_r * x + lam_0 * x0 skip from token embeddings
    swa_window: int = 0               # Sliding-window attention size (>0 enables hybrid SWA; e.g. 512)
    swa_global_every: int = 4         # Keep every K-th layer global full-causal (4 = 3:1 SWA:Global)
    recur_loops: int = 1              # Huginn-style Recurrent-Depth loops over middle core blocks (1 = off)
    recur_prelude: int = 2            # Number of non-looped prelude blocks before recurrent core
    recur_coda: int = 2               # Number of non-looped coda blocks after recurrent core
    recur_spec: str = ""              # Multi-stage AttnRes looping spans, e.g. "3-10x2" or "3-6x2,11-14x2"
    recur_adaptive: bool = False      # Train with random loop depth 1..R per batch for test-time scaling
    recur_aux_weight: float = 0.0     # Pass-1 deep supervision auxiliary CE weight on looped models (>0 enables, e.g. 0.15)
    qk_log_alpha: float = 0.0         # SSMax / Inkling-2-Mini log-scaling alpha on global attn (>0 enables, e.g. 0.15)
    qk_log_floor: int = 2048          # Position floor n_floor for SSMax log(max(pos, n_floor)/n_floor)
    qk_log_all_layers: bool = False   # Also apply SSMax to SWA layers (clamped at swa_window)
    ple_path: str = ""                # Path to frozen donor PLE table (.pt) for Engram/PLE transfer
    ple_dim: int = 0                  # Donor PLE feature dim (auto-detected from ple_path if 0)
    ple_layers: str = "all"           # "all" or comma-separated layer indices (e.g. "1" or "1,5,9")
    ple_conv_k: int = 4               # Causal depthwise conv kernel inside GatedPLELayer (0 = off)
    ple_zero_init: bool = False       # Init alpha_ple=0.0 (ideal for continual pretraining on existing ckpt)
    qwen4_ple_dir: str = ""           # Local Qwen4-35B-A3B-NVFP4 dir for RAM-backed 20.5B FP8 n-gram PLE
    qwen4_ple_layer: int = 1          # Student layer index to inject Qwen4 Layer-1 PLE (default: 1)
    use_mini_engram: bool = False     # Trainable from-scratch GPU-native hashed 2/3-gram Engram table (100% reproducible)
    engram_rows: int = 262144         # Hash table slots per head (4 heads x 262144 x 64 = 67.1M sparse params)
    engram_dim: int = 256             # Total concatenated Engram feature dim across all hash heads
    engram_heads: int = 4             # Number of independent hash heads (half 2-gram, half 3-gram)
    engram_layer: int = 1             # Layer index to inject trainable Mini-Engram (default: 1)
    engram_dropout: float = 0.0       # Feature dropout on Mini-Engram lookup to prevent backbone starvation
    use_mtp: bool = False        # DeepSeek-V3 Multi-Token Prediction (predicts t+2..t+1+D during training)
    mtp_weight: float = 0.3      # Total loss weight for auxiliary MTP heads
    mtp_depth: int = 1           # Sequential MTP depth (1 = t+2 only, 2 = t+2 + t+3)
    use_dmtp: bool = False       # Parallel K-slot Masked/Diffusion MTP head (zero extra KV cache, 1-pass K-token draft)
    dmtp_k: int = 4              # Number of parallel lookahead draft slots (predicts t+2 .. t+1+K)
    dmtp_weight: float = 0.2     # Loss weight for parallel dMTP head
    dmtp_detach: bool = True     # Stop-grad h_t into backbone so dMTP never perturbs base pretrain/SFT/GRPO
    dmtp_mlp_mult: int = 2       # Compact ReLU^2 FFN expansion inside dMTP block (~16M params @ D=1280)
    use_jepa: bool = False       # Hybrid AR + LLM-JEPA latent span predictor (training only)
    jepa_weight: float = 0.2     # Loss weight for JEPA / Diffusion-JEPA objective
    jepa_span: int = 32          # Span length (tokens) for JEPA context -> target latent prediction
    jepa_mode: str = "cosine"    # "cosine", "infonce", or "diffusion" (Flow-Matching AdaLN head)
    jepa_horizons: str = "1"     # Comma-separated span horizons (e.g. "1" or "1,2,4" = +32/+64/+128 tok)
    jepa_temp: float = 0.1       # InfoNCE temperature when jepa_mode == "infonce"
    jepa_reg_weight: float = 0.0 # VICReg / LeJEPA variance+covariance anti-collapse regularizer weight
    jepa_ctx_layer: int = -1     # Context tap layer (-1 = final ln_f; 1..n_layer = tap after block k-1)
    jepa_pool: str = "mean"      # Span pooling: "mean", "attn", "salience" (target-only deviation), or "bpe_idf" (target-only rarity)
    jepa_ema_layers: int = 0     # Top-K blocks mirrored as no_grad EMA target encoder (0 = online stop-grad)
    jepa_ema_decay: float = 0.996  # EMA momentum for target encoder updates
    jepa_diff_depth: int = 3     # Depth of AdaLN-Zero Flow-Matching MLP head
    jepa_diff_samples: int = 2   # Independent (t, eps) draws per (span, horizon) pair
    use_moe: bool = False        # DeepSeek-V3 aux-loss-free fine-grained Sparse MoE MLP
    moe_num_experts: int = 8     # Number of routed experts per MoE layer
    moe_top_k: int = 2           # Active routed experts per token
    moe_expert_dim: int = 1024   # Hidden width per routed expert
    moe_shared_dim: int = 1024   # Always-active shared expert hidden width (0 = disabled)
    moe_first_layer: int = 2     # Keep first N layers dense for stable early representations
    moe_layers: str = ""         # Optional explicit comma-separated MoE layer indices (e.g. "0,1,11" Sandwich)
    use_fp8: bool = False     # Use Blackwell 1x32 MXFP8 Linear kernels during CUDA training
    use_fused_ce: bool = True # Chunked in-place Triton CE (avoids 4.3 GB fp32 logits spike)

    def to_dict(self) -> dict:
        return asdict(self)


def _make_linear(in_features: int, out_features: int, cfg: GPTConfig) -> nn.Linear:
    cls = MXFP8Linear if cfg.use_fp8 else nn.Linear
    return cls(in_features, out_features, bias=cfg.bias)


class RMSNorm(nn.Module):
    """Parameterless RMSNorm using Laminar CUDA kernel (when enabled) or PyTorch F.rms_norm."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if laminar_rmsnorm_enabled():
            return laminar_rms_norm(x, self.dim, eps=self.eps)
        return F.rms_norm(x, (self.dim,), eps=self.eps)


def _make_norm(dim: int, cfg: GPTConfig) -> nn.Module:
    if cfg.norm_type == "rmsnorm":
        return RMSNorm(dim)
    return nn.LayerNorm(dim, bias=cfg.bias)


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 100000.0,
    device: torch.device | None = None,
    use_yarn: bool = False,
    orig_seq_len: int = 2048,
    yarn_beta_fast: float = 32.0,
    yarn_beta_slow: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute half-split (GPT-NeoX / Llama) RoPE cos & sin tables: (T, 1, head_dim // 2).

    When `use_yarn=True` and `seq_len > orig_seq_len`, applies Peng et al. (2023) YaRN
    NTK-by-parts frequency interpolation (preserves high-frequency local dims, smoothly
    stretches low-frequency global dims).
    """
    dim_idx = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (base ** (dim_idx / head_dim))
    if use_yarn and seq_len > orig_seq_len:
        scale = float(seq_len) / float(orig_seq_len)
        inv_freq_interp = inv_freq / scale
        wavelengths = (2.0 * math.pi) / inv_freq
        rotations = float(orig_seq_len) / wavelengths
        ramp = ((rotations - yarn_beta_slow) / max(yarn_beta_fast - yarn_beta_slow, 1e-6)).clamp(0.0, 1.0)
        inv_freq = inv_freq_interp * (1.0 - ramp) + inv_freq * ramp
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim // 2)
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embedding to (B, T, n_head, head_dim) tensor."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos if cos.dtype == x.dtype else cos.to(dtype=x.dtype)
    s = sin if sin.dtype == x.dtype else sin.to(dtype=x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head / Grouped-Query / Multi-Head Latent causal self-attention."""

    def __init__(self, cfg: GPTConfig, layer_idx: int = 0):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.attn_type = cfg.attn_type
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        self.use_qk_norm = cfg.use_qk_norm
        self.use_value_norm = cfg.use_value_norm
        self.use_attn_gate = cfg.use_attn_gate
        # Sliding-Window Attention on non-global layers (Gemma-3 / Qwen3 3:1 hybrid)
        is_global = (cfg.swa_window <= 0) or ((layer_idx + 1) % max(cfg.swa_global_every, 1) == 0) or (layer_idx == cfg.n_layer - 1)
        self.swa_window = 0 if is_global else cfg.swa_window

        if cfg.attn_type == "mla":
            assert 0 < cfg.mla_rope_dim < self.head_dim
            self.n_kv_head = cfg.n_head
            self.kv_lora_rank = cfg.kv_lora_rank
            self.rope_dim = cfg.mla_rope_dim
            self.nope_dim = self.head_dim - self.rope_dim
            # DeepSeek-V2/V3 decoupled-RoPE MLA (MXFP8-aligned projections)
            self.w_q = _make_linear(cfg.n_embd, cfg.n_embd, cfg)
            self.w_dkv = _make_linear(cfg.n_embd, cfg.kv_lora_rank, cfg)
            self.w_ukv = _make_linear(cfg.kv_lora_rank, cfg.n_head * (self.nope_dim + self.head_dim), cfg)
            self.w_kr = nn.Linear(cfg.n_embd, self.rope_dim, bias=False)
        else:
            self.n_kv_head = cfg.n_kv_head if cfg.attn_type == "gqa" else cfg.n_head
            assert cfg.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"
            self.kv_dim = self.n_kv_head * self.head_dim
            # Single fused projection for Q, K, V: (n_embd -> n_embd + 2 * kv_dim)
            self.c_attn = _make_linear(cfg.n_embd, cfg.n_embd + 2 * self.kv_dim, cfg)

        # Optional Qwen3-Next per-head sigmoid gate (zero-init -> 2*sigmoid(0) = 1.0 identity)
        self.c_gate = nn.Linear(cfg.n_embd, cfg.n_head, bias=False) if cfg.use_attn_gate else None
        # Optional ResFormer / Modded-NanoGPT per-KV-head value residual gate (sigmoid(0) = 0.5 mix with v0)
        self.v_lambda_logit = (
            nn.Parameter(torch.zeros(self.n_kv_head, dtype=torch.float32))
            if (cfg.use_value_residual and layer_idx > 0)
            else None
        )
        # Optional SSMax / Inkling-2-Mini learnable per-head log-scaling on global (or all) layers
        self.qk_log_floor = float(max(cfg.qk_log_floor, 1))
        self.qk_log_alpha = (
            nn.Parameter(torch.full((self.n_head,), float(cfg.qk_log_alpha), dtype=torch.float32))
            if (cfg.qk_log_alpha > 0.0 and (self.swa_window <= 0 or cfg.qk_log_all_layers))
            else None
        )
        # Output projection back into the residual stream
        self.c_proj = _make_linear(cfg.n_embd, cfg.n_embd, cfg)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        return_v: bool = False,
        attn_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape

        if self.attn_type == "mla":
            # 1. MLA: compress KV into shared low-rank latent c_kv, decouple RoPE dims
            q = self.w_q(x).view(B, T, self.n_head, self.head_dim)
            q_nope, q_rope = q.split([self.nope_dim, self.rope_dim], dim=-1)

            c_kv = F.rms_norm(self.w_dkv(x), (self.kv_lora_rank,))
            ukv = self.w_ukv(c_kv).view(B, T, self.n_head, self.nope_dim + self.head_dim)
            k_nope, v = ukv.split([self.nope_dim, self.head_dim], dim=-1)

            k_rope = self.w_kr(x).view(B, T, 1, self.rope_dim)
            if cos is not None and sin is not None:
                q_rope = apply_rope(q_rope, cos, sin)
                k_rope = apply_rope(k_rope, cos, sin)
            k_rope = k_rope.expand(-1, -1, self.n_head, -1)

            q = torch.cat((q_nope, q_rope), dim=-1)
            k = torch.cat((k_nope, k_rope), dim=-1)
        else:
            # 1. MHA / GQA: fused QKV projection in (B, T, n_head, head_dim) layout
            qkv = self.c_attn(x)
            q, k, v = qkv.split([C, self.kv_dim, self.kv_dim], dim=2)
            q = q.view(B, T, self.n_head, self.head_dim)
            k = k.view(B, T, self.n_kv_head, self.head_dim)
            v = v.view(B, T, self.n_kv_head, self.head_dim)

            if cos is not None and sin is not None:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)

        # 1c. Apply QK-Norm (and optional Inkling-2-Mini Value-Norm + SSMax log-scaling) per head
        if self.use_qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        if self.qk_log_alpha is not None:
            if pos_ids is None:
                p_f = torch.arange(1, T + 1, device=q.device, dtype=torch.float32).view(1, T, 1, 1)
            else:
                p_f = (pos_ids.to(torch.float32) + 1.0).view(B, T, 1, 1)
            if self.swa_window > 0:
                p_f = p_f.clamp(max=float(self.swa_window))
            log_ratio = torch.log(p_f.clamp(min=self.qk_log_floor) / self.qk_log_floor)
            alpha_h = self.qk_log_alpha.clamp(min=0.0).view(1, 1, self.n_head, 1)
            q = q * (1.0 + alpha_h * log_ratio).to(q.dtype)
        if self.use_value_norm:
            v = F.rms_norm(v, (self.head_dim,))

        # 1d. Optional Value Residual (mix current layer V with layer-0 V)
        v_raw = v if return_v else None
        if self.v_lambda_logit is not None and v0 is not None:
            v_lam = torch.sigmoid(self.v_lambda_logit).to(v.dtype).view(1, 1, self.n_kv_head, 1)
            v = (1.0 - v_lam) * v + v_lam * v0

        # 2. Causal self-attention: custom 4D mask, Laminar TC FA2, FlashAttention varlen, or PyTorch SDPA
        drop_p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=attn_mask,
                dropout_p=drop_p,
                is_causal=False,
                enable_gqa=(self.n_kv_head != self.n_head),
            ).transpose(1, 2)
        elif cu_seqlens is not None and x.is_cuda:
            if laminar_fa2_enabled() and self.swa_window <= 0:
                y = laminar_varlen_causal_attn(q, k, v, cu_seqlens, max_seqlen=T, dropout_p=drop_p)
            else:
                y = flash_varlen_attn(
                    q, k, v, cu_seqlens, max_seqlen=T, dropout_p=drop_p, window_size=(self.swa_window if self.swa_window > 0 else -1)
                )
        elif laminar_fa2_enabled() and x.is_cuda and self.swa_window <= 0:
            y = laminar_fa2_causal_attn(q, k, v, dropout_p=drop_p)
        elif self.swa_window > 0:
            # Causal sliding-window mask fallback (used during eval / non-varlen runs)
            idx_t = torch.arange(T, device=x.device)
            dist = idx_t[:, None] - idx_t[None, :]
            swa_m = (dist >= 0) & (dist < self.swa_window)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=swa_m.view(1, 1, T, T),
                dropout_p=drop_p,
                is_causal=False,
                enable_gqa=(self.n_kv_head != self.n_head),
            ).transpose(1, 2)
        else:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None,
                dropout_p=drop_p,
                is_causal=True,
                enable_gqa=(self.n_kv_head != self.n_head),
            ).transpose(1, 2)

        # 2b. Optional per-head sigmoid gate (eliminates attention sinks)
        if self.c_gate is not None:
            gate = 2.0 * torch.sigmoid(self.c_gate(x))  # (B, T, n_head)
            y = y * gate.unsqueeze(-1)

        # 3. Reassemble all heads side-by-side: (B, T, C) and project out
        y = y.contiguous().view(B, T, C)
        y = self.resid_drop(self.c_proj(y))
        if return_v:
            assert v_raw is not None
            return y, v_raw
        return y


class MLP(nn.Module):
    """Position-wise feed-forward network (ReLU^2, Beam-2 SiTU-GLU, or GELU)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.act = cfg.mlp_act
        if cfg.mlp_act == "situglu":
            # Parameter-matched & 128-aligned gated width: 3 * D * hidden ≈ 2 * D * (4*D)
            hidden = ((int(cfg.mlp_ratio * cfg.n_embd * 2 / 3) + 127) // 128) * 128
            self.c_fc = _make_linear(cfg.n_embd, 2 * hidden, cfg)
            self.c_proj = _make_linear(hidden, cfg.n_embd, cfg)
        else:
            hidden = cfg.mlp_ratio * cfg.n_embd
            self.c_fc = _make_linear(cfg.n_embd, hidden, cfg)
            self.c_proj = _make_linear(hidden, cfg.n_embd, cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act == "relu2":
            x = fused_relu2_mlp(x, self.c_fc, self.c_proj)
        elif self.act == "situglu":
            gate, up = self.c_fc(x).chunk(2, dim=-1)
            # Beam-2 SiTU-GLU: SiLU(gate) * (alpha * tanh(up / alpha)), alpha=20.0
            x = self.c_proj(F.silu(gate) * (20.0 * torch.tanh(up * 0.05)))
        else:
            x = self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))
        x = self.dropout(x)
        return x


class MoEMLP(nn.Module):
    """
    DeepSeek-V3 Fine-Grained Sparse MoE MLP:
      - Always-active shared expert (MXFP8 + fused ReLU^2)
      - Sigmoid-gated top-K routed experts via native torch._grouped_mm (BF16 on CUDA)
      - Auxiliary-loss-free dynamic router bias balancing (updated outside backprop)
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_embd = cfg.n_embd
        self.n_experts = cfg.moe_num_experts
        self.top_k = cfg.moe_top_k
        self.expert_dim = cfg.moe_expert_dim
        self.shared_dim = cfg.moe_shared_dim

        self.router = nn.Linear(cfg.n_embd, self.n_experts, bias=False)
        self.w1_r = nn.Parameter(torch.empty(self.n_experts, cfg.n_embd, self.expert_dim))
        self.w2_r = nn.Parameter(torch.empty(self.n_experts, self.expert_dim, cfg.n_embd))
        if self.shared_dim > 0:
            self.c_fc_s = _make_linear(cfg.n_embd, self.shared_dim, cfg)
            self.c_proj_s = _make_linear(self.shared_dim, cfg.n_embd, cfg)
        else:
            self.c_fc_s = None
            self.c_proj_s = None
        self.register_buffer("expert_bias", torch.zeros(self.n_experts, dtype=torch.float32))
        self.register_buffer("last_counts", torch.zeros(self.n_experts, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x_flat = x.reshape(B * T, C)
        y_shared = fused_relu2_mlp(x_flat, self.c_fc_s, self.c_proj_s) if self.c_fc_s is not None else None

        probs = torch.sigmoid(self.router(x_flat).float())
        sel_scores = probs + self.expert_bias
        _, top_idx = torch.topk(sel_scores, self.top_k, dim=-1)
        top_w = probs.gather(-1, top_idx)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-6)

        if x.is_cuda and hasattr(torch, "_grouped_mm"):
            x_bf16 = x_flat.to(torch.bfloat16)
            N = x_bf16.size(0)
            flat_e = top_idx.reshape(-1)
            order = torch.argsort(flat_e, stable=False)
            tok_idx = (order // self.top_k).to(torch.int32)
            inv_order = torch.empty_like(order)
            inv_order.scatter_(0, order, torch.arange(N * self.top_k, device=x.device, dtype=order.dtype))
            inv_order_2d = inv_order.view(N, self.top_k).to(torch.int32)
            counts = torch.bincount(flat_e, minlength=self.n_experts)
            if self.training:
                self.last_counts.detach().copy_(counts.detach().float())
            offs = counts.cumsum(0, dtype=torch.int32)

            x_sorted = laminar_moe_permute(x_bf16, tok_idx, inv_order_2d)
            z = torch._grouped_mm(x_sorted, self.w1_r.to(torch.bfloat16), offs=offs, out_dtype=torch.bfloat16)
            h = laminar_relu2(z)
            y_sorted = torch._grouped_mm(h, self.w2_r.to(torch.bfloat16), offs=offs, out_dtype=torch.bfloat16)

            y_sh_bf16 = y_shared.to(torch.bfloat16) if y_shared is not None else None
            out = laminar_moe_combine(y_sorted, top_w, inv_order_2d, y_sh_bf16).to(x.dtype)
            return out.view(B, T, C)
        else:
            # Clean CPU / fallback path for portable eval
            y_routed = torch.zeros_like(x_flat)
            for e in range(self.n_experts):
                mask = top_idx == e  # (N, K)
                if not mask.any():
                    continue
                tok_pos, slot = mask.nonzero(as_tuple=True)
                w_e = top_w[tok_pos, slot].to(x.dtype).unsqueeze(-1)
                h_e = F.relu(x_flat[tok_pos] @ self.w1_r[e].to(x.dtype)).square()
                y_e = h_e @ self.w2_r[e].to(x.dtype)
                y_routed.index_add_(0, tok_pos, y_e * w_e)

        out = y_routed if y_shared is None else (y_shared + y_routed)
        return out.view(B, T, C)


class AdaLNFlowBlock(nn.Module):
    """MAR / DiT-style residual AdaLN-Zero MLP block for continuous latent Flow Matching."""

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        self.dim = dim
        self.ada = nn.Linear(dim, 3 * dim, bias=True)
        self.fc1 = nn.Linear(dim, hidden_mult * dim, bias=False)
        self.fc2 = nn.Linear(hidden_mult * dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(F.silu(cond)).chunk(3, dim=-1)
        h = F.rms_norm(x, (self.dim,)) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + gate * h


class DiffJEPAPredictor(nn.Module):
    """
    Continuous Flow-Matching (Rectified Flow) Diffusion Head on top of JEPA span latents.
    Models the full multimodal distribution p(z_{k+h} | z_c, h) by denoising Gaussian noise
    eps ~ N(0, I) along z_t = (1 - t) * eps + t * z_target with logit-normal timesteps.
    """

    def __init__(self, dim: int, num_horizons: int = 3, depth: int = 3, time_dim: int = 256):
        super().__init__()
        self.dim = dim
        self.horizon_emb = nn.Embedding(num_horizons, dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
        )
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.blocks = nn.ModuleList([AdaLNFlowBlock(dim, hidden_mult=2) for _ in range(depth)])
        self.out_proj = nn.Linear(dim, dim, bias=False)
        half = time_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("time_freqs", freqs, persistent=False)

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float() * self.time_freqs
        emb = torch.cat((args.sin(), args.cos()), dim=-1)
        return self.time_mlp(emb.to(self.time_mlp[0].weight.dtype))

    def flow_matching_loss(
        self,
        z_c: torch.Tensor,
        z_t: torch.Tensor,
        horizon_idx: int,
        valid: torch.Tensor | None = None,
        num_samples: int = 2,
    ) -> torch.Tensor:
        # Standardize target to zero-mean unit-variance per vector to match eps ~ N(0, I)
        z_target = F.layer_norm(z_t.float(), (self.dim,))
        c_base = F.rms_norm(z_c, (self.dim,)) + self.horizon_emb.weight[horizon_idx]

        if num_samples > 1:
            z_target = z_target.unsqueeze(0).expand(num_samples, -1, -1, -1)
            c_base = c_base.unsqueeze(0).expand(num_samples, -1, -1, -1)

        eps = torch.randn_like(z_target)
        t = torch.sigmoid(torch.randn((*z_target.shape[:-1], 1), device=z_target.device, dtype=torch.float32))
        z_noisy = (1.0 - t) * eps + t * z_target
        v_target = z_target - eps

        cond = c_base + self._time_embed(t).to(c_base.dtype)
        h = self.in_proj(z_noisy.to(c_base.dtype)) + cond
        for blk in self.blocks:
            h = blk(h, cond)
        v_pred = self.out_proj(F.rms_norm(h, (self.dim,))).float()

        mse = (v_pred - v_target).square().mean(dim=-1)
        if num_samples > 1:
            mse = mse.mean(dim=0)
        if valid is not None:
            return (mse * valid).sum() / valid.sum().clamp_min(1.0)
        return mse.mean()


class ParallelDMTPHead(nn.Module):
    """
    Parallel K-slot Masked/Diffusion Multi-Token Prediction (dMTP) drafter:
      - Zero extra KV cache: K slots attend bidirectionally across the K draft positions (K x K)
        at each anchor step t, drafting K future tokens in ONE parallel forward pass.
      - Shares wte & lm_head with the base GPT (~16M params @ D=1280, ~3.5% overhead).
      - Supports pretrain fused-CE loss, SFT/post-hoc KL distillation, and 1-pass `draft_k()`.
    """

    def __init__(self, dim: int, n_head: int, k: int = 4, mlp_mult: int = 2):
        super().__init__()
        self.dim = dim
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.k = k

        self.anchor_proj = nn.Linear(2 * dim, dim, bias=False)
        self.slot_emb = nn.Embedding(k, dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        hidden = mlp_mult * dim
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward_slots(
        self,
        h_anchor: torch.Tensor,
        emb_next: torch.Tensor,
        mask_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute K parallel draft hidden states `(..., K, D)` from anchor hidden `h_anchor` `(..., D)`
        and sampled next-token embedding `emb_next` `(..., D)`.
        """
        orig_shape = h_anchor.shape[:-1]
        D = self.dim
        K = self.k
        w_dt = self.anchor_proj.weight.dtype
        if h_anchor.dtype != w_dt:
            h_anchor = h_anchor.to(w_dt)
        if emb_next.dtype != w_dt:
            emb_next = emb_next.to(w_dt)
        a = self.anchor_proj(
            torch.cat((F.rms_norm(h_anchor, (D,)), F.rms_norm(emb_next, (D,))), dim=-1)
        )  # (..., D)
        N = a.numel() // D
        a_flat = a.reshape(N, 1, D)

        # Slot 0 is anchored directly on (h_t, y_t); slots 1..K-1 receive <|mask|> embedding + slot_emb
        slots = a_flat + self.slot_emb.weight.to(a.dtype).view(1, K, D)
        if K > 1:
            mask_vec = mask_emb.to(a.dtype).view(1, 1, D)
            slot_mask = torch.zeros((1, K, 1), device=a.device, dtype=a.dtype)
            slot_mask[:, 1:, :] = 1.0
            slots = slots + slot_mask * mask_vec

        # Bidirectional K x K self-attention across parallel draft slots (coherence across drafted span)
        h_norm = F.rms_norm(slots, (D,))
        qkv = self.qkv(h_norm).view(N, K, 3, self.n_head, self.head_dim)
        q, k_t, v = qkv.unbind(dim=2)
        q = F.rms_norm(q.transpose(1, 2), (self.head_dim,))
        k_t = F.rms_norm(k_t.transpose(1, 2), (self.head_dim,))
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k_t, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(N, K, D)
        slots = slots + self.o_proj(y)

        # Compact ReLU^2 FFN + final RMSNorm
        h2 = F.rms_norm(slots, (D,))
        slots = slots + self.fc2(F.relu(self.fc1(h2)).square())
        out = F.rms_norm(slots, (D,))
        return out.view(*orig_shape, K, D)

    @torch.no_grad()
    def draft_k(
        self,
        h_last: torch.Tensor,
        tok_last: torch.Tensor,
        wte: nn.Embedding,
        lm_head_weight: torch.Tensor,
        mask_token_id: int,
        logit_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-pass parallel drafting for inference:
          - `h_last`: `(B, D)` backbone `ln_f` hidden state at current position t
          - `tok_last`: `(B,)` sampled token y_t (token at t+1)
        Returns `(draft_tokens (B, K), draft_logits (B, K, V))`.
        """
        emb_next = wte(tok_last).to(h_last.dtype)
        mask_emb = wte.weight[mask_token_id].to(h_last.dtype)
        slot_h = self.forward_slots(h_last, emb_next, mask_emb)  # (B, K, D)
        if logit_scale is not None:
            slot_h = slot_h * logit_scale.to(slot_h.dtype)
        logits = F.linear(slot_h, lm_head_weight.to(slot_h.dtype))
        return logits.argmax(dim=-1), logits

    def compute_loss(
        self,
        h_backbone: torch.Tensor,
        targets: torch.Tensor,
        wte: nn.Embedding,
        lm_head_weight: torch.Tensor,
        mask_token_id: int,
        bos_token_id: int = 32752,
        use_doc_mask: bool = True,
        detach_backbone: bool = True,
        logit_scale: Optional[torch.Tensor] = None,
        use_fused_ce: bool = True,
        use_fp8: bool = False,
        base_logits: Optional[torch.Tensor] = None,
        kl_alpha: float = 0.0,
        horizon_decay: float = 0.85,
    ) -> Optional[torch.Tensor]:
        """
        Compute K-horizon parallel dMTP loss over sequence `(B, T)`:
          - Given `h_t` and `y_t = targets[:, t]`, slot k in `0..K-1` predicts `targets[:, t + 1 + k]`.
          - Masks out `-100` (SFT prompt tokens) and cross-document `<|bos|>` boundaries.
          - When `base_logits` and `kl_alpha > 0` are supplied (SFT / post-hoc distillation),
            blends `(1 - kl_alpha) * CE + kl_alpha * KL(p_base || p_dmtp)`.
        """
        B, T, D = h_backbone.shape
        K = self.k
        if T <= K + 1:
            return None
        T_eff = T - K
        h_src = h_backbone[:, :T_eff, :].detach() if detach_backbone else h_backbone[:, :T_eff, :]
        y_anchor = targets[:, :T_eff]
        valid_anchor = y_anchor != -100
        if not valid_anchor.any():
            return None

        emb_next = wte(y_anchor.clamp(min=0)).to(h_src.dtype)
        mask_emb = wte.weight[mask_token_id].to(h_src.dtype)
        slot_h = self.forward_slots(h_src, emb_next, mask_emb)  # (B, T_eff, K, D)
        if logit_scale is not None:
            slot_h = slot_h * logit_scale.to(slot_h.dtype)

        # Precompute cumulative <|bos|> count to mask predictions crossing document boundaries
        bos_cum = None
        if use_doc_mask:
            bos_cum = targets.eq(bos_token_id).int().cumsum(dim=1)

        total_loss = h_src.new_zeros((), dtype=torch.float32)
        w_sum = 0.0
        for k_idx in range(K):
            shift = k_idx + 1
            tgt_k = targets[:, shift : shift + T_eff].clone()
            mask_bad = (~valid_anchor) | (tgt_k == -100)
            if bos_cum is not None:
                mask_bad = mask_bad | (bos_cum[:, shift : shift + T_eff] != bos_cum[:, :T_eff])
            if mask_bad.all():
                continue
            tgt_k = tgt_k.masked_fill(mask_bad, -100)
            hk = slot_h[:, :, k_idx, :]  # (B, T_eff, D)

            if base_logits is not None and kl_alpha > 0.0:
                # Online KL distillation + ground-truth CE (used in SFT / frozen-base dMTP training)
                valid_mask = tgt_k != -100
                hk_v = hk[valid_mask]
                t_v = tgt_k[valid_mask]
                draft_logits_v = F.linear(hk_v, lm_head_weight.to(hk_v.dtype)).float()
                ce_k = F.cross_entropy(draft_logits_v, t_v)
                with torch.no_grad():
                    tea_logits_v = base_logits[:, shift : shift + T_eff, :][valid_mask].float()
                    tea_logp = F.log_softmax(tea_logits_v, dim=-1)
                    tea_p = tea_logp.exp()
                stu_logp = F.log_softmax(draft_logits_v, dim=-1)
                kl_k = F.kl_div(stu_logp, tea_p, reduction="batchmean")
                loss_k = (1.0 - kl_alpha) * ce_k + kl_alpha * kl_k
            elif use_fused_ce:
                loss_k = fused_linear_cross_entropy(
                    hk,
                    lm_head_weight,
                    tgt_k,
                    reduction="mean",
                    use_fp8=use_fp8,
                ).float()
            else:
                logits_k = F.linear(hk, lm_head_weight.to(hk.dtype))
                loss_k = F.cross_entropy(logits_k.float().view(-1, logits_k.size(-1)), tgt_k.view(-1), ignore_index=-100)

            w_k = horizon_decay**k_idx
            total_loss = total_loss + w_k * loss_k
            w_sum += w_k

        if w_sum <= 0.0:
            return None
        return total_loss / w_sum


class CausalCanon1D(nn.Module):
    """Physics of LMs 4.1 Canon layer: zero-transpose causal residual depthwise Conv1d(k)."""

    def __init__(self, dim: int, k: int = 4):
        super().__init__()
        self.k = max(1, int(k))
        self.weight = nn.Parameter(torch.zeros(self.k, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype)
        out = x + x * w[0]
        T = x.size(1)
        for d in range(1, self.k):
            if T > d:
                shifted = F.pad(x[:, :-d, :], (0, 0, d, 0))
                out = out + shifted * w[d]
        return out


class BlockAttnResMixer(nn.Module):
    """Depth-wise softmax attention over cached block summaries (V_hist, K_hist) + running partial sum."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        v_hist: torch.Tensor,
        k_hist: torch.Tensor | None = None,
        partial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if partial is None and v_hist.size(0) == 1:
            return v_hist[0]
        if (
            v_hist.is_cuda
            and v_hist.dtype == torch.bfloat16
            and (v_hist.size(0) + (1 if partial is not None else 0)) <= 10
            and self.dim <= 1024
            and (self.dim % 8 == 0)
        ):
            return laminar_block_attnres(v_hist, partial, self.query)
        q = self.query.to(v_hist.dtype)
        kh = k_hist if k_hist is not None else F.rms_norm(v_hist, (self.dim,), eps=1e-6)
        logits_h = torch.matmul(kh, q)  # (S, B, T)
        if partial is None:
            w = F.softmax(logits_h.float(), dim=0).to(v_hist.dtype)
            return (w.unsqueeze(-1) * v_hist).sum(dim=0)
        logit_p = torch.matmul(F.rms_norm(partial, (self.dim,), eps=1e-6), q).unsqueeze(0)
        w = F.softmax(torch.cat((logits_h, logit_p), dim=0).float(), dim=0).to(v_hist.dtype)
        return (w[:-1].unsqueeze(-1) * v_hist).sum(dim=0) + w[-1].unsqueeze(-1) * partial


class MHCSublayerWrapper(nn.Module):
    """
    DeepSeek Manifold-Constrained Hyper-Connections (mHC) around one sub-layer.
    Maintains n parallel residual streams (B, T, n, D) mixed via Sinkhorn-Knopp
    doubly-stochastic H_res matrices for guaranteed bounded signal norms.
    """

    def __init__(self, dim: int, n_streams: int = 4, sinkhorn_iters: int = 5):
        super().__init__()
        self.dim = dim
        self.n = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.phi = nn.Linear(dim, n_streams + n_streams + n_streams * n_streams, bias=False)
        nn.init.zeros_(self.phi.weight)
        # Initialize near identity: uniform pre-read, unit post-write, diagonal H_res
        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        eye = torch.eye(n_streams)
        self.b_res = nn.Parameter(3.0 * eye - 1.0 * (1.0 - eye))

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        # Doubly-stochastic projection in fp32 for clean numerical stability
        M = torch.exp(logits.float().clamp(-10.0, 10.0))
        for _ in range(self.sinkhorn_iters):
            M = M / M.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            M = M / M.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        return M

    def pre_mix(self, x_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (sublayer_input (B, T, D), H_res (B, T, n, n), H_post (B, T, n))."""
        u = laminar_mhc_mean_rmsnorm(x_streams)
        raw = self.phi(u)
        return laminar_mhc_pre_mix(x_streams, raw, self.b_pre, self.b_post, self.b_res, self.sinkhorn_iters)

    @staticmethod
    def post_mix(x_streams: torch.Tensor, y: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor) -> torch.Tensor:
        return laminar_mhc_post_mix(x_streams, y, h_res, h_post)


class HyperballResidualWrapper(nn.Module):
    """
    Beam-2 L2 norm-pinned spherical residual (nGPT / mHC x nGPT, zero Sinkhorn iterations).

    - When n_streams == 1: fast single-stream spherical update
      x' = RMSNorm(x + step * RMSNorm(y)) with zero extra memory/einsum overhead.
    - When n_streams > 1: maintains n parallel unit-RMS streams (B, T, n, D), rotates
      streams via exact Cayley-orthogonal Q = (I - A)(I + A)^{-1}, steps along RMSNorm(y),
      and retracts each stream onto the unit-RMS sphere.
    """

    def __init__(self, dim: int, n_streams: int = 4, init_step: float = 0.15):
        super().__init__()
        self.dim = dim
        self.n = n_streams
        self.w_step = nn.Parameter(torch.full((n_streams,), init_step))
        if n_streams > 1:
            self.w_pre = nn.Parameter(torch.zeros(n_streams))
            self.skew_raw = nn.Parameter(torch.zeros(n_streams, n_streams))
            self.register_buffer("eye_n", torch.eye(n_streams, dtype=torch.float32), persistent=False)
        else:
            self.w_pre = None
            self.skew_raw = None

    def pre_mix(self, x_streams: torch.Tensor) -> torch.Tensor:
        if self.n == 1:
            return x_streams
        h_pre = F.softmax(self.w_pre.float(), dim=-1).to(x_streams.dtype)
        return torch.einsum("n,btnd->btd", h_pre, x_streams)

    def post_mix(self, x_streams: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_hat = F.rms_norm(y, (self.dim,))
        if self.n == 1:
            step = self.w_step.to(x_streams.dtype).view(1, 1, 1)
            return F.rms_norm(x_streams + step * y_hat, (self.dim,))
        # Exact n x n Cayley orthogonal rotation in FP32 (guaranteed ||Q||_2 = 1)
        s = self.skew_raw.float()
        A = 0.5 * (s - s.t())
        Q = torch.linalg.solve(self.eye_n + A, self.eye_n - A).to(x_streams.dtype)
        rot = torch.einsum("nm,btmd->btnd", Q, x_streams)
        step = self.w_step.to(x_streams.dtype).view(1, 1, self.n, 1)
        return F.rms_norm(rot + step * y_hat.unsqueeze(-2), (self.dim,))


class Block(nn.Module):
    """One Pre-Norm Transformer block: Attention/DeltaNet mixer + MLP/MoE sub-layer with residual skips."""

    def __init__(self, cfg: GPTConfig, mixer_kind: str = "A", layer_idx: int = 0):
        super().__init__()
        self.resid_type = cfg.resid_type
        self.mixer_kind = mixer_kind
        self.ln_1 = _make_norm(cfg.n_embd, cfg)
        if mixer_kind == "D":
            self.attn = GatedDeltaNetLayer(cfg.n_embd, cfg.n_head, use_fp8=cfg.use_fp8, bias=cfg.bias)
        elif mixer_kind == "K":
            self.attn = KimiDeltaAttentionLayer(cfg.n_embd, cfg.n_head, use_fp8=cfg.use_fp8, bias=cfg.bias)
        else:
            self.attn = CausalSelfAttention(cfg, layer_idx=layer_idx)
        self.ln_2 = _make_norm(cfg.n_embd, cfg)
        if cfg.use_moe:
            if cfg.moe_layers.strip():
                moe_set = {int(s.strip()) for s in cfg.moe_layers.split(",") if s.strip()}
                use_moe_here = layer_idx in moe_set
            else:
                use_moe_here = layer_idx >= cfg.moe_first_layer
        else:
            use_moe_here = False
        self.mlp = MoEMLP(cfg) if use_moe_here else MLP(cfg)
        if cfg.resid_type == "attnres":
            self.attnres_1 = BlockAttnResMixer(cfg.n_embd)
            self.attnres_2 = BlockAttnResMixer(cfg.n_embd)
        elif cfg.resid_type == "mhc":
            self.mhc_1 = MHCSublayerWrapper(cfg.n_embd, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
            self.mhc_2 = MHCSublayerWrapper(cfg.n_embd, cfg.mhc_streams, cfg.mhc_sinkhorn_iters)
        elif cfg.resid_type == "hyperball":
            self.hb_1 = HyperballResidualWrapper(cfg.n_embd, cfg.mhc_streams)
            self.hb_2 = HyperballResidualWrapper(cfg.n_embd, cfg.mhc_streams)
        if cfg.use_branch_scale:
            init_alpha = 1.0 / math.sqrt(2.0 * cfg.n_layer)
            self.alpha_attn = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))
            self.alpha_mlp = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))
        else:
            self.alpha_attn = None
            self.alpha_mlp = None
        if cfg.use_x0_skip and layer_idx > 0:
            self.x0_lambda_r = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.x0_lambda_0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.x0_lambda_r = None
            self.x0_lambda_0 = None
        canon_spec = cfg.canon_layers.lower().strip()
        self.canon_a = CausalCanon1D(cfg.n_embd, cfg.canon_k) if "a" in canon_spec else None
        self.canon_c = CausalCanon1D(cfg.n_embd, cfg.canon_k) if "c" in canon_spec else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        return_v: bool = False,
        attn_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
        x0_lam_r: torch.Tensor | None = None,
        x0_lam_0: torch.Tensor | None = None,
        a_attn_ovr: torch.Tensor | None = None,
        a_mlp_ovr: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.resid_type == "mhc":
            x_in, h_res, h_post = self.mhc_1.pre_mix(x)
            v_out = None
            if return_v and self.mixer_kind not in ("D", "K"):
                y, v_out = self.attn(
                    self.ln_1(x_in), cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                )
            else:
                y = self.attn(self.ln_1(x_in), cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids)
            if self.alpha_attn is not None:
                y = self.alpha_attn.to(y.dtype) * y
            x = self.mhc_1.post_mix(x, y, h_res, h_post)

            x_in, h_res, h_post = self.mhc_2.pre_mix(x)
            y = self.mlp(self.ln_2(x_in))
            if self.alpha_mlp is not None:
                y = self.alpha_mlp.to(y.dtype) * y
            x = self.mhc_2.post_mix(x, y, h_res, h_post)
            if return_v:
                assert v_out is not None
                return x, v_out
            return x
        if self.resid_type == "hyperball":
            x_in = self.hb_1.pre_mix(x)
            y = self.attn(self.ln_1(x_in), cos=cos, sin=sin, cu_seqlens=cu_seqlens)
            x = self.hb_1.post_mix(x, y)

            x_in = self.hb_2.pre_mix(x)
            y = self.mlp(self.ln_2(x_in))
            x = self.hb_2.post_mix(x, y)
            return x

        lam_r = x0_lam_r if x0_lam_r is not None else self.x0_lambda_r
        lam_0 = x0_lam_0 if x0_lam_0 is not None else self.x0_lambda_0
        if lam_r is not None and x0 is not None:
            x = lam_r.to(x.dtype) * x + lam_0.to(x.dtype) * x0

        h_attn_in = self.ln_1(x)
        if self.canon_a is not None:
            h_attn_in = self.canon_a(h_attn_in)
        v_out = None
        if self.mixer_kind in ("D", "K"):
            attn_out = self.attn(h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens)
        elif return_v:
            attn_out, v_out = self.attn(
                h_attn_in,
                cos=cos,
                sin=sin,
                cu_seqlens=cu_seqlens,
                v0=v0,
                return_v=True,
                attn_mask=attn_mask,
                pos_ids=pos_ids,
            )
        else:
            attn_out = self.attn(
                h_attn_in,
                cos=cos,
                sin=sin,
                cu_seqlens=cu_seqlens,
                v0=v0,
                return_v=False,
                attn_mask=attn_mask,
                pos_ids=pos_ids,
            )

        a_a = a_attn_ovr if a_attn_ovr is not None else self.alpha_attn
        a_m = a_mlp_ovr if a_mlp_ovr is not None else self.alpha_mlp
        if a_a is not None:
            x = x + a_a.to(x.dtype) * attn_out
            h_mlp_in = self.ln_2(x)
            if self.canon_c is not None:
                h_mlp_in = self.canon_c(h_mlp_in)
            x = x + a_m.to(x.dtype) * self.mlp(h_mlp_in)
        else:
            x = x + attn_out
            h_mlp_in = self.ln_2(x)
            if self.canon_c is not None:
                h_mlp_in = self.canon_c(h_mlp_in)
            x = x + self.mlp(h_mlp_in)
        if return_v:
            assert v_out is not None
            return x, v_out
        return x


class GatedPLELayer(nn.Module):
    """Engram / Gemma-4 style context-gated injection of a frozen donor PLE vector.

    Given contextualized residual x (B, T, D) and frozen donor PLE e (B, T, D_ple):
        alpha = sigmoid( dot(RMSNorm(x), RMSNorm(W_K(e))) / sqrt(D) )
        v     = alpha * W_V(e)
        v     = v + SiLU(CausalDepthwiseConv1d(RMSNorm(v)))   # optional local n-gram mixing
        out   = x + alpha_ple * v
    """

    def __init__(self, ple_dim: int, n_embd: int, conv_k: int = 4, init_alpha: float = 0.1):
        super().__init__()
        self.ple_dim = ple_dim
        self.n_embd = n_embd
        self.conv_k = conv_k
        self.w_k = nn.Linear(ple_dim, n_embd, bias=False)
        self.w_v = nn.Linear(ple_dim, n_embd, bias=False)
        self.conv1d = (
            nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, bias=False)
            if conv_k > 1
            else None
        )
        self.alpha_ple = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        e_in = e.to(dtype=x.dtype)
        wk_e = self.w_k(e_in)
        wv_e = self.w_v(e_in)
        w_conv = self.conv1d.weight if self.conv1d is not None else None
        return laminar_gated_ple_forward(x, wk_e, wv_e, w_conv, self.alpha_ple)


class MiniEngramLayer(nn.Module):
    """DeepSeek-V4.1 / Qwen4-inspired trainable from-scratch GPU-native hashed n-gram memory.

    100% self-contained & reproducible (zero external donor tables):
      - Hashes local 2-grams (first H//2 heads) and 3-grams (remaining heads) with distinct
        64-bit odd multiplicative primes, strictly respecting <|bos|> document boundaries.
      - Performs ONE fused GPU embedding gather across all H disjoint head tables into
        (B, T, engram_dim), then injects via context-gated GatedPLELayer + causal depthwise conv.
    """

    # Distinct 64-bit odd multipliers for up to 8 hash heads (zero power-of-2 aliasing)
    _M0 = (
        6364136223846793005,
        2862933555777941757,
        3202034522624059733,
        3935559000370003845,
        7046029254386353131,
        11400714819323198485 & 0x7FFFFFFFFFFFFFFF,
        1442695040888963407,
        2685821657736338717,
    )
    _M1 = (
        1442695040888963407,
        3037000493,
        6364136223846793005,
        2862933555777941757,
        3935559000370003845,
        3202034522624059733,
        7046029254386353131,
        1013904223,
    )
    _M2 = (
        2685821657736338717,
        7046029254386353131,
        1442695040888963407,
        6364136223846793005,
        2862933555777941757,
        3935559000370003845,
        3202034522624059733,
        1664525,
    )

    def __init__(
        self,
        n_embd: int,
        rows_per_head: int = 262144,
        engram_dim: int = 256,
        n_heads: int = 4,
        conv_k: int = 4,
        init_alpha: float = 0.15,
        engram_dropout: float = 0.0,
    ):
        super().__init__()
        assert engram_dim % n_heads == 0, f"engram_dim ({engram_dim}) must be divisible by engram_heads ({n_heads})"
        assert 1 <= n_heads <= len(self._M0), f"engram_heads must be in 1..{len(self._M0)}"
        self.rows_per_head = rows_per_head
        self.engram_dim = engram_dim
        self.n_heads = n_heads
        self.head_dim = engram_dim // n_heads
        self.n_bigram_heads = max(1, n_heads // 2)
        self.engram_dropout = float(engram_dropout)
        # Named `engram_table` so optim.py automatically routes it to AdamW embed_params (excluded from MuonH)
        self.engram_table = nn.Embedding(rows_per_head * n_heads, self.head_dim)
        self.adapter = GatedPLELayer(engram_dim, n_embd, conv_k=conv_k, init_alpha=init_alpha)

        m0 = torch.tensor(self._M0[:n_heads], dtype=torch.int64)
        m1 = torch.tensor(self._M1[:n_heads], dtype=torch.int64)
        m2 = torch.tensor(self._M2[:n_heads], dtype=torch.int64)
        # Zero out M2 for bigram heads so all H heads compute in one vectorized op!
        m2[: self.n_bigram_heads] = 0
        offsets = torch.arange(n_heads, dtype=torch.int64) * rows_per_head
        self.register_buffer("m0", m0.view(1, 1, n_heads), persistent=False)
        self.register_buffer("m1", m1.view(1, 1, n_heads), persistent=False)
        self.register_buffer("m2", m2.view(1, 1, n_heads), persistent=False)
        self.register_buffer("head_offsets", offsets.view(1, 1, n_heads), persistent=False)

    def forward(self, x: torch.Tensor, idx: torch.Tensor, bos_token_id: int) -> torch.Tensor:
        B, T = idx.shape
        t0 = idx
        t1 = F.pad(idx[:, :-1], (1, 0), value=bos_token_id) if T > 1 else torch.full_like(t0, bos_token_id)
        t2 = F.pad(idx[:, :-2], (2, 0), value=bos_token_id) if T > 2 else torch.full_like(t0, bos_token_id)
        is_bos0 = t0.eq(bos_token_id)
        is_bos1 = t1.eq(bos_token_id) | is_bos0
        bos_val = torch.full_like(t0, bos_token_id)
        t1 = torch.where(is_bos0, bos_val, t1)
        t2 = torch.where(is_bos1, bos_val, t2)

        # Vectorized multi-head 2-gram + 3-gram hash -> single fused gather (B, T, H, head_dim)
        h = (t0.unsqueeze(-1) * self.m0) ^ (t1.unsqueeze(-1) * self.m1) ^ (t2.unsqueeze(-1) * self.m2)
        slots = (h & 0x7FFFFFFFFFFFFFFF) % self.rows_per_head + self.head_offsets
        e = self.engram_table(slots).reshape(B, T, self.engram_dim)
        if self.engram_dropout > 0.0 and self.training:
            e = F.dropout(e, p=self.engram_dropout, training=True)
        return self.adapter(x, e)


class GPT(nn.Module):
    """Vanilla GPT-2 language model."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = None if cfg.use_rope else nn.Embedding(cfg.seq_len, cfg.n_embd)
        if cfg.use_rope:
            rope_dim = cfg.mla_rope_dim if cfg.attn_type == "mla" else (cfg.n_embd // cfg.n_head)
            cos, sin = precompute_rope_cache(
                cfg.seq_len,
                rope_dim,
                base=cfg.rope_base,
                use_yarn=cfg.rope_yarn,
                orig_seq_len=cfg.rope_orig_seq_len,
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None
        self.drop = nn.Dropout(cfg.dropout)
        pat = cfg.layer_pattern or "A"
        self.blocks = nn.ModuleList(
            [Block(cfg, mixer_kind=pat[i % len(pat)], layer_idx=i) for i in range(cfg.n_layer)]
        )
        # Optional Huginn-style Recurrent-Depth Looped Core parameters (0 params when recur_loops == 1)
        if cfg.recur_loops > 1:
            assert cfg.recur_prelude + cfg.recur_coda < cfg.n_layer, "Need >=1 core block for recur_loops > 1"
            self.recur_loop_emb = nn.Embedding(cfg.recur_loops, cfg.n_embd)
            self.recur_adapter = nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False)
        else:
            self.recur_loop_emb = None
            self.recur_adapter = None

        # Optional Frozen Donor Per-Layer Embedding (PLE / Engram transfer)
        self._ple_layer_to_slot: dict[int, int] = {}
        if cfg.ple_path:
            ple_blob = torch.load(cfg.ple_path, map_location="cpu", weights_only=True)
            ple_w = ple_blob["weight"]  # [V, L_src, D_ple] or [V, D_ple]
            if ple_w.ndim == 2:
                ple_w = ple_w.unsqueeze(1)
            assert ple_w.shape[0] == cfg.vocab_size, (
                f"PLE vocab mismatch: table has {ple_w.shape[0]} vs model {cfg.vocab_size}"
            )
            l_src, d_ple = int(ple_w.shape[1]), int(ple_w.shape[2])
            cfg.ple_dim = d_ple
            if cfg.ple_layers.strip().lower() == "all":
                active_layers = list(range(cfg.n_layer))
            else:
                active_layers = sorted(
                    {int(x.strip()) for x in cfg.ple_layers.split(",") if x.strip() and 0 <= int(x.strip()) < cfg.n_layer}
                )
            if len(active_layers) == 1:
                src_indices = [min(l_src - 1, max(0, l_src // 4))]
            else:
                src_indices = [
                    int(round(j * (l_src - 1) / max(1, len(active_layers) - 1)))
                    for j in range(len(active_layers))
                ]
            selected = ple_w[:, src_indices, :].to(torch.bfloat16).contiguous()
            self.register_buffer("ple_table", selected, persistent=False)
            init_a = 0.0 if cfg.ple_zero_init else (0.25 / math.sqrt(max(1, len(active_layers))))
            self.ple_adapters = nn.ModuleDict(
                {
                    str(li): GatedPLELayer(d_ple, cfg.n_embd, conv_k=cfg.ple_conv_k, init_alpha=init_a)
                    for li in active_layers
                }
            )
            self._ple_layer_to_slot = {li: slot for slot, li in enumerate(active_layers)}
        else:
            self.register_buffer("ple_table", None, persistent=False)
            self.ple_adapters = None

        # Optional RAM-resident Qwen4-35B-A3B 20.5B FP8 2/3-gram PLE (single early layer, zero VRAM table!)
        if cfg.qwen4_ple_dir:
            from ple.qwen4_ple import Qwen4FP8PLEProvider

            self._qwen4_ple = Qwen4FP8PLEProvider.get(cfg.qwen4_ple_dir)
            init_a = 0.0 if cfg.ple_zero_init else 0.15
            self.qwen4_ple_adapter = GatedPLELayer(
                self._qwen4_ple.embed_dim, cfg.n_embd, conv_k=cfg.ple_conv_k, init_alpha=init_a
            )
            self._qwen4_ple_layer = max(0, min(cfg.n_layer - 1, cfg.qwen4_ple_layer))
        else:
            self._qwen4_ple = None
            self.qwen4_ple_adapter = None
            self._qwen4_ple_layer = -1

        # Optional Trainable From-Scratch GPU-native Mini-Engram (100% self-contained & reproducible)
        if cfg.use_mini_engram:
            init_a = 0.0 if cfg.ple_zero_init else 0.15
            self.mini_engram = MiniEngramLayer(
                n_embd=cfg.n_embd,
                rows_per_head=cfg.engram_rows,
                engram_dim=cfg.engram_dim,
                n_heads=cfg.engram_heads,
                conv_k=cfg.ple_conv_k,
                init_alpha=init_a,
                engram_dropout=cfg.engram_dropout,
            )
            self._mini_engram_layer = max(0, min(cfg.n_layer - 1, cfg.engram_layer))
        else:
            self.mini_engram = None
            self._mini_engram_layer = -1

        self.attnres_final = BlockAttnResMixer(cfg.n_embd) if cfg.resid_type == "attnres" else None
        # Optional Multi-Stage Looping schedule (`--recur-spec "3-10x2"` or `"3-6x2,11-14x2"`)
        # Supported for both Block AttnRes (`resid_type="attnres"`) and standard v48 residual (`resid_type="standard"`).
        self._recur_schedule: list[tuple[int, int, int, bool]] = []
        self._recur_max_iter: int = 1
        self._active_loop_cap: int = 0  # 0 = use full spec; >0 caps iter_idx < cap for adaptive train/eval
        if cfg.resid_type in ("attnres", "standard") and cfg.recur_spec.strip():
            spans: list[tuple[int, int, int]] = []
            for tok_s in cfg.recur_spec.split(","):
                tok_s = tok_s.strip()
                if not tok_s:
                    continue
                rng_s, rep_s = tok_s.lower().split("x")
                lo, hi = (int(v) for v in rng_s.split("-"))
                rep = int(rep_s)
                assert 0 <= lo <= hi < cfg.n_layer and rep >= 1, f"Invalid recur_spec span: {tok_s}"
                spans.append((lo, hi, rep))
            spans.sort(key=lambda t: t[0])
            cur = 0
            stage_id = 0
            for lo, hi, rep in spans:
                assert lo >= cur, f"Overlapping recur_spec spans at {lo}"
                for p_i in range(cur, lo):
                    self._recur_schedule.append((p_i, -1, 0, False))
                for it in range(rep):
                    for idx_in_span, p_i in enumerate(range(lo, hi + 1)):
                        self._recur_schedule.append((p_i, stage_id, it, idx_in_span == 0))
                self._recur_max_iter = max(self._recur_max_iter, rep)
                stage_id += 1
                cur = hi + 1
            for p_i in range(cur, cfg.n_layer):
                self._recur_schedule.append((p_i, -1, 0, False))
            n_virt = len(self._recur_schedule)
            if cfg.resid_type == "attnres":
                self.v_attnres_1 = nn.ModuleList([BlockAttnResMixer(cfg.n_embd) for _ in range(n_virt)])
                self.v_attnres_2 = (
                    nn.ModuleList([BlockAttnResMixer(cfg.n_embd) for _ in range(n_virt)])
                    if cfg.attnres_mode == "all"
                    else None
                )
            else:
                self.v_attnres_1 = None
                self.v_attnres_2 = None
            init_va = 1.0 / math.sqrt(2.0 * n_virt)
            self.v_alpha_attn = nn.Parameter(torch.full((n_virt,), init_va, dtype=torch.float32)) if cfg.use_branch_scale else None
            self.v_alpha_mlp = nn.Parameter(torch.full((n_virt,), init_va, dtype=torch.float32)) if cfg.use_branch_scale else None
            self.v_iter_emb = nn.Parameter(torch.zeros((n_virt, cfg.n_embd), dtype=torch.float32))
            if cfg.resid_type == "standard":
                self.v_x0_lambda_r = nn.ParameterList([nn.Parameter(torch.tensor(1.0, dtype=torch.float32)) for _ in range(n_virt)]) if cfg.use_x0_skip else None
                self.v_x0_lambda_0 = nn.ParameterList([nn.Parameter(torch.tensor(0.0, dtype=torch.float32)) for _ in range(n_virt)]) if cfg.use_x0_skip else None
                self.v_alpha_attn_list = nn.ParameterList([nn.Parameter(torch.tensor(init_va, dtype=torch.float32)) for _ in range(n_virt)]) if cfg.use_branch_scale else None
                self.v_alpha_mlp_list = nn.ParameterList([nn.Parameter(torch.tensor(init_va, dtype=torch.float32)) for _ in range(n_virt)]) if cfg.use_branch_scale else None
                self.v_alpha_attn = None
                self.v_alpha_mlp = None
                self.v_pre_lambda = nn.ParameterList([nn.Parameter(torch.tensor(0.0, dtype=torch.float32)) for _ in range(n_virt)])
            else:
                self.v_x0_lambda_r = None
                self.v_x0_lambda_0 = None
                self.v_alpha_attn_list = None
                self.v_alpha_mlp_list = None
                self.v_pre_lambda = None
        else:
            self.v_attnres_1 = None
            self.v_attnres_2 = None
            self.v_alpha_attn = None
            self.v_alpha_mlp = None
            self.v_alpha_attn_list = None
            self.v_alpha_mlp_list = None
            self.v_iter_emb = None
            self.v_x0_lambda_r = None
            self.v_x0_lambda_0 = None
            self.v_pre_lambda = None

        self.attnres_pass1_aux = (
            BlockAttnResMixer(cfg.n_embd)
            if (cfg.resid_type == "attnres" and len(self._recur_schedule) > 0 and cfg.recur_aux_weight > 0.0)
            else None
        )
        self.ln_f = _make_norm(cfg.n_embd, cfg)
        self.logit_scale = nn.Parameter(torch.tensor(4.0, dtype=torch.float32)) if cfg.use_logit_scale else None
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Optional DeepSeek-V3 Multi-Token Prediction (MTP) sequential auxiliary heads (training only)
        if cfg.use_mtp:
            self.mtp_proj = _make_linear(2 * cfg.n_embd, cfg.n_embd, cfg)
            self.mtp_block = Block(cfg, mixer_kind="A")
            self.mtp_ln = _make_norm(cfg.n_embd, cfg)
            n_extra = max(0, int(cfg.mtp_depth) - 1)
            self.mtp_extra_projs = nn.ModuleList([_make_linear(2 * cfg.n_embd, cfg.n_embd, cfg) for _ in range(n_extra)]) if n_extra > 0 else None
            self.mtp_extra_blocks = nn.ModuleList([Block(cfg, mixer_kind="A") for _ in range(n_extra)]) if n_extra > 0 else None
            self.mtp_extra_lns = nn.ModuleList([_make_norm(cfg.n_embd, cfg) for _ in range(n_extra)]) if n_extra > 0 else None
        else:
            self.mtp_proj = None
            self.mtp_block = None
            self.mtp_ln = None
            self.mtp_extra_projs = None
            self.mtp_extra_blocks = None
            self.mtp_extra_lns = None

        # Optional Parallel K-slot Masked/Diffusion MTP (dMTP) drafter (zero extra KV cache)
        if cfg.use_dmtp:
            self.dmtp_head = ParallelDMTPHead(
                dim=cfg.n_embd,
                n_head=cfg.n_head,
                k=cfg.dmtp_k,
                mlp_mult=cfg.dmtp_mlp_mult,
            )
        else:
            self.dmtp_head = None
        self._dmtp_enabled = bool(cfg.use_dmtp)

        # Optional Hybrid AR + LLM-JEPA / Diffusion-JEPA predictor (training only; 0 eval/inference cost)
        self._jepa_horizons = tuple(int(h) for h in cfg.jepa_horizons.split(",") if h.strip()) if cfg.use_jepa else ()
        self.jepa_horizon_emb = None
        self.jepa_pool_q = nn.Linear(cfg.n_embd, 1, bias=False) if (cfg.use_jepa and cfg.jepa_pool == "attn") else None
        if cfg.use_jepa:
            if cfg.jepa_mode == "diffusion":
                self.jepa_pred = DiffJEPAPredictor(
                    cfg.n_embd,
                    num_horizons=max(1, len(self._jepa_horizons)),
                    depth=cfg.jepa_diff_depth,
                )
            else:
                self.jepa_pred = nn.Sequential(
                    nn.Linear(cfg.n_embd, 2 * cfg.n_embd, bias=False),
                    nn.GELU(),
                    nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False),
                )
                if len(self._jepa_horizons) > 1:
                    self.jepa_horizon_emb = nn.Embedding(len(self._jepa_horizons), cfg.n_embd)
            if cfg.jepa_ema_layers > 0:
                k_ema = min(cfg.jepa_ema_layers, cfg.n_layer)
                self.jepa_ema_blocks = nn.ModuleList(
                    [
                        Block(
                            cfg,
                            mixer_kind=pat[(cfg.n_layer - k_ema + i) % len(pat)],
                            layer_idx=cfg.n_layer - k_ema + i,
                        )
                        for i in range(k_ema)
                    ]
                )
            else:
                self.jepa_ema_blocks = None
        else:
            self.jepa_pred = None
            self.jepa_ema_blocks = None

        # GPT-2 initialization
        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer) so residual variance stays O(1)
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=resid_std)
            if isinstance(block.mlp, MoEMLP):
                nn.init.normal_(block.mlp.w1_r, mean=0.0, std=0.02)
                nn.init.normal_(block.mlp.w2_r, mean=0.0, std=resid_std)
                if block.mlp.c_proj_s is not None:
                    nn.init.normal_(block.mlp.c_proj_s.weight, mean=0.0, std=resid_std)
                nn.init.normal_(block.mlp.router.weight, mean=0.0, std=0.02)
            else:
                nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=resid_std)
            if isinstance(block.attn, CausalSelfAttention) and block.attn.c_gate is not None:
                nn.init.zeros_(block.attn.c_gate.weight)
            if isinstance(block.attn, GatedDeltaNetLayer):
                nn.init.zeros_(block.attn.c_gb.weight)
                with torch.no_grad():
                    block.attn.c_gb.bias[: cfg.n_head].fill_(-2.0)
                    block.attn.c_gb.bias[cfg.n_head :].fill_(0.0)
            if isinstance(block.attn, KimiDeltaAttentionLayer):
                block.attn.reset_gate_params()
            if cfg.resid_type == "mhc":
                nn.init.zeros_(block.mhc_1.phi.weight)
                nn.init.zeros_(block.mhc_2.phi.weight)
            if block.canon_a is not None:
                nn.init.zeros_(block.canon_a.weight)
            if block.canon_c is not None:
                nn.init.zeros_(block.canon_c.weight)
        if self.mtp_block is not None:
            nn.init.normal_(self.mtp_block.attn.c_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(self.mtp_block.mlp.c_proj.weight, mean=0.0, std=resid_std)
            if isinstance(self.mtp_block.attn, CausalSelfAttention) and self.mtp_block.attn.c_gate is not None:
                nn.init.zeros_(self.mtp_block.attn.c_gate.weight)

        if self.dmtp_head is not None:
            nn.init.normal_(self.dmtp_head.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(self.dmtp_head.fc2.weight, mean=0.0, std=resid_std)

        if isinstance(self.jepa_pred, DiffJEPAPredictor):
            for blk in self.jepa_pred.blocks:
                nn.init.zeros_(blk.ada.weight)
                nn.init.zeros_(blk.ada.bias)

        if self.ple_adapters is not None:
            for adapter in self.ple_adapters.values():
                if adapter.conv1d is not None:
                    nn.init.zeros_(adapter.conv1d.weight)
        if self.qwen4_ple_adapter is not None and self.qwen4_ple_adapter.conv1d is not None:
            nn.init.zeros_(self.qwen4_ple_adapter.conv1d.weight)
        if self.mini_engram is not None and self.mini_engram.adapter.conv1d is not None:
            nn.init.zeros_(self.mini_engram.adapter.conv1d.weight)

        if self.jepa_ema_blocks is not None:
            k_ema = len(self.jepa_ema_blocks)
            for p_ema, p_src in zip(self.jepa_ema_blocks.parameters(), self.blocks[-k_ema:].parameters()):
                p_ema.data.copy_(p_src.data)
                p_ema.requires_grad_(False)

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

    @torch.no_grad()
    def extend_rope_cache(
        self,
        new_seq_len: int,
        *,
        rope_base: float | None = None,
        use_yarn: bool | None = None,
        orig_seq_len: int | None = None,
    ) -> None:
        """Resize/recompute non-persistent RoPE cache on the fly for 32k/64k evaluation or extension."""
        if not self.cfg.use_rope:
            return
        self.cfg.seq_len = int(new_seq_len)
        if rope_base is not None:
            self.cfg.rope_base = float(rope_base)
        if use_yarn is not None:
            self.cfg.rope_yarn = bool(use_yarn)
        if orig_seq_len is not None:
            self.cfg.rope_orig_seq_len = int(orig_seq_len)
        rope_dim = self.cfg.mla_rope_dim if self.cfg.attn_type == "mla" else (self.cfg.n_embd // self.cfg.n_head)
        dev = self.wte.weight.device
        cos, sin = precompute_rope_cache(
            self.cfg.seq_len,
            rope_dim,
            base=self.cfg.rope_base,
            device=dev,
            use_yarn=self.cfg.rope_yarn,
            orig_seq_len=self.cfg.rope_orig_seq_len,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @torch.no_grad()
    def update_jepa_ema(self, decay: float | None = None) -> None:
        """Update top-K EMA target encoder blocks from the live online blocks."""
        if self.jepa_ema_blocks is None:
            return
        tau = self.cfg.jepa_ema_decay if decay is None else decay
        k_ema = len(self.jepa_ema_blocks)
        for p_ema, p_src in zip(self.jepa_ema_blocks.parameters(), self.blocks[-k_ema:].parameters()):
            p_ema.lerp_(p_src.data, 1.0 - tau)

    def num_parameters(self, non_embedding: bool = False) -> int:
        # Deduplicate tied parameters automatically via p.data_ptr(); exclude frozen EMA copies
        seen = set()
        total = 0
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        if non_embedding:
            if self.wpe is not None:
                total -= self.wpe.weight.numel()
            if self.cfg.tie_weights:
                total -= self.wte.weight.numel()
            if self.mini_engram is not None:
                total -= self.mini_engram.engram_table.weight.numel()
        return total

    def active_parameters(self, non_embedding: bool = False) -> int:
        total = self.num_parameters(non_embedding=non_embedding)
        inactive = 0
        for blk in self.blocks:
            if isinstance(blk.mlp, MoEMLP):
                inactive += (blk.mlp.n_experts - blk.mlp.top_k) * 2 * blk.mlp.n_embd * blk.mlp.expert_dim
        if not non_embedding and self.mini_engram is not None:
            # Sparse O(1) lookup table: only n_heads rows (engram_dim floats) active per token
            inactive += self.mini_engram.engram_table.weight.numel() - self.mini_engram.engram_dim
        return total - inactive

    def forward(
        self,
        idx: torch.Tensor | None,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
        return_hidden: bool = False,
        attn_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        logits_last_k: int = 0,
        tap_layer: int = -1,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            idx:           (B, T) int64 input token IDs (optional if inputs_embeds is supplied)
            targets:       (B, T) int64 next-token targets (optional)
            inputs_embeds: (B, T, n_embd) continuous embeddings (for Vision Tower / Coconut latent thoughts)
            reduction:     "mean" for training scalar loss, "none" for (B*T,) per-token nats
        Returns:
            loss if targets is provided, otherwise logits of shape (B, T, vocab_size).
        """
        if inputs_embeds is not None:
            B, T, _ = inputs_embeds.shape
            dev = inputs_embeds.device
            x = inputs_embeds
        else:
            assert idx is not None
            B, T = idx.shape
            dev = idx.device
            x = self.wte(idx)
        assert T <= self.cfg.seq_len, f"Sequence length {T} exceeds model seq_len {self.cfg.seq_len}"

        # 1. Positional embeddings (learned only when not using RoPE)
        if self.wpe is not None:
            pos = torch.arange(0, T, dtype=torch.long, device=dev)
            x = x + self.wpe(pos)
        x = self.drop(x)
        # Keep residual stream in autocast dtype (BF16 on CUDA) for 2x lower HBM traffic & VRAM
        # while F.rms_norm, CE log-sum-exp, and master weights remain FP32.
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))

        cu_seqlens = None
        if pos_ids is not None:
            cos = self.rope_cos[pos_ids].to(dtype=x.dtype) if self.rope_cos is not None else None
            sin = self.rope_sin[pos_ids].to(dtype=x.dtype) if self.rope_sin is not None else None
        elif self.cfg.use_doc_mask and idx is not None and dev.type == "cuda" and attn_mask is None:
            cu_seqlens, doc_pos = build_doc_mask_inputs(idx, self.cfg.bos_token_id)
            cos = self.rope_cos[doc_pos].to(dtype=x.dtype) if self.rope_cos is not None else None
            sin = self.rope_sin[doc_pos].to(dtype=x.dtype) if self.rope_sin is not None else None
        else:
            cos = self.rope_cos[:T].unsqueeze(0).to(dtype=x.dtype) if self.rope_cos is not None else None
            sin = self.rope_sin[:T].unsqueeze(0).to(dtype=x.dtype) if self.rope_sin is not None else None

        # 2. Pass through all Transformer blocks
        x0 = x if self.cfg.use_x0_skip else None
        v0: torch.Tensor | None = None
        h_ema_in: torch.Tensor | None = None
        h_jepa_ctx: torch.Tensor | None = None
        h_pass1: torch.Tensor | None = None
        h_tap: torch.Tensor | None = None
        # Compute exact intra-document positions once when SSMax log-scaling is active
        pos_ids: torch.Tensor | None = None
        if self.cfg.qk_log_alpha > 0.0:
            t_pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            if idx is not None and self.cfg.use_doc_mask:
                is_bos = idx.eq(self.cfg.bos_token_id)
                last_bos = torch.where(is_bos, t_pos, torch.zeros_like(t_pos)).cummax(dim=1).values
                pos_ids = (t_pos - last_bos).to(torch.float32)
            else:
                pos_ids = t_pos.to(torch.float32)
        ple_all: torch.Tensor | None = None
        if self.ple_table is not None and idx is not None:
            n_slots = self.ple_table.size(1)
            ple_all = F.embedding(
                idx, self.ple_table.view(self.cfg.vocab_size, n_slots * self.cfg.ple_dim)
            ).view(B, T, n_slots, self.cfg.ple_dim)
        qwen4_e: torch.Tensor | None = None
        if self._qwen4_ple is not None and idx is not None:
            qwen4_e = self._qwen4_ple.lookup(idx, self.cfg.bos_token_id, x.dtype)
        if self.cfg.resid_type == "attnres":
            # Block AttnRes (supports both standard and multi-stage looped `--recur-spec` schedules!)
            use_sched = len(self._recur_schedule) > 0 and self.v_attnres_1 is not None
            if use_sched:
                cap = self._active_loop_cap
                active_steps = [
                    (v_idx, p_i, st_id, it_idx, is_start)
                    for v_idx, (p_i, st_id, it_idx, is_start) in enumerate(self._recur_schedule)
                    if cap <= 0 or it_idx < cap
                ]
                n_virt = len(active_steps)
            else:
                active_steps = [(i, i, -1, 0, False) for i in range(len(self.blocks))]
                n_virt = len(self.blocks)
            block_size = max(1, n_virt // max(1, self.cfg.attnres_blocks))
            max_slabs = 1 + (n_virt + block_size - 1) // block_size
            use_laminar_tape = (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and max_slabs <= 10
                and self.cfg.n_embd <= 1024
                and (self.cfg.n_embd % 8 == 0)
            )
            use_ckpt = bool(self.training and self.cfg.use_grad_checkpoint)
            ar_mode = self.cfg.attnres_mode
            ar_win = int(self.cfg.attnres_window)
            if use_laminar_tape:
                do_fused_rms = self.cfg.norm_type == "rmsnorm"
                tape = AttnResTape(x, max_slabs=max_slabs, window=ar_win)
                partial: torch.Tensor | None = None
                for step_pos, (v_idx, p_i, _st_id, it_idx, is_start) in enumerate(active_steps):
                    if (
                        self.training
                        and targets is not None
                        and self.attnres_pass1_aux is not None
                        and h_pass1 is None
                        and is_start
                        and it_idx == 1
                    ):
                        h_pass1 = tape.mix(partial, self.attnres_pass1_aux.query, iter_emb=None, do_rmsnorm=False)
                    block = self.blocks[p_i]
                    ar1 = self.v_attnres_1[v_idx] if use_sched else block.attnres_1
                    ar2 = (self.v_attnres_2[v_idx] if (use_sched and self.v_attnres_2 is not None) else block.attnres_2)
                    a_attn = self.v_alpha_attn[v_idx] if (use_sched and self.v_alpha_attn is not None) else block.alpha_attn
                    a_mlp = self.v_alpha_mlp[v_idx] if (use_sched and self.v_alpha_mlp is not None) else block.alpha_mlp
                    iter_e = (
                        self.v_iter_emb[v_idx]
                        if (use_sched and is_start and it_idx > 0 and self.v_iter_emb is not None)
                        else None
                    )

                    if ar_mode == "boundary":
                        # Mix only at block starts (step_pos > 0) and loop-pass entries; standard fast residual inside blocks
                        if step_pos == 0:
                            x_cur = x
                        elif partial is None:
                            x_cur = tape.mix(None, ar1.query, iter_emb=iter_e, do_rmsnorm=False)
                        elif use_sched and is_start and it_idx > 0:
                            x_cur = tape.mix(partial, ar1.query, iter_emb=iter_e, do_rmsnorm=False)
                        else:
                            x_cur = partial
                        h_attn_in = block.ln_1(x_cur)
                        if block.canon_a is not None:
                            h_attn_in = block.canon_a(h_attn_in)
                        if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                            if use_ckpt:
                                out_attn, v0 = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, return_v=True, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn, v0 = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        else:
                            if use_ckpt:
                                out_attn = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _v0, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, v0=_v0, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, v0, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        x_cur = x_cur + (a_attn.to(out_attn.dtype) * out_attn if a_attn is not None else out_attn)
                        h_mlp_in = block.ln_2(x_cur)
                        if block.canon_c is not None:
                            h_mlp_in = block.canon_c(h_mlp_in)
                        if use_ckpt:
                            out_mlp = grad_checkpoint(lambda _h, _b=block: _b.mlp(_h), h_mlp_in, use_reentrant=False)
                        else:
                            out_mlp = block.mlp(h_mlp_in)
                        partial = x_cur + (a_mlp.to(out_mlp.dtype) * out_mlp if a_mlp is not None else out_mlp)
                    elif ar_mode == "pre_attn":
                        # Mix only before Attention (50% fewer AttnRes calls); plain pre-norm residual before MLP
                        h = tape.mix(partial, ar1.query, iter_emb=iter_e, do_rmsnorm=False)
                        h_attn_in = block.ln_1(h)
                        if block.canon_a is not None:
                            h_attn_in = block.canon_a(h_attn_in)
                        if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                            if use_ckpt:
                                out_attn, v0 = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, return_v=True, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn, v0 = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        else:
                            if use_ckpt:
                                out_attn = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _v0, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, v0=_v0, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, v0, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        s_attn = a_attn.to(out_attn.dtype) * out_attn if a_attn is not None else out_attn
                        h_mlp_in = block.ln_2(h + s_attn)
                        if block.canon_c is not None:
                            h_mlp_in = block.canon_c(h_mlp_in)
                        partial = s_attn if partial is None else (partial + s_attn)
                        if use_ckpt:
                            out_mlp = grad_checkpoint(lambda _h, _b=block: _b.mlp(_h), h_mlp_in, use_reentrant=False)
                        else:
                            out_mlp = block.mlp(h_mlp_in)
                        partial = partial + (a_mlp.to(out_mlp.dtype) * out_mlp if a_mlp is not None else out_mlp)
                    else:
                        h = tape.mix(partial, ar1.query, iter_emb=iter_e, do_rmsnorm=do_fused_rms)
                        h_attn_in = h if do_fused_rms else block.ln_1(h)
                        if block.canon_a is not None:
                            h_attn_in = block.canon_a(h_attn_in)
                        if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                            if use_ckpt:
                                out_attn, v0 = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, return_v=True, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn, v0 = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        else:
                            if use_ckpt:
                                out_attn = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _v0, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, v0=_v0, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, v0, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        partial = laminar_scale_add(partial, out_attn, a_attn)

                        h = tape.mix(partial, ar2.query, iter_emb=None, do_rmsnorm=do_fused_rms)
                        h_mlp_in = h if do_fused_rms else block.ln_2(h)
                        if block.canon_c is not None:
                            h_mlp_in = block.canon_c(h_mlp_in)
                        if use_ckpt:
                            out_mlp = grad_checkpoint(lambda _h, _b=block: _b.mlp(_h), h_mlp_in, use_reentrant=False)
                        else:
                            out_mlp = block.mlp(h_mlp_in)
                        partial = laminar_scale_add(partial, out_mlp, a_mlp)

                    if self.mini_engram is not None and idx is not None and p_i == self._mini_engram_layer and it_idx == 0:
                        partial = self.mini_engram(partial, idx, self.cfg.bos_token_id)

                    if tap_layer >= 1 and (step_pos + 1) == tap_layer:
                        h_tap = partial

                    if (step_pos + 1) % block_size == 0 or (step_pos + 1) == n_virt:
                        tape.commit(partial)
                        partial = None
                x = tape.mix(None, self.attnres_final.query, iter_emb=None, do_rmsnorm=False)
            else:
                v_hist = x.unsqueeze(0)
                k_hist: torch.Tensor | None = F.rms_norm(x, (self.cfg.n_embd,), eps=1e-6).unsqueeze(0)
                partial = None
                for step_pos, (v_idx, p_i, _st_id, it_idx, is_start) in enumerate(active_steps):
                    vh_cur = v_hist[-ar_win:] if ar_win > 0 else v_hist
                    kh_cur = (k_hist[-ar_win:] if (k_hist is not None and ar_win > 0) else k_hist)
                    if (
                        self.training
                        and targets is not None
                        and self.attnres_pass1_aux is not None
                        and h_pass1 is None
                        and is_start
                        and it_idx == 1
                    ):
                        h_pass1 = self.attnres_pass1_aux(vh_cur, kh_cur, partial)
                    block = self.blocks[p_i]
                    ar1 = self.v_attnres_1[v_idx] if use_sched else block.attnres_1
                    ar2 = (self.v_attnres_2[v_idx] if (use_sched and self.v_attnres_2 is not None) else block.attnres_2)
                    a_attn = self.v_alpha_attn[v_idx] if (use_sched and self.v_alpha_attn is not None) else block.alpha_attn
                    a_mlp = self.v_alpha_mlp[v_idx] if (use_sched and self.v_alpha_mlp is not None) else block.alpha_mlp

                    if ar_mode == "boundary":
                        if step_pos == 0:
                            x_cur = x
                        elif partial is None:
                            x_cur = ar1(vh_cur, kh_cur, None)
                            if use_sched and is_start and it_idx > 0 and self.v_iter_emb is not None:
                                x_cur = x_cur + self.v_iter_emb[v_idx].to(x_cur.dtype)
                        elif use_sched and is_start and it_idx > 0:
                            x_cur = ar1(vh_cur, kh_cur, partial)
                            if self.v_iter_emb is not None:
                                x_cur = x_cur + self.v_iter_emb[v_idx].to(x_cur.dtype)
                        else:
                            x_cur = partial
                        h_attn_in = block.ln_1(x_cur)
                        if block.canon_a is not None:
                            h_attn_in = block.canon_a(h_attn_in)
                        if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                            out_attn, v0 = block.attn(
                                h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                            )
                        else:
                            out_attn = block.attn(
                                h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids
                            )
                        x_cur = x_cur + (a_attn.to(out_attn.dtype) * out_attn if a_attn is not None else out_attn)
                        h_mlp_in = block.ln_2(x_cur)
                        if block.canon_c is not None:
                            h_mlp_in = block.canon_c(h_mlp_in)
                        out_mlp = block.mlp(h_mlp_in)
                        partial = x_cur + (a_mlp.to(out_mlp.dtype) * out_mlp if a_mlp is not None else out_mlp)
                    elif ar_mode == "pre_attn":
                        h = ar1(vh_cur, kh_cur, partial)
                        if use_sched and is_start and it_idx > 0 and self.v_iter_emb is not None:
                            h = h + self.v_iter_emb[v_idx].to(h.dtype)
                        h_attn_in = block.ln_1(h)
                        if block.canon_a is not None:
                            h_attn_in = block.canon_a(h_attn_in)
                        if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                            out_attn, v0 = block.attn(
                                h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                            )
                        else:
                            out_attn = block.attn(
                                h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids
                            )
                        s_attn = a_attn.to(out_attn.dtype) * out_attn if a_attn is not None else out_attn
                        partial = s_attn if partial is None else (partial + s_attn)
                        h_mlp_in = block.ln_2(h + s_attn)
                        if block.canon_c is not None:
                            h_mlp_in = block.canon_c(h_mlp_in)
                        out_mlp = block.mlp(h_mlp_in)
                        partial = partial + (a_mlp.to(out_mlp.dtype) * out_mlp if a_mlp is not None else out_mlp)
                    else:
                        h = ar1(vh_cur, kh_cur, partial)
                        if use_sched and is_start and it_idx > 0 and self.v_iter_emb is not None:
                            h = h + self.v_iter_emb[v_idx].to(h.dtype)
                        h_attn_in = block.ln_1(h)
                        if block.canon_a is not None:
                            h_attn_in = block.canon_a(h_attn_in)
                        if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                            if use_ckpt:
                                out_attn, v0 = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, return_v=True, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn, v0 = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        else:
                            if use_ckpt:
                                out_attn = grad_checkpoint(
                                    lambda _h, _c, _s, _cu, _v0, _am, _pi, _b=block: _b.attn(
                                        _h, cos=_c, sin=_s, cu_seqlens=_cu, v0=_v0, attn_mask=_am, pos_ids=_pi
                                    ),
                                    h_attn_in, cos, sin, cu_seqlens, v0, attn_mask, pos_ids,
                                    use_reentrant=False,
                                )
                            else:
                                out_attn = block.attn(
                                    h_attn_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids
                                )
                        if a_attn is not None:
                            out_attn = a_attn.to(out_attn.dtype) * out_attn
                        partial = out_attn if partial is None else (partial + out_attn)

                        h = ar2(vh_cur, kh_cur, partial)
                        h_mlp_in = block.ln_2(h)
                        if block.canon_c is not None:
                            h_mlp_in = block.canon_c(h_mlp_in)
                        if use_ckpt:
                            out_mlp = grad_checkpoint(lambda _h, _b=block: _b.mlp(_h), h_mlp_in, use_reentrant=False)
                        else:
                            out_mlp = block.mlp(h_mlp_in)
                        if a_mlp is not None:
                            out_mlp = a_mlp.to(out_mlp.dtype) * out_mlp
                        partial = partial + out_mlp

                    if self.mini_engram is not None and idx is not None and p_i == self._mini_engram_layer and it_idx == 0:
                        partial = self.mini_engram(partial, idx, self.cfg.bos_token_id)

                    if (step_pos + 1) % block_size == 0 or (step_pos + 1) == n_virt:
                        v_hist = torch.cat((v_hist, partial.unsqueeze(0)), dim=0)
                        if k_hist is not None:
                            k_hist = torch.cat((k_hist, F.rms_norm(partial, (self.cfg.n_embd,), eps=1e-6).unsqueeze(0)), dim=0)
                        partial = None
                vh_f = v_hist[-ar_win:] if ar_win > 0 else v_hist
                kh_f = (k_hist[-ar_win:] if (k_hist is not None and ar_win > 0) else k_hist)
                x = self.attnres_final(vh_f, kh_f, None)
        elif self.cfg.resid_type == "mhc":
            # DeepSeek mHC: expand into n parallel streams, collapse by mean before ln_f
            x_streams = x.unsqueeze(-2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()
            use_ckpt = bool(self.training and self.cfg.use_grad_checkpoint)
            for i, block in enumerate(self.blocks):
                if self.cfg.use_value_residual and i == 0 and block.mixer_kind not in ("D", "K"):
                    if use_ckpt:
                        x_streams, v0 = grad_checkpoint(
                            lambda _xs, _c, _s, _cu, _am, _b=block: _b(
                                _xs, cos=_c, sin=_s, cu_seqlens=_cu, return_v=True, attn_mask=_am
                            ),
                            x_streams, cos, sin, cu_seqlens, attn_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_streams, v0 = block(
                            x_streams, cos=cos, sin=sin, cu_seqlens=cu_seqlens, return_v=True, attn_mask=attn_mask
                        )
                else:
                    if use_ckpt:
                        x_streams = grad_checkpoint(
                            lambda _xs, _c, _s, _cu, _v0, _am, _b=block: _b(
                                _xs, cos=_c, sin=_s, cu_seqlens=_cu, v0=_v0, attn_mask=_am
                            ),
                            x_streams, cos, sin, cu_seqlens, v0, attn_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_streams = block(x_streams, cos=cos, sin=sin, cu_seqlens=cu_seqlens, v0=v0, attn_mask=attn_mask)
            x = x_streams.mean(dim=-2)
        elif self.cfg.resid_type == "hyperball":
            # Beam-2 L2 norm-pinned spherical residual (1-stream nGPT fast path or n-stream Cayley)
            x_norm = F.rms_norm(x, (self.cfg.n_embd,))
            if self.cfg.mhc_streams == 1:
                x_s = x_norm
                for block in self.blocks:
                    x_s = block(x_s, cos=cos, sin=sin, cu_seqlens=cu_seqlens)
                x = x_s
            else:
                x_streams = x_norm.unsqueeze(-2).expand(-1, -1, self.cfg.mhc_streams, -1).contiguous()
                for block in self.blocks:
                    x_streams = block(x_streams, cos=cos, sin=sin, cu_seqlens=cu_seqlens)
                x = x_streams.mean(dim=-2)
        elif self.cfg.recur_loops > 1 and self.recur_adapter is not None:
            # Huginn-style Recurrent-Depth Transformer: Prelude -> Core x R -> Coda
            p_end = self.cfg.recur_prelude
            c_start = len(self.blocks) - self.cfg.recur_coda
            for i in range(p_end):
                blk = self.blocks[i]
                if self.cfg.use_value_residual and i == 0 and blk.mixer_kind not in ("D", "K"):
                    x, v0 = blk(x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0, return_v=True, attn_mask=attn_mask)
                else:
                    x = blk(x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0, v0=v0, attn_mask=attn_mask)
            x_pre = x
            for r in range(self.cfg.recur_loops):
                if r > 0:
                    x = self.recur_adapter(
                        torch.cat((F.rms_norm(x, (self.cfg.n_embd,)), F.rms_norm(x_pre, (self.cfg.n_embd,))), dim=-1)
                    )
                x = x + self.recur_loop_emb.weight[r].to(x.dtype)
                for i in range(p_end, c_start):
                    x = self.blocks[i](x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0, v0=v0, attn_mask=attn_mask)
            for i in range(c_start, len(self.blocks)):
                x = self.blocks[i](x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0, v0=v0, attn_mask=attn_mask)
        elif len(self._recur_schedule) > 0:
            # Standard v48 residual + Multi-Stage Looping (`--resid-type standard --recur-spec "3-10x2"`)
            # Delegates directly to Block.forward with per-virtual-step 0D scalar overrides so Inductor
            # reuses the exact same fused Block graph as v48 (0 graph breaks, ~110k micro tok/s!).
            cap = self._active_loop_cap
            active_steps = [
                (v_idx, p_i, st_id, it_idx, is_start)
                for v_idx, (p_i, st_id, it_idx, is_start) in enumerate(self._recur_schedule)
                if cap <= 0 or it_idx < cap
            ]
            use_ckpt = bool(self.training and self.cfg.use_grad_checkpoint)
            stage_inputs: dict[int, torch.Tensor] = {}
            for step_pos, (v_idx, p_i, st_id, it_idx, is_start) in enumerate(active_steps):
                block = self.blocks[p_i]
                if is_start and st_id >= 0:
                    if it_idx == 0:
                        stage_inputs[st_id] = x
                    else:
                        if self.v_pre_lambda is not None and st_id in stage_inputs:
                            x = x + self.v_pre_lambda[v_idx].to(x.dtype) * stage_inputs[st_id]
                        if self.v_iter_emb is not None:
                            x = x + self.v_iter_emb[v_idx].to(x.dtype)
                lr_v = self.v_x0_lambda_r[v_idx] if (self.v_x0_lambda_r is not None and step_pos > 0) else None
                l0_v = self.v_x0_lambda_0[v_idx] if (self.v_x0_lambda_0 is not None and step_pos > 0) else None
                aa_v = self.v_alpha_attn_list[v_idx] if self.v_alpha_attn_list is not None else None
                am_v = self.v_alpha_mlp_list[v_idx] if self.v_alpha_mlp_list is not None else None
                x0_step = x0 if step_pos > 0 else None
                if self.cfg.use_value_residual and step_pos == 0 and block.mixer_kind not in ("D", "K"):
                    if use_ckpt:
                        x, v0 = grad_checkpoint(
                            lambda _x, _c, _s, _cu, _x0, _am, _pi, _lr, _l0, _aa, _am2, _b=block: _b(
                                _x, cos=_c, sin=_s, cu_seqlens=_cu, x0=_x0, return_v=True, attn_mask=_am, pos_ids=_pi,
                                x0_lam_r=_lr, x0_lam_0=_l0, a_attn_ovr=_aa, a_mlp_ovr=_am2,
                            ),
                            x, cos, sin, cu_seqlens, x0_step, attn_mask, pos_ids, lr_v, l0_v, aa_v, am_v,
                            use_reentrant=False,
                        )
                    else:
                        x, v0 = block(
                            x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0_step, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids,
                            x0_lam_r=lr_v, x0_lam_0=l0_v, a_attn_ovr=aa_v, a_mlp_ovr=am_v,
                        )
                else:
                    if use_ckpt:
                        x = grad_checkpoint(
                            lambda _x, _c, _s, _cu, _x0, _v0, _am, _pi, _lr, _l0, _aa, _am2, _b=block: _b(
                                _x, cos=_c, sin=_s, cu_seqlens=_cu, x0=_x0, v0=_v0, attn_mask=_am, pos_ids=_pi,
                                x0_lam_r=_lr, x0_lam_0=_l0, a_attn_ovr=_aa, a_mlp_ovr=_am2,
                            ),
                            x, cos, sin, cu_seqlens, x0_step, v0, attn_mask, pos_ids, lr_v, l0_v, aa_v, am_v,
                            use_reentrant=False,
                        )
                    else:
                        x = block(
                            x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0_step, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids,
                            x0_lam_r=lr_v, x0_lam_0=l0_v, a_attn_ovr=aa_v, a_mlp_ovr=am_v,
                        )

                if ple_all is not None and p_i in self._ple_layer_to_slot and it_idx == 0:
                    slot = self._ple_layer_to_slot[p_i]
                    x = self.ple_adapters[str(p_i)](x, ple_all[:, :, slot, :])
                if qwen4_e is not None and p_i == self._qwen4_ple_layer and it_idx == 0:
                    x = self.qwen4_ple_adapter(x, qwen4_e)
                if self.mini_engram is not None and idx is not None and p_i == self._mini_engram_layer and it_idx == 0:
                    x = self.mini_engram(x, idx, self.cfg.bos_token_id)
        else:
            ema_start = len(self.blocks) - len(self.jepa_ema_blocks) if (self.training and self.jepa_ema_blocks is not None) else -1
            ctx_tap = (self.cfg.jepa_ctx_layer - 1) if (self.training and self.jepa_pred is not None and 1 <= self.cfg.jepa_ctx_layer < len(self.blocks)) else -1
            use_ckpt = bool(self.training and self.cfg.use_grad_checkpoint)
            for i, block in enumerate(self.blocks):
                if i == ema_start:
                    h_ema_in = x.detach()
                if self.cfg.use_value_residual and i == 0 and block.mixer_kind not in ("D", "K"):
                    if use_ckpt:
                        x, v0 = grad_checkpoint(
                            lambda _x, _c, _s, _cu, _x0, _am, _pi, _b=block: _b(
                                _x, cos=_c, sin=_s, cu_seqlens=_cu, x0=_x0, return_v=True, attn_mask=_am, pos_ids=_pi
                            ),
                            x, cos, sin, cu_seqlens, x0, attn_mask, pos_ids,
                            use_reentrant=False,
                        )
                    else:
                        x, v0 = block(x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0, return_v=True, attn_mask=attn_mask, pos_ids=pos_ids)
                else:
                    if use_ckpt:
                        x = grad_checkpoint(
                            lambda _x, _c, _s, _cu, _x0, _v0, _am, _pi, _b=block: _b(
                                _x, cos=_c, sin=_s, cu_seqlens=_cu, x0=_x0, v0=_v0, attn_mask=_am, pos_ids=_pi
                            ),
                            x, cos, sin, cu_seqlens, x0, v0, attn_mask, pos_ids,
                            use_reentrant=False,
                        )
                    else:
                        x = block(x, cos=cos, sin=sin, cu_seqlens=cu_seqlens, x0=x0, v0=v0, attn_mask=attn_mask, pos_ids=pos_ids)
                if ple_all is not None and i in self._ple_layer_to_slot:
                    slot = self._ple_layer_to_slot[i]
                    x = self.ple_adapters[str(i)](x, ple_all[:, :, slot, :])
                if qwen4_e is not None and i == self._qwen4_ple_layer:
                    x = self.qwen4_ple_adapter(x, qwen4_e)
                if self.mini_engram is not None and idx is not None and i == self._mini_engram_layer:
                    x = self.mini_engram(x, idx, self.cfg.bos_token_id)
                if i == ctx_tap:
                    h_jepa_ctx = x
                if tap_layer >= 1 and (i + 1) == tap_layer:
                    h_tap = x

        # 3. Final normalization + vocabulary head / fused cross-entropy
        x = self.ln_f(x)
        x_logits = (x * self.logit_scale.to(x.dtype)) if self.logit_scale is not None else x
        if targets is None:
            x_head = x_logits[:, -logits_last_k:, :] if logits_last_k > 0 else x_logits
            logits = self.lm_head(x_head)
            return (logits, x) if return_hidden else logits

        if self.cfg.use_fused_ce:
            loss = fused_linear_cross_entropy(
                x_logits,
                self.lm_head.weight,
                targets,
                reduction=reduction,
                use_fp8=self.cfg.use_fp8 and self.training,
            )
        else:
            logits = self.lm_head(x_logits)
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                targets.view(-1),
                reduction=reduction,
            )

        # 3a-2. Optional Pass-1 Deep Supervision auxiliary CE loss (Ouro/Huginn style; 0 eval cost)
        if self.training and h_pass1 is not None and self.cfg.recur_aux_weight > 0.0 and reduction == "mean":
            h_p1 = self.ln_f(h_pass1)
            if self.logit_scale is not None:
                h_p1 = h_p1 * self.logit_scale.to(h_p1.dtype)
            if self.cfg.use_fused_ce:
                loss_p1 = fused_linear_cross_entropy(
                    h_p1,
                    self.lm_head.weight,
                    targets,
                    reduction="mean",
                    use_fp8=self.cfg.use_fp8 and self.training,
                )
            else:
                logits_p1 = self.lm_head(h_p1)
                loss_p1 = F.cross_entropy(
                    logits_p1.float().view(-1, logits_p1.size(-1)),
                    targets.view(-1),
                    ignore_index=-100,
                )
            loss = loss + self.cfg.recur_aux_weight * loss_p1

        # 3b. Optional DeepSeek-V3 Sequential Multi-Token Prediction (t+2..t+1+D during training; 0 eval cost)
        if self.training and self.mtp_block is not None and reduction == "mean" and T > 1:
            mtp_projs = [self.mtp_proj] + (list(self.mtp_extra_projs) if self.mtp_extra_projs is not None else [])
            mtp_blocks = [self.mtp_block] + (list(self.mtp_extra_blocks) if self.mtp_extra_blocks is not None else [])
            mtp_lns = [self.mtp_ln] + (list(self.mtp_extra_lns) if self.mtp_extra_lns is not None else [])
            n_mtp = min(len(mtp_blocks), T - 1)
            raw_ws = [0.5 ** k for k in range(n_mtp)]
            w_norm = self.cfg.mtp_weight / sum(raw_ws)
            h_prev = x
            cur_valid_mask = torch.ones_like(targets, dtype=torch.bool)
            for k in range(n_mtp):
                shift = k + 1
                if k == 0:
                    cond_tok = targets
                else:
                    cond_tok = torch.full_like(targets, 0)
                    cond_tok[:, :-k] = targets[:, k:]
                next_emb = self.wte(cond_tok.clamp(min=0)).to(dtype=h_prev.dtype)
                mtp_in = mtp_projs[k](
                    torch.cat((F.rms_norm(h_prev, (self.cfg.n_embd,)), F.rms_norm(next_emb, (self.cfg.n_embd,))), dim=-1)
                )
                h_mtp = mtp_lns[k](mtp_blocks[k](mtp_in, cos=cos, sin=sin, cu_seqlens=cu_seqlens))
                targets_tk = torch.full_like(targets, -100)
                targets_tk[:, :-shift] = targets[:, shift:]
                if self.cfg.use_doc_mask:
                    cross_doc = cond_tok[:, :-shift].eq(self.cfg.bos_token_id) | targets[:, shift:].eq(self.cfg.bos_token_id)
                    cur_valid_mask[:, :-shift] = cur_valid_mask[:, :-shift] & (~cross_doc)
                    targets_tk[:, :-shift] = torch.where(
                        cur_valid_mask[:, :-shift], targets_tk[:, :-shift], torch.full_like(targets_tk[:, :-shift], -100)
                    )
                if self.cfg.use_fused_ce:
                    loss_tk = fused_linear_cross_entropy(
                        h_mtp,
                        self.lm_head.weight,
                        targets_tk,
                        reduction="mean",
                        use_fp8=self.cfg.use_fp8 and self.training,
                    )
                else:
                    logits_tk = self.lm_head(h_mtp)
                    loss_tk = F.cross_entropy(
                        logits_tk.float().view(-1, logits_tk.size(-1)),
                        targets_tk.view(-1),
                        ignore_index=-100,
                    )
                loss = loss + (w_norm * raw_ws[k]) * loss_tk
                h_prev = h_mtp

        # 3b-2. Optional Parallel K-slot dMTP drafter (can activate during mid-train/anneal via _dmtp_enabled)
        if self.training and self.dmtp_head is not None and self._dmtp_enabled and reduction == "mean" and T > self.cfg.dmtp_k + 1:
            loss_dmtp = self.dmtp_head.compute_loss(
                x,
                targets,
                wte=self.wte,
                lm_head_weight=self.lm_head.weight,
                mask_token_id=self.cfg.mask_token_id,
                bos_token_id=self.cfg.bos_token_id,
                use_doc_mask=self.cfg.use_doc_mask,
                detach_backbone=self.cfg.dmtp_detach,
                logit_scale=self.logit_scale,
                use_fused_ce=self.cfg.use_fused_ce,
                use_fp8=self.cfg.use_fp8 and self.training,
            )
            if loss_dmtp is not None:
                loss = loss + self.cfg.dmtp_weight * loss_dmtp

        # 3c. Optional Hybrid AR + LLM-JEPA / InfoNCE-JEPA / Diffusion-JEPA (training only; 0 eval/inference cost)
        if self.training and self.jepa_pred is not None and reduction == "mean" and T >= 2 * self.cfg.jepa_span:
            S = self.cfg.jepa_span
            N = T // S
            T_use = N * S
            x_ctx_src = F.rms_norm(h_jepa_ctx, (self.cfg.n_embd,)) if h_jepa_ctx is not None else x
            x_ctx_spans = x_ctx_src[:, :T_use, :].view(B, N, S, -1)

            # Compute target span representations via EMA target encoder (if enabled) or online stop-grad
            if self.jepa_ema_blocks is not None and h_ema_in is not None:
                with torch.no_grad():
                    x_t = h_ema_in
                    for ema_blk in self.jepa_ema_blocks:
                        x_t = ema_blk(x_t, cos=cos, sin=sin, cu_seqlens=cu_seqlens)
                    x_t = self.ln_f(x_t)
                x_tgt_spans = x_t[:, :T_use, :].view(B, N, S, -1).detach()
            else:
                x_tgt_spans = x[:, :T_use, :].view(B, N, S, -1).detach()

            # Precompute cumulative <|bos|> counts per span for O(1) multi-horizon doc-boundary masking
            bos_prefix = None
            if self.cfg.use_doc_mask:
                has_bos = idx[:, :T_use].view(B, N, S).eq(self.cfg.bos_token_id).any(dim=-1).int()
                bos_prefix = has_bos.cumsum(dim=1)

            if self.jepa_pool_q is not None:
                # Learned attention-pooling (works best with mid-layer --jepa-ctx-layer to avoid ln_f AR conflict)
                w_ctx = F.softmax(self.jepa_pool_q(F.rms_norm(x_ctx_spans, (self.cfg.n_embd,))), dim=2)
                span_end = (w_ctx * x_ctx_spans).sum(dim=2)
                w_tgt = F.softmax(self.jepa_pool_q(F.rms_norm(x_tgt_spans, (self.cfg.n_embd,))).detach(), dim=2)
                span_mean = (w_tgt * x_tgt_spans).sum(dim=2)
            elif self.cfg.jepa_pool == "salience":
                # v40 rescue (1a): keep causal span_end intact, weight target span by detached residual-deviation saliency
                span_end = x_ctx_spans[:, :, -1, :]
                mean_t = x_tgt_spans.mean(dim=2, keepdim=True)
                dev = (x_tgt_spans - mean_t).float().norm(dim=-1, keepdim=True)
                dev_z = (dev - dev.mean(dim=2, keepdim=True)) / dev.std(dim=2, keepdim=True).clamp_min(1e-4)
                w_tgt = F.softmax(dev_z, dim=2).to(x_tgt_spans.dtype)
                span_mean = (w_tgt * x_tgt_spans).sum(dim=2)
            elif self.cfg.jepa_pool == "bpe_idf" and idx is not None:
                # v40 rescue (1b): keep causal span_end intact, weight target span by deterministic BPE merge-rarity
                span_end = x_ctx_spans[:, :, -1, :]
                tok_spans = idx[:, :T_use].view(B, N, S).float()
                raw_w = torch.log1p(tok_spans / 256.0).clamp_min(0.1).unsqueeze(-1)
                w_tgt = (raw_w / raw_w.sum(dim=2, keepdim=True)).to(x_tgt_spans.dtype)
                span_mean = (w_tgt * x_tgt_spans).sum(dim=2)
            else:
                span_end = x_ctx_spans[:, :, -1, :]     # (B, N, D) causal end-of-span state
                span_mean = x_tgt_spans.mean(dim=2)     # (B, N, D) target span semantic mean

            jepa_losses = []
            for h_idx, h_step in enumerate(self._jepa_horizons):
                if h_step >= N:
                    continue
                z_c = span_end[:, :-h_step, :]
                z_t = span_mean[:, h_step:, :]
                valid = (bos_prefix[:, h_step:] == bos_prefix[:, :-h_step]).float() if bos_prefix is not None else None
                if isinstance(self.jepa_pred, DiffJEPAPredictor):
                    loss_h = self.jepa_pred.flow_matching_loss(
                        z_c,
                        z_t,
                        horizon_idx=h_idx,
                        valid=valid,
                        num_samples=self.cfg.jepa_diff_samples,
                    )
                else:
                    z_in = (z_c + self.jepa_horizon_emb.weight[h_idx]) if self.jepa_horizon_emb is not None else z_c
                    pred = self.jepa_pred(z_in)
                    if self.cfg.jepa_mode == "infonce":
                        M = pred.size(0) * pred.size(1)
                        p_n = F.normalize(pred.float().reshape(M, -1), dim=-1)
                        t_n = F.normalize(z_t.float().reshape(M, -1), dim=-1)
                        sim = (p_n @ t_n.T) / max(self.cfg.jepa_temp, 1e-4)
                        labels = torch.arange(M, device=sim.device)
                        ce_per = F.cross_entropy(sim, labels, reduction="none")
                        loss_h = (ce_per * valid.reshape(-1)).sum() / valid.sum().clamp_min(1.0) if valid is not None else ce_per.mean()
                    else:
                        jepa_err = 1.0 - F.cosine_similarity(pred.float(), z_t.float(), dim=-1)
                        loss_h = (jepa_err * valid).sum() / valid.sum().clamp_min(1.0) if valid is not None else jepa_err.mean()
                jepa_losses.append(loss_h)

            if jepa_losses:
                loss_jepa = sum(jepa_losses) / len(jepa_losses)
                loss = loss + self.cfg.jepa_weight * loss_jepa

            # Optional VICReg / LeJEPA isotropic variance + off-diagonal covariance anti-collapse regularizer
            if self.cfg.jepa_reg_weight > 0.0:
                z_reg = span_end.float().reshape(-1, self.cfg.n_embd)
                M_reg = z_reg.size(0)
                D_reg = self.cfg.n_embd
                z_centered = z_reg - z_reg.mean(dim=0, keepdim=True)
                std = torch.sqrt(z_centered.square().mean(dim=0) + 1e-4)
                var_loss = F.relu(1.0 - std).mean()
                cov = (z_centered.T @ z_centered) / max(M_reg - 1, 1)
                cov_loss = (cov.square().sum() - cov.diagonal().square().sum()) / D_reg
                loss = loss + self.cfg.jepa_reg_weight * (var_loss + 0.04 * cov_loss)

        if tap_layer >= 1 and h_tap is not None:
            return loss, h_tap
        return loss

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
