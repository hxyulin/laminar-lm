"""
Clean, self-contained Chunked WY-Representation Gated DeltaNet (Yang et al., ICLR 2025 / Qwen3-Next).

Recurrence per head:
    S_t = exp(g_t) * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
    o_t = S_t^T q_t

where:
  - g_t <= 0 is the input-dependent log-decay gate (exp(g_t) in (0, 1])
  - beta_t in (0, 1) is the input-dependent delta update step size
  - q_t, k_t are L2-normalized after short causal depthwise Conv1d(k=4) + SiLU

Uses the exact chunkwise WY factorization (chunk_size=64) so intra-chunk math runs
in parallel on Tensor Cores and inter-chunk recurrence only loops T / 64 = 32 times!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ops import MXFP8Linear


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Exact chunkwise parallel Gated Delta Rule.

    Args:
        q, k, v: (B, H, T, D)
        g:       (B, H, T) log-decay <= 0
        beta:    (B, H, T) write gate in (0, 1)
    Returns:
        out:     (B, H, T, D)
    """
    B, H, T, D = q.shape
    orig_dtype = q.dtype
    pad_len = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        g = F.pad(g, (0, pad_len))
        beta = F.pad(beta, (0, pad_len))

    T_pad = q.shape[2]
    num_chunks = T_pad // chunk_size
    C = chunk_size

    # Reshape into chunks: (B, H, N_c, C, D) and compute in fp32 for exact WY stability
    q_c = q.float().view(B, H, num_chunks, C, D) * (D ** -0.5)
    k_c = k.float().view(B, H, num_chunks, C, D)
    v_c = v.float().view(B, H, num_chunks, C, D)
    g_c = g.float().view(B, H, num_chunks, C)
    beta_c = beta.float().view(B, H, num_chunks, C)

    # Cumulative log-decay within each chunk: gamma_i = sum_{j<=i} g_j <= 0
    gamma = g_c.cumsum(dim=-1)  # (B, H, N_c, C)

    # Pairwise decay mask within chunk: exp(gamma_i - gamma_j) for i >= j (strictly in (0, 1])
    causal_mask = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool))
    strict_lower = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=-1)
    diff = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).clamp(max=0.0)
    decay_mat = torch.where(causal_mask, diff.exp(), torch.zeros_like(diff))

    # Build unit-lower-triangular WY system: (I + A) where A_{ij} = 1_{i>j} * beta_i * exp(gamma_i - gamma_j) * <k_i, k_j>
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # (B, H, N_c, C, C)
    A = torch.where(strict_lower, beta_c.unsqueeze(-1) * decay_mat * kk, torch.zeros_like(kk))
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    L = eye + A  # unit lower triangular

    # Solve (I + A) W = beta * exp(gamma) * K  and  (I + A) U = beta * V in one batched triangular solve
    rhs_w = (beta_c * gamma.exp()).unsqueeze(-1) * k_c
    rhs_u = beta_c.unsqueeze(-1) * v_c
    rhs_wu = torch.cat((rhs_w, rhs_u), dim=-1)  # (B, H, N_c, C, 2D)
    sol_wu = torch.linalg.solve_triangular(L, rhs_wu, upper=False, unitriangular=True)
    W, U = sol_wu.split(D, dim=-1)  # each (B, H, N_c, C, D)

    # Precompute intra-chunk causal attention weights: tril((Q @ K^T) * exp(gamma_i - gamma_j))
    qk_attn = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat  # (B, H, N_c, C, C)
    q_scaled = q_c * gamma.exp().unsqueeze(-1)

    gamma_end = gamma[..., -1:]  # (B, H, N_c, 1)
    chunk_decay = gamma_end.exp().unsqueeze(-1)  # (B, H, N_c, 1, 1)
    k_to_end = k_c * (gamma_end - gamma).clamp(max=0.0).exp().unsqueeze(-1)  # (B, H, N_c, C, D)

    # Inter-chunk recurrence: only num_chunks (32 for T=2048) tiny Tensor-Core matmuls!
    S = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    outs = []
    for c in range(num_chunks):
        v_new = U[:, :, c] - torch.matmul(W[:, :, c], S)  # (B, H, C, D)
        o_c = torch.matmul(q_scaled[:, :, c], S) + torch.matmul(qk_attn[:, :, c], v_new)
        outs.append(o_c)
        S = chunk_decay[:, :, c] * S + torch.matmul(k_to_end[:, :, c].transpose(-1, -2), v_new)

    out = torch.stack(outs, dim=2).reshape(B, H, T_pad, D)
    if pad_len > 0:
        out = out[:, :, :T, :]
    return out.to(orig_dtype)


class GatedDeltaNetLayer(nn.Module):
    """
    Qwen3-Next style Gated DeltaNet linear-time associative memory mixer.
    Drop-in replacement for CausalSelfAttention in 3:1 hybrid architectures.
    """

    def __init__(self, n_embd: int, n_head: int, use_fp8: bool = False, bias: bool = False, conv_k: int = 4):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.conv_kernel = conv_k

        lin_cls = MXFP8Linear if use_fp8 else nn.Linear
        # Fused Q, K, V, and output-gate Z projection (n_embd -> 4 * n_embd, MXFP8-aligned)
        self.c_qkvz = lin_cls(n_embd, 4 * n_embd, bias=bias)
        # Per-head decay (g) and step-size (beta) gates
        self.c_gb = nn.Linear(n_embd, 2 * n_head, bias=True)
        # Initialize decay bias gently negative (exp(-softplus(-2)) ~ 0.88 retention) & beta ~ 0.5
        nn.init.zeros_(self.c_gb.weight)
        with torch.no_grad():
            self.c_gb.bias[:n_head].fill_(-2.0)
            self.c_gb.bias[n_head:].fill_(0.0)

        # Short causal depthwise conv on Q, K, V (standard in Gated DeltaNet / Qwen3-Next)
        self.conv_q = nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, padding=conv_k - 1, bias=False)
        self.conv_k = nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, padding=conv_k - 1, bias=False)
        self.conv_v = nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, padding=conv_k - 1, bias=False)

        self.c_proj = lin_cls(n_embd, n_embd, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del cos, sin, cu_seqlens  # DeltaNet uses exponential decay & causal conv instead of RoPE
        B, T, C = x.shape

        q, k, v, z = self.c_qkvz(x).split(C, dim=2)

        # Causal depthwise conv1d + SiLU on Q, K, V
        q = F.silu(self.conv_q(q.transpose(1, 2))[..., :T].transpose(1, 2))
        k = F.silu(self.conv_k(k.transpose(1, 2))[..., :T].transpose(1, 2))
        v = F.silu(self.conv_v(v.transpose(1, 2))[..., :T].transpose(1, 2))

        q = F.normalize(q.view(B, T, self.n_head, self.head_dim).transpose(1, 2), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, T, self.n_head, self.head_dim).transpose(1, 2), p=2.0, dim=-1, eps=1e-6)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        gb = self.c_gb(x)  # (B, T, 2 * H)
        g_raw, beta_raw = gb.split(self.n_head, dim=-1)
        g = -F.softplus(g_raw.float()).transpose(1, 2)          # (B, H, T) <= 0
        beta = torch.sigmoid(beta_raw.float()).transpose(1, 2)  # (B, H, T) in (0, 1)

        y = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)  # (B, H, T, D)
        y = F.rms_norm(y, (self.head_dim,))
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = y * F.silu(z)
        return self.c_proj(y)


@torch.compiler.disable
def _run_fla_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invoke fused Triton Kimi Delta Attention kernel (`fla.ops.kda.chunk_kda`) cleanly outside Dynamo."""
    from fla.ops.kda import chunk_kda

    B, T, H, D = q.shape
    if cu_seqlens is not None and B > 1:
        # Pack (B, T, H, D) -> (1, B*T, H, D) for exact document-isolated recurrent state resets!
        y, _ = chunk_kda(
            q.reshape(1, B * T, H, D),
            k.reshape(1, B * T, H, D),
            v.reshape(1, B * T, H, D),
            g.reshape(1, B * T, H, D),
            beta.reshape(1, B * T, H),
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens.to(torch.long),
        )
        return y.view(B, T, H, D)
    y, _ = chunk_kda(
        q,
        k,
        v,
        g,
        beta,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens.to(torch.long) if cu_seqlens is not None else None,
    )
    return y


class KimiDeltaAttentionLayer(nn.Module):
    """
    Kimi Linear / Kimi Delta Attention (KDA) linear-time associative memory mixer.

    Upgrades Gated DeltaNet with:
      1. Fine-grained channel-wise log-decay `g_t in R^{H x D}` via a low-rank bottleneck
         (instead of a single scalar decay per head), allowing per-channel retention timescales.
      2. Fused Triton `fla.ops.kda.chunk_kda` kernel with native `cu_seqlens` document-boundary
         state resets (exact isolation across packed documents!) and in-kernel Q/K L2 normalization.
      3. Drop-in replacement for CausalSelfAttention in 3:1 hybrid architectures (`--layer-pattern KKKA`).
    """

    def __init__(self, n_embd: int, n_head: int, use_fp8: bool = False, bias: bool = False, conv_k: int = 4):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.conv_kernel = conv_k

        lin_cls = MXFP8Linear if use_fp8 else nn.Linear
        # Fused Q, K, V, and output-gate Z projection (MXFP8-aligned)
        self.c_qkvz = lin_cls(n_embd, 4 * n_embd, bias=bias)
        # Low-rank channel-wise forget gate (n_embd -> head_dim -> n_embd, Kimi Linear style)
        g_rank = max(64, self.head_dim)
        self.g_down = nn.Linear(n_embd, g_rank, bias=False)
        self.g_up = nn.Linear(g_rank, n_embd, bias=True)
        # Per-head delta step-size beta
        self.c_beta = nn.Linear(n_embd, n_head, bias=True)

        self.reset_gate_params()

        # Short causal depthwise conv on Q, K, V
        self.conv_q = nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, padding=conv_k - 1, bias=False)
        self.conv_k = nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, padding=conv_k - 1, bias=False)
        self.conv_v = nn.Conv1d(n_embd, n_embd, kernel_size=conv_k, groups=n_embd, padding=conv_k - 1, bias=False)

        self.c_proj = lin_cls(n_embd, n_embd, bias=bias)

    def reset_gate_params(self) -> None:
        nn.init.zeros_(self.g_up.weight)
        with torch.no_grad():
            self.g_up.bias.fill_(-2.0)  # exp(-softplus(-2)) ~ 0.88 retention at init
        nn.init.zeros_(self.c_beta.weight)
        with torch.no_grad():
            self.c_beta.bias.fill_(0.0)  # sigmoid(0) = 0.5 write rate at init

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del cos, sin  # KDA uses channel-wise exponential decay + causal conv instead of RoPE
        B, T, C = x.shape

        q, k, v, z = self.c_qkvz(x).split(C, dim=2)

        q = F.silu(self.conv_q(q.transpose(1, 2))[..., :T].transpose(1, 2))
        k = F.silu(self.conv_k(k.transpose(1, 2))[..., :T].transpose(1, 2))
        v = F.silu(self.conv_v(v.transpose(1, 2))[..., :T].transpose(1, 2))

        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        # Fine-grained channel-wise log-decay g <= 0 in FP32
        g_raw = self.g_up(self.g_down(x)).float().view(B, T, self.n_head, self.head_dim)
        g = -F.softplus(g_raw)
        beta = torch.sigmoid(self.c_beta(x).float())  # (B, T, H)

        if x.is_cuda:
            y = _run_fla_chunk_kda(q, k, v, g, beta, cu_seqlens=cu_seqlens)
        else:
            # Clean CPU fallback using head-averaged decay via chunk_gated_delta_rule
            q_n = F.normalize(q.transpose(1, 2), p=2.0, dim=-1, eps=1e-6)
            k_n = F.normalize(k.transpose(1, 2), p=2.0, dim=-1, eps=1e-6)
            y = chunk_gated_delta_rule(
                q_n, k_n, v.transpose(1, 2), g.mean(dim=-1).transpose(1, 2), beta.transpose(1, 2), chunk_size=64
            ).transpose(1, 2)

        y = F.rms_norm(y, (self.head_dim,))
        y = y.contiguous().view(B, T, C)
        y = y * F.silu(z)
        return self.c_proj(y)
