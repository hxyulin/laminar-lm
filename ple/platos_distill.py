"""
Cross-Tokenizer Plato's Key Orthogonal Distillation (`arXiv:2612.33762`) for `laminar-lm`.

Distills the semantic mid-layer geometry of a frozen frontier teacher (e.g. `google/gemma-4-E2B`
layer 15/35, 1536d, 262k SentencePiece vocab) into a `laminar-lm` student (e.g. 12L/768d, 40k
SuperBPE vocab) with ZERO inference overhead:

  1. Exact Causal Character-Boundary Alignment:
     Decodes student tokens via an O(1) lookup table, re-tokenizes with the teacher's fast Rust
     tokenizer (`return_offsets_mapping=True`), and matches exact shared UTF-8 character endings
     (`ce_student == ce_teacher`). At every matched boundary, both models have seen the exact
     same causal text prefix (zero future leakage), recovering ~70% of all tokens across
     completely different vocabularies.

  2. Fixed Orthonormal Teacher PCA Subspace (`V_T`):
     Calibrates once on 4 batches (~45k aligned tokens) to extract the teacher's mean `mu_T` and
     top-`d_S` orthonormal principal basis `V_T` (`V_T^T V_T = I`, capturing 98.1% of Gemma-4-E2B
     L15 variance in 768d).

  3. Isometric Orthogonal Procrustes Alignment (`mode="ortho"`, Plato's Key):
     Maintains an EMA cross-covariance `C_t = EMA(H_S_hat^T Z_T_hat)` and computes the exact
     analytical orthogonal rotation `R = U V^T` (`R^T R = I`) via GPU SVD (~1.5 ms). Minimizes
     `1 - cos(H_S_hat, sg(Z_T_hat @ R^T))`. Because `R` is strictly isometric, the student cannot
     collapse or distort angles to cheat the loss.

  4. Unconstrained Linear Ablation (`mode="linear"`, FitNets control):
     Replaces orthogonal Procrustes `R` with a standard learned `nn.Linear(d_S, d_pca, bias=False)`
     trained end-to-end on the exact same aligned pairs and cosine objective.
"""

from __future__ import annotations

import os
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer


def _load_truncated_teacher(
    teacher_hf: str,
    teacher_layer: int,
    device: torch.device,
) -> Tuple[nn.Module, object, int]:
    """Load frozen truncated text backbone up to `teacher_layer` (1-indexed) with final norm bypassed."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok_t = AutoTokenizer.from_pretrained(teacher_hf, local_files_only=True)
    if tok_t.pad_token is None:
        if "<pad>" in tok_t.get_vocab():
            tok_t.pad_token = "<pad>"
        elif tok_t.eos_token is not None:
            tok_t.pad_token = tok_t.eos_token
        else:
            tok_t.pad_token_id = 0

    cfg = AutoConfig.from_pretrained(teacher_hf, local_files_only=True)
    is_vlm = hasattr(cfg, "text_config")
    if is_vlm:
        full = AutoModelForImageTextToText.from_pretrained(
            teacher_hf, local_files_only=True, dtype=torch.bfloat16
        )
        lm = full.model.language_model
        d_t = int(cfg.text_config.hidden_size)
        del full
    else:
        full = AutoModelForCausalLM.from_pretrained(
            teacher_hf, local_files_only=True, dtype=torch.bfloat16
        )
        lm = full.model
        d_t = int(cfg.hidden_size)
        del full

    n_orig = len(lm.layers)
    keep = max(1, min(teacher_layer, n_orig))
    lm.layers = lm.layers[:keep]
    # Bypass final layer norm so we read the true unwarped mid-layer residual stream
    if hasattr(lm, "norm"):
        lm.norm = nn.Identity()

    lm.to(device=device, dtype=torch.bfloat16).eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    torch.cuda.empty_cache()
    print(
        f"PK Teacher  : {teacher_hf} | layers={keep}/{n_orig} | d_T={d_t} | "
        f"VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
        flush=True,
    )
    return lm, tok_t, d_t


class PlatosKeyDistiller:
    """Cross-tokenizer isometric Plato's Key hidden-state distiller (zero inference overhead)."""

    def __init__(
        self,
        teacher_hf: str,
        teacher_layer: int,
        student_dim: int,
        device: torch.device,
        mode: str = "ortho",
        pca_dim: int = 0,
        ema_decay: float = 0.90,
        svd_every: int = 1,
        warmup_steps: int = 20,
        skip_after_bos: int = 4,
        max_teacher_len: int = 2560,
        linear_lr: float = 1e-3,
        tokenizer_dir: str = TOKENIZER_DIR,
    ):
        assert mode in ("ortho", "linear"), f"Unsupported pk_mode={mode}"
        self.teacher_hf = teacher_hf
        self.teacher_layer = teacher_layer
        self.student_dim = int(student_dim)
        self.device = device
        self.mode = mode
        self.ema_decay = float(ema_decay)
        self.svd_every = max(1, int(svd_every))
        self.warmup_steps = max(0, int(warmup_steps))
        self.skip_after_bos = max(0, int(skip_after_bos))
        self.max_teacher_len = int(max_teacher_len)

        # Student fast single-token decode table
        self.tok_s = MultiDomainTokenizer.from_directory(tokenizer_dir)
        self.bos_s = int(self.tok_s.bos_id)
        vocab_s = self.tok_s.get_vocab_size()
        self.dec_table = [
            self.tok_s.enc.decode_single_token_bytes(i).decode("utf-8", errors="replace")
            for i in range(vocab_s)
        ]

        # Frozen truncated teacher backbone
        self.teacher, self.tok_t, self.teacher_dim = _load_truncated_teacher(
            teacher_hf, teacher_layer, device
        )
        self.teacher_bos_str = (
            "<bos>" if "<bos>" in self.tok_t.get_vocab() else "\n\n"
        )
        self.pca_dim = int(pca_dim) if pca_dim > 0 else min(self.student_dim, self.teacher_dim)
        if self.mode == "ortho":
            assert self.pca_dim <= self.student_dim, (
                f"Ortho Procrustes requires pca_dim ({self.pca_dim}) <= student_dim ({self.student_dim})"
            )

        # Calibrated teacher centering & orthonormal PCA projection (populated by calibrate())
        self.mu_t: torch.Tensor | None = None      # (d_T,) float32
        self.v_t: torch.Tensor | None = None       # (d_T, pca_dim) float32, orthonormal columns

        # Mode-specific alignment state
        self.ema_cov = torch.zeros((self.student_dim, self.pca_dim), dtype=torch.float32, device=device)
        self.ema_steps = 0
        # R has shape (d_S, pca_dim) with orthonormal columns (R^T R = I_pca); square orthogonal when pca_dim == d_S
        self.R = torch.eye(self.student_dim, self.pca_dim, dtype=torch.float32, device=device)

        self.linear_proj: nn.Linear | None = None
        self.linear_opt: torch.optim.AdamW | None = None
        self.linear_base_lr = float(linear_lr)
        if self.mode == "linear":
            self.linear_proj = nn.Linear(self.student_dim, self.pca_dim, bias=False, device=device, dtype=torch.float32)
            nn.init.orthogonal_(self.linear_proj.weight)
            self.linear_opt = torch.optim.AdamW(
                self.linear_proj.parameters(), lr=self.linear_base_lr, weight_decay=0.01
            )

        # Live telemetry
        self.last_loss: float = 0.0
        self.last_cos: float = 0.0
        self.last_n_aligned: int = 0
        self.last_teacher_ms: float = 0.0

    def _align_batch(
        self, x_student_cpu: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map (B, T) student token IDs -> teacher input IDs + exact char-end aligned index pairs."""
        B, T = x_student_cpu.shape
        dec_table = self.dec_table
        bos_s = self.bos_s
        bos_str = self.teacher_bos_str
        skip_bos = self.skip_after_bos

        texts = []
        s_end_maps = []
        for b in range(B):
            row = x_student_cpu[b]
            parts = []
            emap = {}
            pos = 0
            since_bos = skip_bos  # allow tokens at start of sequence unless explicit bos_s seen
            for i in range(T):
                tid = int(row[i])
                if tid == bos_s:
                    s = bos_str
                    since_bos = 0
                else:
                    s = dec_table[tid]
                    since_bos += 1
                pos += len(s)
                parts.append(s)
                if tid != bos_s and len(s) > 0 and since_bos > skip_bos:
                    emap[pos] = i
            texts.append("".join(parts))
            s_end_maps.append(emap)

        enc_t = self.tok_t(
            texts,
            add_special_tokens=False,
            return_offsets_mapping=True,
            padding=True,
            truncation=True,
            max_length=self.max_teacher_len,
            return_tensors="pt",
        )
        t_ids = enc_t["input_ids"]
        t_mask = enc_t["attention_mask"]
        offsets = enc_t["offset_mapping"].numpy()

        sb_list, si_list, tb_list, tj_list = [], [], [], []
        for b in range(B):
            emap = s_end_maps[b]
            off = offsets[b]
            n_t = off.shape[0]
            for j in range(n_t):
                cs = int(off[j, 0])
                ce = int(off[j, 1])
                if ce > cs and ce in emap:
                    sb_list.append(b)
                    si_list.append(emap[ce])
                    tb_list.append(b)
                    tj_list.append(j)

        s_b = torch.tensor(sb_list, dtype=torch.long, device=self.device)
        s_i = torch.tensor(si_list, dtype=torch.long, device=self.device)
        t_b = torch.tensor(tb_list, dtype=torch.long, device=self.device)
        t_j = torch.tensor(tj_list, dtype=torch.long, device=self.device)
        return t_ids.to(self.device, non_blocking=True), t_mask.to(self.device, non_blocking=True), s_b, s_i, t_b, t_j

    @torch.no_grad()
    def _extract_teacher_aligned(
        self, x_student: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run frozen teacher on student batch and return (H_T_aligned [N, d_T], s_b [N], s_i [N])."""
        x_np = x_student.detach().cpu().numpy()
        t_ids, t_mask, s_b, s_i, t_b, t_j = self._align_batch(x_np)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            out = self.teacher(input_ids=t_ids, attention_mask=t_mask, use_cache=False)
        h_t = out.last_hidden_state[t_b, t_j].float()  # (N, d_T)
        return h_t, s_b, s_i

    @torch.no_grad()
    def calibrate(self, loader, n_batches: int = 4, max_seqs_per_batch: int = 8) -> None:
        """Estimate teacher mean `mu_T` and top-`pca_dim` orthonormal PCA basis `V_T` once."""
        t0 = time.perf_counter()
        chunks = []
        it = iter(loader)
        for _ in range(n_batches):
            x, _, _ = next(it)
            x_sub = x[:max_seqs_per_batch]
            h_t, _, _ = self._extract_teacher_aligned(x_sub)
            chunks.append(h_t)
        H = torch.cat(chunks, dim=0)  # (N_cal, d_T) float32 on GPU
        mu = H.mean(dim=0)
        Hc = H - mu
        cov = (Hc.T @ Hc) / max(Hc.shape[0] - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        idx = torch.argsort(eigvals, descending=True)
        eigvals = eigvals[idx].clamp_min(0.0)
        eigvecs = eigvecs[:, idx]

        v_t = eigvecs[:, : self.pca_dim].contiguous()  # (d_T, pca_dim)
        var_explained = float(eigvals[: self.pca_dim].sum() / eigvals.sum().clamp_min(1e-12))

        self.mu_t = mu.contiguous()
        self.v_t = v_t
        dt = time.perf_counter() - t0
        print(
            f"PK Calib    : mode={self.mode} | N={H.shape[0]:,} aligned tok | "
            f"PCA {self.teacher_dim}->{self.pca_dim} explains {var_explained*100:.2f}% var | {dt:.2f}s",
            flush=True,
        )

    def warmup_mult(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return min(1.0, float(step + 1) / float(self.warmup_steps))

    def compute_loss(
        self,
        h_student: torch.Tensor,
        x_student: torch.Tensor,
        step: int,
        max_seqs: int = 0,
    ) -> torch.Tensor:
        """
        Compute cross-tokenizer Plato's Key distillation loss at aligned char boundaries.
        Args:
            h_student: (B, T, d_S) differentiable student mid-layer hidden states
            x_student: (B, T) student input token IDs
            step:      0-indexed optimizer step
            max_seqs:  optional cap on sequences in batch to align (0 = all B sequences)
        """
        assert self.mu_t is not None and self.v_t is not None, "Call calibrate() before compute_loss()"

        t0 = time.perf_counter()
        if max_seqs > 0 and max_seqs < x_student.size(0):
            x_sub = x_student[:max_seqs]
            h_sub = h_student[:max_seqs]
        else:
            x_sub = x_student
            h_sub = h_student

        # 1. Frozen teacher forward + exact char-boundary extraction
        h_t_raw, s_b, s_i = self._extract_teacher_aligned(x_sub)
        n_aligned = int(h_t_raw.size(0))
        if n_aligned < 64:
            return torch.zeros((), device=self.device, dtype=torch.float32)

        # Project centered teacher states onto orthonormal PCA basis and unit-normalize
        with torch.no_grad():
            z_t = (h_t_raw - self.mu_t) @ self.v_t  # (N, pca_dim)
            z_t_hat = F.normalize(z_t, dim=-1, eps=1e-6)

        # 2. Extract differentiable student hidden states at the exact same boundaries
        h_s = h_sub[s_b, s_i].float()  # (N, d_S)
        h_s_centered = h_s - h_s.mean(dim=0, keepdim=True).detach()

        if self.mode == "ortho":
            h_s_hat = F.normalize(h_s_centered, dim=-1, eps=1e-6)
            # Update EMA cross-covariance C = EMA(H_S_hat^T Z_T_hat / N) and solve Procrustes R = U V^T
            with torch.no_grad():
                c_batch = (h_s_hat.detach().T @ z_t_hat) / float(n_aligned)
                if self.ema_steps == 0:
                    self.ema_cov.copy_(c_batch)
                else:
                    self.ema_cov.mul_(self.ema_decay).add_(c_batch, alpha=1.0 - self.ema_decay)
                self.ema_steps += 1
                if self.ema_steps == 1 or (self.ema_steps % self.svd_every == 0):
                    u, _s, vh = torch.linalg.svd(self.ema_cov, full_matrices=False)
                    self.R = (u @ vh).contiguous()  # (d_S, pca_dim), orthonormal columns
                target_rot = z_t_hat @ self.R.T  # (N, d_S), exact isometric rotation into student frame

            cos = (h_s_hat * target_rot).sum(dim=-1)
            loss = (1.0 - cos).mean()
        else:
            assert self.linear_proj is not None
            pred = self.linear_proj(h_s_centered)  # (N, pca_dim)
            cos = F.cosine_similarity(pred, z_t_hat, dim=-1, eps=1e-6)
            loss = (1.0 - cos).mean()

        self.last_loss = float(loss.detach().item())
        self.last_cos = float(cos.detach().mean().item())
        self.last_n_aligned = n_aligned
        self.last_teacher_ms = (time.perf_counter() - t0) * 1000.0
        return loss

    def zero_grad(self) -> None:
        if self.linear_opt is not None:
            self.linear_opt.zero_grad(set_to_none=True)

    def step_optimizer(self, lr_mult: float) -> None:
        if self.linear_opt is not None:
            for g in self.linear_opt.param_groups:
                g["lr"] = self.linear_base_lr * lr_mult
            torch.nn.utils.clip_grad_norm_(self.linear_proj.parameters(), 1.0)
            self.linear_opt.step()
