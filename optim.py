"""
Clean, modular Muon + AdamW optimizer for Transformer pretraining.

- 2D Transformer weight matrices (min(shape) >= 64 inside blocks):
    Shape-batched compiled NorMuon with 5-step Polar Express orthogonalization,
    row/col variance reduction, aspect-ratio LR scaling max(1, M/N)^0.5, and
    cautious weight decay (only decays parameters whose update agrees in sign).
- Embeddings, tied lm_head, small gates (c_gate), and 1D/scalar params:
    Compiled AdamW with per-group base learning rates.
"""

from __future__ import annotations

import torch

POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def _adamw_step_impl(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1.0 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1.0 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1.0 - beta2_t)
    bias1 = 1.0 - beta1_t ** step_t
    bias2 = 1.0 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)


def _muon_step_impl(
    stacked_grads,
    stacked_params,
    momentum_buffer,
    second_momentum_buffer,
    momentum_t,
    lr_t,
    wd_t,
    beta2_t,
    ns_steps: int,
    red_dim: int,
):
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1.0 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # Polar Express orthogonalization in BF16
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X

    # NorMuon variance reduction along the larger dimension
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1.0 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_dim_size) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay (only decay where update and parameter share sign)
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


def _adamw_step_rowpin_impl(p, grad, exp_avg, exp_avg_sq, row_radius, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1.0 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1.0 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1.0 - beta2_t)
    bias1 = 1.0 - beta1_t ** step_t
    bias2 = 1.0 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)
    # Project each embedding row back onto its initial L2 sphere (Beam 2 row-norm pinning)
    cur_norm = p.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
    p.mul_((row_radius / cur_norm).to(p.dtype))


def _muonh_step_impl(
    stacked_grads,
    stacked_params,
    momentum_buffer,
    second_momentum_buffer,
    init_radius,
    momentum_t,
    lr_t,
    beta2_t,
    ns_steps: int,
    red_dim: int,
):
    """Beam-2 MuonH: NorMuon orthogonalized update with exact Frobenius Hyperball retraction."""
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1.0 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # Polar Express orthogonalization in BF16
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X

    # NorMuon variance reduction along the larger dimension
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1.0 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_dim_size) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g_f = (g * final_scale.to(g.dtype)).float()

    # Exact Riemannian Hyperball step on sphere ||W||_F = R:
    # 1. Project orthogonalized update onto tangent space of sphere (g_tan _|_ W)
    # 2. Scale unit tangent vector to angular step lr_t * R and retract to ||W||_F = R
    w_f = stacked_params.float()
    r2 = (init_radius * init_radius).clamp_min(1e-12)
    dot = (g_f * w_f).sum(dim=(-2, -1), keepdim=True)
    g_tan = g_f - (dot / r2) * w_f
    g_unit = g_tan / g_tan.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    w_new = w_f - (lr_t * init_radius) * g_unit
    w_retract = w_new * (init_radius / w_new.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8))
    stacked_params.copy_(w_retract.to(stacked_params.dtype))


def _muonh_perhead_step_impl(
    stacked_grads,
    stacked_full_params,
    momentum_buffer,
    second_momentum_buffer,
    init_radius,
    momentum_t,
    lr_t,
    beta2_t,
    ns_steps: int,
    red_dim: int,
    n_h_each: int,
    split_dim: int,
):
    """Kimi K3 Per-Head Polar Express + NorMuon, with Matrix-Level MuonH Hyperball retraction.

    Orthogonalizes each attention head independently (eliminating cross-head singular-value
    interference), then retracts the reassembled full matrix W onto ||W||_F = R_full so
    individual attention heads remain free to specialize their relative norms (e.g. 2x spread).
    """
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1.0 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X

    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1.0 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_dim_size) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g_h = (g * final_scale.to(g.dtype)).float()

    # Reassemble per-head updates back into full (num_layers, M, N) matrices before Hyperball retraction
    n_layers = stacked_full_params.size(0)
    M = stacked_full_params.size(1)
    N = stacked_full_params.size(2)
    if split_dim == 0:
        g_f = g_h.view(n_layers, M, N)
    else:
        g_f = g_h.view(n_layers, n_h_each, M, N // n_h_each).transpose(1, 2).contiguous().view(n_layers, M, N)

    w_f = stacked_full_params.float()
    r2 = (init_radius * init_radius).clamp_min(1e-12)
    dot = (g_f * w_f).sum(dim=(-2, -1), keepdim=True)
    g_tan = g_f - (dot / r2) * w_f
    g_unit = g_tan / g_tan.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    w_new = w_f - (lr_t * init_radius) * g_unit
    w_retract = w_new * (init_radius / w_new.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8))
    stacked_full_params.copy_(w_retract.to(stacked_full_params.dtype))


_adamw_step_fused = torch.compile(_adamw_step_impl, dynamic=False, fullgraph=True)
_adamw_step_rowpin_fused = torch.compile(_adamw_step_rowpin_impl, dynamic=False, fullgraph=True)
_muon_step_fused = torch.compile(_muon_step_impl, dynamic=False, fullgraph=True)
_muonh_step_fused = torch.compile(_muonh_step_impl, dynamic=False, fullgraph=True)
_muonh_perhead_step_fused = torch.compile(_muonh_perhead_step_impl, dynamic=False, fullgraph=True)


class MuonAdamW(torch.optim.Optimizer):
    """Combined shape-batched NorMuon + compiled AdamW optimizer."""

    def __init__(self, param_groups, use_compile: bool = True):
        super().__init__(param_groups, defaults={})
        self._use_compile = use_compile
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        row_pin = bool(group.get("row_norm_pin", False))
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
                if row_pin and p.ndim >= 2:
                    state["row_radius"] = p.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
            state["step"] += 1
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
            if row_pin and "row_radius" in state:
                step_fn = _adamw_step_rowpin_fused if self._use_compile else _adamw_step_rowpin_impl
                step_fn(
                    p,
                    p.grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    state["row_radius"],
                    self._adamw_step_t,
                    self._adamw_lr_t,
                    self._adamw_beta1_t,
                    self._adamw_beta2_t,
                    self._adamw_eps_t,
                    self._adamw_wd_t,
                )
            else:
                step_fn = _adamw_step_fused if self._use_compile else _adamw_step_impl
                step_fn(
                    p,
                    p.grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    self._adamw_step_t,
                    self._adamw_lr_t,
                    self._adamw_beta1_t,
                    self._adamw_beta2_t,
                    self._adamw_eps_t,
                    self._adamw_wd_t,
                )

    def _step_muon(self, group):
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        hyperball = bool(group.get("hyperball", False))
        p0 = params[0]
        state = self.state[p0]
        is_3d = p0.dim() == 3
        head_split_dim = group.get("head_split_dim", None)
        head_dim = int(group.get("head_dim", 64))
        device, dtype = p0.device, p0.dtype

        if head_split_dim == 0:
            # Kimi K3 Per-Head Muon for row-stacked QKV (c_attn): slice into (head_dim, D) per head!
            n_h_each = p0.shape[0] // head_dim
            stacked_grads = torch.cat([q.grad.view(n_h_each, head_dim, q.shape[1]) for q in params], dim=0)
            stacked_params = (
                torch.stack(params)
                if hyperball
                else torch.cat([q.view(n_h_each, head_dim, q.shape[1]) for q in params], dim=0)
            )
            mat_shape = (head_dim, p0.shape[1])
            num_mats = len(params) * n_h_each
        elif head_split_dim == 1:
            # Kimi K3 Per-Head Muon for col-stacked O-proj (c_proj): slice into (D, head_dim) per head!
            n_h_each = p0.shape[1] // head_dim
            stacked_grads = torch.cat(
                [q.grad.view(q.shape[0], n_h_each, head_dim).transpose(0, 1).contiguous() for q in params], dim=0
            )
            stacked_params = (
                torch.stack(params)
                if hyperball
                else torch.cat(
                    [q.view(q.shape[0], n_h_each, head_dim).transpose(0, 1).contiguous() for q in params], dim=0
                )
            )
            mat_shape = (p0.shape[0], head_dim)
            num_mats = len(params) * n_h_each
        else:
            n_h_each = 1
            mat_shape = p0.shape[-2:]
            num_mats = (len(params) * p0.shape[0]) if is_3d else len(params)
            stacked_grads = torch.cat([q.grad for q in params], dim=0) if is_3d else torch.stack([q.grad for q in params])
            stacked_params = torch.cat(params, dim=0) if is_3d else torch.stack(params)

        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_mats, *mat_shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            s_shape = (num_mats, mat_shape[0], 1) if mat_shape[0] >= mat_shape[1] else (num_mats, 1, mat_shape[1])
            state["second_momentum_buffer"] = torch.zeros(s_shape, dtype=dtype, device=device)
        if hyperball and "init_radius" not in state:
            # Matrix-level Hyperball radius: ||W||_F = scale * sqrt(d_out) (keeps per-head norm freedom!)
            h_scale = float(group.get("hyperball_scale", 1.0))
            if head_split_dim is not None:
                n_r = len(params)
                d_out_r = float(p0.shape[0])
            else:
                n_r = num_mats
                d_out_r = float(mat_shape[0])
            if h_scale > 0.0:
                target_r = h_scale * (d_out_r ** 0.5)
                state["init_radius"] = torch.full((n_r, 1, 1), target_r, dtype=torch.float32, device=device)
            else:
                state["init_radius"] = stacked_params.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

        red_dim = -1 if mat_shape[0] >= mat_shape[1] else -2

        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"])
        if hyperball and head_split_dim is not None:
            self._muon_lr_t.fill_(group["lr"])
            step_fn = _muonh_perhead_step_fused if self._use_compile else _muonh_perhead_step_impl
            step_fn(
                stacked_grads,
                stacked_params,
                state["momentum_buffer"],
                state["second_momentum_buffer"],
                state["init_radius"],
                self._muon_momentum_t,
                self._muon_lr_t,
                self._muon_beta2_t,
                group["ns_steps"],
                red_dim,
                n_h_each,
                int(head_split_dim),
            )
            torch._foreach_copy_(params, list(stacked_params.unbind(0)))
            return
        if hyperball:
            # Relative angular step on hypersphere: lr is already normalized by init_radius R0
            self._muon_lr_t.fill_(group["lr"])
            step_fn = _muonh_step_fused if self._use_compile else _muonh_step_impl
            step_fn(
                stacked_grads,
                stacked_params,
                state["momentum_buffer"],
                state["second_momentum_buffer"],
                state["init_radius"],
                self._muon_momentum_t,
                self._muon_lr_t,
                self._muon_beta2_t,
                group["ns_steps"],
                red_dim,
            )
        else:
            aspect_m, aspect_n = (p0.shape[0], p0.shape[1]) if head_split_dim is not None else mat_shape
            self._muon_lr_t.fill_(group["lr"] * max(1.0, aspect_m / aspect_n) ** 0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            step_fn = _muon_step_fused if self._use_compile else _muon_step_impl
            step_fn(
                stacked_grads,
                stacked_params,
                state["momentum_buffer"],
                state["second_momentum_buffer"],
                self._muon_momentum_t,
                self._muon_lr_t,
                self._muon_wd_t,
                self._muon_beta2_t,
                group["ns_steps"],
                red_dim,
            )
        if head_split_dim == 0:
            n_h_each = p0.shape[0] // head_dim
            restored = stacked_params.view(len(params), n_h_each * head_dim, p0.shape[1])
            torch._foreach_copy_(params, list(restored.unbind(0)))
        elif head_split_dim == 1:
            n_h_each = p0.shape[1] // head_dim
            restored = (
                stacked_params.view(len(params), n_h_each, p0.shape[0], head_dim)
                .transpose(1, 2)
                .contiguous()
                .view(len(params), p0.shape[0], n_h_each * head_dim)
            )
            torch._foreach_copy_(params, list(restored.unbind(0)))
        elif is_3d:
            torch._foreach_copy_(params, list(stacked_params.split(p0.shape[0], dim=0)))
        else:
            torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._step_adamw(group)
            elif group["kind"] == "muon":
                self._step_muon(group)


@torch.no_grad()
def init_hyperball_weights(
    model: torch.nn.Module,
    *,
    hyperball: bool = False,
    hyperball_scale: float = 1.0,
    embed_row_pin: bool = False,
    embed_row_radius: float = 1.0,
    per_head_muon: bool = False,
) -> None:
    """Project initial 2D Muon weights onto ||W||_F = scale * sqrt(d_out) and/or embed rows onto r0."""
    head_dim = 64
    if hasattr(model, "cfg") and hasattr(model.cfg, "n_embd") and hasattr(model.cfg, "n_head"):
        head_dim = model.cfg.n_embd // model.cfg.n_head
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if embed_row_pin and ("wte" in name or "wpe" in name or "lm_head" in name) and p.ndim >= 2:
            cur = p.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            p.mul_((embed_row_radius / cur).to(p.dtype))
        elif (
            hyperball
            and hyperball_scale > 0.0
            and p.ndim in (2, 3)
            and min(p.shape[-2], p.shape[-1]) >= 64
            and "wte" not in name
            and "wpe" not in name
            and "lm_head" not in name
            and "engram_table" not in name
            and ".c_gate" not in name
            and ".router" not in name
            and ".g_up" not in name
            and ".g_down" not in name
            and ".c_beta" not in name
        ):
            # Always project full matrix onto ||W||_F = scale * sqrt(d_out) so attention heads keep norm freedom
            target_r = hyperball_scale * (float(p.shape[-2]) ** 0.5)
            cur = p.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            p.mul_((target_r / cur).to(p.dtype))


def build_muon_adamw(
    model: torch.nn.Module,
    muon_lr: float = 0.02,
    muon_wd: float = 0.2,
    muon_momentum: float = 0.95,
    embed_lr: float = 0.008,
    scalar_lr: float = 0.003,
    betas: tuple[float, float] = (0.8, 0.95),
    use_compile: bool = True,
    hyperball: bool = False,
    hyperball_scale: float = 1.0,
    embed_row_pin: bool = False,
    per_head_muon: bool = False,
    engram_wd: float = 0.0,
) -> MuonAdamW:
    """Partition model parameters cleanly into shape-batched NorMuon/MuonH (optional Per-Head) vs AdamW."""
    muon_params = []
    qkv_head_params = []
    oproj_head_params = []
    embed_params = []
    engram_params = []
    other_params = []
    seen = set()

    head_dim = 64
    if hasattr(model, "cfg") and hasattr(model.cfg, "n_embd") and hasattr(model.cfg, "n_head"):
        head_dim = model.cfg.n_embd // model.cfg.n_head

    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "engram_table" in name:
            engram_params.append(p)
        elif "wte" in name or "wpe" in name or "lm_head" in name:
            embed_params.append(p)
        elif (
            per_head_muon
            and p.ndim == 2
            and ".attn.c_attn.weight" in name
            and p.shape[0] % head_dim == 0
        ):
            qkv_head_params.append(p)
        elif (
            per_head_muon
            and p.ndim == 2
            and ".attn.c_proj.weight" in name
            and p.shape[1] % head_dim == 0
        ):
            oproj_head_params.append(p)
        elif (
            p.ndim in (2, 3)
            and min(p.shape[-2], p.shape[-1]) >= 64
            and ".c_gate" not in name
            and ".router" not in name
            and ".g_up" not in name
            and ".g_down" not in name
            and ".c_beta" not in name
        ):
            muon_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if embed_params:
        param_groups.append(
            dict(
                kind="adamw",
                params=embed_params,
                lr=embed_lr,
                base_lr=embed_lr,
                betas=betas,
                eps=1e-10,
                weight_decay=0.0,
                row_norm_pin=embed_row_pin,
            )
        )
    if engram_params:
        param_groups.append(
            dict(
                kind="adamw",
                params=engram_params,
                lr=embed_lr,
                base_lr=embed_lr,
                betas=betas,
                eps=1e-10,
                weight_decay=engram_wd,
                row_norm_pin=False,
            )
        )
    if other_params:
        param_groups.append(
            dict(
                kind="adamw",
                params=other_params,
                lr=scalar_lr,
                base_lr=scalar_lr,
                betas=betas,
                eps=1e-10,
                weight_decay=0.0,
                row_norm_pin=False,
            )
        )
    for shape in sorted({p.shape for p in muon_params}):
        grp = [p for p in muon_params if p.shape == shape]
        eff_wd = 0.0 if hyperball else muon_wd
        param_groups.append(
            dict(
                kind="muon",
                params=grp,
                lr=muon_lr,
                base_lr=muon_lr,
                momentum=muon_momentum,
                ns_steps=5,
                beta2=0.95,
                weight_decay=eff_wd,
                base_wd=eff_wd,
                hyperball=hyperball,
                hyperball_scale=hyperball_scale,
            )
        )
    for split_dim, plist in ((0, qkv_head_params), (1, oproj_head_params)):
        for shape in sorted({p.shape for p in plist}):
            grp = [p for p in plist if p.shape == shape]
            eff_wd = 0.0 if hyperball else muon_wd
            param_groups.append(
                dict(
                    kind="muon",
                    params=grp,
                    lr=muon_lr,
                    base_lr=muon_lr,
                    momentum=muon_momentum,
                    ns_steps=5,
                    beta2=0.95,
                    weight_decay=eff_wd,
                    base_wd=eff_wd,
                    hyperball=hyperball,
                    hyperball_scale=hyperball_scale,
                    head_split_dim=split_dim,
                    head_dim=head_dim,
                )
            )
    return MuonAdamW(param_groups, use_compile=use_compile)
