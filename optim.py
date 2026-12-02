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


_adamw_step_fused = torch.compile(_adamw_step_impl, dynamic=False, fullgraph=True)
_muon_step_fused = torch.compile(_muon_step_impl, dynamic=False, fullgraph=True)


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
        step_fn = _adamw_step_fused if self._use_compile else _adamw_step_impl
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            self._adamw_step_t.fill_(state["step"])
            self._adamw_lr_t.fill_(group["lr"])
            self._adamw_beta1_t.fill_(group["betas"][0])
            self._adamw_beta2_t.fill_(group["betas"][1])
            self._adamw_eps_t.fill_(group["eps"])
            self._adamw_wd_t.fill_(group["weight_decay"])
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
        step_fn = _muon_step_fused if self._use_compile else _muon_step_impl
        p0 = params[0]
        state = self.state[p0]
        is_3d = p0.dim() == 3
        mat_shape = p0.shape[-2:]
        num_mats = (len(params) * p0.shape[0]) if is_3d else len(params)
        device, dtype = p0.device, p0.dtype

        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_mats, *mat_shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            s_shape = (num_mats, mat_shape[0], 1) if mat_shape[0] >= mat_shape[1] else (num_mats, 1, mat_shape[1])
            state["second_momentum_buffer"] = torch.zeros(s_shape, dtype=dtype, device=device)

        red_dim = -1 if mat_shape[0] >= mat_shape[1] else -2
        stacked_grads = torch.cat([q.grad for q in params], dim=0) if is_3d else torch.stack([q.grad for q in params])
        stacked_params = torch.cat(params, dim=0) if is_3d else torch.stack(params)

        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"])
        self._muon_lr_t.fill_(group["lr"] * max(1.0, mat_shape[0] / mat_shape[1]) ** 0.5)
        self._muon_wd_t.fill_(group["weight_decay"])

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
        if is_3d:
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


def build_muon_adamw(
    model: torch.nn.Module,
    muon_lr: float = 0.02,
    muon_wd: float = 0.2,
    muon_momentum: float = 0.95,
    embed_lr: float = 0.008,
    scalar_lr: float = 0.003,
    betas: tuple[float, float] = (0.8, 0.95),
    use_compile: bool = True,
) -> MuonAdamW:
    """Partition model parameters cleanly into shape-batched NorMuon vs AdamW groups."""
    muon_params = []
    embed_params = []
    other_params = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "wte" in name or "wpe" in name or "lm_head" in name:
            embed_params.append(p)
        elif p.ndim in (2, 3) and min(p.shape[-2], p.shape[-1]) >= 64 and ".c_gate" not in name and ".router" not in name:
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
            )
        )
    for shape in sorted({p.shape for p in muon_params}):
        grp = [p for p in muon_params if p.shape == shape]
        param_groups.append(
            dict(
                kind="muon",
                params=grp,
                lr=muon_lr,
                base_lr=muon_lr,
                momentum=muon_momentum,
                ns_steps=5,
                beta2=0.95,
                weight_decay=muon_wd,
                base_wd=muon_wd,
            )
        )
    return MuonAdamW(param_groups, use_compile=use_compile)
