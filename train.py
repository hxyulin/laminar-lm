"""
Clean, readable Day-0 GPT-2 pretraining loop on the multi-domain uint16 dataset.

Features:
  - Standard AdamW with proper parameter-group weight decay (2D weights decayed, 1D norms/biases exempt)
  - 2-stage WSD learning-rate & data-mixture schedule:
      Stage 1 (0% -> 80%):  warmup + stable plateau on STAGE1_WEIGHTS
      Stage 2 (80% -> 100%): linear cooldown on STAGE2_WEIGHTS (live loader weight switch)
  - BF16 mixed precision + gradient accumulation + gradient clipping + optional torch.compile
  - Atomic checkpoint export (config.json + model.safetensors or model.pt)
  - Automatic 6-domain + position-bucketed long-context BPB evaluation at end of run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass

# Enable persistent TorchInductor FX cache and fast HF downloads before torch imports.
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import torch

from data.loader import MixedTokenLoader
from data.mix_config import DEFAULT_SEQ_LEN, STAGE1_WEIGHTS, STAGE2_WEIGHTS, VOCAB_SIZE
from data.tokenizer import MultiDomainTokenizer
from eval.bpb_suite import evaluate_bpb_suite, format_bpb_report
from ops import fp8_mode, get_flash_attn, mxfp8_weight_cache
from optim import build_muon_adamw, init_hyperball_weights
from model import GPT, GPTConfig, MoEMLP

SAMPLE_PROMPTS = [
    ("prose", "The history of scientific computing began when"),
    ("code", "def binary_search(arr, target):\n    "),
    ("math", "Theorem: For any positive integer n, the sum 1 + 2 + ... + n equals"),
]


@dataclass
class TrainConfig:
    # Model size & architecture (3:1 GQA clean core: ~100.8M params with RoPE & 32K tied vocab)
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4
    attn_type: str = "gqa"
    layer_pattern: str = "A"
    kv_lora_rank: int = 256
    n_embd: int = 768
    seq_len: int = DEFAULT_SEQ_LEN
    use_rope: bool = True
    rope_base: float = 100000.0
    rope_yarn: bool = False
    rope_orig_seq_len: int = 2048
    use_grad_checkpoint: bool = False
    norm_type: str = "rmsnorm"
    use_qk_norm: bool = True
    use_value_norm: bool = False
    mlp_act: str = "relu2"
    use_attn_gate: bool = True
    use_doc_mask: bool = True
    resid_type: str = "standard"
    attnres_blocks: int = 4
    attnres_mode: str = "all"
    attnres_window: int = 0
    canon_layers: str = ""
    canon_k: int = 4
    mhc_streams: int = 4
    use_branch_scale: bool = False
    use_logit_scale: bool = False
    use_value_residual: bool = False
    use_x0_skip: bool = False
    swa_window: int = 0
    swa_global_every: int = 4
    recur_loops: int = 1
    recur_prelude: int = 2
    recur_coda: int = 2
    recur_spec: str = ""
    recur_adaptive: bool = False
    recur_aux_weight: float = 0.0
    qk_log_alpha: float = 0.0
    qk_log_floor: int = 2048
    qk_log_all_layers: bool = False
    ple_path: str = ""
    ple_layers: str = "all"
    ple_conv_k: int = 4
    ple_zero_init: bool = False
    qwen4_ple_dir: str = ""
    qwen4_ple_layer: int = 1
    use_mini_engram: bool = False
    engram_rows: int = 262144
    engram_dim: int = 256
    engram_heads: int = 4
    engram_layer: int = 1
    engram_dropout: float = 0.0
    engram_wd: float = 0.0
    longctx_frac: float = 0.0          # Mix fraction (0..1) of length-filtered longctx_32k shard during long-ctx mid-training
    use_mtp: bool = False
    mtp_weight: float = 0.3
    mtp_depth: int = 1
    use_dmtp: bool = False
    dmtp_k: int = 4
    dmtp_weight: float = 0.2
    dmtp_detach: bool = True
    dmtp_start_frac: float = 0.8       # Activate dMTP in final 20% (mid-train/anneal); set 0.0 for immediate tests
    use_jepa: bool = False
    jepa_weight: float = 0.2
    jepa_span: int = 32
    jepa_mode: str = "cosine"
    jepa_horizons: str = "1"
    jepa_temp: float = 0.1
    jepa_reg_weight: float = 0.0
    jepa_ctx_layer: int = -1
    jepa_pool: str = "mean"
    jepa_ema_layers: int = 0
    jepa_ema_decay: float = 0.996
    jepa_diff_depth: int = 3
    jepa_diff_samples: int = 2
    pk_teacher: str = ""               # HF model ID for Cross-Tokenizer Plato's Key Distillation (e.g. google/gemma-4-E2B)
    pk_teacher_layer: int = 15         # Frozen teacher tap layer (1-indexed; 15/35 = 43% depth on Gemma-4-E2B)
    pk_tap_layer: int = 6              # Student tap layer (1-indexed; e.g. 6/12 = 50% depth)
    pk_mode: str = "ortho"             # "ortho" (Plato's Key Procrustes SVD) or "linear" (FitNets ablation)
    pk_weight: float = 0.5             # Loss weight for Plato's Key distillation objective
    pk_micro_count: int = 1            # Number of micro-batches per optimizer step to run teacher alignment on
    pk_max_seqs: int = 0               # Optional cap on sequences per active micro-batch (0 = full micro_batch_size)
    pk_ema_decay: float = 0.90         # EMA decay for Procrustes cross-covariance matrix
    pk_warmup_steps: int = 20          # Linear warmup steps for pk_weight while R locks in
    use_moe: bool = False
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_expert_dim: int = 1024
    moe_shared_dim: int = 1024
    moe_first_layer: int = 2
    moe_layers: str = ""
    moe_bias_lr: float = 0.001

    # Batching
    micro_batch_size: int = 32         # Sequences per micro-step (32 * 2048 = 65,536 tok)
    total_batch_tokens: int = 262_144  # Effective batch size per optimizer step (0.25M tokens)

    # Budget (stop on whichever limit is reached first; max_steps=0 means time-budget only)
    time_budget_s: float = 900.0       # 15-minute Tier-1 baseline by default
    max_steps: int = 0

    # Optimizer & WSD schedule
    optimizer: str = "muon"            # "muon" (NorMuon + AdamW) or "adamw"
    lr: float = 6e-4                   # Peak LR for pure AdamW mode
    min_lr_ratio: float = 0.1          # Cooldown floor as a fraction of peak LR
    muon_lr: float = 0.02              # Peak LR for 2D Transformer weights in Muon
    muon_wd: float = 0.2               # Cautious weight decay for Muon groups
    muon_momentum: float = 0.95        # Target Muon momentum (warmed 0.85 -> 0.95)
    muon_hyperball: bool = False       # Beam-2 MuonH: pin 2D weights to uniform ||W||_F = scale * sqrt(d_out)
    muon_hyperball_scale: float = 1.0  # Hyperball radius scale c (RMS(W) = c / sqrt(d_in))
    per_head_muon: bool = False        # Kimi K3 Per-Head Muon: orthogonalize Q/K/V/O attention slices per head
    embed_row_pin: bool = False        # Beam-2: pin embedding/lm_head rows to unit L2 norm (auto enables logit_scale)
    embed_lr: float = 0.008            # AdamW LR for tied wte / lm_head embeddings
    scalar_lr: float = 0.003           # AdamW LR for small gates (c_gate) & 1D params
    weight_decay: float = 0.1          # AdamW weight decay (pure AdamW mode)
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_frac: float = 0.05          # 0% -> 5%: linear warmup
    cooldown_frac: float = 0.20        # 80% -> 100%: linear LR decay + Stage 2 data mix
    lr_schedule: str = "wsd"           # "wsd" (warmup-stable-decay) or "cosine" (ideal for norm-pinned MuonH)

    # Precision, kernels & runtime
    seed: int = 42
    compile: bool = True
    backend: str = "inductor"          # "inductor", "laminar-inductor", "laminar", or "eager"
    laminar_root: str = ""             # Optional path to hxyulin/laminar checkout
    laminar_ce: bool = False           # Use Laminar 2-pass online Cross-Entropy kernel
    laminar_fa2: bool = False          # Use Laminar Tensor Core FA2 Fwd+Bwd (non-varlen causal)
    laminar_rmsnorm: bool = False      # Use Laminar register-cached RMSNorm Fwd+Bwd
    use_fp8: bool = True               # Blackwell MXFP8 or Ada/Hopper TensorWise FP8 (auto-disabled if unsupported)
    use_fused_ce: bool = True          # Chunked in-place Triton CE (avoids 4.3 GB logits spike)
    log_every: int = 10
    save_every_s: float = 0.0          # Periodic checkpoint interval in train seconds (0 = end only)
    eval_every_s: float = 0.0          # Periodic mid-run BPB eval interval in train seconds (0 = end only)
    run_name: str = "gpt2_v0_baseline"
    out_dir: str = "runs"
    init_from: str = ""                # Optional checkpoint dir to warm-start / continue pretraining from
    skip_eval: bool = False
    gpu_peak_tflops: float = 0.0       # 0 = auto-detect BF16 TC peak (5090=419, 4090=165.2, H100=989)
    wandb: bool = True
    wandb_project: str = "autoresearch-v2"
    wandb_host: str = os.environ.get("WANDB_BASE_URL", "")


def build_optimizer(model: GPT, cfg: TrainConfig, device: torch.device) -> torch.optim.Optimizer:
    """Build either NorMuon+AdamW (default) or pure fused AdamW with base_lr on every group."""
    if cfg.optimizer == "muon":
        return build_muon_adamw(
            model,
            muon_lr=cfg.muon_lr,
            muon_wd=cfg.muon_wd,
            muon_momentum=cfg.muon_momentum,
            embed_lr=cfg.embed_lr,
            scalar_lr=cfg.scalar_lr,
            betas=(0.8, cfg.beta2),
            use_compile=(cfg.compile and device.type == "cuda"),
            hyperball=cfg.muon_hyperball,
            hyperball_scale=cfg.muon_hyperball_scale,
            embed_row_pin=cfg.embed_row_pin,
            per_head_muon=cfg.per_head_muon,
            engram_wd=cfg.engram_wd,
        )

    decay_params = []
    nodecay_params = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if p.ndim >= 2 and "wte" not in name and "wpe" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay, "base_lr": cfg.lr},
        {"params": nodecay_params, "weight_decay": 0.0, "base_lr": cfg.lr},
    ]
    return torch.optim.AdamW(
        groups,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        fused=(device.type == "cuda"),
    )


def get_wsd_lr_mult(progress: float, cfg: TrainConfig) -> float:
    """LR multiplier over progress in [0, 1] supporting WSD and Cosine schedules."""
    progress = max(0.0, min(1.0, progress))
    if cfg.warmup_frac > 0.0 and progress < cfg.warmup_frac:
        return progress / cfg.warmup_frac
    if cfg.lr_schedule == "cosine":
        t = (progress - cfg.warmup_frac) / max(1.0 - cfg.warmup_frac, 1e-6)
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * t))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cos_decay
    cooldown_start = 1.0 - cfg.cooldown_frac
    if cfg.cooldown_frac > 0.0 and progress > cooldown_start:
        t = (progress - cooldown_start) / cfg.cooldown_frac
        return 1.0 + t * (cfg.min_lr_ratio - 1.0)
    return 1.0


def save_checkpoint(model: GPT, train_cfg, save_dir: str, extra_meta: dict) -> str:
    """Atomically save config.json + model weights (safetensors if installed, else .pt)."""
    os.makedirs(save_dir, exist_ok=True)
    train_blob = train_cfg if isinstance(train_cfg, dict) else asdict(train_cfg)
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(
            {
                "model": model.cfg.to_dict(),
                "train": train_blob,
                "meta": extra_meta,
            },
            f,
            indent=2,
        )

    # Deduplicate tied weights cleanly for safetensors compatibility
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    try:
        from safetensors.torch import save_file

        if model.cfg.tie_weights and "lm_head.weight" in state and "wte.weight" in state:
            # safetensors forbids shared storage aliases; store wte.weight once and retie on load
            state.pop("lm_head.weight")
        ckpt_path = os.path.join(save_dir, "model.safetensors")
        tmp_path = ckpt_path + ".tmp"
        save_file(state, tmp_path)
        os.replace(tmp_path, ckpt_path)
    except ImportError:
        ckpt_path = os.path.join(save_dir, "model.pt")
        tmp_path = ckpt_path + ".tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, ckpt_path)
    return ckpt_path


def init_wandb(cfg: TrainConfig, model_cfg: GPTConfig, total_params: int, non_emb_params: int):
    """Initialize self-hosted Weights & Biases run if enabled & installed."""
    if not cfg.wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("[warn] wandb not installed; continuing without W&B tracking.")
        return None

    if cfg.wandb_host:
        os.environ.setdefault("WANDB_BASE_URL", cfg.wandb_host)

    run = wandb.init(
        project=cfg.wandb_project,
        name=cfg.run_name,
        config={
            **asdict(cfg),
            **model_cfg.to_dict(),
            "total_params_m": round(total_params / 1e6, 2),
            "non_emb_params_m": round(non_emb_params / 1e6, 2),
        },
    )
    return run


@torch.no_grad()
def generate_samples(model: GPT, device: torch.device, max_new_tokens: int = 80) -> list[tuple[str, str]]:
    """Generate short qualitative samples on fixed prompts to track quality across runs."""
    was_training = model.training
    model.eval()
    samples: list[tuple[str, str]] = []
    try:
        tok = MultiDomainTokenizer.from_directory()
        use_amp = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            for tag, prompt in SAMPLE_PROMPTS:
                ids = tok.encode(prompt, prepend="<|bos|>")
                idx = torch.tensor([ids], dtype=torch.long, device=device)
                out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40)
                text = tok.decode(out[0].tolist())
                samples.append((tag, text))
    except Exception as exc:
        print(f"[warn] sample generation skipped: {exc}")
    finally:
        if was_training:
            model.train()
    return samples


def detect_gpu_peak_tflops(device: torch.device) -> float:
    """Return dense BF16 Tensor Core peak TFLOP/s (FP32 accum) for MFU reporting."""
    if device.type != "cuda":
        return 0.0
    name = torch.cuda.get_device_name(device).upper()
    if "5090" in name:
        return 419.0
    if "4090" in name:
        return 165.2
    if "H100" in name or "H200" in name:
        return 989.0
    if "B200" in name or "B100" in name:
        return 2250.0
    if "A100" in name:
        return 312.0
    if "L40" in name or "6000 ADA" in name:
        return 362.0
    cap = torch.cuda.get_device_capability(device)
    return 419.0 if cap[0] >= 12 else 165.2


def train(cfg: TrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.manual_seed_all(cfg.seed)
        torch.set_float32_matmul_precision("high")  # Enable TF32 for any fp32 matmuls
    if cfg.gpu_peak_tflops <= 0.0:
        cfg.gpu_peak_tflops = detect_gpu_peak_tflops(device) if use_cuda else 1.0

    # 1. Build model (auto-detect vocab_size & special IDs from active tokenizer cache, e.g. 32k or 40k SuperBPE)
    vocab_size = VOCAB_SIZE
    bos_token_id = 32752
    mask_token_id = 32755
    try:
        _tok = MultiDomainTokenizer.from_directory()
        vocab_size = _tok.get_vocab_size()
        bos_token_id = _tok.bos_id
        mask_token_id = _tok.mask_id
    except Exception as _exc:
        print(f"[warn] tokenizer auto-detect fallback to 32768: {_exc}")

    fp8_kind = fp8_mode(device) if (cfg.use_fp8 and use_cuda) else "none"
    fp8_active = fp8_kind != "none"
    model_cfg = GPTConfig(
        vocab_size=vocab_size,
        bos_token_id=bos_token_id,
        mask_token_id=mask_token_id,
        seq_len=cfg.seq_len,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_kv_head=cfg.n_kv_head,
        attn_type=cfg.attn_type,
        layer_pattern=cfg.layer_pattern,
        kv_lora_rank=cfg.kv_lora_rank,
        n_embd=cfg.n_embd,
        use_rope=cfg.use_rope,
        rope_base=cfg.rope_base,
        rope_yarn=cfg.rope_yarn,
        rope_orig_seq_len=cfg.rope_orig_seq_len,
        use_grad_checkpoint=cfg.use_grad_checkpoint,
        norm_type=cfg.norm_type,
        use_qk_norm=cfg.use_qk_norm,
        use_value_norm=cfg.use_value_norm,
        mlp_act=cfg.mlp_act,
        use_attn_gate=cfg.use_attn_gate,
        use_doc_mask=cfg.use_doc_mask,
        resid_type=cfg.resid_type,
        attnres_blocks=cfg.attnres_blocks,
        attnres_mode=cfg.attnres_mode,
        attnres_window=cfg.attnres_window,
        canon_layers=cfg.canon_layers,
        canon_k=cfg.canon_k,
        mhc_streams=cfg.mhc_streams,
        use_branch_scale=cfg.use_branch_scale,
        use_logit_scale=(cfg.use_logit_scale or cfg.embed_row_pin),
        use_value_residual=cfg.use_value_residual,
        use_x0_skip=cfg.use_x0_skip,
        swa_window=cfg.swa_window,
        swa_global_every=cfg.swa_global_every,
        recur_loops=cfg.recur_loops,
        recur_prelude=cfg.recur_prelude,
        recur_coda=cfg.recur_coda,
        recur_spec=cfg.recur_spec,
        recur_adaptive=cfg.recur_adaptive,
        recur_aux_weight=cfg.recur_aux_weight,
        qk_log_alpha=cfg.qk_log_alpha,
        qk_log_floor=cfg.qk_log_floor,
        qk_log_all_layers=cfg.qk_log_all_layers,
        ple_path=cfg.ple_path,
        ple_layers=cfg.ple_layers,
        ple_conv_k=cfg.ple_conv_k,
        ple_zero_init=cfg.ple_zero_init,
        qwen4_ple_dir=cfg.qwen4_ple_dir,
        qwen4_ple_layer=cfg.qwen4_ple_layer,
        use_mini_engram=cfg.use_mini_engram,
        engram_rows=cfg.engram_rows,
        engram_dim=cfg.engram_dim,
        engram_heads=cfg.engram_heads,
        engram_layer=cfg.engram_layer,
        engram_dropout=cfg.engram_dropout,
        use_mtp=cfg.use_mtp,
        mtp_weight=cfg.mtp_weight,
        mtp_depth=cfg.mtp_depth,
        use_dmtp=cfg.use_dmtp,
        dmtp_k=cfg.dmtp_k,
        dmtp_weight=cfg.dmtp_weight,
        dmtp_detach=cfg.dmtp_detach,
        use_jepa=cfg.use_jepa,
        jepa_weight=cfg.jepa_weight,
        jepa_span=cfg.jepa_span,
        jepa_mode=cfg.jepa_mode,
        jepa_horizons=cfg.jepa_horizons,
        jepa_temp=cfg.jepa_temp,
        jepa_reg_weight=cfg.jepa_reg_weight,
        jepa_ctx_layer=cfg.jepa_ctx_layer,
        jepa_pool=cfg.jepa_pool,
        jepa_ema_layers=cfg.jepa_ema_layers,
        jepa_ema_decay=cfg.jepa_ema_decay,
        jepa_diff_depth=cfg.jepa_diff_depth,
        jepa_diff_samples=cfg.jepa_diff_samples,
        use_moe=cfg.use_moe,
        moe_num_experts=cfg.moe_num_experts,
        moe_top_k=cfg.moe_top_k,
        moe_expert_dim=cfg.moe_expert_dim,
        moe_shared_dim=cfg.moe_shared_dim,
        moe_first_layer=cfg.moe_first_layer,
        moe_layers=cfg.moe_layers,
        use_fp8=fp8_active,
        use_fused_ce=cfg.use_fused_ce,
    )
    raw_model = GPT(model_cfg).to(device)
    prev_tokens = 0
    prev_steps = 0
    if cfg.init_from:
        ckpt_st = os.path.join(cfg.init_from, "model.safetensors")
        ckpt_pt = os.path.join(cfg.init_from, "model.pt")
        if os.path.exists(ckpt_st):
            from safetensors.torch import load_file

            state = load_file(ckpt_st, device=str(device))
        elif os.path.exists(ckpt_pt):
            state = torch.load(ckpt_pt, map_location=device, weights_only=True)
        else:
            raise FileNotFoundError(f"No model.safetensors or model.pt found in {cfg.init_from}")
        if model_cfg.tie_weights and "wte.weight" in state and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["wte.weight"]
        missing, unexpected = raw_model.load_state_dict(state, strict=False)
        non_opt_missing = [
            k for k in missing
            if not (k.startswith("dmtp_head.") or k.endswith(".qk_log_alpha"))
        ]
        if non_opt_missing or unexpected:
            raise RuntimeError(
                f"Strict checkpoint mismatch on --init-from {cfg.init_from}: "
                f"missing={non_opt_missing}, unexpected={unexpected}"
            )
        if model_cfg.tie_weights:
            raw_model.lm_head.weight = raw_model.wte.weight
        prev_cfg_path = os.path.join(cfg.init_from, "config.json")
        if os.path.exists(prev_cfg_path):
            with open(prev_cfg_path) as f:
                prev_meta = json.load(f).get("meta", {})
                prev_tokens = int(prev_meta.get("total_tokens", 0))
                prev_steps = int(prev_meta.get("steps", 0))
        print(
            f"Init-From   : {cfg.init_from} "
            f"(prev_steps={prev_steps}, prev_tokens={prev_tokens/1e9:.3f}B, "
            f"missing={len(missing)}, unexpected={len(unexpected)})"
        )
    elif cfg.muon_hyperball or cfg.embed_row_pin:
        init_hyperball_weights(
            raw_model,
            hyperball=cfg.muon_hyperball,
            hyperball_scale=cfg.muon_hyperball_scale,
            embed_row_pin=cfg.embed_row_pin,
            embed_row_radius=1.0,
            per_head_muon=cfg.per_head_muon,
        )
    total_params = raw_model.num_parameters(non_embedding=False)
    active_params = raw_model.active_parameters(non_embedding=False)
    non_emb_params = raw_model.active_parameters(non_embedding=True)
    # Exact fwd+bwd FLOPs/token: active transformer blocks + lm_head + full causal self-attention
    flops_per_token = (
        6.0 * non_emb_params
        + 6.0 * vocab_size * cfg.n_embd
        + 12.0 * cfg.n_layer * cfg.n_embd * cfg.seq_len
    )

    # 2. Compute gradient accumulation steps
    tokens_per_micro = cfg.micro_batch_size * cfg.seq_len
    assert cfg.total_batch_tokens % tokens_per_micro == 0, (
        f"total_batch_tokens ({cfg.total_batch_tokens}) must be a multiple of "
        f"micro_batch_size * seq_len ({tokens_per_micro})"
    )
    grad_accum_steps = cfg.total_batch_tokens // tokens_per_micro

    prec_label = (
        "MXFP8 (1x32 E8M0)"
        if fp8_kind == "mxfp8"
        else ("Ada FP8 (E4M3FN TensorWise)" if fp8_kind == "ada_fp8" else "BF16")
    )
    print(f"=== Run: {cfg.run_name} ===")
    print(f"Device      : {device}" + (f" ({torch.cuda.get_device_name(0)}, {cfg.gpu_peak_tflops:.1f} TF BF16)" if use_cuda else ""))
    print(f"Model       : {cfg.n_layer}L / {cfg.n_embd}d / {cfg.n_head}H | seq_len={cfg.seq_len} | vocab={vocab_size}")
    print(f"Precision   : {prec_label} | fused_ce={cfg.use_fused_ce} | backend={cfg.backend}")
    print(f"Params      : {total_params / 1e6:.2f}M total / {active_params / 1e6:.2f}M active ({non_emb_params / 1e6:.2f}M active non-emb) | {flops_per_token/1e6:.1f} MFLOP/tok")
    print(f"Batch       : micro={cfg.micro_batch_size} x accum={grad_accum_steps} = {cfg.total_batch_tokens:,} tok/step")

    # Configure Laminar PyTorch backend & custom CUDA ops when requested.
    # For `laminar-inductor`, enable Laminar's 2-pass online CE by default (matches peak MFU)
    # and keep FA2 / RMSNorm opt-in via `--laminar-fa2` / `--laminar-rmsnorm`.
    # For pure `laminar`, enable all three Laminar training kernels by default.
    use_pure_laminar = cfg.backend == "laminar"
    use_laminar_hybrid = cfg.backend == "laminar-inductor"
    want_lam_ce = cfg.laminar_ce or use_pure_laminar or use_laminar_hybrid
    want_lam_fa2 = cfg.laminar_fa2 or use_pure_laminar
    want_lam_rms = cfg.laminar_rmsnorm or use_pure_laminar
    if use_pure_laminar or use_laminar_hybrid or want_lam_ce or want_lam_fa2 or want_lam_rms:
        from laminar_backend import configure_laminar_ops, register_laminar_torch_backend

        reg = register_laminar_torch_backend(cfg.laminar_root or None)
        configure_laminar_ops(
            use_ce=want_lam_ce,
            use_fa2=want_lam_fa2,
            use_rmsnorm=want_lam_rms,
            laminar_root=cfg.laminar_root or None,
        )
        print(
            f"Laminar     : lib={reg['info']['runtime_lib']} | "
            f"ce={want_lam_ce} fa2={want_lam_fa2} rmsnorm={want_lam_rms}"
        )

    run = init_wandb(cfg, model_cfg, total_params, non_emb_params)

    try:
        # 3. Optimizer & optional torch.compile
        optimizer = build_optimizer(raw_model, cfg, device)
        # Pre-warm FlashAttention handle outside Dynamo so varlen attention compiles with 0 graph breaks
        if use_cuda and cfg.use_doc_mask and not want_lam_fa2:
            get_flash_attn()
        if cfg.compile and cfg.backend != "eager" and use_cuda:
            torch._dynamo.config.cache_size_limit = 64
            torch._dynamo.config.recompile_limit = 64
            model = torch.compile(raw_model, backend=cfg.backend)
        else:
            model = raw_model

        # 4. Zero-overhead multi-domain dataloader (starts on Stage 1 weights; blends longctx shard if requested)
        s1_weights = dict(STAGE1_WEIGHTS)
        s2_weights = dict(STAGE2_WEIGHTS)
        if cfg.longctx_frac > 0.0:
            lf = min(1.0, max(0.0, cfg.longctx_frac))
            s1_weights = {k: v * (1.0 - lf) for k, v in s1_weights.items()}
            s2_weights = {k: v * (1.0 - lf) for k, v in s2_weights.items()}
            s1_weights["longctx"] = lf
            s2_weights["longctx"] = lf
            print(f"LongCtx Mix : {lf*100:.0f}% genuine longctx docs + {(1.0-lf)*100:.0f}% standard replay")
        loader = MixedTokenLoader(
            batch_size=cfg.micro_batch_size,
            seq_len=cfg.seq_len,
            weights=s1_weights,
            device=device,
            seed=cfg.seed,
        )
        pk_distiller = None
        if cfg.pk_teacher:
            from ple.platos_distill import PlatosKeyDistiller

            pk_distiller = PlatosKeyDistiller(
                teacher_hf=cfg.pk_teacher,
                teacher_layer=cfg.pk_teacher_layer,
                student_dim=cfg.n_embd,
                device=device,
                mode=cfg.pk_mode,
                ema_decay=cfg.pk_ema_decay,
                warmup_steps=cfg.pk_warmup_steps,
            )
            cal_loader = MixedTokenLoader(
                batch_size=cfg.micro_batch_size,
                seq_len=cfg.seq_len,
                weights=s1_weights,
                device=device,
                seed=cfg.seed + 999,
            )
            pk_distiller.calibrate(cal_loader, n_batches=4, max_seqs_per_batch=min(8, cfg.micro_batch_size))
            del cal_loader
        data_iter = iter(loader)
        in_stage2 = False
        cooldown_start = 1.0 - cfg.cooldown_frac

        # 5. Training loop (time starts after first compiled warmup step so compile latency isn't counted)
        save_dir = os.path.join(cfg.out_dir, cfg.run_name)
        eval_bs = min(16, max(4, cfg.micro_batch_size))
        model.train()
        step = 0
        total_tokens = 0
        timed_tokens = 0
        train_elapsed_s = 0.0
        last_save_s = 0.0
        last_eval_s = 0.0
        ema_loss = None

        while True:
            # Compute training progress in [0, 1]
            if cfg.max_steps > 0 and cfg.time_budget_s > 0:
                progress = max(step / cfg.max_steps, train_elapsed_s / cfg.time_budget_s)
            elif cfg.max_steps > 0:
                progress = step / cfg.max_steps
            else:
                progress = train_elapsed_s / max(cfg.time_budget_s, 1e-6)

            if step > 0 and progress >= 1.0:
                break

            # Switch data mixture live when entering Stage 2 WSD cooldown
            if not in_stage2 and progress >= cooldown_start:
                loader.set_weights(s2_weights)
                in_stage2 = True
                print(f"[step {step:5d}] Entering Stage 2 WSD cooldown (progress={progress:.3f})")

            # Update learning rate (and Muon momentum warmup + WD decay)
            lr_mult = get_wsd_lr_mult(progress, cfg)
            muon_mom = 0.85 + min(1.0, step / 150.0) * (cfg.muon_momentum - 0.85)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * lr_mult
                if group.get("kind") == "muon":
                    group["momentum"] = muon_mom
                    group["weight_decay"] = group["base_wd"] * (1.0 - progress)
            lr = (cfg.muon_lr if cfg.optimizer == "muon" else cfg.lr) * lr_mult

            if model_cfg.use_dmtp:
                raw_model._dmtp_enabled = progress >= cfg.dmtp_start_frac
            if model_cfg.recur_adaptive and raw_model._recur_max_iter > 1:
                raw_model._active_loop_cap = int(torch.randint(1, raw_model._recur_max_iter + 1, ()).item())

            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            # Gradient accumulation over micro-batches (cache MXFP8 weights across accum micro-batches)
            optimizer.zero_grad(set_to_none=True)
            if pk_distiller is not None:
                pk_distiller.zero_grad()
            loss_accum = torch.zeros((), device=device)
            pk_micros = min(cfg.pk_micro_count, grad_accum_steps) if pk_distiller is not None else 0
            pk_w_eff = (cfg.pk_weight * pk_distiller.warmup_mult(step)) if pk_distiller is not None else 0.0
            with mxfp8_weight_cache(enabled=fp8_active and grad_accum_steps > 1):
                for mb_i in range(grad_accum_steps):
                    x, y, _ = next(data_iter)
                    use_pk_mb = pk_distiller is not None and mb_i < pk_micros
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                        if use_pk_mb:
                            loss, h_tap = model(x, y, reduction="mean", tap_layer=cfg.pk_tap_layer)
                        else:
                            loss = model(x, y, reduction="mean")
                        scaled_loss = loss / grad_accum_steps
                    if use_pk_mb:
                        loss_pk = pk_distiller.compute_loss(h_tap, x, step=step, max_seqs=cfg.pk_max_seqs)
                        scaled_loss = scaled_loss + (pk_w_eff / float(pk_micros)) * loss_pk
                    scaled_loss.backward()
                    loss_accum += loss.detach() / grad_accum_steps

            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item()
            optimizer.step()
            if pk_distiller is not None:
                pk_distiller.step_optimizer(lr_mult)
            if model_cfg.use_jepa and model_cfg.jepa_ema_layers > 0:
                raw_model.update_jepa_ema()
            if model_cfg.use_moe and cfg.moe_bias_lr > 0.0:
                with torch.no_grad():
                    for blk in raw_model.blocks:
                        if isinstance(blk.mlp, MoEMLP):
                            c = blk.mlp.last_counts
                            blk.mlp.expert_bias.add_(torch.sign(c.mean() - c), alpha=cfg.moe_bias_lr).clamp_(-2.0, 2.0)

            if model_cfg.use_dmtp:
                raw_model._dmtp_enabled = progress >= cfg.dmtp_start_frac
            if model_cfg.recur_adaptive and raw_model._recur_max_iter > 1:
                raw_model._active_loop_cap = int(torch.randint(1, raw_model._recur_max_iter + 1, ()).item())

            if use_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            loss_val = loss_accum.item()

            step += 1
            total_tokens += cfg.total_batch_tokens
            # Exclude step 1 from wall-clock timer if torch.compile is tracing/compiling kernels
            if step > 1 or not cfg.compile:
                train_elapsed_s += dt
                timed_tokens += cfg.total_batch_tokens

            ema_loss = loss_val if ema_loss is None else 0.9 * ema_loss + 0.1 * loss_val

            if step == 1 or step % cfg.log_every == 0:
                tok_per_s = cfg.total_batch_tokens / max(dt, 1e-6)
                mfu_pct = 100.0 * (flops_per_token * tok_per_s) / (cfg.gpu_peak_tflops * 1e12)
                stage_tag = "S2" if in_stage2 else "S1"
                pk_str = (
                    f" | pk_cos {pk_distiller.last_cos:.3f} (n={pk_distiller.last_n_aligned})"
                    if pk_distiller is not None
                    else ""
                )
                print(
                    f"step {step:5d} | {stage_tag} | loss {loss_val:.4f} (ema {ema_loss:.4f}) "
                    f"| lr {lr:.2e} | gnorm {grad_norm:.2f} | {tok_per_s/1e3:6.1f}k tok/s "
                    f"| mfu {mfu_pct:4.1f}% | {train_elapsed_s:6.1f}s | {total_tokens/1e6:7.1f}M tok{pk_str}"
                )
                if run is not None:
                    run.log(
                        {
                            "train/loss": loss_val,
                            "train/ema_loss": ema_loss,
                            "train/lr": lr,
                            "train/grad_norm": grad_norm,
                            "train/tok_per_s": tok_per_s,
                            "train/mfu_pct": mfu_pct,
                            "train/tokens_m": total_tokens / 1e6,
                            "train/stage": 2 if in_stage2 else 1,
                        },
                        step=step,
                    )

            # Periodic checkpointing (outside train_elapsed_s so wall-clock training budget is preserved)
            if cfg.save_every_s > 0.0 and (train_elapsed_s - last_save_s) >= cfg.save_every_s:
                last_save_s = train_elapsed_s
                cur_avg_tok_s = timed_tokens / max(train_elapsed_s, 1e-6)
                mid_meta = {
                    "steps": step,
                    "total_tokens": total_tokens,
                    "train_elapsed_s": round(train_elapsed_s, 2),
                    "avg_tok_per_s": round(cur_avg_tok_s, 1),
                    "final_train_loss": round(ema_loss or 0.0, 6),
                    "total_params": total_params,
                    "active_params": active_params,
                    "non_emb_params": non_emb_params,
                    "partial": True,
                }
                ckpt_latest = save_checkpoint(raw_model, cfg, save_dir, mid_meta)
                print(f"[ckpt @ step {step:5d} | {train_elapsed_s/3600:.2f}h | {total_tokens/1e9:.2f}B tok] saved {ckpt_latest}", flush=True)

            # Periodic mid-run validation BPB probe (outside train_elapsed_s)
            if cfg.eval_every_s > 0.0 and (train_elapsed_s - last_eval_s) >= cfg.eval_every_s:
                last_eval_s = train_elapsed_s
                if use_cuda:
                    torch.cuda.empty_cache()
                mid_report = evaluate_bpb_suite(
                    raw_model,
                    batch_size=eval_bs,
                    seq_len=min(cfg.seq_len, DEFAULT_SEQ_LEN),
                    device=device,
                    save_json=os.path.join(save_dir, f"eval_bpb_step{step:06d}.json"),
                )
                print(
                    f"[mid-eval @ step {step:5d} | {total_tokens/1e9:.2f}B tok] "
                    f"composite_bpb={mid_report['composite_bpb']:.6f} | "
                    + " ".join(f"{k}={v:.4f}" for k, v in mid_report["domain_bpb"].items()),
                    flush=True,
                )
                if run is not None:
                    mid_metrics = {"val/composite_bpb": mid_report["composite_bpb"]}
                    for dom, val in mid_report["domain_bpb"].items():
                        mid_metrics[f"val/{dom}_bpb"] = val
                    run.log(mid_metrics, step=step)
                model.train()
                if use_cuda:
                    torch.cuda.empty_cache()

        avg_tok_s = timed_tokens / max(train_elapsed_s, 1e-6)
        print(f"\nTraining complete: {step} steps, {total_tokens/1e6:.2f}M tokens in {train_elapsed_s:.1f}s ({avg_tok_s/1e3:.1f}k tok/s)")

        # 6. Save checkpoint
        meta = {
            "steps": step,
            "total_tokens": total_tokens,
            "cumulative_steps": prev_steps + step,
            "cumulative_tokens": prev_tokens + total_tokens,
            "init_from": cfg.init_from,
            "train_elapsed_s": round(train_elapsed_s, 2),
            "avg_tok_per_s": round(avg_tok_s, 1),
            "final_train_loss": round(ema_loss or 0.0, 6),
            "total_params": total_params,
            "active_params": active_params,
            "non_emb_params": non_emb_params,
        }
        ckpt_path = save_checkpoint(raw_model, cfg, save_dir, meta)
        print(f"Checkpoint saved to {ckpt_path}")

        # 7. Run 6-domain + position-bucketed long-context validation BPB suite
        if pk_distiller is not None:
            del pk_distiller
            pk_distiller = None
        raw_model._active_loop_cap = 0
        if not cfg.skip_eval:
            if use_cuda:
                torch.cuda.empty_cache()
            report = evaluate_bpb_suite(
                raw_model,
                batch_size=eval_bs,
                seq_len=min(cfg.seq_len, DEFAULT_SEQ_LEN),
                device=device,
                save_json=os.path.join(save_dir, "eval_bpb.json"),
            )
            print("\n" + format_bpb_report(report))

            if run is not None:
                eval_metrics = {
                    "val/composite_bpb": report["composite_bpb"],
                    "summary/avg_tok_per_s": avg_tok_s,
                    "summary/total_tokens_m": total_tokens / 1e6,
                }
                for dom, val in report["domain_bpb"].items():
                    eval_metrics[f"val/{dom}_bpb"] = val
                for bucket, val in report.get("longdoc_pos_bpb", {}).items():
                    eval_metrics[f"longdoc/{bucket}"] = val
                run.log(eval_metrics, step=step)
                run.summary.update(eval_metrics)

            samples = generate_samples(raw_model, device=device)
            if samples:
                print("\n=== Sample Generations ===")
                for tag, text in samples:
                    print(f"[{tag}] {text[:240].replace(chr(10), ' ')}")
                if run is not None:
                    import wandb

                    table = wandb.Table(columns=["prompt", "completion"], data=samples)
                    run.log({"samples": table}, step=step)
    finally:
        if run is not None:
            run.finish()


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Vanilla GPT-2 Day-0 Pretraining")
    p.add_argument("--run-name", type=str, default="gpt2_v0_baseline")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--init-from", type=str, default="", help="Optional checkpoint directory to warm-start / continue from")
    p.add_argument("--n-layer", type=int, default=12)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--n-kv-head", type=int, default=4)
    p.add_argument("--attn-type", type=str, default="gqa", choices=["mha", "gqa", "mla"])
    p.add_argument("--layer-pattern", type=str, default="A")
    p.add_argument("--kv-lora-rank", type=int, default=256)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--micro-batch-size", type=int, default=32)
    p.add_argument("--total-batch-tokens", type=int, default=262_144)
    p.add_argument("--time-budget-s", type=float, default=900.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"])
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--cooldown-frac", type=float, default=0.20)
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--muon-wd", type=float, default=0.2)
    p.add_argument("--muon-hyperball", action="store_true", help="Beam-2 MuonH Frobenius norm-pinned 2D updates")
    p.add_argument("--muon-hyperball-scale", type=float, default=1.0, help="MuonH radius scale c (RMS=c/sqrt(d_in))")
    p.add_argument("--per-head-muon", action="store_true", help="Kimi K3 Per-Head Muon on Q/K/V/O attention slices")
    p.add_argument("--embed-row-pin", action="store_true", help="Beam-2 row-norm pinned embeddings/head (+ logit_scale)")
    p.add_argument("--branch-scale", action="store_true", help="Learnable per-sublayer residual branch scalars")
    p.add_argument("--logit-scale", action="store_true", help="Learnable final logit temperature scalar")
    p.add_argument("--value-residual", action="store_true", help="ResFormer / Modded-NanoGPT v0 value residual across layers")
    p.add_argument("--x0-skip", action="store_true", help="Learnable x0 input-embedding residual skip per layer")
    p.add_argument("--swa-window", type=int, default=0, help="Hybrid Sliding-Window Attention window size (e.g. 512)")
    p.add_argument("--swa-global-every", type=int, default=4, help="Keep every K-th layer global full-causal (4 = 3:1)")
    p.add_argument("--recur-loops", type=int, default=1, help="Huginn-style recurrent-depth core loops (e.g. 2)")
    p.add_argument("--recur-prelude", type=int, default=2)
    p.add_argument("--recur-coda", type=int, default=2)
    p.add_argument("--recur-spec", type=str, default="", help="Multi-stage AttnRes looping spans, e.g. '3-10x2' or '3-6x2,11-14x2'")
    p.add_argument("--recur-adaptive", action="store_true", help="Sample loop depth 1..R during training for test-time scaling")
    p.add_argument("--recur-aux-weight", type=float, default=0.0, help="Pass-1 deep supervision auxiliary CE weight on looped models")
    p.add_argument("--qk-log-alpha", type=float, default=0.0, help="SSMax log-scaling alpha on global attention (e.g. 0.15)")
    p.add_argument("--qk-log-floor", type=int, default=2048, help="Position floor for SSMax log-scaling")
    p.add_argument("--qk-log-all-layers", action="store_true", help="Apply SSMax to SWA layers too (clamped at swa_window)")
    p.add_argument("--ple-path", type=str, default="", help="Path to frozen donor PLE table (.pt) for Engram/PLE transfer")
    p.add_argument("--ple-layers", type=str, default="all", help="'all' or comma-separated layer indices (e.g. '1' or '1,5,9')")
    p.add_argument("--ple-conv-k", type=int, default=4, help="Causal depthwise conv kernel inside GatedPLELayer (0=off)")
    p.add_argument("--ple-zero-init", action="store_true", help="Zero-init PLE residual gates for continual pretraining")
    p.add_argument("--qwen4-ple-dir", type=str, default="", help="Local Qwen4-35B-A3B-NVFP4 dir for 20.5B RAM FP8 PLE")
    p.add_argument("--qwen4-ple-layer", type=int, default=1, help="Layer index for Qwen4 PLE injection (default: 1)")
    p.add_argument("--mini-engram", action="store_true", help="Trainable from-scratch GPU-native hashed 2/3-gram Engram table")
    p.add_argument("--engram-rows", type=int, default=262144, help="Hash slots per head for Mini-Engram (default: 262144)")
    p.add_argument("--engram-dim", type=int, default=256, help="Total Mini-Engram feature dim across heads (default: 256)")
    p.add_argument("--engram-heads", type=int, default=4, help="Number of Mini-Engram hash heads (default: 4)")
    p.add_argument("--engram-layer", type=int, default=1, help="Layer index for Mini-Engram injection (default: 1)")
    p.add_argument("--engram-dropout", type=float, default=0.0, help="Feature dropout on Mini-Engram output (prevents backbone starvation)")
    p.add_argument("--engram-wd", type=float, default=0.0, help="AdamW weight decay on Mini-Engram table (e.g. 0.01)")
    p.add_argument("--longctx-frac", type=float, default=0.0, help="Fraction of length-filtered longctx shard in training mix (e.g. 0.5)")
    p.add_argument("--embed-lr", type=float, default=0.008)
    p.add_argument("--scalar-lr", type=float, default=0.003)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every-s", type=float, default=0.0, help="Periodic checkpoint save interval in train seconds")
    p.add_argument("--eval-every-s", type=float, default=0.0, help="Periodic mid-run BPB eval interval in train seconds")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument(
        "--backend",
        type=str,
        default="inductor",
        choices=["inductor", "laminar-inductor", "laminar", "eager"],
        help="torch.compile backend (laminar / laminar-inductor use hxyulin/laminar CUDA kernels)",
    )
    p.add_argument("--laminar-root", type=str, default="", help="Path to hxyulin/laminar checkout")
    p.add_argument("--laminar-ce", action="store_true", help="Enable Laminar 2-pass online Cross-Entropy")
    p.add_argument("--laminar-fa2", action="store_true", help="Enable Laminar TC FA2 Fwd+Bwd (non-varlen)")
    p.add_argument("--laminar-rmsnorm", action="store_true", help="Enable Laminar RMSNorm Fwd+Bwd")
    p.add_argument("--no-rope", action="store_true")
    p.add_argument("--rope-base", type=float, default=100000.0)
    p.add_argument("--rope-yarn", action="store_true", help="Enable YaRN NTK-by-parts RoPE scaling for 32k/64k extension")
    p.add_argument("--rope-orig-seq-len", type=int, default=2048, help="Original pretraining seq_len for YaRN scale factor")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable per-block activation checkpointing (for 32k/64k VRAM)")
    p.add_argument("--norm-type", type=str, default="rmsnorm", choices=["rmsnorm", "layernorm"])
    p.add_argument("--no-qk-norm", action="store_true")
    p.add_argument("--value-norm", action="store_true", help="Inkling-2-Mini parameterless RMSNorm on V per head")
    p.add_argument("--mlp-act", type=str, default="relu2", choices=["relu2", "situglu", "gelu"])
    p.add_argument("--no-attn-gate", action="store_true")
    p.add_argument("--no-doc-mask", action="store_true")
    p.add_argument("--resid-type", type=str, default="standard", choices=["standard", "attnres", "mhc", "hyperball"])
    p.add_argument("--attnres-blocks", type=int, default=4)
    p.add_argument("--attnres-mode", type=str, default="all", choices=["all", "pre_attn", "boundary"])
    p.add_argument("--attnres-window", type=int, default=0, help="ARLoop sliding-window depth attention (0=full history, >0=last W slabs)")
    p.add_argument("--canon-layers", type=str, default="", help="Canon layers: '' (off), 'a' (pre-attn), 'ac' (pre-attn + pre-mlp)")
    p.add_argument("--canon-k", type=int, default=4, help="Causal depthwise conv width for Canon layers")
    p.add_argument("--mhc-streams", type=int, default=4)
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--mtp-weight", type=float, default=0.3)
    p.add_argument("--mtp-depth", type=int, default=1, help="Sequential MTP depth (1=t+2, 2=t+2+t+3)")
    p.add_argument("--dmtp", action="store_true", help="Attach parallel K-slot Masked/Diffusion MTP drafter")
    p.add_argument("--dmtp-k", type=int, default=4, help="Number of parallel dMTP lookahead slots")
    p.add_argument("--dmtp-weight", type=float, default=0.2)
    p.add_argument("--no-dmtp-detach", action="store_true", help="Allow dMTP gradients into backbone (default: detached)")
    p.add_argument("--dmtp-start-frac", type=float, default=0.8, help="Progress fraction to activate dMTP (0.8 = final 20% anneal)")
    p.add_argument("--jepa", action="store_true")
    p.add_argument("--jepa-weight", type=float, default=0.2)
    p.add_argument("--jepa-span", type=int, default=32)
    p.add_argument("--jepa-mode", type=str, default="cosine", choices=["cosine", "infonce", "diffusion"])
    p.add_argument("--jepa-horizons", type=str, default="1")
    p.add_argument("--jepa-temp", type=float, default=0.1)
    p.add_argument("--jepa-reg-weight", type=float, default=0.0)
    p.add_argument("--jepa-ctx-layer", type=int, default=-1)
    p.add_argument("--jepa-pool", type=str, default="mean", choices=["mean", "attn", "salience", "bpe_idf"])
    p.add_argument("--jepa-ema-layers", type=int, default=0)
    p.add_argument("--jepa-ema-decay", type=float, default=0.996)
    p.add_argument("--jepa-diff-depth", type=int, default=3)
    p.add_argument("--jepa-diff-samples", type=int, default=2)
    p.add_argument("--pk-teacher", type=str, default="", help="HF teacher for Plato's Key cross-tokenizer distillation")
    p.add_argument("--pk-teacher-layer", type=int, default=15, help="1-indexed teacher tap layer (default: 15)")
    p.add_argument("--pk-tap-layer", type=int, default=6, help="1-indexed student tap layer (default: 6)")
    p.add_argument("--pk-mode", type=str, default="ortho", choices=["ortho", "linear"])
    p.add_argument("--pk-weight", type=float, default=0.5)
    p.add_argument("--pk-micro-count", type=int, default=1)
    p.add_argument("--pk-max-seqs", type=int, default=0)
    p.add_argument("--pk-ema-decay", type=float, default=0.90)
    p.add_argument("--pk-warmup-steps", type=int, default=20)
    p.add_argument("--moe", action="store_true")
    p.add_argument("--moe-experts", type=int, default=8)
    p.add_argument("--moe-top-k", type=int, default=2)
    p.add_argument("--moe-expert-dim", type=int, default=1024)
    p.add_argument("--moe-shared-dim", type=int, default=1024)
    p.add_argument("--moe-first-layer", type=int, default=2)
    p.add_argument("--moe-layers", type=str, default="", help="Optional comma-separated MoE layer indices (e.g. '0,1,11')")
    p.add_argument("--moe-bias-lr", type=float, default=0.001)
    p.add_argument("--no-fp8", action="store_true")
    p.add_argument("--gpu-peak-tflops", type=float, default=0.0)
    p.add_argument("--no-fused-ce", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", type=str, default="autoresearch-v2")
    p.add_argument("--wandb-host", type=str, default=os.environ.get("WANDB_BASE_URL", ""))
    a = p.parse_args()
    return TrainConfig(
        run_name=a.run_name,
        out_dir=a.out_dir,
        init_from=a.init_from,
        n_layer=a.n_layer,
        n_head=a.n_head,
        n_kv_head=a.n_kv_head,
        attn_type=a.attn_type,
        layer_pattern=a.layer_pattern,
        kv_lora_rank=a.kv_lora_rank,
        n_embd=a.n_embd,
        seq_len=a.seq_len,
        micro_batch_size=a.micro_batch_size,
        total_batch_tokens=a.total_batch_tokens,
        time_budget_s=a.time_budget_s,
        max_steps=a.max_steps,
        optimizer=a.optimizer,
        lr=a.lr,
        min_lr_ratio=a.min_lr_ratio,
        warmup_frac=a.warmup_frac,
        cooldown_frac=a.cooldown_frac,
        lr_schedule=a.lr_schedule,
        muon_lr=a.muon_lr,
        muon_wd=a.muon_wd,
        muon_hyperball=a.muon_hyperball,
        muon_hyperball_scale=a.muon_hyperball_scale,
        per_head_muon=a.per_head_muon,
        embed_row_pin=a.embed_row_pin,
        use_branch_scale=a.branch_scale,
        use_logit_scale=a.logit_scale,
        use_value_residual=a.value_residual,
        use_x0_skip=a.x0_skip,
        swa_window=a.swa_window,
        swa_global_every=a.swa_global_every,
        recur_loops=a.recur_loops,
        recur_prelude=a.recur_prelude,
        recur_coda=a.recur_coda,
        recur_spec=a.recur_spec,
        recur_adaptive=a.recur_adaptive,
        recur_aux_weight=a.recur_aux_weight,
        qk_log_alpha=a.qk_log_alpha,
        qk_log_floor=a.qk_log_floor,
        qk_log_all_layers=a.qk_log_all_layers,
        ple_path=a.ple_path,
        ple_layers=a.ple_layers,
        ple_conv_k=a.ple_conv_k,
        ple_zero_init=a.ple_zero_init,
        qwen4_ple_dir=a.qwen4_ple_dir,
        qwen4_ple_layer=a.qwen4_ple_layer,
        use_mini_engram=a.mini_engram,
        engram_rows=a.engram_rows,
        engram_dim=a.engram_dim,
        engram_heads=a.engram_heads,
        engram_layer=a.engram_layer,
        engram_dropout=a.engram_dropout,
        engram_wd=a.engram_wd,
        longctx_frac=a.longctx_frac,
        embed_lr=a.embed_lr,
        scalar_lr=a.scalar_lr,
        weight_decay=a.weight_decay,
        log_every=a.log_every,
        save_every_s=a.save_every_s,
        eval_every_s=a.eval_every_s,
        seed=a.seed,
        compile=(not a.no_compile) and (a.backend != "eager"),
        backend="eager" if a.no_compile else a.backend,
        laminar_root=a.laminar_root,
        laminar_ce=a.laminar_ce,
        laminar_fa2=a.laminar_fa2,
        laminar_rmsnorm=a.laminar_rmsnorm,
        use_rope=not a.no_rope,
        rope_base=a.rope_base,
        rope_yarn=a.rope_yarn,
        rope_orig_seq_len=a.rope_orig_seq_len,
        use_grad_checkpoint=a.grad_checkpoint,
        norm_type=a.norm_type,
        use_qk_norm=not a.no_qk_norm,
        use_value_norm=a.value_norm,
        mlp_act=a.mlp_act,
        use_attn_gate=not a.no_attn_gate,
        use_doc_mask=not a.no_doc_mask,
        resid_type=a.resid_type,
        attnres_blocks=a.attnres_blocks,
        attnres_mode=a.attnres_mode,
        attnres_window=a.attnres_window,
        canon_layers=a.canon_layers,
        canon_k=a.canon_k,
        mhc_streams=a.mhc_streams,
        use_mtp=a.mtp,
        mtp_weight=a.mtp_weight,
        mtp_depth=a.mtp_depth,
        use_dmtp=a.dmtp,
        dmtp_k=a.dmtp_k,
        dmtp_weight=a.dmtp_weight,
        dmtp_detach=not a.no_dmtp_detach,
        dmtp_start_frac=a.dmtp_start_frac,
        use_jepa=a.jepa,
        jepa_weight=a.jepa_weight,
        jepa_span=a.jepa_span,
        jepa_mode=a.jepa_mode,
        jepa_horizons=a.jepa_horizons,
        jepa_temp=a.jepa_temp,
        jepa_reg_weight=a.jepa_reg_weight,
        jepa_ctx_layer=a.jepa_ctx_layer,
        jepa_pool=a.jepa_pool,
        jepa_ema_layers=a.jepa_ema_layers,
        jepa_ema_decay=a.jepa_ema_decay,
        jepa_diff_depth=a.jepa_diff_depth,
        jepa_diff_samples=a.jepa_diff_samples,
        pk_teacher=a.pk_teacher,
        pk_teacher_layer=a.pk_teacher_layer,
        pk_tap_layer=a.pk_tap_layer,
        pk_mode=a.pk_mode,
        pk_weight=a.pk_weight,
        pk_micro_count=a.pk_micro_count,
        pk_max_seqs=a.pk_max_seqs,
        pk_ema_decay=a.pk_ema_decay,
        pk_warmup_steps=a.pk_warmup_steps,
        use_moe=a.moe,
        moe_num_experts=a.moe_experts,
        moe_top_k=a.moe_top_k,
        moe_expert_dim=a.moe_expert_dim,
        moe_shared_dim=a.moe_shared_dim,
        moe_first_layer=a.moe_first_layer,
        moe_layers=a.moe_layers,
        moe_bias_lr=a.moe_bias_lr,
        use_fp8=not a.no_fp8,
        gpu_peak_tflops=a.gpu_peak_tflops,
        use_fused_ce=not a.no_fused_ce,
        skip_eval=a.skip_eval,
        wandb=not a.no_wandb,
        wandb_project=a.project,
        wandb_host=a.wandb_host,
    )


if __name__ == "__main__":
    train(parse_args())
