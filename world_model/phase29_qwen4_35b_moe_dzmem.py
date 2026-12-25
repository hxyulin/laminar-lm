"""
Phase 29: Full DZ-Mem Attachment on a 35-Billion-Parameter Hybrid MoE (Qwen4-35B-A3B, 40L, 256 Experts, 1M Ctx)
on a Single 32 GB RTX 5090 (100% Frozen Base Weights & Frozen MoE Routers).

Exploits two architectural properties of Zero-LoRA Upper-Layer Cross-Attention:
  1. Stage 1 (512 B Write Dead-Zone GRU, 3 seeds, 4C -> 1,024C / ~1.85M estimated session tokens):
     Streams layers 0..29 once (~15 s) from NVFP4->BF16 safetensors (with Layer 1's 160M-row N-gram PLE table
     kept in FP8 on CPU RAM) to build the centered Dual-Tap bank (L10 + L29 + emb, d=2048).
  2. Stage 2 (Zero-LoRA Upper-Layer Cross-Attn at L31/34/37, 3 seeds, symmetric Question:/Answer: wrapper):
     Because layers 0..29 are 100% frozen and receive no memory injection, we precompute exact frozen h_29
     states once for training sequences and 997 OOD prompts, keep ONLY layers 30..39 (~16.5 GB BF16) +
     hyper_connection_mixer + lm_head + our ~28M Zero-LoRA adapter on the 32 GB RTX 5090, and run exact
     PyTorch autograd with zero base-weight or MoE-router updates.
  3. Exact 40-Layer Autoregressive Free-Form Evaluation (4C, 16C, 512C, 1,024C) & 997-Item OOD (MMLU + ARC-C):
     Evaluates Base vs. Static XAttn vs. DZ-Mem on the real 35B MoE.

Usage:
    python -m world_model.phase29_qwen4_35b_moe_dzmem --out logs/phase29_qwen4_35b_moe_dzmem.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextDecoderLayer,
    create_compression_mask,
    create_recurrent_attention_mask,
)

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.qwen3_256k_gru_eval import _norm_match
from world_model.phase25_qwen25_7b_1m_thorough import (
    GatedMemoryCrossAttn,
    Q_PROMPTS_TRAIN,
    ThoroughEpisode,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase26_tmlr_rigor_suite import _load_mmlu_subset, _mean_std, _precompute_mems, _save
from world_model.phase27_margin_and_ablations import MarginQueryGatedCrossAttn, _load_arc_challenge
from world_model.phase28b_symmetric_readgate_probe import ALL_GENERAL_PROMPTS

MODEL_DIR = "/home/hxyulin/models/qwen4-35b-a3b-nvidia-nvfp4"
FP4_LUT_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4(packed_u8: torch.Tensor, scale_fp8: torch.Tensor, scale2_f32: torch.Tensor, lut_gpu: torch.Tensor) -> torch.Tensor:
    dev = lut_gpu.device
    p = packed_u8.to(dev, non_blocking=True)
    lo = (p & 0x0F).long()
    hi = ((p >> 4) & 0x0F).long()
    vals = torch.stack([lut_gpu[lo], lut_gpu[hi]], dim=-1).reshape(p.shape[0], p.shape[1] * 2)
    s1 = scale_fp8.to(dev, dtype=torch.float32, non_blocking=True).repeat_interleave(16, dim=-1)
    s2 = scale2_f32.to(dev, dtype=torch.float32, non_blocking=True)
    return (vals * s1 * s2).to(torch.bfloat16)


class FP8CpuNgramTable(nn.Module):
    """Keeps Layer 1's 160M-row N-gram PLE table in compact FP8 on CPU (~20 GB) and scales only looked-up rows."""
    def __init__(self, fp8_table: torch.Tensor, scale: float):
        super().__init__()
        self.register_buffer("weight", fp8_table, persistent=False)
        self.scale = float(scale)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        out_fp8 = F.embedding(idx.cpu(), self.weight)
        return (out_fp8.float() * self.scale).to(torch.bfloat16)


class Qwen4Streamer:
    """Fast NVFP4->BF16 layer streamer for 40-layer Qwen4-35B-A3B on a single 32 GB GPU."""
    def __init__(self, model_dir: str, device: torch.device):
        self.model_dir = model_dir
        self.device = device
        self.lut_gpu = FP4_LUT_CPU.to(device)
        self.idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
        self.tc = AutoConfig.from_pretrained(model_dir).text_config
        self.d_model = self.tc.hidden_size       # 2048
        self.hc_count = self.tc.hc_count         # 4
        self.n_layers = self.tc.num_hidden_layers  # 40
        self.handles: Dict[str, object] = {}

        # Keep lightweight shell components permanently on GPU (~0.8 GB total)
        with torch.device("meta"):
            shell = Qwen4MoeForCausalLM(self.tc)
        self.embed_tokens = shell.model.embed_tokens.to_empty(device=device).to(torch.bfloat16)
        self.embed_tokens.weight.data.copy_(self.get_t("model.language_model.embed_tokens.weight"))
        self.rotary_emb = type(shell.model.rotary_emb)(self.tc).to(device)
        self.hc_mixer = shell.model.hyper_connection_mixer.to_empty(device=device).to(torch.bfloat16)
        for k, p in self.hc_mixer.named_parameters():
            p.data.copy_(self.get_t(f"model.language_model.hyper_connection_mixer.{k}"))
        self.lm_head = shell.lm_head.to_empty(device=device).to(torch.bfloat16)
        self.lm_head.weight.data.copy_(self.get_t("lm_head.weight"))
        for m in (self.embed_tokens, self.hc_mixer, self.lm_head):
            for p in m.parameters():
                p.requires_grad_(False)

        # Load Layer 1's compact FP8 PLE shards ONCE into CPU RAM (~20 GB, ~3 s!)
        t0 = time.perf_counter()
        base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
        shards = sorted([sk for sk in self.idx if sk.startswith(base)], key=lambda s: int(re.search(r"shard_(\d+)", s).group(1)))
        self.ple_fp8_cpu = torch.cat([self.get_t(sk) for sk in shards], dim=0)
        self.ple_scale = float(self.get_t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale").float().item())
        print(f"  Loaded Layer-1 FP8 PLE table {tuple(self.ple_fp8_cpu.shape)} ({self.ple_fp8_cpu.numel()/1e9:.1f} GB CPU) in {time.perf_counter()-t0:.1f}s", flush=True)

    def get_t(self, key: str) -> torch.Tensor:
        fn = self.idx[key]
        if fn not in self.handles:
            self.handles[fn] = safe_open(f"{self.model_dir}/{fn}", framework="pt")
        return self.handles[fn].get_tensor(key)

    def load_layer(self, lyr_i: int) -> nn.Module:
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(self.tc, layer_idx=lyr_i)
        prefix = f"model.language_model.layers.{lyr_i}."
        sd = {}
        has_ple = False
        for k, _ in layer.named_parameters():
            if k.startswith("mlp.experts."):
                continue
            if k.endswith("ngram_embedding.weight"):
                has_ple = True
                continue
            sd[k] = self.get_t(prefix + k).to(device=self.device, dtype=torch.bfloat16)
        for k, _ in layer.named_buffers():
            full_k = prefix + k
            if full_k in self.idx:
                sd[k] = self.get_t(full_k).to("cpu" if has_ple else self.device)

        ne, inter, hid = self.tc.num_experts, self.tc.moe_intermediate_size, self.tc.hidden_size
        gu = torch.empty((ne, 2 * inter, hid), dtype=torch.bfloat16, device=self.device)
        dn = torch.empty((ne, hid, inter), dtype=torch.bfloat16, device=self.device)
        for ei in range(ne):
            ep = f"{prefix}mlp.experts.{ei}."
            gu[ei, :inter] = _dequant_nvfp4(self.get_t(ep + "gate_proj.weight"), self.get_t(ep + "gate_proj.weight_scale"), self.get_t(ep + "gate_proj.weight_scale_2"), self.lut_gpu)
            gu[ei, inter:] = _dequant_nvfp4(self.get_t(ep + "up_proj.weight"), self.get_t(ep + "up_proj.weight_scale"), self.get_t(ep + "up_proj.weight_scale_2"), self.lut_gpu)
            dn[ei] = _dequant_nvfp4(self.get_t(ep + "down_proj.weight"), self.get_t(ep + "down_proj.weight_scale"), self.get_t(ep + "down_proj.weight_scale_2"), self.lut_gpu)
        sd["mlp.experts.gate_up_proj"] = gu
        sd["mlp.experts.down_proj"] = dn
        layer.load_state_dict(sd, strict=False, assign=True)

        if has_ple:
            layer.ple.ple_embedding.ngram_embedding = FP8CpuNgramTable(self.ple_fp8_cpu, self.ple_scale)
            layer.ple.to("cpu")
            orig_ple = layer.ple.forward
            dev = self.device
            def _cpu_ple(*a, _o=orig_ple, _d=dev, **kw):
                a2 = tuple(x.cpu() if isinstance(x, torch.Tensor) else x for x in a)
                kw2 = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
                return _o(*a2, **kw2).to(_d)
            layer.ple.forward = _cpu_ple

        for p in layer.parameters():
            p.requires_grad_(False)
        layer.eval()
        return layer

    @torch.no_grad()
    def stream_prefix_layers(
        self,
        input_ids_list: List[torch.Tensor],
        attn_masks_list: List[torch.Tensor],
        stop_after_layer: int = 29,
        capture_layers: Tuple[int, ...] = (),
    ) -> Tuple[List[torch.Tensor], Dict[int, List[torch.Tensor]]]:
        """
        Streams layers `0 .. stop_after_layer` ONCE across all batches (minimizing layer reloads!),
        returning the final hidden states `(B, T, 4*2048)` on CPU plus any captured layer means `(B, T, 2048)`.
        """
        n_batches = len(input_ids_list)
        # Initialize embeddings on CPU
        h_cur: List[torch.Tensor] = []
        captured: Dict[int, List[torch.Tensor]] = {c: [] for c in capture_layers}
        for bi in range(n_batches):
            emb = self.embed_tokens(input_ids_list[bi].to(self.device))
            if 0 in capture_layers:
                captured[0].append(emb.cpu())
            h_cur.append(emb.repeat(1, 1, self.hc_count).cpu())

        for lyr_i in range(stop_after_layer + 1):
            layer = self.load_layer(lyr_i)
            for bi in range(n_batches):
                ids_g = input_ids_list[bi].to(self.device)
                am_g = attn_masks_list[bi].to(self.device)
                h_g = h_cur[bi].to(self.device)
                bsz, seqlen = ids_g.shape
                pos_1d = (am_g.long().cumsum(dim=-1) - 1).clamp_min(0)
                pos_ids = pos_1d.unsqueeze(0).expand(3, -1, -1)
                emb_dummy = h_g[:, :, : self.d_model]
                pos_emb = self.rotary_emb(emb_dummy, pos_ids)
                mk = {"config": self.tc, "inputs_embeds": emb_dummy, "attention_mask": am_g, "cache": None}
                idx_mask = create_compression_mask(**mk)
                lin_mask = create_recurrent_attention_mask(**mk)
                h_out = layer(h_g, position_embeddings=pos_emb, attention_mask=idx_mask, conv_mask=lin_mask, cache=None, ple_input_ids=ids_g)
                h_cur[bi] = h_out.cpu()
                if (lyr_i + 1) in capture_layers:
                    # Collapse 4 mHC streams by mean to (B, T, d_model)
                    h_mean = h_out.view(bsz, seqlen, self.hc_count, self.d_model).mean(dim=2)
                    captured[lyr_i + 1].append(h_mean.cpu())
            del layer
            torch.cuda.empty_cache()

        return h_cur, captured


class Qwen4DualTapBank:
    """Centered Dual-Tap bank (`L10 + L29 + emb`, d=2048) extracted from frozen 40-layer Qwen4-35B-A3B."""
    def __init__(self, d_model: int, device: torch.device, max_tokens: int = 56):
        self.d_model = d_model
        self.device = device
        self.max_tokens = max_tokens
        self.str_to_id: Dict[str, int] = {}
        self.tok_bank: torch.Tensor = torch.empty(0)
        self.tok_mask: torch.Tensor = torch.empty(0)

    @torch.no_grad()
    def build(self, streamer: Qwen4Streamer, tok, all_texts: List[str], train_texts: List[str], batch_size: int = 64) -> None:
        t0 = time.perf_counter()
        uniq = sorted(set(all_texts))
        self.str_to_id = {t: i for i, t in enumerate(uniq)}
        n_items = len(uniq)
        l_early, l_late = 10, 29  # 25% and 72.5% of 40L
        print(f"  Streaming 40L Qwen4-35B-A3B Dual-Tap (emb + L{l_early} + L{l_late}) on {n_items} unique strings...", flush=True)

        ids_batches, am_batches = [], []
        for i in range(0, n_items, batch_size):
            enc = tok(uniq[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=self.max_tokens)
            ids_batches.append(enc["input_ids"])
            am_batches.append(enc["attention_mask"])

        _, cap = streamer.stream_prefix_layers(ids_batches, am_batches, stop_after_layer=l_late - 1, capture_layers=(0, l_early, l_late))

        raw = torch.zeros(n_items, self.max_tokens, self.d_model, dtype=torch.float16)
        mask_cpu = torch.zeros(n_items, self.max_tokens, dtype=torch.bool)
        cursor = 0
        for bi in range(len(ids_batches)):
            e0 = F.layer_norm(cap[0][bi].float(), (self.d_model,))
            he = F.layer_norm(cap[l_early][bi].float(), (self.d_model,))
            hl = F.layer_norm(cap[l_late][bi].float(), (self.d_model,))
            mix = 0.45 * hl + 0.35 * he + 0.20 * e0
            am = am_batches[bi]
            b_n, seqlen = am.shape
            raw[cursor : cursor + b_n, :seqlen] = mix.to(torch.float16)
            mask_cpu[cursor : cursor + b_n, :seqlen] = am.bool()
            cursor += b_n

        tr_ids = torch.tensor(sorted({self.str_to_id[t] for t in train_texts}), dtype=torch.long)
        valid_tr = raw[tr_ids][mask_cpu[tr_ids]].float()
        mu = valid_tr.mean(0)
        sd = valid_tr.std(0).clamp_min(1e-4)
        normed = ((raw.float() - mu) / sd).clamp(-6.0, 6.0) * mask_cpu.unsqueeze(-1).float()
        self.tok_bank = normed.to(self.device, dtype=torch.float16)
        self.tok_mask = mask_cpu.to(self.device)
        print(f"  Dual-Tap bank ready in {time.perf_counter()-t0:.1f}s -> {tuple(self.tok_bank.shape)}", flush=True)


class MHCMemoryCrossAttnWrapper(nn.Module):
    """Applies a `d=2048` QueryGatedCrossAttn coherently across Qwen4's 4 mHC residual streams (`4*2048 = 8192`)."""
    def __init__(self, inner_xattn: nn.Module, d_model: int = 2048, hc_count: int = 4):
        super().__init__()
        self.inner = inner_xattn
        self.d_model = d_model
        self.hc_count = hc_count

    @property
    def last_gate_tensor(self):
        return getattr(self.inner, "last_gate_tensor", None)

    @property
    def last_gate_mean(self) -> float:
        return getattr(self.inner, "last_gate_mean", 0.0)

    def forward(self, h_mhc: torch.Tensor, mem_toks: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = h_mhc.shape
        h_mean = h_mhc.view(bsz, seqlen, self.hc_count, self.d_model).mean(dim=2)
        h_upd = self.inner(h_mean, mem_toks)
        delta = (h_upd - h_mean).to(h_mhc.dtype)
        return h_mhc + delta.unsqueeze(2).expand(-1, -1, self.hc_count, -1).reshape(bsz, seqlen, self.hc_count * self.d_model)


def _run_top_layers(
    h_start: torch.Tensor,
    attn_mask: torch.Tensor,
    top_layers: nn.ModuleList,
    streamer: Qwen4Streamer,
    xattns: Optional[nn.ModuleList],
    tap_offsets: Dict[int, int],
    mem_toks: Optional[torch.Tensor],
) -> torch.Tensor:
    bsz, seqlen, _ = h_start.shape
    pos_1d = (attn_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    pos_ids = pos_1d.unsqueeze(0).expand(3, -1, -1)
    emb_dummy = h_start[:, :, : streamer.d_model]
    pos_emb = streamer.rotary_emb(emb_dummy, pos_ids)
    mk = {"config": streamer.tc, "inputs_embeds": emb_dummy, "attention_mask": attn_mask, "cache": None}
    idx_mask = create_compression_mask(**mk)
    lin_mask = create_recurrent_attention_mask(**mk)

    h = h_start
    for idx_off, layer in enumerate(top_layers):
        h = layer(h, position_embeddings=pos_emb, attention_mask=idx_mask, conv_mask=lin_mask, cache=None, ple_input_ids=None)
        if mem_toks is not None and xattns is not None and idx_off in tap_offsets:
            h = xattns[tap_offsets[idx_off]](h, mem_toks)
    h_mix = streamer.hc_mixer(h)
    return streamer.lm_head(h_mix)


def _train_stage2_qwen4_35b(
    streamer: Qwen4Streamer,
    top_layers: nn.ModuleList,
    gru,
    train_eps: List[ThoroughEpisode],
    bank: Qwen4DualTapBank,
    mem_cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    gen_cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    tap_offsets: Dict[int, int],
    n_mem_tokens: int = 16,
    use_read_gate: bool = True,
    use_kl: bool = True,
    read_dead_zone: float = 0.15,
    steps: int = 1500,
    seed: int = 142,
):
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()
    d_llm = streamer.d_model
    torch.manual_seed(seed)
    rng = random.Random(seed)

    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_mem_tokens * d_llm)).to(device)
    if use_read_gate:
        xattns = nn.ModuleList([
            MHCMemoryCrossAttnWrapper(MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=read_dead_zone), d_llm, streamer.hc_count)
            for _ in tap_offsets
        ]).to(device)
    else:
        xattns = nn.ModuleList([
            MHCMemoryCrossAttnWrapper(GatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8), d_llm, streamer.hc_count)
            for _ in tap_offsets
        ]).to(device)

    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }

    train_params = list(mem_proj.parameters()) + list(xattns.parameters())
    n_params = sum(p.numel() for p in train_params)
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
    t0 = time.perf_counter()

    # Precompute base logits on general preservation prompts ONCE (100% frozen top_layers!)
    gen_base_probs = []
    if use_kl:
        with torch.no_grad():
            for h_g, am_g, ids_g, ql in gen_cache:
                lg = _run_top_layers(h_g.unsqueeze(0).to(device), am_g.unsqueeze(0).to(device), top_layers, streamer, None, tap_offsets, None)
                gen_base_probs.append(F.softmax(lg[0, ql - 1 : len(ids_g) - 1].float(), dim=-1).cpu())

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        if use_read_gate:
            cur_dz = read_dead_zone * min(1.0, max(0.0, (step - 150) / 300.0))
            for x in xattns:
                x.inner.cur_dead_zone = cur_dz

        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]

        hs_b, ams_b, lbls_b, qls_b = [], [], [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            p_txt = rng.choice(paraphrases[q.slot_key])
            h_s, am_s, ids_s, ql = mem_cache[(p_txt, q.answer)]
            hs_b.append(h_s); ams_b.append(am_s); lbls_b.append(ids_s); qls_b.append(ql)

        max_l = max(x.size(0) for x in hs_b)
        h_pad = torch.zeros(8, max_l, streamer.hc_count * d_llm, dtype=torch.bfloat16, device=device)
        am_pad = torch.zeros(8, max_l, dtype=torch.long, device=device)
        lbl_pad = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        m_ans = torch.zeros(8, max_l, dtype=torch.bool, device=device)
        for bi, (h_s, am_s, ids_s, ql) in enumerate(zip(hs_b, ams_b, lbls_b, qls_b)):
            L = h_s.size(0)
            h_pad[bi, :L] = h_s.to(device)
            am_pad[bi, :L] = am_s.to(device)
            lbl_pad[bi, ql:L] = ids_s[ql:L].to(device)
            m_ans[bi, ql - 1 : L - 1] = True

        mem_toks = mem_proj(m_batch).view(8, n_mem_tokens, d_llm)
        logits = _run_top_layers(h_pad, am_pad, top_layers, streamer, xattns, tap_offsets, mem_toks)
        loss_mem = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), lbl_pad[:, 1:].reshape(-1), ignore_index=-100)
        total_loss = loss_mem
        if use_read_gate:
            g_mem_ans = sum(x.last_gate_tensor.squeeze(-1)[m_ans].mean() for x in xattns) / len(xattns)
            total_loss = total_loss + 0.25 * F.relu(0.60 - g_mem_ans)

        # Symmetric general preservation EVERY 2nd step
        if (use_kl or use_read_gate) and (step % 2 == 0):
            g_idxs = rng.sample(range(len(gen_cache)), k=4)
            g_hs = [gen_cache[gi][0] for gi in g_idxs]
            g_ams = [gen_cache[gi][1] for gi in g_idxs]
            g_qls = [gen_cache[gi][3] for gi in g_idxs]
            max_gl = max(x.size(0) for x in g_hs)
            gh_pad = torch.zeros(4, max_gl, streamer.hc_count * d_llm, dtype=torch.bfloat16, device=device)
            gam_pad = torch.zeros(4, max_gl, dtype=torch.long, device=device)
            ans_mask = torch.zeros(4, max_gl, dtype=torch.bool, device=device)
            dec_mask = torch.zeros(4, max_gl, dtype=torch.bool, device=device)
            for bi, (h_s, am_s, ql) in enumerate(zip(g_hs, g_ams, g_qls)):
                L = h_s.size(0)
                gh_pad[bi, :L] = h_s.to(device)
                gam_pad[bi, :L] = am_s.to(device)
                ans_mask[bi, ql - 1 : L - 1] = True
                dec_mask[bi, ql - 1] = True

            g_logits = _run_top_layers(gh_pad, gam_pad, top_layers, streamer, xattns, tap_offsets, mem_toks[:4])
            if use_kl:
                bp_cat = torch.cat([gen_base_probs[gi] for gi in g_idxs], dim=0).to(device)
                kl_loss = F.kl_div(F.log_softmax(g_logits[ans_mask].float(), dim=-1), bp_cat, reduction="batchmean")
                total_loss = total_loss + 1.0 * kl_loss
            if use_read_gate:
                g_mask = gam_pad.float()
                g_all = sum((x.last_gate_tensor.squeeze(-1) * g_mask).sum() / g_mask.sum().clamp_min(1.0) for x in xattns) / len(xattns)
                g_dec = sum(x.last_gate_tensor.squeeze(-1)[dec_mask].mean() for x in xattns) / len(xattns)
                g_ans = sum(x.last_gate_tensor.squeeze(-1)[ans_mask].mean() for x in xattns) / len(xattns)
                total_loss = total_loss + 0.30 * g_all + 0.60 * g_ans + 0.80 * g_dec

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

    mem_proj.eval(); xattns.eval()
    return mem_proj, xattns, round(time.perf_counter() - t0, 1), n_params


@torch.no_grad()
def _eval_stage2_qwen4_exact_40L(
    streamer: Qwen4Streamer,
    top_layers: nn.ModuleList,
    tok,
    gru,
    mem_proj: nn.Module,
    xattns: nn.ModuleList,
    tap_offsets: Dict[int, int],
    eps: List[ThoroughEpisode],
    bank: Qwen4DualTapBank,
    eos_id: int,
    pad_id: int,
    device: torch.device,
    n_mem_tokens: int = 16,
    max_eps: int = 25,
    max_new_tokens: int = 10,
) -> dict:
    """
    100% EXACT full-40-layer autoregressive greedy generation across `max_eps * 6 = 150` queries in parallel:
      - Step 0 uses precomputed prompt `h_29` (only 6 unique test prompts!) -> exact TTFT measurement
      - Steps 1..max_new_tokens stream layers 0..29 once per step over only the active unfinished queries!
    """
    d_llm = streamer.d_model
    eval_list = eps[:max_eps]
    # Precompute episode memory tokens (max_eps, n_mem_tokens, d_llm)
    ep_mem_toks = []
    q_records = []
    for ei, ep in enumerate(eval_list):
        seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
        seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
        is_cmp = torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device)
        m_vec, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
        ep_mem_toks.append(mem_proj(m_vec).view(n_mem_tokens, d_llm))
        for q in ep.queries:
            q_records.append((ei, q))
    ep_mem_t = torch.stack(ep_mem_toks, dim=0)  # (max_eps, n_mem_tokens, d_llm)

    # Encode prompts
    prompt_seqs = [tok.encode(f"Question: {q.prompt}\nAnswer:", add_special_tokens=True) for _, q in q_records]
    gen_seqs: List[List[int]] = [[] for _ in q_records]
    finished = [False] * len(q_records)
    ttfts, g_lasts = [], []

    # Measure exact step-0 top-layer latency & cache initial prompt h_29 via unique prompts
    uniq_p = sorted(set(q.prompt for _, q in q_records))
    u_enc = tok([f"Question: {p}\nAnswer:" for p in uniq_p], return_tensors="pt", padding=True)
    # Left-pad? No, right-pad and track exact length!
    u_h29, _ = streamer.stream_prefix_layers([u_enc["input_ids"]], [u_enc["attention_mask"]], stop_after_layer=29)
    p_to_h29 = {}
    for ui, p in enumerate(uniq_p):
        L = int(u_enc["attention_mask"][ui].sum().item())
        p_to_h29[p] = u_h29[0][ui, :L]

    # Step 0 (exact!)
    for qi, (ei, q) in enumerate(q_records):
        h0 = p_to_h29[q.prompt].unsqueeze(0).to(device)
        am0 = torch.ones(1, h0.size(1), dtype=torch.long, device=device)
        mt = ep_mem_t[ei].unsqueeze(0)
        torch.cuda.synchronize(); tq = time.perf_counter()
        lg = _run_top_layers(h0, am0, top_layers, streamer, xattns, tap_offsets, mt)
        torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
        if hasattr(xattns[0], "last_gate_tensor") and xattns[0].last_gate_tensor is not None:
            g_lasts.append(sum(float(x.last_gate_tensor[:, -1, :].detach().mean().item()) for x in xattns) / len(xattns))
        nxt = int(lg[0, -1].argmax().item())
        if nxt == eos_id or tok.decode([nxt]) in ("\n", "\r\n"):
            finished[qi] = True
        else:
            gen_seqs[qi].append(nxt)

    # Steps 1..max_new_tokens: batch ONLY unfinished queries through layers 0..29!
    for step_t in range(1, max_new_tokens):
        active_qis = [qi for qi, fin in enumerate(finished) if not fin]
        if not active_qis:
            break
        cur_seqs = [prompt_seqs[qi] + gen_seqs[qi] for qi in active_qis]
        max_l = max(len(s) for s in cur_seqs)
        # Split into micro-batches of 64 for clean memory
        id_bs, am_bs, len_bs = [], [], []
        for s_off in range(0, len(active_qis), 64):
            chunk = cur_seqs[s_off : s_off + 64]
            cl = max(len(x) for x in chunk)
            ids_c = torch.full((len(chunk), cl), pad_id, dtype=torch.long)
            am_c = torch.zeros((len(chunk), cl), dtype=torch.long)
            lens_c = []
            for bi, x in enumerate(chunk):
                ids_c[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
                am_c[bi, : len(x)] = 1
                lens_c.append(len(x))
            id_bs.append(ids_c); am_bs.append(am_c); len_bs.append(lens_c)

        h29_bs, _ = streamer.stream_prefix_layers(id_bs, am_bs, stop_after_layer=29)
        pos_ptr = 0
        for b_i, h29_c in enumerate(h29_bs):
            c_n = h29_c.size(0)
            qis_c = active_qis[pos_ptr : pos_ptr + c_n]
            mt_c = torch.stack([ep_mem_t[q_records[qi][0]] for qi in qis_c], dim=0)
            lg_c = _run_top_layers(h29_c.to(device), am_bs[b_i].to(device), top_layers, streamer, xattns, tap_offsets, mt_c)
            for j, qi in enumerate(qis_c):
                last_pos = len_bs[b_i][j] - 1
                nxt = int(lg_c[j, last_pos].argmax().item())
                if nxt == eos_id or "\n" in tok.decode([nxt]):
                    finished[qi] = True
                else:
                    gen_seqs[qi].append(nxt)
            pos_ptr += c_n

    tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
    cors = {k: 0 for k in tots}
    for qi, (_, q) in enumerate(q_records):
        pred = tok.decode(gen_seqs[qi], skip_special_tokens=True).splitlines()[0].strip() if gen_seqs[qi] else ""
        ok = _norm_match(pred, q.answer)
        tots["all"] += 1; cors["all"] += int(ok)
        tots[q.qtype] += 1; cors[q.qtype] += int(ok)

    row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
    row["top10L_ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
    row["g_read_last"] = round(sum(g_lasts) / max(len(g_lasts), 1), 4) if g_lasts else 1.0
    return row


@torch.no_grad()
def _eval_mc_cached_h29(
    streamer: Qwen4Streamer,
    top_layers: nn.ModuleList,
    xattns: Optional[nn.ModuleList],
    tap_offsets: Dict[int, int],
    m_toks: Optional[torch.Tensor],
    h29_batches: List[torch.Tensor],
    am_batches: List[torch.Tensor],
    golds: List[int],
    choice_ids: List[int],
    device: torch.device,
) -> Tuple[dict, List[int]]:
    correct = 0
    preds: List[int] = []
    g_vals, g_lasts = [], []
    g_ptr = 0
    for h_c, am_c in zip(h29_batches, am_batches):
        bsz = h_c.size(0)
        mt = None if m_toks is None else m_toks.expand(bsz, -1, -1)
        lg = _run_top_layers(h_c.to(device), am_c.to(device), top_layers, streamer, xattns, tap_offsets, mt)
        if mt is not None and xattns is not None and hasattr(xattns[0], "last_gate_mean") and xattns[0].last_gate_tensor is not None:
            g_vals.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
            g_lasts.append(sum(float(x.last_gate_tensor[:, -1, :].detach().mean().item()) for x in xattns) / len(xattns))
        p_idx = lg[:, -1, choice_ids].argmax(dim=-1).tolist()
        for pi, gi in zip(p_idx, golds[g_ptr : g_ptr + bsz]):
            preds.append(pi)
            correct += int(pi == gi)
        g_ptr += bsz
    return {
        "correct": correct,
        "total": len(golds),
        "acc": round(100.0 * correct / max(len(golds), 1), 2),
        "g_read_mean": round(sum(g_vals) / max(len(g_vals), 1), 6) if g_vals else 0.0,
        "g_read_last": round(sum(g_lasts) / max(len(g_lasts), 1), 6) if g_lasts else 0.0,
    }, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--out", default="logs/phase29_qwen4_35b_moe_dzmem.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 29: Full DZ-Mem Attachment on 35B Hybrid MoE (Qwen4-35B-A3B, 40L, 256 Experts) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    streamer = Qwen4Streamer(args.model_dir, device)

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":     generate_thorough_episodes(40, (4, 4),       "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":   generate_thorough_episodes(40, (16, 16),     "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "64C_480t":   generate_thorough_episodes(32, (64, 64),     "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C_1.9k":  generate_thorough_episodes(32, (256, 256),   "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
        "512C_4k_1M": generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C_8k_2M": generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    bank = Qwen4DualTapBank(streamer.d_model, device, max_tokens=56)
    bank.build(streamer, tok, all_texts, train_texts, batch_size=64)

    results = {
        "model": "Qwen/Qwen4-35B-A3B",
        "arch": {"layers": streamer.n_layers, "d_llm": streamer.d_model, "hc_count": streamer.hc_count, "num_experts": streamer.tc.num_experts},
        "stage1_3seed": {"tau_w_0.00": [], "tau_w_0.05": []},
        "stage1_summary": {},
        "stage2_3seed": [],
        "stage2_summary": {},
        "ood": {},
    }

    # 1. Stage-1 3-Seed Write Dead-Zone (4C -> 1,024C / ~1.85M estimated session tokens!)
    print("\n--- Stage 1: Qwen4-35B-A3B Write Dead-Zone (tau_w=0.05) vs Continuous Sigmoid (3 Seeds, 4C -> 1,024C) ---", flush=True)
    dz_grus = {}
    for sd in (42, 137, 2026):
        for tw, key in ((0.00, "tau_w_0.00"), (0.05, "tau_w_0.05")):
            gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=tw, device=device, steps=2000, seed=sd)
            ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=tw)
            results["stage1_3seed"][key].append({"seed": sd, "splits": ev})
            if tw == 0.05:
                dz_grus[sd] = gru
                results["stage1_gru_params"] = sum(p.numel() for p in gru.parameters())
            else:
                del gru
            _save(args.out, results)

    for key in ("tau_w_0.00", "tau_w_0.05"):
        results["stage1_summary"][key] = {
            sp: {
                "all": _mean_std([r["splits"][sp]["all"] for r in results["stage1_3seed"][key]]),
                "triple_override": _mean_std([r["splits"][sp]["triple_override"] for r in results["stage1_3seed"][key]]),
            }
            for sp in eval_splits.keys()
        }
    s1_0 = results["stage1_summary"]["tau_w_0.00"]["512C_4k_1M"]["all"]
    s1_5 = results["stage1_summary"]["tau_w_0.05"]["512C_4k_1M"]["all"]
    s1_1k = results["stage1_summary"]["tau_w_0.05"]["1024C_8k_2M"]["all"]
    print(f"\n  >> [Qwen4-35B-A3B Stage-1] 512C: Sigmoid={s1_0['mean']}±{s1_0['std']}% | DZ-Mem={s1_5['mean']}±{s1_5['std']}% | 1,024C DZ-Mem={s1_1k['mean']}±{s1_1k['std']}%", flush=True)

    # 2. Precompute Frozen h_29 States ONCE for Stage-2 Training (152 seqs) + MMLU-500 + ARC-497 (997 seqs)!
    print("\n--- Precomputing Frozen Layer-29 States (Stage-2 Train + MMLU-500 + ARC-497) ---", flush=True)
    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }
    mem_pairs = []
    for sk, ps in paraphrases.items():
        vals = SLOTS_SPEC[sk] if sk in SLOTS_SPEC else [t[0] for t in FAILURE_TRAPS]
        for p_txt in ps:
            for ans in vals:
                mem_pairs.append((p_txt, ans))

    mem_seqs_raw, mem_qls = [], []
    for p_txt, ans in mem_pairs:
        q_ids = tok.encode(f"Question: {p_txt}\nAnswer:", add_special_tokens=True)
        a_ids = tok.encode(" " + ans, add_special_tokens=False) + [eos_id]
        mem_seqs_raw.append(q_ids + a_ids); mem_qls.append(len(q_ids))

    gen_seqs_raw, gen_qls = [], []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        q_ids = tok.encode(f"Question: {q_txt}\nAnswer:", add_special_tokens=True)
        a_ids = tok.encode(" " + a_txt, add_special_tokens=False) + [eos_id]
        gen_seqs_raw.append(q_ids + a_ids); gen_qls.append(len(q_ids))

    def _pack_right(seqs: List[List[int]], bsz: int = 32):
        ib, ab = [], []
        for s in range(0, len(seqs), bsz):
            ch = seqs[s : s + bsz]
            ml = max(len(x) for x in ch)
            ids = torch.full((len(ch), ml), pad_id, dtype=torch.long)
            am = torch.zeros((len(ch), ml), dtype=torch.long)
            for bi, x in enumerate(ch):
                ids[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
                am[bi, : len(x)] = 1
            ib.append(ids); ab.append(am)
        return ib, ab

    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    orig_side = tok.padding_side
    tok.padding_side = "left"

    def _pack_mc(rows: List[dict], is_mmlu: bool, bsz: int = 16):
        prompts, golds = [], []
        for row in rows:
            ch = row["choices"]
            if is_mmlu:
                p = f"The following is a multiple choice question about {row.get('subject', 'general knowledge')}.\nQuestion: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            else:
                p = f"Science Question: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            prompts.append(p); golds.append(int(row["answer"]))
        ib, ab = [], []
        for s in range(0, len(prompts), bsz):
            enc = tok(prompts[s : s + bsz], return_tensors="pt", padding=True, truncation=True, max_length=384)
            ib.append(enc["input_ids"]); ab.append(enc["attention_mask"])
        return ib, ab, golds

    mem_ib, mem_ab = _pack_right(mem_seqs_raw, bsz=32)
    gen_ib, gen_ab = _pack_right(gen_seqs_raw, bsz=16)
    mmlu_ib, mmlu_ab, mmlu_golds = _pack_mc(mmlu_rows, is_mmlu=True, bsz=16)
    arc_ib, arc_ab, arc_golds = _pack_mc(arc_rows, is_mmlu=False, bsz=16)
    tok.padding_side = orig_side

    # Single streaming pass of layers 0..29 across ALL batches!
    t_pre = time.perf_counter()
    all_ib = mem_ib + gen_ib + mmlu_ib + arc_ib
    all_ab = mem_ab + gen_ab + mmlu_ab + arc_ab
    all_h29, _ = streamer.stream_prefix_layers(all_ib, all_ab, stop_after_layer=29)
    print(f"  Precomputed frozen h_29 for {len(mem_pairs)} mem + {len(ALL_GENERAL_PROMPTS)} gen + 997 OOD prompts in {time.perf_counter()-t_pre:.1f}s!", flush=True)

    c0 = len(mem_ib)
    c1 = c0 + len(gen_ib)
    c2 = c1 + len(mmlu_ib)
    mem_h29_bs, gen_h29_bs, mmlu_h29_bs, arc_h29_bs = all_h29[:c0], all_h29[c0:c1], all_h29[c1:c2], all_h29[c2:]

    mem_cache = {}
    ptr = 0
    for h_c, am_c, ids_c in zip(mem_h29_bs, mem_ab, mem_ib):
        for bi in range(h_c.size(0)):
            L = int(am_c[bi].sum().item())
            mem_cache[mem_pairs[ptr]] = (h_c[bi, :L].clone(), am_c[bi, :L].clone(), ids_c[bi, :L].clone(), mem_qls[ptr])
            ptr += 1

    gen_cache = []
    ptr = 0
    for h_c, am_c, ids_c in zip(gen_h29_bs, gen_ab, gen_ib):
        for bi in range(h_c.size(0)):
            L = int(am_c[bi].sum().item())
            gen_cache.append((h_c[bi, :L].clone(), am_c[bi, :L].clone(), ids_c[bi, :L].clone(), gen_qls[ptr]))
            ptr += 1

    # 3. Load ONLY Top 10 Layers (30..39, ~16.5 GB BF16!) Permanently on GPU for Exact Stage-2 Training & Eval!
    print("\n--- Loading Frozen Top-10 Layers (L30..39) of Qwen4-35B-A3B onto RTX 5090 ---", flush=True)
    t_top = time.perf_counter()
    top_layers = nn.ModuleList([streamer.load_layer(li) for li in range(30, 40)])
    print(f"  Loaded L30..39 in {time.perf_counter()-t_top:.1f}s | GPU VRAM = {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    tap_offsets = {1: 0, 4: 1, 7: 2}  # Absolute layers L31, L34, L37!
    results["stage2_tap_layers"] = [31, 34, 37]
    results["stage2_n_mem_tokens"] = 16

    print("\n--- Stage 2: Qwen4-35B-A3B Zero-LoRA Upper-Layer Cross-Attn (L31/34/37, 3 Seeds) ---", flush=True)
    keep_s2 = None
    for sd in (42, 137, 2026):
        mp, xa, trs, n_p = _train_stage2_qwen4_35b(
            streamer, top_layers, dz_grus[sd], train_eps, bank, mem_cache, gen_cache, device,
            tap_offsets=tap_offsets, n_mem_tokens=16, use_read_gate=True, use_kl=True,
            read_dead_zone=0.15, steps=1500, seed=sd + 100,
        )
        results["stage2_params"] = n_p
        sd_row = {"seed": sd, "train_s": trs, "splits": {}}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M"):
            row = _eval_stage2_qwen4_exact_40L(
                streamer, top_layers, tok, dz_grus[sd], mp, xa, tap_offsets, eval_splits[sp], bank, eos_id, pad_id, device,
                n_mem_tokens=16, max_eps=20, max_new_tokens=10,
            )
            sd_row["splits"][sp] = row
            print(f"  [Qwen4-35B S2 sd={sd} {sp:11s}] ALL={row['all']:5.1f}% (ret={row['retention']:.1f} ovr3={row['triple_override']:.1f} trapR={row['trap_resist']:.1f} ftrap={row['fail_trap']:.1f}) | g_last={row['g_read_last']:.3f} | top10L_ttft={row['top10L_ttft_ms']:.1f}ms", flush=True)
        results["stage2_3seed"].append(sd_row)
        if sd == 42:
            keep_s2 = (mp, xa)
        else:
            del mp, xa
        _save(args.out, results)

    results["stage2_summary"] = {
        sp: {m: _mean_std([r["splits"][sp][m] for r in results["stage2_3seed"]]) for m in ("all", "triple_override", "trap_resist", "fail_trap", "top10L_ttft_ms")}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M")
    }

    # 4. OOD Non-Regression on Qwen4-35B-A3B (MMLU-500 + ARC-Challenge-497, Symmetric Question:/Answer:)
    print("\n--- Stage 3: Qwen4-35B-A3B OOD Non-Regression (MMLU-500 + ARC-Challenge-497) ---", flush=True)
    choice_ids = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    mp42, xa42 = keep_s2
    sample_ep = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
        m_act, _ = dz_grus[42].run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
        act_toks = mp42(m_act).view(1, 16, streamer.d_model)

    m_base, m_bp = _eval_mc_cached_h29(streamer, top_layers, None, tap_offsets, None, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_base, a_bp = _eval_mc_cached_h29(streamer, top_layers, None, tap_offsets, None, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)
    m_dz, m_dp = _eval_mc_cached_h29(streamer, top_layers, xa42, tap_offsets, act_toks, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_dz, a_dp = _eval_mc_cached_h29(streamer, top_layers, xa42, tap_offsets, act_toks, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)
    del mp42, xa42

    # Static XAttn baseline (no read gate, no KL)
    st_mp, st_xa, *_ = _train_stage2_qwen4_35b(
        streamer, top_layers, dz_grus[42], train_eps, bank, mem_cache, gen_cache, device,
        tap_offsets=tap_offsets, n_mem_tokens=16, use_read_gate=False, use_kl=False, steps=850, seed=142,
    )
    with torch.no_grad():
        st_toks = st_mp(m_act).view(1, 16, streamer.d_model)
    m_st, _ = _eval_mc_cached_h29(streamer, top_layers, st_xa, tap_offsets, st_toks, mmlu_h29_bs, mmlu_ab, mmlu_golds, choice_ids, device)
    a_st, _ = _eval_mc_cached_h29(streamer, top_layers, st_xa, tap_offsets, st_toks, arc_h29_bs, arc_ab, arc_golds, choice_ids, device)

    results["ood"] = {
        "mmlu_500": {
            "base": m_base,
            "static_xattn": m_st,
            "dzmem": {**m_dz, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(m_bp, m_dp)) / len(m_bp), 2)},
        },
        "arc_497": {
            "base": a_base,
            "static_xattn": a_st,
            "dzmem": {**a_dz, "exact_agree_base": round(100.0 * sum(a == b for a, b in zip(a_bp, a_dp)) / len(a_bp), 2)},
        },
    }
    print(
        f"  [Qwen4-35B-A3B OOD] MMLU: Base={m_base['acc']:.2f}% | Static={m_st['acc']:.2f}% | DZ-Mem={m_dz['acc']:.2f}% (agr={results['ood']['mmlu_500']['dzmem']['exact_agree_base']}%, g_last={m_dz['g_read_last']:.5f})\n"
        f"                      ARC-C: Base={a_base['acc']:.2f}% | Static={a_st['acc']:.2f}% | DZ-Mem={a_dz['acc']:.2f}% (agr={results['ood']['arc_497']['dzmem']['exact_agree_base']}%, g_last={a_dz['g_read_last']:.5f})",
        flush=True,
    )
    _save(args.out, results)
    print(f"\n=== Phase 29 Qwen4-35B-A3B COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
