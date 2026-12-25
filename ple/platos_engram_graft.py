"""
Experiment 2: Cross-Model World Knowledge Transfer via DeepSeek-V4.1 196.6B Engram Grafting
onto Frozen / LoRA-Adapted Qwen3-0.6B-Base (with Strict Shuffled-Engram Control!).

Evaluates whether DeepSeek-V4.1's static O(1) Engram tables (L1 + L14, 196.6B MXFP4)
transfer BRAND-NEW WORLD KNOWLEDGE on completely UNSEEN held-out entities (`facts.jsonl`
test split, disjoint subjects from train) into a totally different model family (`Qwen3-0.6B-Base`).

Conditions compared apples-to-apples on the exact same 6,149 train / 1,325 test facts:
  1. `zero_shot_base`        : Raw frozen Qwen3-0.6B-Base
  2. `ctrl_shuffled_L8`      : Frozen backbone + L8 adapter fed SHUFFLED Engram (template/prior control!)
  3. `graft_L1_rand`         : Frozen backbone + L1 adapter (random init) fed real DS4 L1+L14 Engram
  4. `graft_L8_rand`         : Frozen backbone + L8 adapter (random init) fed real DS4 L1+L14 Engram
  5. `graft_L8_plato_init`   : Frozen backbone + L8 adapter initialized via Plato's Key Ridge map
  6. `graft_L1_L8_dual`      : Frozen backbone + dual-depth (DS4 L1 -> Qwen L1, DS4 L14 -> Qwen L8)
  7. `ctrl_shuffled_L8_lora` : L8 shuffled Engram + r=16 LoRA on Qwen layers 8..27 (control!)
  8. `graft_L8_plato_lora`   : L8 real DS4 Engram (Plato-init) + r=16 LoRA on Qwen layers 8..27
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ple.ds4_engram import DeepSeekV41EngramExtractor


def _setup_platos_key(pk_repo: str) -> None:
    src = str(Path(pk_repo) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _align_ds_to_rec_tokens(
    ds_offsets: list[tuple[int, int]],
    rec_offsets: list[tuple[int, int]],
    has_ds_bos: bool,
) -> list[int]:
    """Map each recipient token index -> best matching DeepSeek token index via char spans."""
    # DeepSeek token 0 is BOS if has_ds_bos
    ds_shift = 1 if has_ds_bos else 0
    ds_ends = [b for _, b in ds_offsets]
    mapped: list[int] = []
    for ra, rb in rec_offsets:
        if rb == 0 and ra == 0:
            # Special / BOS token in recipient
            mapped.append(0)
            continue
        # Find the last DeepSeek token whose span overlaps [ra, rb), preferring matching end `rb`
        best_j = 0
        best_ov = -1
        for j, (da, db) in enumerate(ds_offsets):
            ov = min(rb, db) - max(ra, da)
            if ov > 0 and (ov > best_ov or (ov == best_ov and db >= ds_ends[best_j])):
                best_ov = ov
                best_j = j
            elif best_ov <= 0 and db <= rb:
                best_j = j
        mapped.append(best_j + ds_shift)
    return mapped


class GatedEngramAdapter(nn.Module):
    """Lightweight context-gated Engram residual adapter with optional Plato's Key linear init."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        bottleneck: int = 0,
        init_W: torch.Tensor | None = None,
        init_mu_x: torch.Tensor | None = None,
        init_mu_y: torch.Tensor | None = None,
        init_alpha: float = 0.05,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.bottleneck = bottleneck

        self.register_buffer("mu_x", torch.zeros(d_in) if init_mu_x is None else init_mu_x.float().clone())
        self.register_buffer("mu_y", torch.zeros(d_out) if init_mu_y is None else init_mu_y.float().clone())
        self.use_plato_init = init_W is not None

        if init_W is not None:
            # Linear Plato's Key / Ridge path: (e - mu_x) @ W + mu_y, plus residual learnable MLP delta
            self.v_lin = nn.Linear(d_in, d_out, bias=True)
            with torch.no_grad():
                self.v_lin.weight.copy_(init_W.T.float())
                self.v_lin.bias.copy_(self.mu_y)
            self.v_delta = nn.Sequential(
                nn.Linear(d_in, 512, bias=False),
                nn.GELU(),
                nn.Linear(512, d_out, bias=False),
            )
            nn.init.zeros_(self.v_delta[-1].weight)
        elif bottleneck > 0:
            self.v_lin = None
            self.v_delta = nn.Sequential(
                nn.Linear(d_in, bottleneck, bias=False),
                nn.LayerNorm(bottleneck),
                nn.GELU(),
                nn.Linear(bottleneck, d_out, bias=True),
            )
            nn.init.zeros_(self.v_delta[-1].weight)
            nn.init.zeros_(self.v_delta[-1].bias)
        else:
            self.v_lin = nn.Linear(d_in, d_out, bias=True)
            nn.init.normal_(self.v_lin.weight, std=0.01)
            nn.init.zeros_(self.v_lin.bias)
            self.v_delta = None

        # Context-aware scalar gate (DeepSeek Engram style: dot(RMSNorm(h), RMSNorm(k_proj(e))))
        self.k_proj = nn.Linear(d_in, d_out, bias=False)
        nn.init.normal_(self.k_proj.weight, std=0.01)
        self.gate_bias = nn.Parameter(torch.tensor(0.0 if init_W is None else 0.0))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        self.inv_sqrt_d = 1.0 / math.sqrt(d_out)

    def forward(self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # h: [B, T, d_out], e: [B, T, d_in]
        orig_dtype = h.dtype
        hf = h.float()
        ef = e.float() - self.mu_x

        if self.v_lin is not None:
            v = self.v_lin(ef)
            if self.v_delta is not None:
                v = v + self.v_delta(ef)
        else:
            v = self.v_delta(ef)

        # If Plato-initialized, `v` is an estimate of target h_B, so residual delta is (v - h) or v
        k = self.k_proj(ef)
        h_n = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_n = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        dot = (h_n * k_n).sum(dim=-1, keepdim=True) * self.inv_sqrt_d
        gate = torch.sigmoid(dot + self.gate_bias)

        delta = self.alpha * gate * ((v - hf) if self.use_plato_init else v)
        if mask is not None:
            delta = delta * mask.unsqueeze(-1).float()
        return (hf + delta).to(orig_dtype)


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper for readout layers (zero-init B, clean unwrap)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return out + lora.to(out.dtype)


def _attach_lora(model: nn.Module, start_layer: int, r: int = 16) -> tuple[list[nn.Parameter], list[tuple[nn.Module, str, nn.Linear]]]:
    params: list[nn.Parameter] = []
    originals: list[tuple[nn.Module, str, nn.Linear]] = []
    layers = model.model.layers
    for li in range(start_layer, len(layers)):
        blk = layers[li]
        for parent, attr in [
            (blk.self_attn, "q_proj"),
            (blk.self_attn, "v_proj"),
            (blk.self_attn, "o_proj"),
            (blk.mlp, "gate_proj"),
            (blk.mlp, "up_proj"),
            (blk.mlp, "down_proj"),
        ]:
            orig = getattr(parent, attr)
            wrapped = LoRALinear(orig, r=r, alpha=2.0 * r)
            setattr(parent, attr, wrapped)
            originals.append((parent, attr, orig))
            params.extend([wrapped.A, wrapped.B])
    return params, originals


def _detach_lora(originals: list[tuple[nn.Module, str, nn.Linear]]) -> None:
    for parent, attr, orig in originals:
        setattr(parent, attr, orig)


def _fit_ridge_cpu(X: torch.Tensor, Y: torch.Tensor, lam: float = 300.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Xf = X.to(torch.float64)
    Yf = Y.to(torch.float64)
    mu_x = Xf.mean(0)
    mu_y = Yf.mean(0)
    Xc = Xf - mu_x
    Yc = Yf - mu_y
    n, d = Xc.shape
    if n < d:
        K = Xc @ Xc.T + lam * torch.eye(n, dtype=torch.float64)
        W = Xc.T @ torch.linalg.solve(K, Yc)
    else:
        A = Xc.T @ Xc + lam * torch.eye(d, dtype=torch.float64)
        W = torch.linalg.solve(A, Xc.T @ Yc)
    return mu_x.float(), mu_y.float(), W.float()


@torch.no_grad()
def _extract_aligned_engram_bank(
    ext: DeepSeekV41EngramExtractor,
    rec_tok,
    prompts_text: Sequence[str],
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[int]]]:
    """
    For each prompt text, compute DeepSeek L1_value and L14_value for every token,
    then char-span-align onto the recipient tokenizer's token positions.
    Returns `(l1_list, l14_list, rec_ids_list)` where each tensor is CPU BF16 `[T_rec, 5120]`.
    """
    t0 = time.time()
    all_rows = {1: [], 14: []}
    ds_spans: list[tuple[int, int]] = []
    rec_ids_list: list[list[int]] = []
    align_maps: list[list[int]] = []
    cursor = 0

    for text in prompts_text:
        ds_enc = ext.tokenizer.encode(text, add_special_tokens=False)
        ds_seq = [ext.bos_token_id] + list(ds_enc.ids)
        h = ext.hash_sequence(ds_seq)
        all_rows[1].append(h[1])
        all_rows[14].append(h[14])
        ds_spans.append((cursor, cursor + len(ds_seq)))
        cursor += len(ds_seq)

        r_enc = rec_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        r_ids = list(r_enc["input_ids"])
        r_offs = list(r_enc["offset_mapping"])
        rec_ids_list.append(r_ids)
        align_maps.append(_align_ds_to_rec_tokens(ds_enc.offsets, r_offs, has_ds_bos=True))

    # Bulk NVMe fetch + GPU wkv value projection for L1 and L14
    proj_vals: dict[int, torch.Tensor] = {}
    d = ext.hidden_size
    hc = ext.hc_mult
    for lid in (1, 14):
        stacked = np.concatenate(all_rows[lid], axis=0)  # [M, 24]
        embs = ext.fetch_rows_f32(lid, stacked).reshape(stacked.shape[0], ext.raw_dim)
        M = embs.shape[0]
        val_bf16 = torch.empty((M, d), dtype=torch.bfloat16)
        wkv_v_T = ext.wkv[lid][hc * d : (hc + 1) * d].T  # [6144, 5120]
        for s0 in range(0, M, 2048):
            s1 = min(M, s0 + 2048)
            x = torch.from_numpy(embs[s0:s1]).to(device)
            val_bf16[s0:s1] = (x @ wkv_v_T).to(torch.bfloat16).cpu()
        proj_vals[lid] = val_bf16
        del embs

    l1_list: list[torch.Tensor] = []
    l14_list: list[torch.Tensor] = []
    for i, (a, b) in enumerate(ds_spans):
        idx = torch.tensor(align_maps[i], dtype=torch.long)
        l1_list.append(proj_vals[1][a:b][idx].clone())
        l14_list.append(proj_vals[14][a:b][idx].clone())

    print(
        f"[engram_bank] Extracted & aligned {len(prompts_text)} prompts ({cursor:,} DS tokens) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return l1_list, l14_list, rec_ids_list


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 2: DeepSeek-V4.1 196.6B Engram Grafting onto Qwen3-0.6B-Base")
    ap.add_argument("--ds4-dir", default="/home/hxyulin/models/deepseek-v41-flash-nvfp4")
    ap.add_argument("--platos-key-repo", default="/tmp/platos-key")
    ap.add_argument("--recipient-hf", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lora-lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="/tmp/platos_engram_exp2_qwen3_0.6b.json")
    args = ap.parse_args()

    _setup_platos_key(args.platos_key_repo)
    from platos_key import ModelSpec, grade, load_facts, make_splits, render
    from platos_key.data import fact_splits
    from platos_key.extract import load_model

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    facts_path = str(Path(args.platos_key_repo) / "data" / "facts.jsonl")
    facts = load_facts(facts_path)
    splits = fact_splits(facts_path) or make_splits(facts)
    train_idx = splits["train"]
    test_idx = splits["test"]
    all_idx = train_idx + test_idx
    all_facts = [facts[i] for i in all_idx]
    all_prompts = [render(f).text for f in all_facts]
    n_tr = len(train_idx)
    n_te = len(test_idx)

    print(f"=== Experiment 2: Cross-Model Engram Graft ({args.recipient_hf}) ===", flush=True)
    print(f"Train facts: {n_tr} | Held-out UNSEEN-entity test facts: {n_te}", flush=True)

    # 1. Load recipient model & tokenizer (frozen by default)
    r_spec = ModelSpec("qwen3-0.6b", args.recipient_hf, "qwen", "Qwen3-0.6B-Base", 28, dtype="bfloat16")
    model, rec_tok = load_model(r_spec, device=device, dtype="bfloat16")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pad_id = rec_tok.pad_token_id if rec_tok.pad_token_id is not None else rec_tok.eos_token_id
    bos_id = rec_tok.bos_token_id if rec_tok.bos_token_id is not None else rec_tok.eos_token_id
    d_rec = model.config.hidden_size

    # 2. Extract char-aligned DeepSeek L1 + L14 Engram vectors for every prompt token
    ext = DeepSeekV41EngramExtractor(args.ds4_dir, device=device)
    l1_bank, l14_bank, prompt_rec_ids = _extract_aligned_engram_bank(ext, rec_tok, all_prompts, device)
    ext.close()
    del ext
    gc.collect()
    torch.cuda.empty_cache()

    # Pre-tokenize answer strings (" " + object) and build full training sequences (with BOS prepended)
    # Also locate subject-last token position in each prompt for Plato's Key initialization!
    full_ids: list[list[int]] = []
    prompt_lens: list[int] = []
    subj_pos: list[int] = []
    l1_full: list[torch.Tensor] = []
    l14_full: list[torch.Tensor] = []
    zero_5120 = torch.zeros(1, 5120, dtype=torch.bfloat16)

    for i, f in enumerate(all_facts):
        p_ids = [bos_id] + prompt_rec_ids[i]
        a_ids = rec_tok(" " + f.object, add_special_tokens=False)["input_ids"]
        if not a_ids:
            a_ids = [rec_tok.eos_token_id]
        # Subject last token index (inside p_ids)
        pref = render(f).prefix
        pref_len = len(rec_tok(pref, add_special_tokens=False)["input_ids"])
        subj_pos.append(min(len(p_ids) - 1, max(1, pref_len)))

        full_ids.append(p_ids + a_ids)
        prompt_lens.append(len(p_ids))
        # Engram is active on prompt tokens (shift by 1 for BOS), zero on answer tokens (no answer leakage!)
        l1_seq = torch.cat([zero_5120, l1_bank[i], torch.zeros(len(a_ids), 5120, dtype=torch.bfloat16)], dim=0)
        l14_seq = torch.cat([zero_5120, l14_bank[i], torch.zeros(len(a_ids), 5120, dtype=torch.bfloat16)], dim=0)
        l1_full.append(l1_seq)
        l14_full.append(l14_seq)

    del l1_bank, l14_bank
    gc.collect()

    # Build a deterministic permutation of train & test indices for the SHUFFLED Engram control!
    rng_shuf = random.Random(args.seed + 999)
    shuf_map = list(range(len(all_facts)))
    rng_shuf.shuffle(shuf_map)

    def _collate_train(indices: list[int], mode: str, shuffled: bool = False):
        bs = len(indices)
        max_len = max(len(full_ids[i]) for i in indices)
        x = torch.full((bs, max_len), pad_id, dtype=torch.long)
        y = torch.full((bs, max_len), -100, dtype=torch.long)
        attn_m = torch.zeros((bs, max_len), dtype=torch.long)
        eng_m = torch.zeros((bs, max_len), dtype=torch.float32)

        d_l1 = 5120
        e1 = torch.zeros((bs, max_len, d_l1), dtype=torch.bfloat16) if mode in ("L1", "L1+L14", "dual") else None
        e14 = torch.zeros((bs, max_len, d_l1), dtype=torch.bfloat16) if mode in ("L14", "L1+L14", "dual") else None

        for b, idx in enumerate(indices):
            seq = full_ids[idx]
            L = len(seq)
            pl = prompt_lens[idx]
            x[b, :L] = torch.tensor(seq, dtype=torch.long)
            y[b, pl:L] = torch.tensor(seq[pl:L], dtype=torch.long)
            attn_m[b, :L] = 1
            eng_m[b, 1:pl] = 1.0  # only non-BOS prompt tokens

            src = shuf_map[idx] if shuffled else idx
            src_pl = prompt_lens[src]
            copy_len = min(pl, src_pl)
            if e1 is not None:
                e1[b, :copy_len] = l1_full[src][:copy_len]
            if e14 is not None:
                e14[b, :copy_len] = l14_full[src][:copy_len]

        return x.to(device), y.to(device), attn_m.to(device), eng_m.to(device), (
            e1.to(device) if e1 is not None else None,
            e14.to(device) if e14 is not None else None,
        )

    @torch.no_grad()
    def _eval_heldout(adapters: dict[int, tuple[GatedEngramAdapter, str]], shuffled: bool = False) -> dict[str, Any]:
        """Evaluate BOTH exact held-out answer NLL AND greedy generation accuracy on all 1,325 test facts."""
        for ad, _ in adapters.values():
            ad.eval()
        model.eval()

        # 1. Held-out answer NLL
        total_nll = 0.0
        total_tok = 0
        test_local = list(range(n_tr, n_tr + n_te))
        for s0 in range(0, n_te, args.batch_size):
            batch_i = test_local[s0 : s0 + args.batch_size]
            x, y, attn_m, eng_m, (e1, e14) = _collate_train(batch_i, "dual", shuffled=shuffled)
            hooks = []
            for lid, (ad, src_mode) in adapters.items():
                e_in = e1 if src_mode == "L1" else (e14 if src_mode == "L14" else torch.cat([e1, e14], dim=-1))
                def _make_hook(adapter, ein, em):
                    def _hook(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = adapter(h, ein, em)
                        return (h2, *out[1:]) if isinstance(out, tuple) else h2
                    return _hook
                hooks.append(model.model.layers[lid].register_forward_hook(_make_hook(ad, e_in, eng_m)))
            try:
                logits = model(input_ids=x, attention_mask=attn_m).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = y[:, 1:].contiguous()
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                n_valid = int((shift_labels != -100).sum().item())
                total_nll += float(loss_sum.item())
                total_tok += n_valid
            finally:
                for hk in hooks:
                    hk.remove()
        avg_nll = total_nll / max(1, total_tok)

        # 2. Exact greedy generation on all 1,325 held-out test prompts (left-padded batching + KV cache!)
        gen_texts: list[str] = []
        for s0 in range(0, n_te, args.batch_size):
            batch_i = test_local[s0 : s0 + args.batch_size]
            bs = len(batch_i)
            p_seqs = [full_ids[i][: prompt_lens[i]] for i in batch_i]
            max_p = max(len(s) for s in p_seqs)
            x = torch.full((bs, max_p), pad_id, dtype=torch.long, device=device)
            attn_m = torch.zeros((bs, max_p), dtype=torch.long, device=device)
            eng_m = torch.zeros((bs, max_p), dtype=torch.float32, device=device)
            e1 = torch.zeros((bs, max_p, 5120), dtype=torch.bfloat16, device=device)
            e14 = torch.zeros((bs, max_p, 5120), dtype=torch.bfloat16, device=device)

            for b, idx in enumerate(batch_i):
                seq = p_seqs[b]
                L = len(seq)
                off = max_p - L  # left-pad!
                x[b, off:] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_m[b, off:] = 1
                eng_m[b, off + 1 :] = 1.0
                src = shuf_map[idx] if shuffled else idx
                copy_len = min(L, prompt_lens[src])
                e1[b, off : off + copy_len] = l1_full[src][:copy_len].to(device)
                e14[b, off : off + copy_len] = l14_full[src][:copy_len].to(device)

            # Prefill WITH Engram adapters active (generation tokens don't touch prompt Engram)
            prefill_done = [False]
            hooks = []
            for lid, (ad, src_mode) in adapters.items():
                e_in = e1 if src_mode == "L1" else (e14 if src_mode == "L14" else torch.cat([e1, e14], dim=-1))
                def _make_gen_hook(adapter, ein, em):
                    def _hook(_mod, _inp, out):
                        if prefill_done[0]:
                            return out
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = adapter(h, ein, em)
                        return (h2, *out[1:]) if isinstance(out, tuple) else h2
                    return _hook
                hooks.append(model.model.layers[lid].register_forward_hook(_make_gen_hook(ad, e_in, eng_m)))

            try:
                out = model(input_ids=x, attention_mask=attn_m, use_cache=True)
                prefill_done[0] = True
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen = [next_tok]
                cur_m = torch.cat([attn_m, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
                for _ in range(15):
                    out = model(input_ids=next_tok, attention_mask=cur_m, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen.append(next_tok)
                    cur_m = torch.cat([cur_m, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
                gen_ids = torch.cat(gen, dim=1).cpu().tolist()
                for row in gen_ids:
                    gen_texts.append(rec_tok.decode(row, skip_special_tokens=True))
            finally:
                for hk in hooks:
                    hk.remove()

        test_facts = all_facts[n_tr:]
        hits = [grade(txt, f).correct for txt, f in zip(gen_texts, test_facts)]
        acc = sum(hits) / max(1, len(hits))
        return {"test_acc": acc, "test_hits": sum(hits), "test_total": len(hits), "test_nll": avg_nll, "hits_vec": hits, "samples": gen_texts[:5]}

    # 3. Extract recipient Layer-8 hidden states at subject-last token on TRAIN set for Plato's Key init!
    print("[Init] Extracting recipient L8 subject states on train set for closed-form Plato's Key init...", flush=True)
    Z_b_l8_list = []
    Z_a_l1l14_list = []
    with torch.no_grad():
        for s0 in range(0, n_tr, args.batch_size):
            batch_i = list(range(s0, min(n_tr, s0 + args.batch_size)))
            bs = len(batch_i)
            p_seqs = [full_ids[i][: prompt_lens[i]] for i in batch_i]
            max_p = max(len(s) for s in p_seqs)
            x = torch.full((bs, max_p), pad_id, dtype=torch.long, device=device)
            attn_m = torch.zeros((bs, max_p), dtype=torch.long, device=device)
            for b, idx in enumerate(batch_i):
                L = len(p_seqs[b])
                x[b, :L] = torch.tensor(p_seqs[b], dtype=torch.long, device=device)
                attn_m[b, :L] = 1
            captured = {}
            def _cap(_m, _i, out):
                captured["h"] = (out[0] if isinstance(out, tuple) else out).detach().cpu().float()
            hk = model.model.layers[8].register_forward_hook(_cap)
            try:
                model(input_ids=x, attention_mask=attn_m)
            finally:
                hk.remove()
            for b, idx in enumerate(batch_i):
                sp = subj_pos[idx]
                Z_b_l8_list.append(captured["h"][b, sp])
                Z_a_l1l14_list.append(torch.cat([l1_full[idx][sp].float(), l14_full[idx][sp].float()], dim=-1))

    Z_b_l8 = torch.stack(Z_b_l8_list, dim=0)        # [n_tr, d_rec]
    Z_a_l1l14 = torch.stack(Z_a_l1l14_list, dim=0)  # [n_tr, 10240]
    mu_x_pk, mu_y_pk, W_pk = _fit_ridge_cpu(Z_a_l1l14, Z_b_l8, lam=300.0)
    print(f"[Init] Fitted closed-form Plato's Key Ridge map W={tuple(W_pk.shape)} on {n_tr} train facts.", flush=True)
    del Z_b_l8, Z_a_l1l14, Z_b_l8_list, Z_a_l1l14_list

    # 4. Run zero-shot baseline first
    results: dict[str, Any] = {}
    base_res = _eval_heldout({}, shuffled=False)
    base_hits = base_res.pop("hits_vec")
    results["zero_shot_base"] = base_res
    print(f"\n[0] zero_shot_base        | test_acc={base_res['test_acc']:6.2%} ({base_res['test_hits']}/{base_res['test_total']}) | test_nll={base_res['test_nll']:.4f}", flush=True)

    def _run_condition(
        name: str,
        adapter_specs: dict[int, tuple[GatedEngramAdapter, str]],
        shuffled: bool = False,
        use_lora: bool = False,
        lora_start: int = 8,
    ) -> dict[str, Any]:
        t0 = time.time()
        torch.manual_seed(args.seed)
        random.seed(args.seed)

        params_ad = []
        for ad, _ in adapter_specs.values():
            ad.to(device)
            params_ad.extend(ad.parameters())

        lora_orig = []
        param_groups = [{"params": params_ad, "lr": args.lr, "weight_decay": 1e-2}]
        if use_lora:
            lora_params, lora_orig = _attach_lora(model, start_layer=lora_start, r=16)
            param_groups.append({"params": lora_params, "lr": args.lora_lr, "weight_decay": 1e-2})

        opt = torch.optim.AdamW(param_groups)
        train_local = list(range(n_tr))
        total_steps = args.epochs * ((n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

        # Optional Step-0 eval for Plato-initialized condition
        step0 = None
        if any(ad.use_plato_init for ad, _ in adapter_specs.values()) and not use_lora:
            s0_res = _eval_heldout(adapter_specs, shuffled=shuffled)
            s0_res.pop("hits_vec")
            step0 = s0_res
            print(f"    (step 0) {name:21s} | test_acc={s0_res['test_acc']:6.2%} | test_nll={s0_res['test_nll']:.4f}", flush=True)

        for ep in range(args.epochs):
            random.shuffle(train_local)
            for ad, _ in adapter_specs.values():
                ad.train()
            for s0 in range(0, n_tr, args.batch_size):
                batch_i = train_local[s0 : s0 + args.batch_size]
                x, y, attn_m, eng_m, (e1, e14) = _collate_train(batch_i, "dual", shuffled=shuffled)
                hooks = []
                for lid, (ad, src_mode) in adapter_specs.items():
                    e_in = e1 if src_mode == "L1" else (e14 if src_mode == "L14" else torch.cat([e1, e14], dim=-1))
                    def _make_hook(adapter, ein, em):
                        def _hook(_mod, _inp, out):
                            h = out[0] if isinstance(out, tuple) else out
                            h2 = adapter(h, ein, em)
                            return (h2, *out[1:]) if isinstance(out, tuple) else h2
                        return _hook
                    hooks.append(model.model.layers[lid].register_forward_hook(_make_hook(ad, e_in, eng_m)))
                try:
                    logits = model(input_ids=x, attention_mask=attn_m).logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = y[:, 1:].contiguous()
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in param_groups for p in g["params"]], 1.0
                    )
                    opt.step()
                    sched.step()
                finally:
                    for hk in hooks:
                        hk.remove()

        ev = _eval_heldout(adapter_specs, shuffled=shuffled)
        hits_vec = ev.pop("hits_vec")
        gained = sum(1 for b, n in zip(base_hits, hits_vec) if (not b) and n)
        lost = sum(1 for b, n in zip(base_hits, hits_vec) if b and (not n))
        ev["gained_vs_base"] = gained
        ev["lost_vs_base"] = lost
        ev["net_gain"] = gained - lost
        ev["elapsed_s"] = round(time.time() - t0, 1)
        ev["alphas"] = {str(lid): round(float(ad.alpha.item()), 4) for lid, (ad, _) in adapter_specs.items()}
        if step0 is not None:
            ev["step0"] = step0

        print(
            f"[+] {name:24s} | test_acc={ev['test_acc']:6.2%} ({ev['test_hits']:4d}/{ev['test_total']}) "
            f"| net={ev['net_gain']:+4d} (+{gained}/-{lost}) | nll={ev['test_nll']:.4f} | alpha={ev['alphas']} | {ev['elapsed_s']}s",
            flush=True,
        )

        if lora_orig:
            _detach_lora(lora_orig)
        del opt, sched
        for ad, _ in adapter_specs.values():
            ad.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        return ev

    # 5. Run all controlled conditions!
    results["ctrl_shuffled_L8"] = _run_condition(
        "ctrl_shuffled_L8",
        {8: (GatedEngramAdapter(10240, d_rec, bottleneck=512, init_alpha=0.05), "L1+L14")},
        shuffled=True,
    )
    results["graft_L1_rand"] = _run_condition(
        "graft_L1_rand",
        {1: (GatedEngramAdapter(10240, d_rec, bottleneck=512, init_alpha=0.05), "L1+L14")},
        shuffled=False,
    )
    results["graft_L8_rand"] = _run_condition(
        "graft_L8_rand",
        {8: (GatedEngramAdapter(10240, d_rec, bottleneck=512, init_alpha=0.05), "L1+L14")},
        shuffled=False,
    )
    results["graft_L8_plato_init"] = _run_condition(
        "graft_L8_plato_init",
        {8: (GatedEngramAdapter(10240, d_rec, init_W=W_pk, init_mu_x=mu_x_pk, init_mu_y=mu_y_pk, init_alpha=0.20), "L1+L14")},
        shuffled=False,
    )
    results["graft_L1_L8_dual"] = _run_condition(
        "graft_L1_L8_dual",
        {
            1: (GatedEngramAdapter(5120, d_rec, bottleneck=512, init_alpha=0.05), "L1"),
            8: (GatedEngramAdapter(5120, d_rec, bottleneck=512, init_alpha=0.05), "L14"),
        },
        shuffled=False,
    )
    results["ctrl_shuffled_L8_lora"] = _run_condition(
        "ctrl_shuffled_L8_lora",
        {8: (GatedEngramAdapter(10240, d_rec, bottleneck=512, init_alpha=0.05), "L1+L14")},
        shuffled=True,
        use_lora=True,
        lora_start=8,
    )
    results["graft_L8_plato_lora"] = _run_condition(
        "graft_L8_plato_lora",
        {8: (GatedEngramAdapter(10240, d_rec, init_W=W_pk, init_mu_x=mu_x_pk, init_mu_y=mu_y_pk, init_alpha=0.20), "L1+L14")},
        shuffled=False,
        use_lora=True,
        lora_start=8,
    )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Experiment 2 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
