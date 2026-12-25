"""
Experiment 1: Zero-Gradient "Platonic Engram" Probe.

Tests whether DeepSeek-V4.1-Flash's static O(1) Engram hash tables (L1 & L14, 196.6B MXFP4)
already live in the Platonic factual-key manifold of independently trained frozen LLMs
(Qwen3-1.7B-Base, Qwen3-0.6B-Base, SmolLM2-360M) — using ZERO donor Transformer layers and
ZERO gradient updates!

Uses the exact official `HazyResearch/platos-key` (`arXiv:2612.33762`) benchmark (`facts.jsonl`),
orthogonal Procrustes map `PlatosKey`, Ridge baseline, held-out entity-swap evaluation, and
dark-memory rescue evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ple.ds4_engram import DeepSeekV41EngramExtractor


def _setup_platos_key(pk_repo: str) -> None:
    src = str(Path(pk_repo) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form centered Ridge regression Y_hat = mu_y + (X - mu_x) @ W (float64)."""
    Xf = X.to(torch.float64)
    Yf = Y.to(torch.float64)
    mu_x = Xf.mean(0)
    mu_y = Yf.mean(0)
    Xc = Xf - mu_x
    Yc = Yf - mu_y
    n, d = Xc.shape
    if n < d:
        # Woodbury / dual form: W = X^T (X X^T + lam I)^-1 Y
        K = Xc @ Xc.T + lam * torch.eye(n, dtype=torch.float64)
        W = Xc.T @ torch.linalg.solve(K, Yc)
    else:
        A = Xc.T @ Xc + lam * torch.eye(d, dtype=torch.float64)
        W = torch.linalg.solve(A, Xc.T @ Yc)
    return mu_x, mu_y, W


def _apply_ridge(X: torch.Tensor, mu_x: torch.Tensor, mu_y: torch.Tensor, W: torch.Tensor, norm_match: float | None = None) -> torch.Tensor:
    out = mu_y + (X.to(torch.float64) - mu_x) @ W
    if norm_match is not None:
        c = out - mu_y
        nrm = c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out = mu_y + c * (norm_match / nrm)
    return out.to(torch.float32)


def _fit_pca_pk(X: torch.Tensor, Y: torch.Tensor, k: int):
    """Low-rank PCA-projected Plato's Key: project X to top-k PCs, then orthogonal Procrustes -> Y."""
    from platos_key.maps import pca_basis, orthogonal_procrustes
    Xf = X.to(torch.float64)
    Yf = Y.to(torch.float64)
    mu_x = Xf.mean(0)
    mu_y = Yf.mean(0)
    Xc = Xf - mu_x
    Yc = Yf - mu_y
    k_eff = min(k, Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
    Vx, _ = pca_basis(Xc, k=k_eff)      # [d_x, k]
    Xp = Xc @ Vx                        # [n, k]
    R, S = orthogonal_procrustes(Xp, Yc)  # [k, d_y]
    s = float(S.sum() / (Xp.pow(2).sum().clamp_min(1e-30)))
    # Also compute exact norm-matched scale
    return mu_x, mu_y, Vx, R, s


def _apply_pca_pk(X: torch.Tensor, mu_x: torch.Tensor, mu_y: torch.Tensor, Vx: torch.Tensor, R: torch.Tensor, s: float, norm_match: float | None = None) -> torch.Tensor:
    out = mu_y + s * ((X.to(torch.float64) - mu_x) @ Vx) @ R
    if norm_match is not None:
        c = out - mu_y
        nrm = c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out = mu_y + c * (norm_match / nrm)
    return out.to(torch.float32)


def _fit_mlp_probe(X: torch.Tensor, Y: torch.Tensor, device: torch.device, hidden: int = 1024, steps: int = 400, lr: float = 3e-3, wd: float = 1e-2) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tiny 2-layer GELU MLP probe on GPU to measure nonlinear information ceiling in Engram."""
    X_cpu = X.float()
    Y_cpu = Y.float()
    mu_x = X_cpu.mean(0, keepdim=True)
    sd_x = X_cpu.std(0, keepdim=True).clamp_min(1e-5)
    mu_y = Y_cpu.mean(0, keepdim=True)
    sd_y = Y_cpu.std(0, keepdim=True).clamp_min(1e-5)
    Xn = ((X_cpu - mu_x) / sd_x).to(device)
    Yn = ((Y_cpu - mu_y) / sd_y).to(device)
    mlp = torch.nn.Sequential(
        torch.nn.Linear(X.shape[-1], hidden),
        torch.nn.LayerNorm(hidden),
        torch.nn.GELU(),
        torch.nn.Dropout(0.15),
        torch.nn.Linear(hidden, Y.shape[-1]),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    N = Xn.shape[0]
    bs = min(512, N)
    mlp.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (bs,), device=device)
        pred = mlp(Xn[idx])
        loss = torch.nn.functional.mse_loss(pred, Yn[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    mlp.eval()
    return mlp, mu_x.to(device), sd_x.to(device), mu_y.to(device), sd_y.to(device)


@torch.no_grad()
def _apply_mlp_probe(X: torch.Tensor, bundle, device: torch.device, norm_match: float | None = None) -> torch.Tensor:
    mlp, mu_x, sd_x, mu_y, sd_y = bundle
    Xn = (X.float().to(device) - mu_x) / sd_x
    out = (mlp(Xn) * sd_y + mu_y).cpu()
    if norm_match is not None:
        my = mu_y.cpu()
        c = out - my
        nrm = c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out = my + c * (norm_match / nrm)
    return out


def _linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X.to(torch.float64) - X.to(torch.float64).mean(0)
    Yc = Y.to(torch.float64) - Y.to(torch.float64).mean(0)
    hsic_xy = (Xc.T @ Yc).pow(2).sum()
    hsic_xx = (Xc.T @ Xc).pow(2).sum()
    hsic_yy = (Yc.T @ Yc).pow(2).sum()
    return float(hsic_xy / (torch.sqrt(hsic_xx * hsic_yy).clamp_min(1e-30)))


def _cos_sim_mean(A: torch.Tensor, B: torch.Tensor) -> float:
    a = A.to(torch.float64)
    b = B.to(torch.float64)
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return float((a * b).sum(dim=-1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-gradient Plato's Key x DeepSeek-V4.1 Engram probe")
    ap.add_argument("--ds4-dir", default="/home/hxyulin/models/deepseek-v41-flash-nvfp4")
    ap.add_argument("--platos-key-repo", default="/tmp/platos-key")
    ap.add_argument("--recipient-hf", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--recipient-name", default="qwen3-1.7b")
    ap.add_argument("--recipient-layers", type=str, default="4,8,10,12,16")
    ap.add_argument("--donor-llm-hf", type=str, default="", help="Optional full LLM donor baseline (e.g. Qwen/Qwen3-4B)")
    ap.add_argument("--donor-llm-layer", type=int, default=14)
    ap.add_argument("--max-facts", type=int, default=4000)
    ap.add_argument("--fit-all-train", action="store_true", help="Fit alignment on ALL unique train entities (not just recipient-recalled)")
    ap.add_argument("--eval-mlp", action="store_true", help="Also train a 2-layer MLP ceiling probe on best Engram features")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", default="/tmp/platos_engram_exp1.json")
    args = ap.parse_args()

    _setup_platos_key(args.platos_key_repo)
    from platos_key import ModelSpec, PlatosKey, grade, load_facts, make_splits, render
    from platos_key.data import answers_overlap, entity_key, fact_splits, unique_by_prefix
    from platos_key.extract import PatchSpec, encode_prompt, load_model, run_greedy
    from platos_key.maps import OutlierRowsError, drop_outlier_rows

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    facts_path = str(Path(args.platos_key_repo) / "data" / "facts.jsonl")
    facts = load_facts(facts_path)
    splits = fact_splits(facts_path) or make_splits(facts)

    if args.max_facts and args.max_facts < len(facts):
        rng_sub = random.Random(args.seed)
        keep = set(rng_sub.sample(range(len(facts)), args.max_facts))
        splits = {k: [i for i in v if i in keep] for k, v in splits.items()}

    eval_rows = splits["train"] + splits["test"]
    sub_facts = [facts[i] for i in eval_rows]
    pos_of = {r: p for p, r in enumerate(eval_rows)}
    rec_layers = [int(x) for x in args.recipient_layers.split(",") if x.strip()]

    print(f"=== Experiment 1: Platonic Engram Probe ===", flush=True)
    print(f"Recipient : {args.recipient_hf} | layers={rec_layers}", flush=True)
    print(f"Facts     : {len(splits['train'])} train, {len(splits['test'])} test (total {len(sub_facts)})", flush=True)

    # 1. Extract DeepSeek-V4.1 L1 + L14 Engram vectors (ZERO donor Transformer forward pass!)
    t0 = time.time()
    ext = DeepSeekV41EngramExtractor(args.ds4_dir, device=device)

    # Mode A: In-prompt prefix up to end of subject (exact Plato's Key site!)
    prompt_prefixes = [render(f).prefix for f in sub_facts]
    # Mode B: Subject entity string only (" " + subject so leading space matches mid-sentence BPE)
    subject_only = [" " + f.subject for f in sub_facts]
    # Track DeepSeek subject token length for 1-tok vs multi-tok breakdown
    subj_ds_lens = [len(ext.tokenizer.encode(" " + f.subject, add_special_tokens=False).ids) for f in sub_facts]

    print(f"[1/4] Extracting DeepSeek Engram (in-prompt last token) for {len(sub_facts)} facts...", flush=True)
    eng_prompt = ext.extract_batch_features(prompt_prefixes, add_bos=True, pool="last")
    print(f"[1/4] Extracting DeepSeek Engram (subject-only last token & mean)...", flush=True)
    eng_subj_last = ext.extract_batch_features(subject_only, add_bos=False, pool="last")
    eng_subj_mean = ext.extract_batch_features(subject_only, add_bos=False, pool="mean")
    ext.close()
    del ext
    gc.collect()
    torch.cuda.empty_cache()
    print(f"      DeepSeek Engram extraction done in {time.time() - t0:.2f}s!", flush=True)

    # Assemble candidate Engram donor feature spaces
    donor_feats: dict[str, torch.Tensor] = {
        "ds4_L14_value_prompt": eng_prompt["L14_value"],
        "ds4_L14_key_mean_prompt": eng_prompt["L14_key_mean"],
        "ds4_L14_key_weighted_prompt": eng_prompt["L14_key_weighted"],
        "ds4_L14_raw_prompt": eng_prompt["L14_raw"],
        "ds4_L1_value_prompt": eng_prompt["L1_value"],
        "ds4_L1_raw_prompt": eng_prompt["L1_raw"],
        "ds4_L1+L14_value_prompt": torch.cat([eng_prompt["L1_value"], eng_prompt["L14_value"]], dim=-1),
        "ds4_L14_val+key_prompt": torch.cat([eng_prompt["L14_value"], eng_prompt["L14_key_weighted"]], dim=-1),
        "ds4_L14_value_subj_last": eng_subj_last["L14_value"],
        "ds4_L14_value_subj_mean": eng_subj_mean["L14_value"],
        "ds4_L14_raw_subj_mean": eng_subj_mean["L14_raw"],
        "ds4_L1+L14_val_subj_mean": torch.cat([eng_subj_mean["L1_value"], eng_subj_mean["L14_value"]], dim=-1),
    }

    # Optional: Full LLM donor baseline on exact same facts for apple-to-apple ceiling comparison
    if args.donor_llm_hf:
        print(f"[1b/4] Extracting full-LLM donor baseline {args.donor_llm_hf} @ L{args.donor_llm_layer}...", flush=True)
        d_spec = ModelSpec("donor-llm", args.donor_llm_hf, "qwen", args.donor_llm_hf, 36, dtype="bfloat16")
        d_model, d_tok = load_model(d_spec, device=device, dtype="bfloat16")
        d_encs = [encode_prompt(d_tok, render(f)) for f in sub_facts]
        d_res = run_greedy(
            d_model, d_tok, d_encs,
            batch_size=args.batch_size, max_new_tokens=1, device=device,
            record_sites=[("resid", args.donor_llm_layer)], record_positions=("subj",),
        )
        donor_feats[f"full_llm_L{args.donor_llm_layer}"] = d_res.records[("resid", args.donor_llm_layer, "subj")].cpu().float()
        del d_model, d_tok, d_res
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Extract Recipient hidden states across candidate layers + zero-shot recall
    print(f"[2/4] Loading recipient {args.recipient_hf} and extracting layers {rec_layers}...", flush=True)
    r_spec = ModelSpec(args.recipient_name, args.recipient_hf, "qwen", args.recipient_name, 28, dtype="bfloat16")
    rec_model, rec_tok = load_model(r_spec, device=device, dtype="bfloat16")
    rec_encs = [encode_prompt(rec_tok, render(f)) for f in sub_facts]
    rec_res = run_greedy(
        rec_model, rec_tok, rec_encs,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, device=device,
        record_sites=[("resid", l) for l in rec_layers], record_positions=("subj",),
    )
    ok_b_list = [grade(txt, f).correct for txt, f in zip(rec_res.gen_text, sub_facts)]
    ok_b = {r: ok_b_list[p] for p, r in enumerate(eval_rows)}
    n_train_ok = sum(ok_b[r] for r in splits["train"])
    n_test_ok = sum(ok_b[r] for r in splits["test"])
    print(
        f"      Recipient zero-shot recall: train {n_train_ok}/{len(splits['train'])} ({n_train_ok/len(splits['train']):.1%}), "
        f"test {n_test_ok}/{len(splits['test'])} ({n_test_ok/len(splits['test']):.1%})",
        flush=True,
    )

    # Build train unique-entity fit set
    train_rec = unique_by_prefix(facts, [r for r in splits["train"] if ok_b[r]])
    train_all_uniq = unique_by_prefix(facts, list(splits["train"]))
    fit_rows = train_all_uniq if args.fit_all_train else train_rec
    print(f"      Unique train entities: {len(train_rec)} recalled by recipient, {len(train_all_uniq)} total (using {len(fit_rows)} to fit)", flush=True)

    rng = random.Random(args.seed)
    test_ok_rows = [r for r in splits["test"] if ok_b[r]]
    test_fail_rows = [r for r in splits["test"] if not ok_b[r]]
    swap_pairs: list[tuple[int, int]] = []
    for tr in test_ok_rows:
        tf = facts[tr]
        cands = [
            c for c in test_ok_rows
            if facts[c].relation == tf.relation
            and entity_key(facts[c].subject) != entity_key(tf.subject)
            and not answers_overlap(facts[c], tf)
        ]
        if cands:
            swap_pairs.append((tr, rng.choice(cands)))

    targets = [facts[t] for t, _ in swap_pairs]
    contexts = [facts[c] for _, c in swap_pairs]
    ctx_encs = [encode_prompt(rec_tok, render(c)) for c in contexts]
    target_is_multi = [subj_ds_lens[pos_of[t]] >= 2 for t, _ in swap_pairs]
    print(
        f"      Held-out swap pairs: {len(swap_pairs)} "
        f"(multi-tok={sum(target_is_multi)}, 1-tok={len(target_is_multi)-sum(target_is_multi)})",
        flush=True,
    )

    def _eval_patch(layer: int, patch_vecs: torch.Tensor | None, encs_list, target_facts) -> tuple[float, list[bool], list[str]]:
        patch = None
        if patch_vecs is not None:
            patch = PatchSpec(
                site="resid",
                layer=layer,
                rel_positions=[e.position("subj") for e in encs_list],
                values=patch_vecs.to(device),
            )
        outs = run_greedy(
            rec_model, rec_tok, encs_list,
            batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, device=device, patch=patch,
        ).gen_text
        hits = [grade(o, f).correct for o, f in zip(outs, target_facts)]
        return sum(hits) / max(1, len(hits)), hits, outs

    # 3. Quick CKA + within-model layer sweep to pick best recipient layer, plus evaluate across layers
    report: dict[str, Any] = {
        "recipient": args.recipient_hf,
        "train_recalled": len(train_rec),
        "test_pairs": len(swap_pairs),
        "test_zero_shot_acc": n_test_ok / max(1, len(splits["test"])),
        "within_model": {},
        "cka_matrix": {},
        "swap_results": [],
        "dark_memories": {},
    }

    print("\n[3/4] Measuring within-model ceiling & Linear CKA across recipient layers...", flush=True)
    no_swap_acc, _, _ = _eval_patch(rec_layers[0], None, ctx_encs, targets)
    report["no_swap_acc"] = no_swap_acc
    print(f"      No-swap baseline: {no_swap_acc:.1%}", flush=True)

    train_pos = [pos_of[r] for r in fit_rows]
    test_t_pos = [pos_of[t] for t, _ in swap_pairs]
    test_c_pos = [pos_of[c] for _, c in swap_pairs]

    best_layer = rec_layers[0]
    best_wm = -1.0
    for l in rec_layers:
        Z_b_all = rec_res.records[("resid", l, "subj")].cpu().float()
        wm_acc, _, _ = _eval_patch(l, Z_b_all[test_t_pos], ctx_encs, targets)
        report["within_model"][str(l)] = wm_acc
        cka_l14 = _linear_cka(donor_feats["ds4_L14_value_prompt"][train_pos], Z_b_all[train_pos])
        cka_l14k = _linear_cka(donor_feats["ds4_L14_key_weighted_prompt"][train_pos], Z_b_all[train_pos])
        cka_l1 = _linear_cka(donor_feats["ds4_L1_value_prompt"][train_pos], Z_b_all[train_pos])
        report["cka_matrix"][str(l)] = {"L14_value": cka_l14, "L14_key_w": cka_l14k, "L1_value": cka_l1}
        print(
            f"      Layer {l:2d}: within-model={wm_acc:5.1%} | CKA L14_val={cka_l14:.4f} L14_keyW={cka_l14k:.4f} L1_val={cka_l1:.4f}",
            flush=True,
        )
        if wm_acc > best_wm:
            best_wm = wm_acc
            best_layer = l

    # Also test a layer sweep on the top 2 early/mid layers (Plato's Key often peaks at ~28-35% depth)
    probe_layers = sorted(set([best_layer, rec_layers[len(rec_layers) // 2], rec_layers[0]]))
    print(f"\n[4/4] Running Plato's Key (Procrustes) + Ridge swap tests on recipient layers {probe_layers}...", flush=True)

    best_engram_cfg: dict[str, Any] = {"acc": -1.0}

    for l in probe_layers:
        Z_b_all = rec_res.records[("resid", l, "subj")].cpu().float()
        Z_b_tr_raw = Z_b_all[train_pos]
        Z_b_te = Z_b_all[test_t_pos]
        Z_b_ctx = Z_b_all[test_c_pos]
        wm_acc = report["within_model"][str(l)]
        target_rad = float((Z_b_tr_raw.to(torch.float64) - Z_b_tr_raw.to(torch.float64).mean(0)).norm(dim=-1).mean())

        print(f"\n--- Recipient Layer {l} (within-model ceiling = {wm_acc:.1%}) ---", flush=True)
        for feat_name, Z_a_all in donor_feats.items():
            # Only run all features on best_layer; on secondary layers run key subset to keep fast
            if l != best_layer and feat_name not in (
                "ds4_L14_value_prompt", "ds4_L14_key_weighted_prompt", "ds4_L14_raw_prompt",
                "ds4_L1_value_prompt", "ds4_L1+L14_value_prompt", f"full_llm_L{args.donor_llm_layer}",
            ):
                continue

            Z_a_tr = Z_a_all[train_pos]
            Z_b_tr = Z_b_tr_raw
            try:
                keep_idx, _ = drop_outlier_rows(Z_a_tr, Z_b_tr, name=feat_name)
                idx_t = torch.as_tensor(keep_idx, dtype=torch.long)
                Z_a_tr, Z_b_tr = Z_a_tr[idx_t], Z_b_tr[idx_t]
            except OutlierRowsError:
                pass

            Z_a_te = Z_a_all[test_t_pos]

            # A. Official Plato's Key (centering + orthogonal Procrustes + uniform scale)
            pk = PlatosKey().fit(Z_a_tr, Z_b_tr)
            Z_hat_pk = pk.transform(Z_a_te).float()
            cos_pk = _cos_sim_mean(Z_hat_pk, Z_b_te)
            acc_pk, hits_pk, _ = _eval_patch(l, Z_hat_pk, ctx_encs, targets)
            ret_pk = acc_pk / wm_acc if wm_acc > 0 else 0.0
            m_acc = sum(h for h, m in zip(hits_pk, target_is_multi) if m) / max(1, sum(target_is_multi))
            s_acc = sum(h for h, m in zip(hits_pk, target_is_multi) if not m) / max(1, len(target_is_multi) - sum(target_is_multi))

            # B. Norm-matched Ridge regression (to separate orthogonal geometry vs non-orthogonal linear readout!)
            # Choose best ridge lambda on held-out cosine (quick 3-point check on train 85/15 split)
            n_val = max(50, len(Z_a_tr) // 7)
            best_lam, best_vcos = 1e2, -1.0
            for lam in (1.0, 30.0, 300.0, 3000.0):
                mx, my, W = _fit_ridge(Z_a_tr[:-n_val], Z_b_tr[:-n_val], lam=lam)
                vh = _apply_ridge(Z_a_tr[-n_val:], mx, my, W, norm_match=target_rad)
                vc = _cos_sim_mean(vh, Z_b_tr[-n_val:])
                if vc > best_vcos:
                    best_vcos, best_lam = vc, lam
            mx, my, W = _fit_ridge(Z_a_tr, Z_b_tr, lam=best_lam)
            Z_hat_rg = _apply_ridge(Z_a_te, mx, my, W, norm_match=target_rad)
            cos_rg = _cos_sim_mean(Z_hat_rg, Z_b_te)
            acc_rg, hits_rg, _ = _eval_patch(l, Z_hat_rg, ctx_encs, targets)
            ret_rg = acc_rg / wm_acc if wm_acc > 0 else 0.0
            m_rg = sum(h for h, m in zip(hits_rg, target_is_multi) if m) / max(1, sum(target_is_multi))
            s_rg = sum(h for h, m in zip(hits_rg, target_is_multi) if not m) / max(1, len(target_is_multi) - sum(target_is_multi))

            # C. PCA-truncated Plato's Key (k=256) + optional MLP ceiling on key features
            pca_pk_acc, pca_pk_cos = -1.0, 0.0
            if feat_name.startswith("ds4_"):
                pmx, pmy, pV, pR, ps = _fit_pca_pk(Z_a_tr, Z_b_tr, k=256)
                Z_hat_ppk = _apply_pca_pk(Z_a_te, pmx, pmy, pV, pR, ps, norm_match=target_rad)
                pca_pk_cos = _cos_sim_mean(Z_hat_ppk, Z_b_te)
                pca_pk_acc, _, _ = _eval_patch(l, Z_hat_ppk, ctx_encs, targets)

            mlp_acc, mlp_cos = -1.0, 0.0
            if args.eval_mlp and l == best_layer and feat_name in (
                "ds4_L1_value_prompt", "ds4_L14_value_prompt", "ds4_L1+L14_value_prompt",
                "ds4_L1+L14_val_subj_mean", "ds4_L14_raw_prompt", "ds4_L1_raw_prompt",
            ):
                mb = _fit_mlp_probe(Z_a_tr, Z_b_tr, device=device, hidden=1024, steps=500)
                Z_hat_mlp = _apply_mlp_probe(Z_a_te, mb, device=device, norm_match=target_rad)
                mlp_cos = _cos_sim_mean(Z_hat_mlp, Z_b_te)
                mlp_acc, _, _ = _eval_patch(l, Z_hat_mlp, ctx_encs, targets)

            # D. Residual blend with context hidden state (alpha=0.5) for Ridge
            acc_blend, _, _ = _eval_patch(l, 0.5 * Z_b_ctx + 0.5 * Z_hat_rg, ctx_encs, targets)

            row_rec = {
                "layer": l,
                "feature": feat_name,
                "dim": int(Z_a_all.shape[-1]),
                "pk_acc": acc_pk,
                "pk_ret": ret_pk,
                "pk_multi_acc": m_acc,
                "pk_1tok_acc": s_acc,
                "pk_cos": cos_pk,
                "pca256_pk_acc": pca_pk_acc,
                "pca256_pk_cos": pca_pk_cos,
                "ridge_lam": best_lam,
                "ridge_acc": acc_rg,
                "ridge_ret": ret_rg,
                "ridge_multi_acc": m_rg,
                "ridge_1tok_acc": s_rg,
                "ridge_cos": cos_rg,
                "ridge_blend50_acc": acc_blend,
                "mlp_acc": mlp_acc,
                "mlp_cos": mlp_cos,
            }
            report["swap_results"].append(row_rec)
            extra = f" | PK256={pca_pk_acc:5.1%}" if pca_pk_acc >= 0 else ""
            if mlp_acc >= 0:
                extra += f" | MLP={mlp_acc:5.1%}(cos={mlp_cos:.3f})"
            print(
                f"  {feat_name:28s} | PK={acc_pk:5.1%} (ret {ret_pk:5.1%}, cos={cos_pk:.3f}) "
                f"| Ridge={acc_rg:5.1%} (ret {ret_rg:5.1%}, 2+t={m_rg:5.1%}, cos={cos_rg:.3f}){extra}",
                flush=True,
            )

            if feat_name.startswith("ds4_"):
                if acc_pk > best_engram_cfg["acc"]:
                    best_engram_cfg = {"acc": acc_pk, "layer": l, "feature": feat_name, "mode": "pk", "pk": pk}
                if acc_rg > best_engram_cfg["acc"]:
                    best_engram_cfg = {
                        "acc": acc_rg, "layer": l, "feature": feat_name, "mode": "ridge",
                        "mx": mx, "my": my, "W": W, "rad": target_rad,
                    }

    # 5. Dark-Memory Rescue Test using the best DeepSeek Engram map!
    if test_fail_rows and best_engram_cfg["acc"] >= 0:
        dl = best_engram_cfg["layer"]
        dfeat = best_engram_cfg["feature"]
        fail_facts = [facts[r] for r in test_fail_rows]
        fail_encs = [encode_prompt(rec_tok, render(f)) for f in fail_facts]
        fail_pos = [pos_of[r] for r in test_fail_rows]
        Z_a_fail = donor_feats[dfeat][fail_pos]
        Z_b_fail = rec_res.records[("resid", dl, "subj")].cpu().float()[fail_pos]

        # Compute mapped vectors for both PK and Ridge on the best Engram feature
        Z_b_tr_dl = rec_res.records[("resid", dl, "subj")].cpu().float()[train_pos]
        Z_a_tr_dl = donor_feats[dfeat][train_pos]
        pk_best = PlatosKey().fit(Z_a_tr_dl, Z_b_tr_dl)
        Z_hat_fail_pk = pk_best.transform(Z_a_fail).float()
        rad_dl = float((Z_b_tr_dl.to(torch.float64) - Z_b_tr_dl.to(torch.float64).mean(0)).norm(dim=-1).mean())
        mx_b, my_b, W_b = _fit_ridge(Z_a_tr_dl, Z_b_tr_dl, lam=300.0)
        Z_hat_fail_rg = _apply_ridge(Z_a_fail, mx_b, my_b, W_b, norm_match=rad_dl)

        print(f"\n[Dark-Memory Rescue] Testing {len(fail_facts)} recipient-failed test facts with {dfeat} @ L{dl}:", flush=True)
        dm_out: dict[str, Any] = {"n_failed": len(fail_facts), "feature": dfeat, "layer": dl}
        for label, vecs in [
            ("pk_overwrite", Z_hat_fail_pk),
            ("ridge_overwrite", Z_hat_fail_rg),
            ("ridge_blend25", 0.75 * Z_b_fail + 0.25 * Z_hat_fail_rg),
            ("ridge_blend50", 0.50 * Z_b_fail + 0.50 * Z_hat_fail_rg),
        ]:
            r_acc, r_hits, r_outs = _eval_patch(dl, vecs, fail_encs, fail_facts)
            dm_out[label] = r_acc
            rescued_ex = [
                f"{f.subject} ({f.relation}) -> '{o.strip()[:30]}' [gold={f.object}]"
                for f, h, o in zip(fail_facts, r_hits, r_outs) if h
            ][:5]
            print(f"  {label:18s}: rescued {sum(r_hits):3d}/{len(fail_facts)} ({r_acc:5.1%})", flush=True)
            for ex in rescued_ex:
                print(f"      + {ex}", flush=True)
        report["dark_memories"] = dm_out

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
