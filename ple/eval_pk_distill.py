"""
Evaluate Plato's Key Distillation checkpoints on:
  1. Held-out Linear CKA + Procrustes Cosine alignment to frozen Gemma-4-E2B L15 (verifies manifold transfer).
  2. Official HazyResearch/platos-key `facts.jsonl` test split (mean answer NLL + exact greedy recall).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from data.loader import make_domain_val_loader
from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from ple.platos_distill import PlatosKeyDistiller


def _linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X.to(torch.float64) - X.to(torch.float64).mean(0)
    Yc = Y.to(torch.float64) - Y.to(torch.float64).mean(0)
    hsic_xy = (Xc.T @ Yc).pow(2).sum()
    hsic_xx = (Xc.T @ Xc).pow(2).sum()
    hsic_yy = (Yc.T @ Yc).pow(2).sum()
    return float(hsic_xy / torch.sqrt(hsic_xx * hsic_yy).clamp_min(1e-30))


def _procrustes_cos(H_s_tr: torch.Tensor, H_t_tr: torch.Tensor, H_s_te: torch.Tensor, H_t_te: torch.Tensor) -> float:
    """Fit orthogonal Procrustes R on train split, evaluate cosine on held-out test split."""
    ms, mt = H_s_tr.mean(0), H_t_tr.mean(0)
    hs_tr = F.normalize((H_s_tr - ms).double(), dim=-1)
    ht_tr = F.normalize((H_t_tr - mt).double(), dim=-1)
    u, _, vh = torch.linalg.svd(hs_tr.T @ ht_tr, full_matrices=False)
    R = u @ vh
    hs_te = F.normalize((H_s_te - ms).double(), dim=-1)
    ht_te = F.normalize((H_t_te - mt).double(), dim=-1)
    return float((hs_te * (ht_te @ R.T)).sum(dim=-1).mean())


@torch.no_grad()
def eval_manifold_alignment(
    model,
    distiller: PlatosKeyDistiller,
    tap_layer: int,
    device: torch.device,
) -> dict:
    val_it = make_domain_val_loader("edu", batch_size=8, seq_len=2048, device=device)
    hs_list, ht_list = [], []
    for _ in range(2):
        x, y = next(val_it)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, h_tap = model(x, y, reduction="mean", tap_layer=tap_layer)
        h_t_raw, s_b, s_i = distiller._extract_teacher_aligned(x)
        z_t = (h_t_raw - distiller.mu_t) @ distiller.v_t
        h_s = h_tap[s_b, s_i].float()
        hs_list.append(h_s.cpu())
        ht_list.append(z_t.cpu())

    H_s = torch.cat(hs_list, dim=0)
    H_t = torch.cat(ht_list, dim=0)
    half = H_s.shape[0] // 2
    cka = _linear_cka(H_s[half:], H_t[half:])
    pcos = _procrustes_cos(H_s[:half], H_t[:half], H_s[half:], H_t[half:])
    return {"val_cka_to_gemma4": round(cka, 4), "val_procrustes_cos": round(pcos, 4), "n_val_tok": int(H_s.shape[0] - half)}


@torch.no_grad()
def eval_facts(
    model,
    tok: MultiDomainTokenizer,
    pk_repo: str,
    device: torch.device,
    max_facts: int = 1000,
) -> dict:
    src = str(Path(pk_repo) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from platos_key import load_facts, make_splits, render
    from platos_key.data import fact_splits

    facts_path = str(Path(pk_repo) / "data" / "facts.jsonl")
    facts = load_facts(facts_path)
    splits = fact_splits(facts_path) or make_splits(facts)
    test_facts = [facts[i] for i in splits["test"]][:max_facts]

    total_nll = 0.0
    total_toks = 0
    exact_1tok = 0
    exact_full = 0
    n_valid = 0

    for f in test_facts:
        prompt_str = render(f).prefix
        ans_str = " " + f.answer if not prompt_str.endswith((" ", "\n")) else f.answer
        p_ids = [tok.bos_id] + tok.encode(prompt_str)
        a_ids = tok.encode(ans_str)
        if not a_ids:
            continue
        full = p_ids + a_ids
        if len(full) > model.cfg.seq_len:
            continue
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(x)
        k = len(a_ids)
        t_logits = logits[0, -k:, :].float()
        t_ids = y[0, -k:]
        nll_sum = F.cross_entropy(t_logits, t_ids, reduction="sum").item()
        preds = t_logits.argmax(dim=-1)
        total_nll += nll_sum
        total_toks += k
        if preds[0].item() == t_ids[0].item():
            exact_1tok += 1
        if bool((preds == t_ids).all().item()):
            exact_full += 1
        n_valid += 1

    return {
        "n_facts": n_valid,
        "facts_ans_nll": round(total_nll / max(total_toks, 1), 4),
        "facts_1tok_acc": round(100.0 * exact_1tok / max(n_valid, 1), 2),
        "facts_exact_acc": round(100.0 * exact_full / max(n_valid, 1), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--teacher-hf", default="google/gemma-4-E2B")
    ap.add_argument("--teacher-layer", type=int, default=15)
    ap.add_argument("--tap-layer", type=int, default=6)
    ap.add_argument("--pk-repo", default="/tmp/platos-key")
    ap.add_argument("--out-json", default="/tmp/v55_pk_eval.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    # Load teacher once and calibrate on edu val
    first_model, _ = load_checkpoint(args.ckpts[0], device=device)
    d_s = first_model.cfg.n_embd
    del first_model
    torch.cuda.empty_cache()

    distiller = PlatosKeyDistiller(
        teacher_hf=args.teacher_hf,
        teacher_layer=args.teacher_layer,
        student_dim=d_s,
        device=device,
        mode="ortho",
    )
    from data.loader import MixedTokenLoader
    cal_loader = MixedTokenLoader(batch_size=8, seq_len=2048, device=device, seed=1041)
    distiller.calibrate(cal_loader, n_batches=4, max_seqs_per_batch=8)
    del cal_loader

    results = {}
    for ckpt in args.ckpts:
        name = Path(ckpt).name
        model, _ = load_checkpoint(ckpt, device=device)
        m_res = eval_manifold_alignment(model, distiller, args.tap_layer, device)
        f_res = eval_facts(model, tok, args.pk_repo, device)
        row = {**m_res, **f_res}
        results[name] = row
        print(f"[{name}] {json.dumps(row)}", flush=True)
        del model
        torch.cuda.empty_cache()

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
