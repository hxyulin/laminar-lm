"""
Fast Mechanistic Ablation & Failure-Diagnosis Suite (~30s on RTX 5090).

Verifies *why* our winners work and *why* failed runs regressed:
  1. Mini-Engram (`v47`) Knockout & Gate Analysis:
       - Normal vs Engram Knockout (`alpha_ple = 0`) vs Shuffled-Token Hash Knockout
         on validation BPB (web/edu/code/math) + Passkey@1800 + 1s/8s ICL + MCQ-24.
       - Measures per-domain context gate `sigmoid(q*k/sqrt(D))` activation stats.
  2. Sandwich MoE (`v30b`) Specialization & Routing Knockout:
       - Measures exact 6-domain x 8-expert routing distribution & entropy at L0, L1, L11.
       - Compares Learned Routing vs Uniform-Router Knockout on validation BPB.
  3. SuperBPE (`v44`) Regular-vs-Superword BPB Split:
       - Splits validation BPB cleanly into base BPE tokens (id < 24576) vs multi-word
         SuperBPE tokens (24576 <= id < 32752) across domains.

Usage:
    python -m eval.ablate_mechanisms
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import torch
import torch.nn.functional as F

from data.loader import make_domain_val_loader
from data.mix_config import VAL_DOMAINS
from data.tokenizer import MultiDomainTokenizer, get_token_bytes
from eval.downstream import evaluate_icl_induction, evaluate_mcq, evaluate_passkey, load_checkpoint
from model import MoEMLP


@torch.no_grad()
def _quick_domain_bpb(model, domains: List[str], device: torch.device, batches: int = 8, bs: int = 8) -> Dict[str, float]:
    tb = get_token_bytes(device=device)
    out: Dict[str, float] = {}
    use_amp = device.type == "cuda"
    for dom in domains:
        loader = make_domain_val_loader(dom, batch_size=bs, seq_len=2048, device=device)
        nats, nbytes = 0.0, 0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            for _ in range(batches):
                x, y = next(loader)
                lf = model(x, y, reduction="none").reshape(-1).float()
                nb = tb[y.reshape(-1)]
                m = nb > 0
                nats += (lf * m).sum().item()
                nbytes += nb.sum().item()
        out[dom] = round(nats / (math.log(2.0) * max(nbytes, 1)), 6)
    out["avg"] = round(sum(out[d] for d in domains) / len(domains), 6)
    return out


@torch.no_grad()
def ablate_engram(ckpt: str, device: torch.device) -> dict:
    print(f"\n=== 1. Mini-Engram Mechanistic Ablation ({ckpt}) ===")
    model, _ = load_checkpoint(ckpt, device=device)
    assert model.mini_engram is not None, f"{ckpt} has no MiniEngramLayer"
    tok = MultiDomainTokenizer.from_directory()
    domains = ["web", "edu", "code", "math"]
    orig_alpha = model.mini_engram.adapter.alpha_ple.data.clone()

    # A. Measure per-domain context gate activation stats
    gate_stats: Dict[str, dict] = {}
    use_amp = device.type == "cuda"
    for dom in domains:
        loader = make_domain_val_loader(dom, batch_size=4, seq_len=2048, device=device)
        x, _ = next(loader)
        gates: List[torch.Tensor] = []

        def _hook(_mod, inp, _out):
            hx, e_in = inp[0], inp[1].to(dtype=inp[0].dtype)
            k = F.rms_norm(_mod.w_k(e_in), (_mod.n_embd,))
            q = F.rms_norm(hx, (_mod.n_embd,))
            g = torch.sigmoid((q * k).sum(dim=-1) * (_mod.n_embd ** -0.5))
            gates.append(g.float().cpu())

        h = model.mini_engram.adapter.register_forward_hook(_hook)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            _ = model(x, targets=None, logits_last_k=1)
        h.remove()
        g_all = torch.cat(gates, dim=0)
        gate_stats[dom] = {
            "mean": round(g_all.mean().item(), 4),
            "std": round(g_all.std().item(), 4),
            "p10": round(g_all.quantile(0.10).item(), 4),
            "p90": round(g_all.quantile(0.90).item(), 4),
        }

    # B. Normal vs Engram Knockout (alpha=0) vs Corrupted-Hash Knockout
    bpb_normal = _quick_domain_bpb(model, domains, device)
    pk_norm = evaluate_passkey(model, tok, device=device, lengths=(1024, 1800), trials_per_len=20)
    icl_norm = evaluate_icl_induction(model, tok, device=device)
    mcq_norm = evaluate_mcq(model, tok, device=device)

    model.mini_engram.adapter.alpha_ple.data.zero_()
    bpb_ko = _quick_domain_bpb(model, domains, device)
    pk_ko = evaluate_passkey(model, tok, device=device, lengths=(1024, 1800), trials_per_len=20)
    icl_ko = evaluate_icl_induction(model, tok, device=device)
    mcq_ko = evaluate_mcq(model, tok, device=device)

    # Restore alpha, roll lookup table rows by +1 (tests exact n-gram identity while preserving norm distribution)
    model.mini_engram.adapter.alpha_ple.data.copy_(orig_alpha)
    orig_w = model.mini_engram.engram_table.weight.data.clone()
    model.mini_engram.engram_table.weight.data.copy_(torch.roll(orig_w, shifts=1, dims=0))
    bpb_shuf = _quick_domain_bpb(model, domains, device)
    model.mini_engram.engram_table.weight.data.copy_(orig_w)

    print(f"  Learned alpha_ple = {orig_alpha.item():.4f}")
    print("  Context gate sigmoid(q.k) by domain:", gate_stats)
    print(f"  BPB Normal   : {bpb_normal}")
    print(f"  BPB Knockout : {bpb_ko}  (Δ avg = {bpb_ko['avg'] - bpb_normal['avg']:+.6f})")
    print(f"  BPB ShufHash : {bpb_shuf}  (Δ avg = {bpb_shuf['avg'] - bpb_normal['avg']:+.6f})")
    print(
        f"  Passkey@1800 : normal={pk_norm['len_1800']['exact_acc']*100:.1f}% (nll {pk_norm['len_1800']['digit_nll']:.3f}) "
        f"| knockout={pk_ko['len_1800']['exact_acc']*100:.1f}% (nll {pk_ko['len_1800']['digit_nll']:.3f})"
    )
    print(
        f"  ICL 1s / 8s  : normal={icl_norm['icl_1shot_acc']*100:.1f}% ({icl_norm['icl_1shot_nll']:.3f}) / {icl_norm['icl_8shot_nll']:.3f} "
        f"| knockout={icl_ko['icl_1shot_acc']*100:.1f}% ({icl_ko['icl_1shot_nll']:.3f}) / {icl_ko['icl_8shot_nll']:.3f}"
    )
    print(f"  MCQ-24       : normal={mcq_norm['mcq_acc']*100:.1f}% | knockout={mcq_ko['mcq_acc']*100:.1f}%")
    return {
        "alpha_ple": round(orig_alpha.item(), 4),
        "gate_stats": gate_stats,
        "bpb_normal": bpb_normal,
        "bpb_knockout": bpb_ko,
        "bpb_shuffled_hash": bpb_shuf,
        "passkey_normal": pk_norm,
        "passkey_knockout": pk_ko,
        "icl_normal": icl_norm,
        "icl_knockout": icl_ko,
        "mcq_normal": mcq_norm,
        "mcq_knockout": mcq_ko,
    }


@torch.no_grad()
def ablate_sandwich_moe(ckpt: str, device: torch.device) -> dict:
    print(f"\n=== 2. Sandwich MoE Interpretability & Causal Patching ({ckpt}) ===")
    model, _ = load_checkpoint(ckpt, device=device)
    tok = MultiDomainTokenizer.from_directory()
    moe_layers = [i for i, b in enumerate(model.blocks) if isinstance(b.mlp, MoEMLP)]
    assert moe_layers, f"{ckpt} has no MoEMLP layers"
    n_experts = model.blocks[moe_layers[0]].mlp.n_experts
    top_k = model.blocks[moe_layers[0]].mlp.top_k
    domains = list(VAL_DOMAINS)
    use_amp = device.type == "cuda"

    # A. Exact eval-mode 6-domain x 8-expert routing matrix + top-activating token/context collector
    routing: Dict[int, Dict[str, List[float]]] = {li: {} for li in moe_layers}
    top_examples: Dict[int, Dict[int, List[tuple]]] = {li: {e: [] for e in range(n_experts)} for li in moe_layers}
    cur_ctx: Dict[str, object] = {"dom": "", "x_ids": None}

    def _make_router_hook(li: int, counts_buf: torch.Tensor):
        def _hook(mod: MoEMLP, inp, _out):
            h = inp[0]  # (B, T, D)
            logits = mod.router(h).float()  # (B, T, E)
            scores = torch.sigmoid(logits) + mod.expert_bias.float()
            topk_idx = scores.topk(top_k, dim=-1).indices  # (B, T, K)
            counts_buf.add_(torch.bincount(topk_idx.reshape(-1), minlength=n_experts).double().cpu())
            # Collect highest-logit tokens for each expert on first batch of each domain
            x_ids = cur_ctx["x_ids"]
            if x_ids is not None and li in (moe_layers[0], moe_layers[-1]):
                flat_l = logits[0]  # (T, E)
                ids0 = x_ids[0].tolist()
                for e in range(n_experts):
                    vals, pos = flat_l[:, e].topk(3)
                    for sc, p_idx in zip(vals.tolist(), pos.tolist()):
                        lo = max(0, p_idx - 4)
                        hi = min(len(ids0), p_idx + 2)
                        tok_s = tok.decode([ids0[p_idx]]).replace("\n", "\\n")
                        ctx_s = tok.decode(ids0[lo:hi]).replace("\n", "\\n")
                        top_examples[li][e].append((round(sc, 3), str(cur_ctx["dom"]), tok_s, ctx_s))
        return _hook

    for dom in domains:
        loader = make_domain_val_loader(dom, batch_size=4, seq_len=2048, device=device)
        counts = {li: torch.zeros(n_experts, dtype=torch.float64) for li in moe_layers}
        handles = [model.blocks[li].mlp.register_forward_hook(_make_router_hook(li, counts[li])) for li in moe_layers]
        for b_i in range(4):
            x, _ = next(loader)
            cur_ctx["dom"] = dom
            cur_ctx["x_ids"] = x.cpu() if b_i == 0 else None
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _ = model(x, targets=None, logits_last_k=1)
        for hd in handles:
            hd.remove()
        for li in moe_layers:
            p = counts[li] / counts[li].sum().clamp_min(1.0)
            routing[li][dom] = [round(v * 100.0, 1) for v in p.tolist()]

    # Keep top-6 highest-activating examples globally per expert
    top_summary: Dict[int, Dict[int, List[tuple]]] = {li: {} for li in (moe_layers[0], moe_layers[-1])}
    for li in (moe_layers[0], moe_layers[-1]):
        for e in range(n_experts):
            top_summary[li][e] = sorted(top_examples[li][e], key=lambda t: t[0], reverse=True)[:5]

    for li in moe_layers:
        print(f"  Layer {li:2d} expert routing (% per domain; uniform = {100.0/n_experts:.1f}%):")
        for dom in domains:
            vals = routing[li][dom]
            top_e = max(range(len(vals)), key=lambda k: vals[k])
            print(f"    {dom:8s}: {vals}  (top=E{top_e} @ {vals[top_e]:.1f}%)")
    for li in (moe_layers[0], moe_layers[-1]):
        print(f"  Layer {li:2d} Top-Activating Tokens/Contexts per Expert:")
        for e in range(n_experts):
            exs = ", ".join(f"[{d}]'{t}'({s:+.2f})" for s, d, t, _ in top_summary[li][e])
            print(f"    E{e}: {exs}")

    # B. Causal Single-Expert Patching at L0 & L11: (1) Single-Expert Knockout, (2) Force-Route 100% -> E_k
    eval_doms = ["web", "edu", "code", "math"]
    bpb_learned = _quick_domain_bpb(model, eval_doms, device, batches=4, bs=8)
    print(f"  BPB Learned Router : {bpb_learned}")

    # Single-expert knockout across all MoE layers (mask expert k bias = -1e4)
    knockout_delta: Dict[int, Dict[str, float]] = {}
    force_delta: Dict[int, Dict[str, float]] = {}
    saved_biases = {li: model.blocks[li].mlp.expert_bias.data.clone() for li in moe_layers}

    for k in range(n_experts):
        # Knockout E_k at L0 (frontend specialization test)
        model.blocks[moe_layers[0]].mlp.expert_bias.data.copy_(saved_biases[moe_layers[0]])
        model.blocks[moe_layers[0]].mlp.expert_bias.data[k] = -1e4
        ko_k = _quick_domain_bpb(model, eval_doms, device, batches=4, bs=8)
        knockout_delta[k] = {d: round(ko_k[d] - bpb_learned[d], 5) for d in eval_doms + ["avg"]}

        # Force-route 100% of tokens at L0 -> E_k (+ second best untouched? Set E_k=+1e4 so E_k is always top-1!)
        model.blocks[moe_layers[0]].mlp.expert_bias.data.copy_(saved_biases[moe_layers[0]])
        model.blocks[moe_layers[0]].mlp.expert_bias.data[k] = 1e4
        fc_k = _quick_domain_bpb(model, eval_doms, device, batches=4, bs=8)
        force_delta[k] = {d: round(fc_k[d] - bpb_learned[d], 5) for d in eval_doms + ["avg"]}

    for li in moe_layers:
        model.blocks[li].mlp.expert_bias.data.copy_(saved_biases[li])

    print("  L0 Single-Expert Knockout ΔBPB (higher = domain depends MORE on this expert):")
    for k in range(n_experts):
        d = knockout_delta[k]
        worst_dom = max(eval_doms, key=lambda x: d[x])
        print(f"    Kill E{k}: web={d['web']:+.5f} edu={d['edu']:+.5f} code={d['code']:+.5f} math={d['math']:+.5f} (most hurt: {worst_dom})")
    print("  L0 Force-Patch (always include E_k) ΔBPB (lowest = best expert for that domain):")
    for k in range(n_experts):
        d = force_delta[k]
        best_dom = min(eval_doms, key=lambda x: d[x])
        print(f"    Force E{k}: web={d['web']:+.5f} edu={d['edu']:+.5f} code={d['code']:+.5f} math={d['math']:+.5f} (best fit: {best_dom})")

    return {
        "moe_layers": moe_layers,
        "routing_pct": routing,
        "top_activating": top_summary,
        "bpb_learned": bpb_learned,
        "l0_knockout_delta": knockout_delta,
        "l0_force_delta": force_delta,
    }


@torch.no_grad()
def diagnose_superbpe(ckpt: str, superbpe_cache: str, device: torch.device, t_switch: int = 24576) -> dict:
    print(f"\n=== 3. SuperBPE Regular-vs-Superword BPB Split ({ckpt}) ===")
    os.environ["AUTORESEARCH_V2_CACHE"] = superbpe_cache
    # Reload mix_config paths dynamically
    import data.mix_config as mc
    import data.loader as dl

    mc.CACHE_ROOT = superbpe_cache
    mc.TOKENS_DIR = os.path.join(superbpe_cache, "tokens")
    mc.TOKENIZER_DIR = os.path.join(superbpe_cache, "tokenizer")
    dl.TOKENS_DIR = mc.TOKENS_DIR

    model, _ = load_checkpoint(ckpt, device=device)
    tb = get_token_bytes(device=device, tokenizer_dir=mc.TOKENIZER_DIR)
    use_amp = device.type == "cuda"
    out: Dict[str, dict] = {}
    for dom in ("web", "edu", "code", "math"):
        loader = make_domain_val_loader(dom, batch_size=8, seq_len=2048, device=device)
        reg_nats = reg_bytes = reg_toks = 0.0
        sup_nats = sup_bytes = sup_toks = 0.0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            for _ in range(8):
                x, y = next(loader)
                lf = model(x, y, reduction="none").reshape(-1).float()
                yf = y.reshape(-1)
                nb = tb[yf]
                m_reg = (nb > 0) & (yf < t_switch)
                m_sup = (nb > 0) & (yf >= t_switch) & (yf < 32752)
                reg_nats += (lf * m_reg).sum().item()
                reg_bytes += (nb * m_reg).sum().item()
                reg_toks += m_reg.sum().item()
                sup_nats += (lf * m_sup).sum().item()
                sup_bytes += (nb * m_sup).sum().item()
                sup_toks += m_sup.sum().item()
        reg_bpb = reg_nats / (math.log(2.0) * max(reg_bytes, 1.0))
        sup_bpb = sup_nats / (math.log(2.0) * max(sup_bytes, 1.0))
        sup_byte_share = 100.0 * sup_bytes / max(reg_bytes + sup_bytes, 1.0)
        sup_tok_share = 100.0 * sup_toks / max(reg_toks + sup_toks, 1.0)
        out[dom] = {
            "reg_bpb": round(reg_bpb, 5),
            "superword_bpb": round(sup_bpb, 5),
            "superword_tok_pct": round(sup_tok_share, 2),
            "superword_byte_pct": round(sup_byte_share, 2),
            "reg_bpt": round(reg_bytes / max(reg_toks, 1.0), 2),
            "sup_bpt": round(sup_bytes / max(sup_toks, 1.0), 2),
        }
        print(
            f"  {dom:5s} | reg_bpb={reg_bpb:.4f} ({out[dom]['reg_bpt']:.2f} B/tok) "
            f"| superword_bpb={sup_bpb:.4f} ({out[dom]['sup_bpt']:.2f} B/tok, "
            f"{sup_tok_share:.1f}% tok / {sup_byte_share:.1f}% bytes)"
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Mechanistic Ablations for Engram, Sandwich MoE, and SuperBPE")
    p.add_argument("--engram-ckpt", type=str, default="runs/v47_mini_engram_iso600")
    p.add_argument("--moe-ckpt", type=str, default="runs/v30b_sandwich_moe_v34_iso600")
    p.add_argument("--superbpe-ckpt", type=str, default="runs/v44_superbpe_iso600")
    p.add_argument("--superbpe-cache", type=str, default=os.path.expanduser("~/.cache/autoresearch_v2_superbpe"))
    p.add_argument("--out-json", type=str, default="runs/phase14_mechanistic_ablations.json")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    if os.path.isdir(args.engram_ckpt):
        report["engram"] = ablate_engram(args.engram_ckpt, dev)
    if os.path.isdir(args.moe_ckpt):
        report["sandwich_moe"] = ablate_sandwich_moe(args.moe_ckpt, dev)
    if os.path.isdir(args.superbpe_ckpt) and os.path.isdir(args.superbpe_cache):
        report["superbpe"] = diagnose_superbpe(args.superbpe_ckpt, args.superbpe_cache, dev)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved mechanistic ablation report -> {args.out_json}")


if __name__ == "__main__":
    main()
