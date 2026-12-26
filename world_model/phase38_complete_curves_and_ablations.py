"""
Phase 38: Complete 6-Point Horizon Curves (4C/16C/64C/256C/512C/1,024C) + Matched 3-Seed Write-Side Ablations.

Closes two visual/statistical gaps identified in review:
  1. Complete 6-point 3-seed extrapolation curves (`4C, 16C, 64C, 256C, 512C, 1,024C`, logging
     `triple_override` at every horizon including 1,024C!) on:
     - Qwen2.5-7B-Instruct-1M: Continuous Sigmoid (`tau_w=0`), DZ-Mem Probe (`tau_w=0.05`),
       and Stage-2 Zero-LoRA Free-Gen (`N_tok=16`).
     - Gemma-4-E2B: Continuous Sigmoid (`tau_w=0`, through 1,024C) and DZ-Mem Probe (`tau_w=0.10`).
  2. Matched 3-seed Write-Side Factorized Ablations on Qwen2.5-7B-1M under the EXACT standard
     schedule (`lr=1.5e-3, bs=48, 2,000 steps`, seeds 42, 137, 2026):
     - `no_centering` (raw uncentered dual-tap features)
     - `no_salience` (`s(u_t) = 0`)
     - `no_freeze` (explicit compaction freeze disabled)
     - `full_dzmem` (matched full DZ-Mem control)
"""

from __future__ import annotations

import argparse
import gc
import math
import random
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    DeadZoneResidualGRU,
    Q_PROMPTS_TRAIN,
    Qwen25DualTapBank,
    ThoroughEpisode,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase26_tmlr_rigor_suite import _mean_std, _save
from world_model.phase27_margin_and_ablations import _eval_probe_custom
from world_model.phase28_gemma4_cross_family import Gemma4DualTapBank
from world_model.phase30_stage2_gap_and_1024c_swe import (
    _eval_freegen_qwen25,
    _train_stage2_qwen25_n16,
)


def train_stage1_matched_ablation(
    train_eps: List[ThoroughEpisode],
    bank: Qwen25DualTapBank,
    device: torch.device,
    dead_zone: float = 0.05,
    freeze_compact: bool = True,
    use_salience: bool = True,
    steps: int = 2000,
    seed: int = 42,
):
    """Exact matched standard Stage-1 schedule (lr=1.5e-3, bs=48, 100-step warmup, 2,000 steps)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    ans_to_idx = {a: i for i, a in enumerate(all_answers)}
    ans_ids_t = torch.tensor([bank.str_to_id[a] for a in all_answers], dtype=torch.long, device=device)
    all_q_keys = sorted(set(Q_PROMPTS_TRAIN.keys()))
    qk_to_idx = {k: i for i, k in enumerate(all_q_keys)}
    q_valid_mask = torch.zeros(len(all_q_keys), len(all_answers), dtype=torch.bool, device=device)
    for sk, vals in SLOTS_SPEC.items():
        for v in vals:
            q_valid_mask[qk_to_idx[sk], ans_to_idx[v]] = True
    for tc, _, _ in FAILURE_TRAPS:
        q_valid_mask[qk_to_idx["trap"], ans_to_idx[tc]] = True

    d_mem = 256
    gru = DeadZoneResidualGRU(bank.tok_bank.size(-1), d_mem=d_mem, dead_zone=dead_zone).to(device)
    if not use_salience:
        for p in gru.salience_head.parameters():
            nn.init.zeros_(p)
            p.requires_grad_(False)
    q_emb = nn.Embedding(len(all_q_keys), d_mem).to(device)
    aux_mlp = nn.Sequential(nn.Linear(d_mem * 3, d_mem), nn.SiLU(), nn.Linear(d_mem, len(all_answers))).to(device)
    aux_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem), device=device))

    params = [p for p in (list(gru.parameters()) + list(q_emb.parameters()) + list(aux_mlp.parameters()) + [aux_scale]) if p.requires_grad]
    lr = 1.5e-3
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    for step in range(1, steps + 1):
        gru.train()
        batch = rng.sample(train_eps, k=48)
        max_t = max(len(ep.turns) for ep in batch)
        seq_ids = torch.zeros(len(batch), max_t, dtype=torch.long, device=device)
        seq_mask = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
        is_cmp = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
        for bi, ep in enumerate(batch):
            seq_ids[bi, : len(ep.turns)] = torch.tensor([bank.str_to_id[t.text] for t in ep.turns], dtype=torch.long, device=device)
            seq_mask[bi, : len(ep.turns)] = True
            if freeze_compact:
                for ti, t in enumerate(ep.turns):
                    if t.kind == "compact":
                        is_cmp[bi, ti] = True

        cur_dz = dead_zone * min(1.0, max(0.0, (step - 200) / 400.0)) if dead_zone > 0 else 0.0
        all_st, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask, return_all_states=True, eval_dead_zone=cur_dz)
        last_idx = seq_mask.sum(dim=1) - 1

        m_list, qi_list, y_list, w_list = [], [], [], []
        for bi, ep in enumerate(batch):
            for q in ep.queries:
                m_list.append(all_st[bi, last_idx[bi]])
                qi_list.append(qk_to_idx[q.slot_key])
                y_list.append(ans_to_idx[q.answer])
                w_list.append(1.4 if q.qtype in ("retention", "triple_override", "trap_resist") else 1.0)
            for t_snap, snap_qs in ep.mid_snapshots:
                for mq in snap_qs:
                    m_list.append(all_st[bi, t_snap])
                    qi_list.append(qk_to_idx[mq.slot_key])
                    y_list.append(ans_to_idx[mq.answer])
                    w_list.append(1.2)

        M_cat = torch.stack(m_list, dim=0)
        qi_t = torch.tensor(qi_list, dtype=torch.long, device=device)
        Q_cat = q_emb(qi_t)
        A_vecs = gru.turn_enc(bank.tok_bank[ans_ids_t], bank.tok_mask[ans_ids_t])
        logits = (M_cat @ A_vecs.T) * aux_scale + aux_mlp(torch.cat([M_cat, Q_cat, M_cat * Q_cat], dim=-1))
        logits = logits.masked_fill(~q_valid_mask[qi_t], -1e4)
        per_ex = F.cross_entropy(logits, torch.tensor(y_list, dtype=torch.long, device=device), reduction="none")
        w_t = torch.tensor(w_list, dtype=torch.float32, device=device)
        loss = (per_ex * w_t).sum() / w_t.sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if step <= 100:
            cur_lr = lr * (step / 100.0)
        else:
            frac = (step - 100) / float(max(1, steps - 100))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

    gru.eval()
    return gru, q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx


class UncenteredQwen25DualTapBank(Qwen25DualTapBank):
    """Dual-tap bank without (mu, sigma) training-set centering for ablation."""
    @torch.no_grad()
    def build(self, llm, tok, all_texts: List[str], train_texts: List[str], batch_size: int = 96):
        uniq = sorted(set(all_texts))
        self.str_to_id = {t: i for i, t in enumerate(uniq)}
        N = len(uniq)
        n_layers = llm.config.num_hidden_layers
        l_early = max(1, round(n_layers * 0.25))
        l_late = max(2, round(n_layers * 0.72))
        max_len = 56
        raw = torch.zeros(N, max_len, self.d_model, dtype=torch.float16)
        mask_cpu = torch.zeros(N, max_len, dtype=torch.bool)
        for i in range(0, N, batch_size):
            batch = uniq[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(self.device)
            hs = llm(**enc, output_hidden_states=True, use_cache=False).hidden_states
            mix = 0.45 * F.layer_norm(hs[l_late].float(), (self.d_model,)) + 0.35 * F.layer_norm(hs[l_early].float(), (self.d_model,)) + 0.20 * F.layer_norm(hs[0].float(), (self.d_model,))
            am = enc["attention_mask"]
            raw[i : i + len(batch), : am.size(1)] = mix.to(torch.float16).cpu()
            mask_cpu[i : i + len(batch), : am.size(1)] = am.bool().cpu()
        self.tok_bank = raw.clamp(-6.0, 6.0).to(self.device)
        self.tok_mask = mask_cpu.to(self.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/phase38_complete_curves_and_ablations.json")
    ap.add_argument("--part2-only", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_6pt = {
        "4C":     generate_thorough_episodes(40, (4, 4),       "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C":    generate_thorough_episodes(40, (16, 16),     "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "64C":    generate_thorough_episodes(32, (64, 64),     "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C":   generate_thorough_episodes(32, (256, 256),   "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
        "512C":   generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C":  generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
    }
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for eps in eval_6pt.values() for ep in eps for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    import json, os
    if args.part2_only and os.path.exists(args.out):
        out = json.load(open(args.out))
    else:
        out = {"qwen25_6pt": {}, "qwen25_write_ablations_3seed": {}, "gemma4_6pt": {}}

    if not args.part2_only:
        # ==================== PART 1: Qwen2.5-7B-1M (6-pt curves + 3-seed write ablations) ====================
    print("=== Phase 38 Part 1: Qwen2.5-7B-1M 6-Point Curves + 3-Seed Write Ablations ===", flush=True)
    m_q25 = "Qwen/Qwen2.5-7B-Instruct-1M"
    tok = AutoTokenizer.from_pretrained(m_q25, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(m_q25, dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size

    bank = Qwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    # 6-point Sigmoid (tau_w=0) & DZ-Mem (tau_w=0.05) + Stage-2 N_tok=16
    s1_sig, s1_dz, s2_n16 = [], [], []
    for sd in (42, 137, 2026):
        g0, qe0, am0, as0, ai0, qv0, q20, a20 = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.0, device=device, steps=2000, seed=sd)
        ev0 = eval_probe_horizons(g0, qe0, am0, as0, ai0, qv0, q20, a20, eval_6pt, bank, device, eval_dead_zone=0.0)
        s1_sig.append({"seed": sd, "splits": ev0})
        print(f"  [Q25 Sigmoid sd={sd}] " + " | ".join(f"{h}={ev0[h]['all']:.1f}" for h in eval_6pt), flush=True)
        del g0

        g1, qe1, am1, as1, ai1, qv1, q21, a21 = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=sd)
        ev1 = eval_probe_horizons(g1, qe1, am1, as1, ai1, qv1, q21, a21, eval_6pt, bank, device, eval_dead_zone=0.05)
        s1_dz.append({"seed": sd, "splits": ev1})
        print(f"  [Q25 DZ-S1  sd={sd}] " + " | ".join(f"{h}={ev1[h]['all']:.1f}" for h in eval_6pt), flush=True)

        mp, xa, cs, hks, trs, _ = _train_stage2_qwen25_n16(llm, tok, g1, train_eps, bank, device, n_mem_tokens=16, seed=sd + 100, steps=1500, read_dead_zone=0.10)
        ev2 = {h: _eval_freegen_qwen25(llm, tok, g1, mp, xa, cs, eval_6pt[h], bank, 16, device, max_eps=24) for h in eval_6pt}
        s2_n16.append({"seed": sd, "splits": ev2})
        print(f"  [Q25 DZ-S2  sd={sd}] " + " | ".join(f"{h}={ev2[h]['all']:.1f}" for h in eval_6pt), flush=True)
        for hk in hks:
            hk.remove()
        del g1, mp, xa
        gc.collect()
        torch.cuda.empty_cache()

    out["qwen25_6pt"] = {
        "sigmoid_summary": {h: {m: _mean_std([r["splits"][h][m] for r in s1_sig]) for m in ("all", "triple_override")} for h in eval_6pt},
        "dz_s1_summary": {h: {m: _mean_std([r["splits"][h][m] for r in s1_dz]) for m in ("all", "triple_override")} for h in eval_6pt},
        "dz_s2_n16_summary": {h: {m: _mean_std([r["splits"][h][m] for r in s2_n16]) for m in ("all", "triple_override")} for h in eval_6pt},
        "dz_s1_seeds": s1_dz,
    }

    # Matched 3-Seed Write-Side Ablations (lr=1.5e-3, bs=48, 2,000 steps)
    print("\n--- Matched 3-Seed Write-Side Ablations (Qwen2.5-7B-1M) ---", flush=True)
    raw_bank = UncenteredQwen25DualTapBank(d_llm, device)
    raw_bank.build(llm, tok, all_texts, train_texts)
    ab_splits = {"4C": eval_6pt["4C"], "16C": eval_6pt["16C"], "512C": eval_6pt["512C"]}

    for vname, use_bank, freeze_c, use_sal in [
        ("no_centering", raw_bank, True, True),
        ("no_salience",  bank,     True, False),
        ("no_freeze",    bank,     False, True),
        ("full_dzmem",   bank,     True, True),
    ]:
        rows = []
        for sd in (42, 137, 2026):
            g, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_matched_ablation(
                train_eps, use_bank, device, dead_zone=0.05, freeze_compact=freeze_c, use_salience=use_sal, steps=2000, seed=sd
            )
            ev = _eval_probe_custom(g, qe, am, asc, aid, qvm, q2i, a2i, ab_splits, use_bank, device, eval_dead_zone=0.05, freeze_compact=freeze_c)
            rows.append({"seed": sd, "splits": ev})
            del g
        summ = {
            h: _mean_std([r["splits"][h]["all"] for r in rows]) for h in ab_splits
        }
        summ["z_noise_512C"] = round(sum(r["splits"]["512C"].get("z_dist", 0.0) for r in rows) / 3.0, 5)
        summ["z_cmp_512C"] = round(sum(r["splits"]["512C"].get("z_compact", 0.0) for r in rows) / 3.0, 5)
        out["qwen25_write_ablations_3seed"][vname] = {"summary": summ, "seeds": rows}
        print(
            f"  [WriteAbl {vname:12s}] 4C={summ['4C']['mean']:.1f}±{summ['4C']['std']:.1f} | "
            f"16C={summ['16C']['mean']:.1f}±{summ['16C']['std']:.1f} | "
            f"512C={summ['512C']['mean']:.1f}±{summ['512C']['std']:.1f} | z_noise={summ['z_noise_512C']}",
            flush=True,
        )

    del llm, tok, bank, raw_bank
    gc.collect()
    torch.cuda.empty_cache()
    _save(args.out, out)

    # ==================== PART 2: Gemma-4-E2B 6-Point Curves (4C -> 1,024C) ====================
    print("\n=== Phase 38 Part 2: Gemma-4-E2B Complete 6-Point Curves (Sigmoid + DZ tau_w=0.10) ===", flush=True)
    m_g4 = "google/gemma-4-E2B"
    gtok = AutoTokenizer.from_pretrained(m_g4, local_files_only=True)
    if gtok.pad_token_id is None:
        gtok.pad_token_id = gtok.eos_token_id
    gllm = AutoModelForCausalLM.from_pretrained(m_g4, dtype=torch.bfloat16, local_files_only=True).to(device)
    gllm.eval()
    for p in gllm.parameters():
        p.requires_grad_(False)

    gbank = Gemma4DualTapBank(gllm.config.text_config.hidden_size, device)
    gbank.build(gllm, gtok, all_texts, train_texts)
    del gllm
    gc.collect()
    torch.cuda.empty_cache()

    g_sig, g_dz = [], []
    for sd in (42, 137, 2026):
        g0, qe0, am0, as0, ai0, qv0, q20, a20 = train_stage1_thorough(train_eps, gbank, d_mem=256, dead_zone=0.0, device=device, steps=2000, seed=sd)
        ev0 = eval_probe_horizons(g0, qe0, am0, as0, ai0, qv0, q20, a20, eval_6pt, gbank, device, eval_dead_zone=0.0)
        g_sig.append({"seed": sd, "splits": ev0})
        print(f"  [Gemma4 Sigmoid sd={sd}] " + " | ".join(f"{h}={ev0[h]['all']:.1f}" for h in eval_6pt), flush=True)
        del g0

        g1, qe1, am1, as1, ai1, qv1, q21, a21 = train_stage1_thorough(train_eps, gbank, d_mem=256, dead_zone=0.10, device=device, steps=2000, seed=sd)
        ev1 = eval_probe_horizons(g1, qe1, am1, as1, ai1, qv1, q21, a21, eval_6pt, gbank, device, eval_dead_zone=0.10)
        g_dz.append({"seed": sd, "splits": ev1})
        print(f"  [Gemma4 DZ-0.10 sd={sd}] " + " | ".join(f"{h}={ev1[h]['all']:.1f}" for h in eval_6pt), flush=True)
        del g1

    out["gemma4_6pt"] = {
        "sigmoid_summary": {h: {m: _mean_std([r["splits"][h][m] for r in g_sig]) for m in ("all", "triple_override")} for h in eval_6pt},
        "dz_tau010_summary": {h: {m: _mean_std([r["splits"][h][m] for r in g_dz]) for m in ("all", "triple_override")} for h in eval_6pt},
    }
    _save(args.out, out)
    print(f"\n=== Phase 38 COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
