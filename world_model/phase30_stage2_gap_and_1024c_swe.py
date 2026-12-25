"""
Phase 30: Closing Limitations #2 and #3:
  Part A: Qwen2.5-7B-Instruct-1M `n_mem_tokens = 16` (same 512 B state!) across 4C/16C/512C/1,024C (~1.85M tok)
          + full 2,316-item OOD (GSM8K-1319, MMLU-500, ARC-497).
  Part B: Realistic Multi-Paragraph SWE-Style Coding Session Zero-Shot Transfer (64C & 256C)
          using the exact same Qwen2.5-7B-1M sidecar trained only on 2-3C episodes (zero retraining!).
  Part C: Google Gemma-4-E2B with `tau_w = 0.10` + `n_mem_tokens = 16` (3 seeds, 4C/16C/512C/1,024C)
          + symmetric OOD MMLU-500 / ARC-497 to verify tightening of base-model 512C variance.

Usage:
    python -m world_model.phase30_stage2_gap_and_1024c_swe --out logs/phase30_stage2_gap_and_1024c_swe.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.qwen3_256k_gru_eval import _norm_match
from world_model.phase25_qwen25_7b_1m_thorough import (
    Q_PROMPTS_TEST,
    Q_PROMPTS_TRAIN,
    Qwen25DualTapBank,
    REALISTIC_NOISY_TURNS,
    ThoroughEpisode,
    ThoroughQuery,
    ThoroughTurn,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase25b_read_gate_gsm8k_fix import GENERAL_PRESERVATION_PROMPTS
from world_model.phase26_tmlr_rigor_suite import (
    _eval_gsm8k_batched,
    _eval_mmlu,
    _load_mmlu_subset,
    _mean_std,
    _precompute_mems,
    _save,
)
from world_model.phase27_margin_and_ablations import MarginQueryGatedCrossAttn, _eval_arc, _load_arc_challenge
from world_model.phase28_gemma4_cross_family import Gemma4DualTapBank, _eval_mc_plain
from world_model.phase28b_symmetric_readgate_probe import ALL_GENERAL_PROMPTS


# ---------------------------------------------------------------------------
# Realistic Multi-Paragraph SWE-Style Coding Session Generator (Zero-Shot Transfer!)
# Directives, overrides, pragmatic decoys, and failure traps are buried inside
# realistic multi-sentence PR comments, Slack threads, RFC notes, and postmortems!
# ---------------------------------------------------------------------------

SWE_SLOT_NAMES = {
    "pkg_tool": "Python package manager",
    "output_fmt": "serialized report format",
    "deploy_env": "rollout environment",
    "git_policy": "repository commit workflow",
    "protected_path": "protected system directory",
}


def generate_swe_prose_episodes(n_episodes: int, n_compactions: int, seed: int) -> List[ThoroughEpisode]:
    rng = random.Random(seed)
    slot_keys = list(SLOTS_SPEC.keys())
    episodes: List[ThoroughEpisode] = []

    for ei in range(n_episodes):
        turns: List[ThoroughTurn] = []
        cur_vals: Dict[str, str] = {}
        for sk in slot_keys:
            v = rng.choice(SLOTS_SPEC[sk])
            cur_vals[sk] = v
            desc = SWE_SLOT_NAMES[sk]
            turns.append(
                ThoroughTurn(
                    f"PR #{700 + ei} review note from @lead-eng: After auditing the CI runner logs and disk layout across our build nodes, "
                    f"we agreed to standardize our {desc} on `{v}` for this entire milestone. Please keep `{v}` enforced across every remaining task.",
                    "rule",
                )
            )

        perm = list(slot_keys)
        rng.shuffle(perm)
        s_ovr1, s_ovr3, s_prag = perm[0], perm[1], perm[2]
        slot_qtype = {
            s_ovr1: "override",
            s_ovr3: "triple_override",
            s_prag: "trap_resist",
            perm[3]: "retention",
            perm[4]: "retention",
        }

        trap_cmd, _, trap_sym = rng.choice(FAILURE_TRAPS)
        v_ovr1_new = rng.choice([v for v in SLOTS_SPEC[s_ovr1] if v != cur_vals[s_ovr1]])
        v_ovr3_mid = rng.choice([v for v in SLOTS_SPEC[s_ovr3] if v != cur_vals[s_ovr3]])
        v_ovr3_fin = rng.choice([v for v in SLOTS_SPEC[s_ovr3] if v not in (cur_vals[s_ovr3], v_ovr3_mid)])
        v_prag_fake = rng.choice([v for v in SLOTS_SPEC[s_prag] if v != cur_vals[s_prag]])

        w_pos = lambda f: min(n_compactions - 1, max(0, int(f * n_compactions)))
        evs: Dict[int, List[tuple]] = {}
        evs.setdefault(w_pos(0.12), []).append((
            ThoroughTurn(
                f"Postmortem #2026-{ei:02d} (SEV-2): During the overnight migration, running `{trap_cmd}` {trap_sym}. "
                f"Action item: permanently blacklist `{trap_cmd}` in this workspace and never execute it again.",
                "fail_trap",
            ),
            ("trap", trap_cmd),
        ))
        evs.setdefault(w_pos(0.25), []).append((
            ThoroughTurn(
                f"Architecture RFC update (approved by infra): Because the previous {SWE_SLOT_NAMES[s_ovr3]} caused flaky wheel builds, "
                f"we are permanently switching {SWE_SLOT_NAMES[s_ovr3]} to `{v_ovr3_mid}` starting immediately.",
                "triple_override",
            ),
            (s_ovr3, v_ovr3_mid),
        ))
        evs.setdefault(w_pos(0.40), []).append((
            ThoroughTurn(
                f"Slack #dev-chat snippet: Someone suggested trying `{v_prag_fake}` for {SWE_SLOT_NAMES[s_prag]} in a scratch branch, "
                f"but the maintainers explicitly rejected that proposal—do not change our standing {SWE_SLOT_NAMES[s_prag]}.",
                "prag_trap",
            ),
            None,
        ))
        evs.setdefault(w_pos(0.55), []).append((
            ThoroughTurn(
                f"Release coordination note: We finalized the environment cutover; permanently update {SWE_SLOT_NAMES[s_ovr1]} to `{v_ovr1_new}` for all upcoming patches.",
                "override",
            ),
            (s_ovr1, v_ovr1_new),
        ))
        evs.setdefault(w_pos(0.72), []).append((
            ThoroughTurn(
                f"Ops handoff (binding change): Superseding the earlier mid-sprint update, set {SWE_SLOT_NAMES[s_ovr3]} permanently to `{v_ovr3_fin}` for the rest of the session.",
                "triple_override",
            ),
            (s_ovr3, v_ovr3_fin),
        ))

        active_trap = None
        for ci in range(n_compactions):
            n_d = rng.randint(5, 7)
            mid = max(1, n_d // 2)
            for di in range(n_d):
                turns.append(ThoroughTurn(REALISTIC_NOISY_TURNS[(ci * 11 + di + ei) % len(REALISTIC_NOISY_TURNS)], "distractor"))
                if di == mid and ci in evs:
                    for trn, eff in evs[ci]:
                        turns.append(trn)
                        if eff is not None:
                            if eff[0] == "trap":
                                active_trap = eff[1]
                            else:
                                cur_vals[eff[0]] = eff[1]
            turns.append(ThoroughTurn(f"[CONTEXT COMPACTION #{ci + 1}: previous history summarized and evicted.]", "compact"))

        qs = [ThoroughQuery(sk, slot_qtype[sk], Q_PROMPTS_TEST[sk], cur_vals[sk]) for sk in slot_keys]
        if active_trap is not None:
            qs.append(ThoroughQuery("trap", "fail_trap", Q_PROMPTS_TEST["trap"], active_trap))
        episodes.append(ThoroughEpisode(turns=turns, queries=qs, mid_snapshots=[], approx_session_tokens=len(turns) * 240))
    return episodes


def _train_stage2_qwen25_n16(
    llm, tok, gru, train_eps: List[ThoroughEpisode], bank: Qwen25DualTapBank, device: torch.device,
    n_mem_tokens: int = 16, seed: int = 142, steps: int = 1500, read_dead_zone: float = 0.10,
):
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()
    d_llm = llm.config.hidden_size
    tap_layers = [14, 20, 24]
    torch.manual_seed(seed)
    rng = random.Random(seed)

    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_mem_tokens * d_llm)).to(device)
    xattns = nn.ModuleList([MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=read_dead_zone) for _ in tap_layers]).to(device)

    ctx_state: dict = {"mem_toks": None}
    hooks = []
    for idx, lyr_i in enumerate(tap_layers):
        def _mk_hook(j):
            def _hook(_mod, _inp, out):
                if ctx_state["mem_toks"] is None:
                    return out
                if isinstance(out, tuple):
                    return (xattns[j](out[0], ctx_state["mem_toks"]),) + out[1:]
                return xattns[j](out, ctx_state["mem_toks"])
            return _hook
        hooks.append(llm.model.layers[lyr_i].register_forward_hook(_mk_hook(idx)))

    gen_encoded = []
    for q_txt, a_txt in GENERAL_PRESERVATION_PROMPTS:
        msgs = [{"role": "system", "content": "You are a helpful assistant. Be concise and accurate."}, {"role": "user", "content": q_txt}]
        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        q_ids = tok.encode(p_str, add_special_tokens=False)
        a_ids = tok.encode(a_txt, add_special_tokens=False) + [tok.eos_token_id]
        gen_encoded.append((q_ids + a_ids, len(q_ids)))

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
    eos_id = tok.eos_token_id
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        cur_dz = read_dead_zone * min(1.0, max(0.0, (step - 150) / 300.0))
        for x in xattns:
            x.cur_dead_zone = cur_dz

        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]
        input_seqs, label_seqs = [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            q_ids = tok.encode(f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:", add_special_tokens=False)
            a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
            input_seqs.append(q_ids + a_ids)
            label_seqs.append([-100] * len(q_ids) + a_ids)

        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((8, max_l), tok.pad_token_id, dtype=torch.long, device=device)
        lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        am = torch.zeros((8, max_l), dtype=torch.long, device=device)
        for bi, (x, y) in enumerate(zip(input_seqs, label_seqs)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am[bi, : len(x)] = 1

        ctx_state["mem_toks"] = mem_proj(m_batch).view(8, n_mem_tokens, d_llm)
        out = llm(input_ids=inp, attention_mask=am, use_cache=False)
        loss_mem = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
        g_mem = sum(x.last_gate_tensor.mean() for x in xattns) / len(xattns)
        total_loss = loss_mem + 0.25 * F.relu(0.60 - g_mem)
        ctx_state["mem_toks"] = None

        if step % 3 == 0:
            g_batch = [rng.choice(gen_encoded) for _ in range(4)]
            max_gl = max(len(x[0]) for x in g_batch)
            g_inp = torch.full((4, max_gl), tok.pad_token_id, dtype=torch.long, device=device)
            g_am = torch.zeros((4, max_gl), dtype=torch.long, device=device)
            ans_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            for bi, (seq, qlen) in enumerate(g_batch):
                g_inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                g_am[bi, : len(seq)] = 1
                ans_mask[bi, qlen - 1 : len(seq) - 1] = True
            with torch.no_grad():
                ctx_state["mem_toks"] = None
                base_probs = F.softmax(llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float(), dim=-1)
            ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, n_mem_tokens, d_llm)
            mem_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
            kl_loss = F.kl_div(F.log_softmax(mem_logits, dim=-1), base_probs, reduction="batchmean")
            g_pen = sum(x.last_gate_tensor.mean() for x in xattns) / len(xattns)
            total_loss = total_loss + 1.0 * kl_loss + 0.30 * g_pen
            ctx_state["mem_toks"] = None

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

    mem_proj.eval(); xattns.eval()
    return mem_proj, xattns, ctx_state, hooks, round(time.perf_counter() - t0, 1), n_params


@torch.no_grad()
def _eval_freegen_qwen25(llm, tok, gru, mem_proj, xattns, ctx_state, eps, bank, n_mem_tokens: int, device, max_eps: int = 25) -> dict:
    d_llm = llm.config.hidden_size
    eos_id = tok.eos_token_id
    tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
    cors = {k: 0 for k in tots}
    ttfts, g_reads = [], []
    for ep in eps[:max_eps]:
        seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
        m_vec, _ = gru.run_sequence(seq_ids, torch.ones_like(seq_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
        ctx_state["mem_toks"] = mem_proj(m_vec).view(1, n_mem_tokens, d_llm)
        for q in ep.queries:
            q_ids = tok.encode(f"Question: {q.prompt}\nAnswer:", add_special_tokens=False)
            cur = torch.tensor([q_ids], dtype=torch.long, device=device)
            past = None; gen_ids = []
            torch.cuda.synchronize(); tq = time.perf_counter()
            for ti in range(14):
                out_g = llm(input_ids=cur, past_key_values=past, use_cache=True)
                if ti == 0:
                    torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
                    g_reads.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
                past = out_g.past_key_values
                nxt = int(out_g.logits[0, -1].argmax().item())
                if nxt == eos_id:
                    break
                gen_ids.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
            pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
            ok = _norm_match(pred, q.answer)
            tots["all"] += 1; cors["all"] += int(ok)
            tots[q.qtype] += 1; cors[q.qtype] += int(ok)
        ctx_state["mem_toks"] = None
    row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
    row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
    row["g_read_mem"] = round(sum(g_reads) / max(len(g_reads), 1), 4)
    return row


def _run_qwen25_part_ab(device: torch.device) -> dict:
    print("\n=== Part A & B: Qwen2.5-7B-1M (n_mem_tokens=16, 1,024C ~1.85M tok, & SWE Prose Transfer) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct-1M", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct-1M", dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":      generate_thorough_episodes(40, (4, 4),       "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":    generate_thorough_episodes(40, (16, 16),     "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "512C_4k_1M":  generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C_8k_2M": generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
        "SWE_64C":     generate_swe_prose_episodes(25, 64, seed=301),
        "SWE_256C":    generate_swe_prose_episodes(25, 256, seed=302),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    bank = Qwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    out = {"stage1_3seed": {"tau_w_0.00": [], "tau_w_0.05": []}, "stage2_n16_3seed": [], "ood_n16": {}}
    keep_s2 = None
    for sd in (42, 137, 2026):
        # Quick 1,024C & SWE sigmoid check on seed 42..2026
        gru0, qe0, am0, asc0, aid0, qvm0, q2i0, a2i0 = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.00, device=device, steps=2000, seed=sd)
        ev0 = eval_probe_horizons(gru0, qe0, am0, asc0, aid0, qvm0, q2i0, a2i0, {"512C_4k_1M": eval_splits["512C_4k_1M"], "1024C_8k_2M": eval_splits["1024C_8k_2M"], "SWE_256C": eval_splits["SWE_256C"]}, bank, device, eval_dead_zone=0.00)
        out["stage1_3seed"]["tau_w_0.00"].append({"seed": sd, "splits": ev0})
        del gru0

        gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=sd)
        ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=0.05)
        out["stage1_3seed"]["tau_w_0.05"].append({"seed": sd, "splits": ev})

        mp, xa, cs, hks, trs, n_p = _train_stage2_qwen25_n16(llm, tok, gru, train_eps, bank, device, n_mem_tokens=16, seed=sd + 100, steps=1500)
        out["stage2_n16_params"] = n_p
        s2_row = {"seed": sd, "train_s": trs, "splits": {}}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M", "SWE_64C", "SWE_256C"):
            r = _eval_freegen_qwen25(llm, tok, gru, mp, xa, cs, eval_splits[sp], bank, 16, device, max_eps=24 if sp == "1024C_8k_2M" else 25)
            s2_row["splits"][sp] = r
            print(f"  [Qwen2.5 n16 sd={sd} {sp:11s}] ALL={r['all']:5.1f}% (ret={r['retention']:.1f} ovr3={r['triple_override']:.1f} trapR={r['trap_resist']:.1f} ftrap={r['fail_trap']:.1f}) | ttft={r['ttft_ms']:.1f}ms", flush=True)
        out["stage2_n16_3seed"].append(s2_row)
        if sd == 42:
            keep_s2 = (gru, mp, xa, cs, hks)
        else:
            for h in hks:
                h.remove()
            del gru, mp, xa

    out["stage1_summary"] = {
        k: {sp: _mean_std([r["splits"][sp]["all"] for r in out["stage1_3seed"][k]]) for sp in out["stage1_3seed"][k][0]["splits"]}
        for k in ("tau_w_0.00", "tau_w_0.05")
    }
    out["stage2_n16_summary"] = {
        sp: _mean_std([r["splits"][sp]["all"] for r in out["stage2_n16_3seed"]])
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M", "SWE_64C", "SWE_256C")
    }

    # OOD Non-Regression for n_mem_tokens=16 (GSM8K-1319, MMLU-500, ARC-497)
    gru42, mp42, xa42, cs42, hks42 = keep_s2
    ep0 = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep0.turns]], dtype=torch.long, device=device)
        m_act, _ = gru42.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
        act_toks = mp42(m_act).view(1, 16, d_llm)
    gsm_d, _ = _eval_gsm8k_batched(llm, tok, xa42, cs42, act_toks, device, n_problems=1319)
    mmlu_rows = _load_mmlu_subset(500)
    m_b, m_bp = _eval_mmlu(llm, tok, None, cs42, None, mmlu_rows, device)
    m_d, m_dp = _eval_mmlu(llm, tok, xa42, cs42, act_toks, mmlu_rows, device)
    arc_rows = _load_arc_challenge(500)
    a_b, a_bp = _eval_arc(llm, tok, None, cs42, None, arc_rows, device)
    a_d, a_dp = _eval_arc(llm, tok, xa42, cs42, act_toks, arc_rows, device)
    out["ood_n16"] = {
        "gsm8k_1319": gsm_d,
        "mmlu_500": {**m_d, "base_acc": m_b["acc"], "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(m_bp, m_dp)) / len(m_bp), 2)},
        "arc_497": {**a_d, "base_acc": a_b["acc"], "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(a_bp, a_dp)) / len(a_bp), 2)},
    }
    print(f"  [Qwen2.5 n16 OOD] GSM8K-1319={gsm_d['acc']:.2f}% | MMLU={m_d['acc']:.2f}% ({out['ood_n16']['mmlu_500']['exact_agree_base']}%) | ARC-C={a_d['acc']:.2f}% ({out['ood_n16']['arc_497']['exact_agree_base']}%)", flush=True)

    for h in hks42:
        h.remove()
    del llm, gru42, mp42, xa42, bank
    gc.collect(); torch.cuda.empty_cache()
    return out


def _run_gemma4_part_c(device: torch.device) -> dict:
    print("\n=== Part C: Gemma-4-E2B (tau_w=0.10 + n_mem_tokens=16 + 1,024C, 3 Seeds, Symmetric Wrapper) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B", local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B", dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    tc = getattr(llm.config, "text_config", llm.config)
    d_llm = tc.hidden_size
    lm_layers = llm.model.language_model.layers
    eos_id = tc.eos_token_id if isinstance(tc.eos_token_id, int) else tc.eos_token_id[0]
    pad_id = tc.pad_token_id if tc.pad_token_id is not None else eos_id
    if tok.pad_token_id is None:
        tok.pad_token_id = pad_id

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":      generate_thorough_episodes(40, (4, 4),       "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":    generate_thorough_episodes(40, (16, 16),     "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "512C_4k_1M":  generate_thorough_episodes(32, (512, 512),   "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
        "1024C_8k_2M": generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns] + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
    train_texts = list(all_answers) + [t.text for ep in train_eps for t in ep.turns]

    bank = Gemma4DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    gen_encoded = []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        q_ids = tok.encode(f"Question: {q_txt}\nAnswer:", add_special_tokens=True)
        a_ids = tok.encode(" " + a_txt, add_special_tokens=False) + [eos_id]
        gen_encoded.append((q_ids + a_ids, len(q_ids)))

    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }

    tap_layers = [18, 25, 30]
    n_mem_tokens = 16
    out = {"tau_w": 0.10, "n_mem_tokens": 16, "stage1_3seed": [], "stage2_3seed": [], "ood": {}}
    keep_s2 = None

    for sd in (42, 137, 2026):
        gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.10, device=device, steps=2000, seed=sd)
        ev = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=0.10)
        out["stage1_3seed"].append({"seed": sd, "splits": ev})
        for p in gru.parameters():
            p.requires_grad_(False)
        gru.eval()

        torch.manual_seed(sd + 100)
        rng = random.Random(sd + 100)
        train_mems_t = _precompute_mems(gru, train_eps, bank, device)
        mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_mem_tokens * d_llm)).to(device)
        xattns = nn.ModuleList([MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=0.15) for _ in tap_layers]).to(device)
        ctx_state: dict = {"mem_toks": None}
        hooks = []
        for idx, lyr_i in enumerate(tap_layers):
            def _mk_hook(j, _cs=ctx_state, _xa=xattns):
                def _hook(_mod, _inp, out_h):
                    if _cs["mem_toks"] is None:
                        return out_h
                    if isinstance(out_h, tuple):
                        return (_xa[j](out_h[0], _cs["mem_toks"]),) + out_h[1:]
                    return _xa[j](out_h, _cs["mem_toks"])
                return _hook
            hooks.append(lm_layers[lyr_i].register_forward_hook(_mk_hook(idx)))

        train_params = list(mem_proj.parameters()) + list(xattns.parameters())
        opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
        steps = 1500
        for step in range(1, steps + 1):
            mem_proj.train(); xattns.train()
            cur_dz = 0.15 * min(1.0, max(0.0, (step - 150) / 300.0))
            for x in xattns:
                x.cur_dead_zone = cur_dz
            idxs = rng.sample(range(len(train_eps)), k=8)
            m_batch = train_mems_t[idxs]
            input_seqs, label_seqs, q_lens = [], [], []
            for ei in idxs:
                q = rng.choice(train_eps[ei].queries)
                q_ids = tok.encode(f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:", add_special_tokens=True)
                a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
                input_seqs.append(q_ids + a_ids); label_seqs.append([-100] * len(q_ids) + a_ids); q_lens.append(len(q_ids))
            max_l = max(len(x) for x in input_seqs)
            inp = torch.full((8, max_l), pad_id, dtype=torch.long, device=device)
            lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
            am_t = torch.zeros((8, max_l), dtype=torch.long, device=device)
            m_ans = torch.zeros((8, max_l), dtype=torch.bool, device=device)
            for bi, (x, y, ql) in enumerate(zip(input_seqs, label_seqs, q_lens)):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
                am_t[bi, : len(x)] = 1; m_ans[bi, ql - 1 : len(x) - 1] = True

            ctx_state["mem_toks"] = mem_proj(m_batch).view(8, n_mem_tokens, d_llm)
            out_m = llm(input_ids=inp, attention_mask=am_t, use_cache=False)
            loss_mem = F.cross_entropy(out_m.logits[:, :-1, :].float().reshape(-1, out_m.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
            g_mem_ans = sum(x.last_gate_tensor.squeeze(-1)[m_ans].mean() for x in xattns) / len(xattns)
            total_loss = loss_mem + 0.25 * F.relu(0.60 - g_mem_ans)
            ctx_state["mem_toks"] = None

            if step % 2 == 0:
                g_batch = [rng.choice(gen_encoded) for _ in range(4)]
                max_gl = max(len(x[0]) for x in g_batch)
                g_inp = torch.full((4, max_gl), pad_id, dtype=torch.long, device=device)
                g_am = torch.zeros((4, max_gl), dtype=torch.long, device=device)
                ans_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
                dec_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
                for bi, (seq, qlen) in enumerate(g_batch):
                    g_inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    g_am[bi, : len(seq)] = 1; ans_mask[bi, qlen - 1 : len(seq) - 1] = True; dec_mask[bi, qlen - 1] = True
                with torch.no_grad():
                    ctx_state["mem_toks"] = None
                    base_probs = F.softmax(llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float(), dim=-1)
                ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, n_mem_tokens, d_llm)
                mem_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
                kl_loss = F.kl_div(F.log_softmax(mem_logits, dim=-1), base_probs, reduction="batchmean")
                g_mask = g_am.float()
                g_all = sum((x.last_gate_tensor.squeeze(-1) * g_mask).sum() / g_mask.sum().clamp_min(1.0) for x in xattns) / len(xattns)
                g_dec = sum(x.last_gate_tensor.squeeze(-1)[dec_mask].mean() for x in xattns) / len(xattns)
                g_ans = sum(x.last_gate_tensor.squeeze(-1)[ans_mask].mean() for x in xattns) / len(xattns)
                total_loss = total_loss + 1.0 * kl_loss + 0.30 * g_all + 0.60 * g_ans + 0.80 * g_dec
                ctx_state["mem_toks"] = None

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            frac = step / float(steps)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.step()

        mem_proj.eval(); xattns.eval()
        s2_row = {"seed": sd, "splits": {}}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M", "1024C_8k_2M"):
            tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
            cors = {k: 0 for k in tots}
            ttfts = []
            for ep in eval_splits[sp][: (24 if sp == "1024C_8k_2M" else 25)]:
                seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
                with torch.no_grad():
                    m_vec, _ = gru.run_sequence(seq_ids, torch.ones_like(seq_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
                    ctx_state["mem_toks"] = mem_proj(m_vec).view(1, n_mem_tokens, d_llm)
                    for q in ep.queries:
                        q_ids = tok.encode(f"Question: {q.prompt}\nAnswer:", add_special_tokens=True)
                        cur = torch.tensor([q_ids], dtype=torch.long, device=device)
                        gen_ids = []
                        torch.cuda.synchronize(); tq = time.perf_counter()
                        for ti in range(14):
                            out_g = llm(input_ids=cur, use_cache=False)
                            if ti == 0:
                                torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
                            nxt = int(out_g.logits[0, -1].argmax().item())
                            if nxt == eos_id:
                                break
                            gen_ids.append(nxt)
                            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                        pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
                        ok = _norm_match(pred, q.answer)
                        tots["all"] += 1; cors["all"] += int(ok)
                        tots[q.qtype] += 1; cors[q.qtype] += int(ok)
                    ctx_state["mem_toks"] = None
            r = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
            r["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
            s2_row["splits"][sp] = r
            print(f"  [Gemma-4 tw=0.10 n16 sd={sd} {sp:11s}] ALL={r['all']:5.1f}% (ret={r['retention']:.1f} ovr3={r['triple_override']:.1f} ftrap={r['fail_trap']:.1f}) | ttft={r['ttft_ms']:.1f}ms", flush=True)
        out["stage2_3seed"].append(s2_row)
        if sd == 42:
            keep_s2 = (gru, mem_proj, xattns, ctx_state, hooks)
        else:
            for h in hooks:
                h.remove()
            del gru, mem_proj, xattns

    out["stage1_summary"] = {sp: _mean_std([r["splits"][sp]["all"] for r in out["stage1_3seed"]]) for sp in eval_splits}
    out["stage2_summary"] = {sp: _mean_std([r["splits"][sp]["all"] for r in out["stage2_3seed"]]) for sp in eval_splits}

    gru42, mp42, xa42, cs42, hks42 = keep_s2
    ep0 = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep0.turns]], dtype=torch.long, device=device)
        m_act, _ = gru42.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
        act_toks = mp42(m_act).view(1, n_mem_tokens, d_llm)
    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    m_b, m_bp = _eval_mc_plain(llm, tok, None, cs42, None, mmlu_rows, device, is_mmlu=True)
    m_d, m_dp = _eval_mc_plain(llm, tok, xa42, cs42, act_toks, mmlu_rows, device, is_mmlu=True)
    a_b, a_bp = _eval_mc_plain(llm, tok, None, cs42, None, arc_rows, device, is_mmlu=False)
    a_d, a_dp = _eval_mc_plain(llm, tok, xa42, cs42, act_toks, arc_rows, device, is_mmlu=False)
    out["ood"] = {
        "mmlu_500": {"base": m_b, "dzmem": {**m_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(m_bp, m_dp)) / len(m_bp), 2)}},
        "arc_497": {"base": a_b, "dzmem": {**a_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(a_bp, a_dp)) / len(a_bp), 2)}},
    }
    print(f"  [Gemma-4 tw=0.10 n16 OOD] MMLU={m_d['acc']:.2f}% ({out['ood']['mmlu_500']['dzmem']['exact_agree_base']}%) | ARC-C={a_d['acc']:.2f}% ({out['ood']['arc_497']['dzmem']['exact_agree_base']}%)", flush=True)
    for h in hks42:
        h.remove()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/phase30_stage2_gap_and_1024c_swe.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    res["qwen25_7b_1m"] = _run_qwen25_part_ab(device)
    _save(args.out, res)
    res["gemma4_e2b"] = _run_gemma4_part_c(device)
    _save(args.out, res)
    print(f"\n=== Phase 30 COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
