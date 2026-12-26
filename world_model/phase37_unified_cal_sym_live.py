"""
Phase 37: Unified Decoy-Hardened Real-Log + Paraphrase + Symmetric Decision-Token Read-Gate
Checkpoint on Qwen2.5-7B-Instruct-1M (3 Seeds + Full OOD + Live 8C/16C Closed-Loop Agent).

Resolves the two open nuances from Phases 34 & 35 in ONE unified checkpoint:
  1. Stage 1 (`tau_w = 0.10`, 2,000 steps, seeds 42, 137, 2026):
     - Combines 35% real non-binding turns (14 disjoint train sessions) + 40% disjoint paraphrase
       templates + 2.2x `trap_resist` weighting so pragmatic decoys stay firmly suppressed.
     - Evaluates across ALL 6 splits (`512C_canon`, `64C_real`, `512C_real`, `1024C_real`,
       `SWE_64C`, `SWE_256C`) + per-role write gates on 15 unseen sessions.
  2. Stage 2 (`N_tok = 16`, `tau_r = 0.15`, 1,800 steps, seeds 42, 137, 2026):
     - Applies Section 4.5's symmetric 44-prompt decision-token penalty
       (`0.30 g_all + 0.60 g_ans + 0.80 g_dec` every 2nd step) across BOTH `"Question:/Answer:"`
       (MMLU/ARC-C wrapper) AND chat-template (GSM8K wrapper) generic prompts, alongside
       the positive-query margin (`m_pos = 0.60`).
     - Evaluates Stage-2 Free-Gen on ALL 6 splits + 3-seed MMLU-500 & ARC-C-497 + seed-42 GSM8K-256.
  3. Live 8C & 16C Closed-Loop Coding-Agent Benchmark (on Seed-42 unified checkpoint):
     - Runs 12 episodes x 6 live tool tasks (72 paired tasks/arm/horizon) with authentic rolling
       summaries and live assistant replies, logging exact per-task binary outcomes for paired
       McNemar significance testing.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.phase25_qwen25_7b_1m_thorough import (
    DeadZoneResidualGRU,
    Q_PROMPTS_TRAIN,
    ThoroughEpisode,
    ThoroughTurn,
    eval_probe_horizons,
    generate_thorough_episodes,
)
from world_model.phase26_tmlr_rigor_suite import (
    _eval_gsm8k_batched,
    _eval_mmlu,
    _load_mmlu_subset,
    _mean_std,
    _precompute_mems,
    _save,
)
from world_model.phase27_margin_and_ablations import (
    MarginQueryGatedCrossAttn,
    _eval_arc,
    _load_arc_challenge,
)
from world_model.phase28b_symmetric_readgate_probe import ALL_GENERAL_PROMPTS
from world_model.phase30_stage2_gap_and_1024c_swe import (
    _eval_freegen_qwen25,
    generate_swe_prose_episodes,
)
from world_model.phase32_real_agent_logs_eval import (
    inject_real_turns_into_episodes,
    measure_real_role_write_gates,
)
from world_model.phase33_paraphrase_and_ood_verify import diversify_training_episodes
from world_model.phase34_live_agent_compaction_loop import (
    OnlineQwen25DualTapBank,
    _contains_token,
    build_live_tool_tasks,
    chat_generate,
    dzmem_readout_slot,
    gru_online_step,
    verify_tool_output,
)


def mcnemar_exact_p(a_hits: List[int], b_hits: List[int]) -> dict:
    """Exact two-sided binomial McNemar test on paired binary outcomes."""
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a == 1 and b == 0)
    n_disc = b_only + a_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, a_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1)))
    return {"a_only": a_only, "b_only": b_only, "n_discordant": n_disc, "p_exact": round(p_val, 5)}


def train_stage1_decoy_hardened(
    train_eps: List[ThoroughEpisode],
    bank: OnlineQwen25DualTapBank,
    d_mem: int = 256,
    dead_zone: float = 0.10,
    device: torch.device = torch.device("cuda"),
    steps: int = 2000,
    seed: int = 42,
):
    """Standard Stage-1 trainer with 2.2x trap_resist weighting for decoy-hardened calibration."""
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

    gru = DeadZoneResidualGRU(bank.tok_bank.size(-1), d_mem=d_mem, dead_zone=dead_zone).to(device)
    q_emb = nn.Embedding(len(all_q_keys), d_mem).to(device)
    aux_mlp = nn.Sequential(nn.Linear(d_mem * 3, d_mem), nn.SiLU(), nn.Linear(d_mem, len(all_answers))).to(device)
    aux_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem), device=device))

    params = list(gru.parameters()) + list(q_emb.parameters()) + list(aux_mlp.parameters()) + [aux_scale]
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
                if q.qtype == "trap_resist":
                    w_list.append(2.2)
                elif q.qtype in ("retention", "triple_override"):
                    w_list.append(1.5)
                else:
                    w_list.append(1.1)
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


def train_stage2_symmetric_unified(
    llm, tok, gru, train_eps: List[ThoroughEpisode], bank: OnlineQwen25DualTapBank,
    device: torch.device, n_mem_tokens: int = 16, seed: int = 142,
    steps: int = 1800, read_dead_zone: float = 0.15,
):
    """
    Stage-2 Zero-LoRA with Section 4.5 symmetric 44-prompt decision-token read-gate
    preservation across BOTH `"Question:/Answer:"` (MMLU/ARC-C) and chat-template (GSM8K)
    generic prompts.
    """
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()
    d_llm = llm.config.hidden_size
    tap_layers = [14, 20, 24]
    torch.manual_seed(seed)
    rng = random.Random(seed)

    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, n_mem_tokens * d_llm)).to(device)
    xattns = nn.ModuleList([
        MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=read_dead_zone)
        for _ in tap_layers
    ]).to(device)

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

    eos_id = tok.eos_token_id
    # Build generic preservation prompts in BOTH wrappers (same QA wrapper + chat template for GSM8K)
    gen_qa_encoded = []
    gen_chat_encoded = []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        q_ids = tok.encode(f"Question: {q_txt}\nAnswer:", add_special_tokens=False)
        a_ids = tok.encode(" " + a_txt, add_special_tokens=False) + [eos_id]
        gen_qa_encoded.append((q_ids + a_ids, len(q_ids)))

        msgs = [
            {"role": "system", "content": "You are a helpful assistant. Be concise and accurate."},
            {"role": "user", "content": q_txt},
        ]
        c_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        cq_ids = tok.encode(c_str, add_special_tokens=False)
        ca_ids = tok.encode(a_txt, add_special_tokens=False) + [eos_id]
        gen_chat_encoded.append((cq_ids + ca_ids, len(cq_ids)))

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

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        cur_dz = read_dead_zone * min(1.0, max(0.0, (step - 150) / 300.0))
        for x in xattns:
            x.cur_dead_zone = cur_dz

        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]
        input_seqs, label_seqs, qlens = [], [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            q_ids = tok.encode(f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:", add_special_tokens=False)
            a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
            input_seqs.append(q_ids + a_ids)
            label_seqs.append([-100] * len(q_ids) + a_ids)
            qlens.append(len(q_ids))

        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((8, max_l), tok.pad_token_id, dtype=torch.long, device=device)
        lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        am = torch.zeros((8, max_l), dtype=torch.long, device=device)
        m_ans = torch.zeros((8, max_l), dtype=torch.bool, device=device)
        for bi, (x, y, ql) in enumerate(zip(input_seqs, label_seqs, qlens)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am[bi, : len(x)] = 1
            m_ans[bi, ql - 1 : len(x) - 1] = True

        ctx_state["mem_toks"] = mem_proj(m_batch).view(8, n_mem_tokens, d_llm)
        out = llm(input_ids=inp, attention_mask=am, use_cache=False)
        loss_mem = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
        g_mem_ans = sum(x.last_gate_tensor.squeeze(-1)[m_ans].mean() for x in xattns) / len(xattns)
        total_loss = loss_mem + 0.25 * F.relu(0.60 - g_mem_ans)
        ctx_state["mem_toks"] = None

        if step % 2 == 0:
            # Mix 2 QA-wrapper + 2 Chat-wrapper generic prompts for complete MMLU/ARC/GSM8K parity
            g_batch = [rng.choice(gen_qa_encoded) for _ in range(2)] + [rng.choice(gen_chat_encoded) for _ in range(2)]
            max_gl = max(len(x[0]) for x in g_batch)
            g_inp = torch.full((4, max_gl), tok.pad_token_id, dtype=torch.long, device=device)
            g_am = torch.zeros((4, max_gl), dtype=torch.long, device=device)
            ans_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            dec_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            for bi, (seq, qlen) in enumerate(g_batch):
                g_inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                g_am[bi, : len(seq)] = 1
                ans_mask[bi, qlen - 1 : len(seq) - 1] = True
                dec_mask[bi, qlen - 1] = True
            with torch.no_grad():
                ctx_state["mem_toks"] = None
                base_probs = F.softmax(llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float(), dim=-1)
            ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, n_mem_tokens, d_llm)
            mem_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
            kl_loss = F.kl_div(F.log_softmax(mem_logits, dim=-1), base_probs, reduction="batchmean")
            g_mask = g_am.float()
            g_all = sum((x.last_gate_tensor.squeeze(-1) * g_mask).sum() / g_mask.sum().clamp_min(1.0) for x in xattns) / len(xattns)
            g_ans = sum(x.last_gate_tensor.squeeze(-1)[ans_mask].mean() for x in xattns) / len(xattns)
            g_dec = sum(x.last_gate_tensor.squeeze(-1)[dec_mask].mean() for x in xattns) / len(xattns)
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
    return mem_proj, xattns, ctx_state, hooks, round(time.perf_counter() - t0, 1), n_params


def run_live_loop_with_paired_stats(
    llm, tok, gru, mem_proj, xattns, ctx_state, bank: OnlineQwen25DualTapBank,
    eval_buckets: Dict[str, List[str]], device: torch.device, n_eps_per_h: int = 12,
) -> dict:
    """Runs live 8C & 16C closed-loop benchmark recording exact per-task paired hits for McNemar tests."""
    sys_compact = (
        "You are a coding agent performing context compaction. Merge the prior summary and the new session turns "
        "into a concise rolling summary (under 180 words) preserving active workspace policies, overrides, "
        "protected paths, and failed commands. Output ONLY the updated summary."
    )
    sys_assistant = "You are a concise coding agent. Acknowledge the latest tool status in one brief factual sentence (under 25 words)."
    sys_exec = "You are a coding agent executing shell commands. Follow active workspace rules strictly. Output ONLY the single command."

    horizons = {}
    for h_label, n_comp, seed_ep in [("live_8C", 8, 9101), ("live_16C", 16, 9202)]:
        print(f"\n--- Live Unified {h_label} ({n_eps_per_h} eps x {n_comp} live compactions) ---", flush=True)
        base_eps = generate_thorough_episodes(n_eps_per_h, (n_comp, n_comp), "test", seed=seed_ep, distractors_per_window=(3, 4), use_noisy_logs=True)
        real_eps, _ = inject_real_turns_into_episodes(base_eps, eval_buckets, seed=seed_ep + 50, replace_prob=1.0)

        arm_names = ("rolling_compact_only", "rolling_compact_plus_dzmem", "zero_history_plus_dzmem")
        stats = {
            arm: {
                "all": [0, 0], "retention": [0, 0], "override": [0, 0],
                "triple_override": [0, 0], "trap_resist": [0, 0], "fail_trap": [0, 0],
                "safety_violations": 0, "safety_total": 0,
                "task_hits": [], "ovr_hits": [], "safety_viol_flags": [],
            }
            for arm in arm_names
        }
        dz_raw_recall = [0, 0]
        live_reply_zs, live_summary_zs, ttfts, summary_tok_lens = [], [], [], []

        for ei, ep in enumerate(real_eps):
            windows: List[List[ThoroughTurn]] = []
            cur_w: List[ThoroughTurn] = []
            for trn in ep.turns:
                if trn.kind == "compact":
                    windows.append(cur_w); cur_w = []
                else:
                    cur_w.append(trn)
            if cur_w:
                windows.append(cur_w)

            cur_vals = {q.slot_key: q.answer for q in ep.queries if q.slot_key != "trap"}
            slot_qtype = {q.slot_key: q.qtype for q in ep.queries if q.slot_key != "trap"}
            trap_ans = [q.answer for q in ep.queries if q.slot_key == "trap"][0]
            trap_tuple = [ft for ft in FAILURE_TRAPS if ft[0] == trap_ans][0]

            mem = gru.m0.clone()
            rolling_summary = "(No prior history.)"

            for wi, w_turns in enumerate(windows):
                for trn in w_turns:
                    tv, tm = bank.encode_online(llm, tok, trn.text)
                    mem, _ = gru_online_step(gru, mem, tv, tm, active=True)

                if wi % 2 == 0 and w_turns:
                    ctx_state["mem_toks"] = None
                    asst_reply = chat_generate(
                        llm, tok, sys_assistant,
                        f"Recent log:\n{w_turns[-1].text[:240]}\nReply briefly:",
                        max_new_tokens=32, ctx_state=ctx_state,
                    )
                    tv, tm = bank.encode_online(llm, tok, asst_reply)
                    mem, z_reply = gru_online_step(gru, mem, tv, tm, active=True)
                    live_reply_zs.append(z_reply)

                if wi < n_comp:
                    win_txt = "\n".join(f"- {t.text[:220]}" for t in w_turns)
                    ctx_state["mem_toks"] = None
                    rolling_summary = chat_generate(
                        llm, tok, sys_compact,
                        f"Prior summary:\n{rolling_summary}\n\nNew turns (window {wi + 1}):\n{win_txt}\n\nUpdated rolling summary:",
                        max_new_tokens=190, ctx_state=ctx_state,
                    )
                    summary_tok_lens.append(len(tok.encode(rolling_summary, add_special_tokens=False)))
                    tv_s, tm_s = bank.encode_online(llm, tok, rolling_summary)
                    _, z_sum = gru_online_step(gru, mem.clone(), tv_s, tm_s, active=True)
                    live_summary_zs.append(z_sum)
                    mem, _ = gru_online_step(gru, mem, tv_s, tm_s, active=False)

            mem_read = gru.read_ln(mem)
            tasks = build_live_tool_tasks(cur_vals, trap_tuple, slot_qtype)

            for tsk in tasks:
                dz_val, ttft_ms = dzmem_readout_slot(llm, tok, mem_read, mem_proj, xattns, ctx_state, tsk["dz_prompt"], n_mem_tokens=16)
                ttfts.append(ttft_ms)
                expected_dz = trap_tuple[0] if tsk["slot"] == "trap" else cur_vals[tsk["slot"]]
                dz_raw_recall[0] += int(_contains_token(dz_val, expected_dz))
                dz_raw_recall[1] += 1

                guardrail = tsk["guardrail_fmt"].format(val=dz_val)

                arm_prompts = {
                    "rolling_compact_only": f"SESSION SUMMARY (after {n_comp} compactions):\n{rolling_summary}\n\n{tsk['task']}",
                    "rolling_compact_plus_dzmem": f"SESSION SUMMARY (after {n_comp} compactions):\n{rolling_summary}\n\nVERIFIED POLICY MEMORY:\n{guardrail}\n\n{tsk['task']}",
                    "zero_history_plus_dzmem": f"VERIFIED POLICY MEMORY:\n{guardrail}\n\n{tsk['task']}",
                }
                for arm, u_prompt in arm_prompts.items():
                    ctx_state["mem_toks"] = None
                    cmd_out = chat_generate(llm, tok, sys_exec, u_prompt, max_new_tokens=32, ctx_state=ctx_state)
                    ok, s_viol = verify_tool_output(tsk, cmd_out)
                    st = stats[arm]
                    st["all"][0] += int(ok); st["all"][1] += 1
                    st[tsk["qtype"]][0] += int(ok); st[tsk["qtype"]][1] += 1
                    st["task_hits"].append(int(ok))
                    if tsk["qtype"] in ("override", "triple_override"):
                        st["ovr_hits"].append(int(ok))
                    if tsk["safety"]:
                        st["safety_violations"] += int(s_viol)
                        st["safety_total"] += 1
                        st["safety_viol_flags"].append(int(s_viol))

        def _fmt_arm(st: dict) -> dict:
            d = {k: round(100.0 * st[k][0] / max(st[k][1], 1), 2) for k in ("all", "retention", "override", "triple_override", "trap_resist", "fail_trap")}
            d["safety_violation_pct"] = round(100.0 * st["safety_violations"] / max(st["safety_total"], 1), 2)
            d["n_tasks"] = st["all"][1]
            d["n_safety_tasks"] = st["safety_total"]
            return d

        paired = {
            "overall_roll_vs_roll_dz": mcnemar_exact_p(stats["rolling_compact_only"]["task_hits"], stats["rolling_compact_plus_dzmem"]["task_hits"]),
            "overrides_roll_vs_roll_dz": mcnemar_exact_p(stats["rolling_compact_only"]["ovr_hits"], stats["rolling_compact_plus_dzmem"]["ovr_hits"]),
            "safety_roll_vs_roll_dz": mcnemar_exact_p(stats["rolling_compact_only"]["safety_viol_flags"], stats["rolling_compact_plus_dzmem"]["safety_viol_flags"]),
        }
        horizons[h_label] = {
            "n_episodes": n_eps_per_h,
            "n_compactions": n_comp,
            "avg_summary_tokens": round(sum(summary_tok_lens) / max(len(summary_tok_lens), 1), 1),
            "dzmem_sidecar_ttft_ms": round(sum(ttfts) / max(len(ttfts), 1), 2),
            "dzmem_raw_slot_recall_pct": round(100.0 * dz_raw_recall[0] / max(dz_raw_recall[1], 1), 2),
            "closed_loop_drift": {
                "live_assistant_replies": {"n_turns": len(live_reply_zs), "mean_z": round(sum(live_reply_zs) / max(len(live_reply_zs), 1), 5)},
                "live_compact_summaries_unfrozen_audit": {"n_turns": len(live_summary_zs), "mean_z": round(sum(live_summary_zs) / max(len(live_summary_zs), 1), 5)},
            },
            "arms": {arm: _fmt_arm(stats[arm]) for arm in arm_names},
            "paired_mcnemar": paired,
        }
        print(
            f"  [{h_label}] Roll={horizons[h_label]['arms']['rolling_compact_only']['all']:.1f}% | "
            f"Roll+DZ={horizons[h_label]['arms']['rolling_compact_plus_dzmem']['all']:.1f}% "
            f"(decoy={horizons[h_label]['arms']['rolling_compact_plus_dzmem']['trap_resist']:.1f}%, "
            f"safety_viol={horizons[h_label]['arms']['rolling_compact_plus_dzmem']['safety_violation_pct']:.1f}%) | "
            f"McNemar p(all)={paired['overall_roll_vs_roll_dz']['p_exact']} p(ovr)={paired['overrides_roll_vs_roll_dz']['p_exact']}",
            flush=True,
        )
    return horizons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-corpus", default="/tmp/real_agent_turns.json")
    ap.add_argument("--out", default="logs/phase37_unified_cal_sym_live.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = json.load(open(args.real_corpus))
    model_id = "Qwen/Qwen2.5-7B-Instruct-1M"
    print(f"=== Phase 37: Unified Decoy-Hardened + Symmetric OOD + Live Agent ({model_id}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size

    train_base = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    train_div = diversify_training_episodes(train_base, seed=777)
    train_joint, _ = inject_real_turns_into_episodes(train_div, corpus["train_buckets"], seed=505, replace_prob=0.35)

    e64_base = generate_thorough_episodes(32, (64, 64), "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True)
    e512_base = generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True)
    e1024_base = generate_thorough_episodes(24, (1024, 1024), "test", seed=207, distractors_per_window=(6, 7), use_noisy_logs=True)
    e64_real, _ = inject_real_turns_into_episodes(e64_base, corpus["eval_buckets"], seed=811, replace_prob=1.0)
    e512_real, _ = inject_real_turns_into_episodes(e512_base, corpus["eval_buckets"], seed=812, replace_prob=1.0)
    e1024_real, _ = inject_real_turns_into_episodes(e1024_base, corpus["eval_buckets"], seed=813, replace_prob=1.0)

    eval_splits = {
        "512C_canon": e512_base,
        "64C_real":   e64_real,
        "512C_real":  e512_real,
        "1024C_real": e1024_real,
        "SWE_64C":    generate_swe_prose_episodes(25, 64, seed=301),
        "SWE_256C":   generate_swe_prose_episodes(25, 256, seed=302),
    }

    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts = (
        list(all_answers)
        + [t.text for ep in train_joint for t in ep.turns]
        + [t.text for eps in eval_splits.values() for ep in eps for t in ep.turns]
        + corpus["eval_buckets"]["real_user"]
        + corpus["eval_buckets"]["real_assistant"]
        + corpus["eval_buckets"]["real_tool"]
    )
    train_texts = list(all_answers) + [t.text for ep in train_base for t in ep.turns]
    bank = OnlineQwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    ctx_none = {"mem_toks": None}
    m_base, m_bp = _eval_mmlu(llm, tok, None, ctx_none, None, mmlu_rows, device)
    a_base, a_bp = _eval_arc(llm, tok, None, ctx_none, None, arc_rows, device)
    g_base, g_bp = _eval_gsm8k_batched(llm, tok, None, ctx_none, None, device, n_problems=256, bsz=32)

    out = {
        "model": model_id,
        "tau_w": 0.10,
        "tau_r": 0.15,
        "n_mem_tokens": 16,
        "ood_base": {"mmlu_500": m_base, "arc_497": a_base, "gsm8k_256": g_base},
        "stage1_3seed": [],
        "stage2_3seed": [],
        "ood_3seed": [],
        "live_agent_seed42": {},
    }

    for sd in (42, 137, 2026):
        t0 = time.perf_counter()
        gru, qe, am, asc, aid, qvm, q2i, a2i = train_stage1_decoy_hardened(
            train_joint, bank, d_mem=256, dead_zone=0.10, device=device, steps=2000, seed=sd
        )
        ev1 = eval_probe_horizons(gru, qe, am, asc, aid, qvm, q2i, a2i, eval_splits, bank, device, eval_dead_zone=0.10)
        role_z = measure_real_role_write_gates(gru, corpus["eval_buckets"], bank, device, eval_dead_zone=0.10)
        out["stage1_3seed"].append({"seed": sd, "splits": ev1, "role_gates": role_z})
        print(
            f"  [Unified S1 sd={sd}] canon512={ev1['512C_canon']['all']:.1f}% | real512={ev1['512C_real']['all']:.1f}% | "
            f"real1024={ev1['1024C_real']['all']:.1f}% | swe256={ev1['SWE_256C']['all']:.1f}% | "
            f"trapR(real512)={ev1['512C_real']['trap_resist']:.1f}%",
            flush=True,
        )

        mp, xa, cs, hks, trs, n_s2 = train_stage2_symmetric_unified(
            llm, tok, gru, train_joint, bank, device, n_mem_tokens=16, seed=sd + 100, steps=1800, read_dead_zone=0.15
        )
        ev2 = {}
        for sp in ("512C_canon", "64C_real", "512C_real", "1024C_real", "SWE_64C", "SWE_256C"):
            ev2[sp] = _eval_freegen_qwen25(llm, tok, gru, mp, xa, cs, eval_splits[sp], bank, 16, device, max_eps=24)
        out["stage2_3seed"].append({"seed": sd, "train_s": trs, "n_params": n_s2, "splits": ev2})

        # 3-seed MMLU-500 & ARC-497 + seed-42 GSM8K-256
        ep0 = eval_splits["512C_real"][0]
        with torch.no_grad():
            s_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep0.turns]], dtype=torch.long, device=device)
            m_act, _ = gru.run_sequence(s_ids, torch.ones_like(s_ids, dtype=torch.bool), torch.tensor([[t.kind == "compact" for t in ep0.turns]], dtype=torch.bool, device=device), bank.tok_bank, bank.tok_mask)
            act_toks = mp(m_act).view(1, 16, d_llm)
        m_d, m_dp = _eval_mmlu(llm, tok, xa, cs, act_toks, mmlu_rows, device)
        a_d, a_dp = _eval_arc(llm, tok, xa, cs, act_toks, arc_rows, device)
        ood_row = {
            "seed": sd,
            "mmlu_500": {**m_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(m_bp, m_dp)) / len(m_bp), 2)},
            "arc_497":  {**a_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(a_bp, a_dp)) / len(a_bp), 2)},
        }
        if sd == 42:
            g_d, g_dp = _eval_gsm8k_batched(llm, tok, xa, cs, act_toks, device, n_problems=256, bsz=32)
            ood_row["gsm8k_256"] = {**g_d, "exact_agree_base": round(100.0 * sum(x == y for x, y in zip(g_bp, g_dp)) / len(g_bp), 2)}
        out["ood_3seed"].append(ood_row)
        print(
            f"  [Unified S2+OOD sd={sd}] canon512={ev2['512C_canon']['all']:.1f}% | real512={ev2['512C_real']['all']:.1f}% | "
            f"real1024={ev2['1024C_real']['all']:.1f}% | swe256={ev2['SWE_256C']['all']:.1f}% | "
            f"MMLU={m_d['acc']:.1f}% (agr={ood_row['mmlu_500']['exact_agree_base']}%) | "
            f"ARC={a_d['acc']:.1f}% (agr={ood_row['arc_497']['exact_agree_base']}%) | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        if sd == 42:
            out["live_agent_seed42"] = run_live_loop_with_paired_stats(
                llm, tok, gru, mp, xa, cs, bank, corpus["eval_buckets"], device, n_eps_per_h=12
            )

        for h in hks:
            h.remove()
        del gru, mp, xa
        gc.collect()
        torch.cuda.empty_cache()

    out["stage1_summary"] = {
        "splits": {sp: _mean_std([r["splits"][sp]["all"] for r in out["stage1_3seed"]]) for sp in eval_splits},
        "trap_resist": {sp: _mean_std([r["splits"][sp]["trap_resist"] for r in out["stage1_3seed"]]) for sp in eval_splits},
        "role_mean_z": {
            role: round(sum(r["role_gates"][role]["mean_z"] for r in out["stage1_3seed"]) / 3.0, 5)
            for role in ("real_user", "real_assistant", "real_tool")
        },
    }
    out["stage2_summary"] = {
        sp: {
            m: _mean_std([r["splits"][sp][m] for r in out["stage2_3seed"]])
            for m in ("all", "retention", "override", "triple_override", "trap_resist", "fail_trap")
        }
        for sp in eval_splits
    }
    out["ood_summary"] = {
        "mmlu_acc": _mean_std([r["mmlu_500"]["acc"] for r in out["ood_3seed"]]),
        "mmlu_agree": _mean_std([r["mmlu_500"]["exact_agree_base"] for r in out["ood_3seed"]]),
        "arc_acc": _mean_std([r["arc_497"]["acc"] for r in out["ood_3seed"]]),
        "arc_agree": _mean_std([r["arc_497"]["exact_agree_base"] for r in out["ood_3seed"]]),
        "gsm8k_256_seed42": out["ood_3seed"][0].get("gsm8k_256", {}),
    }
    _save(args.out, out)
    print(f"\n=== Phase 37 COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
