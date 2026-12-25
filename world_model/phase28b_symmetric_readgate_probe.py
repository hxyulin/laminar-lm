"""
Phase 28b: Pure Semantic Read-Gate Verification (100% Symmetric Prompt Wrappers).

Eliminates any possibility of a surface-template shortcut by wrapping BOTH memory queries
and negative general-preservation prompts in the EXACT same format:
  - google/gemma-4-E2B (base pretrained): `Question: {q}\nAnswer:` for memory, general, MMLU, ARC
  - Qwen/Qwen2.5-7B-Instruct-1M (chat):   identical `apply_chat_template` for memory, general, GSM8K, MMLU, ARC

Also applies negative read-gate suppression directly at the answer-decision positions (`ans_mask`
and the final prompt token `qlen - 1`), and pairs the existing 20 long general prompts with 24
short-answer general prompts (strictly disjoint from GSM8K, MMLU, and ARC-Challenge) so the gate
cannot shortcut on prompt length or wrapper tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.qwen3_256k_gru_eval import _norm_match
from world_model.phase25_qwen25_7b_1m_thorough import (
    Q_PROMPTS_TRAIN,
    Qwen25DualTapBank,
    eval_gsm8k_nonregression,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase25b_read_gate_gsm8k_fix import GENERAL_PRESERVATION_PROMPTS
from world_model.phase26_tmlr_rigor_suite import _eval_gsm8k_batched, _eval_mmlu, _load_mmlu_subset, _mean_std, _precompute_mems, _save
from world_model.phase27_margin_and_ablations import MarginQueryGatedCrossAttn, _eval_arc, _load_arc_challenge
from world_model.phase28_gemma4_cross_family import Gemma4DualTapBank, _eval_freegen_gemma4, _eval_mc_plain

# 24 additional generic short-answer prompts (100% disjoint from GSM8K, MMLU, ARC-Challenge)
# covering everyday facts, basic arithmetic, vocabulary, and brief coding questions so the
# negative distribution includes short-prompt / short-answer items matching memory query length.
SHORT_GENERAL_PROMPTS = [
    ("What is the capital city of Japan?", "Tokyo"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What is 7 multiplied by 8?", "56"),
    ("Which language uses the file extension .rs?", "Rust"),
    ("What is the chemical symbol for gold?", "Au"),
    ("How many days are in a standard leap year?", "366"),
    ("What HTTP status code means Not Found?", "404"),
    ("Which ocean lies between Europe and North America?", "Atlantic"),
    ("What is the square root of 144?", "12"),
    ("Which data structure follows Last-In, First-Out order?", "Stack"),
    ("What gas do plants primarily absorb during photosynthesis?", "Carbon dioxide"),
    ("What is the freezing point of water in Celsius?", "0"),
    ("Which port does HTTPS use by default?", "443"),
    ("What is the largest continent by land area?", "Asia"),
    ("Which keyword defines a function in Python?", "def"),
    ("How many bits are in a single byte?", "8"),
    ("What is the opposite of the word opaque?", "Transparent"),
    ("Which organ pumps blood through the human body?", "Heart"),
    ("What command prints the current working directory in Unix?", "pwd"),
    ("What is 15 percent of 200?", "30"),
    ("Which metal is liquid at room temperature?", "Mercury"),
    ("What does CPU stand for?", "Central Processing Unit"),
    ("How many sides does a hexagon have?", "6"),
    ("Which SQL keyword retrieves rows from a table?", "SELECT"),
]

ALL_GENERAL_PROMPTS = list(GENERAL_PRESERVATION_PROMPTS) + SHORT_GENERAL_PROMPTS


def _run_gemma4_symmetric(device: torch.device) -> dict:
    print("\n=== [1/2] Gemma-4-E2B Symmetric Semantic Read-Gate (3 Seeds) ===", flush=True)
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
        "4C_30t":     generate_thorough_episodes(40, (4, 4),     "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":   generate_thorough_episodes(40, (16, 16),   "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "512C_4k_1M": generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
    }

    all_texts, train_texts = [], []
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts.extend(all_answers); train_texts.extend(all_answers)
    for ep in train_eps:
        for t in ep.turns:
            all_texts.append(t.text); train_texts.append(t.text)
    for eps in eval_splits.values():
        for ep in eps:
            for t in ep.turns:
                all_texts.append(t.text)

    bank = Gemma4DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    gen_encoded = []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        p_str = f"Question: {q_txt}\nAnswer:"
        q_ids = tok.encode(p_str, add_special_tokens=True)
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
    seed_runs = []
    keep_s2 = None
    for sd in (42, 137, 2026):
        gru, *_ = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=sd)
        for p in gru.parameters():
            p.requires_grad_(False)
        gru.eval()

        torch.manual_seed(sd + 100)
        rng = random.Random(sd + 100)
        train_mems_t = _precompute_mems(gru, train_eps, bank, device)
        mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
        xattns = nn.ModuleList([MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=0.15) for _ in tap_layers]).to(device)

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
            hooks.append(lm_layers[lyr_i].register_forward_hook(_mk_hook(idx)))

        train_params = list(mem_proj.parameters()) + list(xattns.parameters())
        opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
        steps = 1500
        t0 = time.perf_counter()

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
                q_str = f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:"
                q_ids = tok.encode(q_str, add_special_tokens=True)
                a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
                input_seqs.append(q_ids + a_ids)
                label_seqs.append([-100] * len(q_ids) + a_ids)
                q_lens.append(len(q_ids))

            max_l = max(len(x) for x in input_seqs)
            inp = torch.full((8, max_l), pad_id, dtype=torch.long, device=device)
            lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
            am = torch.zeros((8, max_l), dtype=torch.long, device=device)
            m_ans = torch.zeros((8, max_l), dtype=torch.bool, device=device)
            for bi, (x, y, ql) in enumerate(zip(input_seqs, label_seqs, q_lens)):
                inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
                am[bi, : len(x)] = 1
                m_ans[bi, ql - 1 : len(x) - 1] = True

            ctx_state["mem_toks"] = mem_proj(m_batch).view(8, 8, d_llm)
            out = llm(input_ids=inp, attention_mask=am, use_cache=False)
            loss_mem = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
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
                    g_am[bi, : len(seq)] = 1
                    ans_mask[bi, qlen - 1 : len(seq) - 1] = True
                    dec_mask[bi, qlen - 1] = True

                with torch.no_grad():
                    ctx_state["mem_toks"] = None
                    base_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
                    base_probs = F.softmax(base_logits, dim=-1)

                ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, 8, d_llm)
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

        train_s = round(time.perf_counter() - t0, 1)
        mem_proj.eval(); xattns.eval()

        s2 = {}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M"):
            s2[sp] = _eval_freegen_gemma4(llm, tok, gru, mem_proj, xattns, ctx_state, eval_splits[sp], bank, d_llm, eos_id, device, max_eps=25)
            print(f"  [Gemma-4 Sym sd={sd} {sp:10s}] ALL={s2[sp]['all']:5.1f}% (ret={s2[sp]['retention']:.1f} ovr3={s2[sp]['triple_override']:.1f} ftrap={s2[sp]['fail_trap']:.1f}) | g_mem={s2[sp]['g_read_mem']:.3f} | ttft={s2[sp]['ttft_ms']:.1f}ms", flush=True)
        seed_runs.append({"seed": sd, "train_s": train_s, "splits": s2})
        if sd == 42:
            keep_s2 = (gru, mem_proj, xattns, ctx_state, hooks)
        else:
            for h in hooks:
                h.remove()
            del gru, mem_proj, xattns

    s2_summary = {
        sp: {m: _mean_std([r["splits"][sp][m] for r in seed_runs]) for m in ("all", "triple_override", "trap_resist", "fail_trap", "ttft_ms")}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M")
    }
    print(f"  >> [Gemma-4 Sym 3-Seed] 4C={s2_summary['4C_30t']['all']['mean']}±{s2_summary['4C_30t']['all']['std']}% | 16C={s2_summary['16C_110t']['all']['mean']}±{s2_summary['16C_110t']['all']['std']}% | 512C={s2_summary['512C_4k_1M']['all']['mean']}±{s2_summary['512C_4k_1M']['all']['std']}%", flush=True)

    gru, mem_proj, xattns, ctx_state, hooks = keep_s2
    mmlu_rows = _load_mmlu_subset(500)
    arc_rows = _load_arc_challenge(500)
    sample_ep = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
        s_msk = torch.ones_like(s_ids, dtype=torch.bool)
        s_cmp = torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device)
        m_act, _ = gru.run_sequence(s_ids, s_msk, s_cmp, bank.tok_bank, bank.tok_mask)
        act_toks = mem_proj(m_act).view(1, 8, d_llm)

    m_base, m_bp = _eval_mc_plain(llm, tok, None, ctx_state, None, mmlu_rows, device, is_mmlu=True)
    a_base, a_bp = _eval_mc_plain(llm, tok, None, ctx_state, None, arc_rows, device, is_mmlu=False)
    m_dz, m_dp = _eval_mc_plain(llm, tok, xattns, ctx_state, act_toks, mmlu_rows, device, is_mmlu=True)
    a_dz, a_dp = _eval_mc_plain(llm, tok, xattns, ctx_state, act_toks, arc_rows, device, is_mmlu=False)
    m_agr = round(100.0 * sum(a == b for a, b in zip(m_bp, m_dp)) / len(m_bp), 2)
    a_agr = round(100.0 * sum(a == b for a, b in zip(a_bp, a_dp)) / len(a_bp), 2)
    print(f"  [Gemma-4 Sym OOD] MMLU: Base={m_base['acc']:.2f}% | DZ={m_dz['acc']:.2f}% (agr={m_agr}%, g={m_dz['g_read_mean']:.5f}, g_last={m_dz['g_read_last']:.5f})", flush=True)
    print(f"                    ARC-C: Base={a_base['acc']:.2f}% | DZ={a_dz['acc']:.2f}% (agr={a_agr}%, g={a_dz['g_read_mean']:.5f}, g_last={a_dz['g_read_last']:.5f})", flush=True)

    for h in hooks:
        h.remove()
    del llm, gru, mem_proj, xattns, bank
    torch.cuda.empty_cache()
    return {
        "stage2_3seed": seed_runs,
        "stage2_summary": s2_summary,
        "mmlu_500": {"base": m_base, "dzmem": {**m_dz, "exact_agree_base": m_agr}},
        "arc_497": {"base": a_base, "dzmem": {**a_dz, "exact_agree_base": a_agr}},
    }


def _run_qwen25_symmetric(device: torch.device) -> dict:
    print("\n=== [2/2] Qwen2.5-7B-Instruct-1M Symmetric Chat-Template Read-Gate (Seed 42) ===", flush=True)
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
        "4C_30t":     generate_thorough_episodes(40, (4, 4),     "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":   generate_thorough_episodes(40, (16, 16),   "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "512C_4k_1M": generate_thorough_episodes(32, (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
    }

    all_texts, train_texts = [], []
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    all_texts.extend(all_answers); train_texts.extend(all_answers)
    for ep in train_eps:
        for t in ep.turns:
            all_texts.append(t.text); train_texts.append(t.text)
    for eps in eval_splits.values():
        for ep in eps:
            for t in ep.turns:
                all_texts.append(t.text)

    bank = Qwen25DualTapBank(d_llm, device)
    bank.build(llm, tok, all_texts, train_texts)

    gru, *_ = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=42)
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()

    tap_layers = [14, 20, 24]
    torch.manual_seed(142)
    rng = random.Random(142)
    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
    xattns = nn.ModuleList([MarginQueryGatedCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=0.10) for _ in tap_layers]).to(device)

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

    def _chat(prompt_txt: str) -> str:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant. Be concise and accurate."},
            {"role": "user", "content": prompt_txt},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    gen_encoded = []
    for q_txt, a_txt in ALL_GENERAL_PROMPTS:
        q_ids = tok.encode(_chat(q_txt), add_special_tokens=False)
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
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
    steps = 1500
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        cur_dz = 0.10 * min(1.0, max(0.0, (step - 150) / 300.0))
        for x in xattns:
            x.cur_dead_zone = cur_dz

        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]

        input_seqs, label_seqs, q_lens = [], [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            q_ids = tok.encode(_chat(rng.choice(paraphrases[q.slot_key])), add_special_tokens=False)
            a_ids = tok.encode(q.answer, add_special_tokens=False) + [tok.eos_token_id]
            input_seqs.append(q_ids + a_ids)
            label_seqs.append([-100] * len(q_ids) + a_ids)
            q_lens.append(len(q_ids))

        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((8, max_l), tok.pad_token_id, dtype=torch.long, device=device)
        lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        am = torch.zeros((8, max_l), dtype=torch.long, device=device)
        m_ans = torch.zeros((8, max_l), dtype=torch.bool, device=device)
        for bi, (x, y, ql) in enumerate(zip(input_seqs, label_seqs, q_lens)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am[bi, : len(x)] = 1
            m_ans[bi, ql - 1 : len(x) - 1] = True

        ctx_state["mem_toks"] = mem_proj(m_batch).view(8, 8, d_llm)
        out = llm(input_ids=inp, attention_mask=am, use_cache=False)
        loss_mem = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
        g_mem_ans = sum(x.last_gate_tensor.squeeze(-1)[m_ans].mean() for x in xattns) / len(xattns)
        total_loss = loss_mem + 0.25 * F.relu(0.60 - g_mem_ans)
        ctx_state["mem_toks"] = None

        if step % 2 == 0:
            g_batch = [rng.choice(gen_encoded) for _ in range(4)]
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
                base_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
                base_probs = F.softmax(base_logits, dim=-1)

            ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, 8, d_llm)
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

    train_s = round(time.perf_counter() - t0, 1)
    mem_proj.eval(); xattns.eval()

    # Evaluate Stage-2 free-form generation inside the EXACT same chat template!
    s2 = {}
    for sp in ("4C_30t", "16C_110t", "512C_4k_1M"):
        tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
        cors = {k: 0 for k in tots}
        g_reads, ttfts = [], []
        for ep in eval_splits[sp][:25]:
            seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
            seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
            is_cmp = torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device)
            with torch.no_grad():
                m_vec, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
                ctx_state["mem_toks"] = mem_proj(m_vec).view(1, 8, d_llm)
                for q in ep.queries:
                    q_ids = tok.encode(_chat(q.prompt), add_special_tokens=False)
                    cur = torch.tensor([q_ids], dtype=torch.long, device=device)
                    torch.cuda.synchronize(); tq = time.perf_counter()
                    out_p = llm(input_ids=cur, use_cache=True)
                    torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
                    g_reads.append(sum(float(x.last_gate_tensor[:, -1, :].detach().mean().item()) for x in xattns) / len(xattns))
                    past = out_p.past_key_values
                    nxt = int(out_p.logits[0, -1].argmax().item())
                    gen_ids = []
                    for _ in range(14):
                        if nxt == tok.eos_token_id:
                            break
                        gen_ids.append(nxt)
                        out_s = llm(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
                        past = out_s.past_key_values
                        nxt = int(out_s.logits[0, -1].argmax().item())
                    pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
                    ok = _norm_match(pred, q.answer)
                    tots["all"] += 1; cors["all"] += int(ok)
                    tots[q.qtype] += 1; cors[q.qtype] += int(ok)
                ctx_state["mem_toks"] = None
        row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
        row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
        row["g_read_last_mem"] = round(sum(g_reads) / max(len(g_reads), 1), 4)
        s2[sp] = row
        print(f"  [Qwen2.5 Sym {sp:10s}] ALL={row['all']:5.1f}% (ret={row['retention']:.1f} ovr3={row['triple_override']:.1f} ftrap={row['fail_trap']:.1f}) | g_last={row['g_read_last_mem']:.3f} | ttft={row['ttft_ms']:.1f}ms", flush=True)

    # OOD: GSM8K-128, MMLU-500, ARC-497 (all using identical chat template!)
    sample_ep = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
        s_msk = torch.ones_like(s_ids, dtype=torch.bool)
        s_cmp = torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device)
        m_act, _ = gru.run_sequence(s_ids, s_msk, s_cmp, bank.tok_bank, bank.tok_mask)
        act_toks = mem_proj(m_act).view(1, 8, d_llm)

    gsm_b, gsm_bp = _eval_gsm8k_batched(llm, tok, None, ctx_state, None, device, n_problems=128)
    gsm_d, gsm_dp = _eval_gsm8k_batched(llm, tok, xattns, ctx_state, act_toks, device, n_problems=128)
    gsm_agr = round(100.0 * sum(a == b for a, b in zip(gsm_bp, gsm_dp)) / len(gsm_bp), 2)

    mmlu_rows = _load_mmlu_subset(500)
    m_base, m_bp = _eval_mmlu(llm, tok, None, ctx_state, None, mmlu_rows, device)
    m_dz, m_dp = _eval_mmlu(llm, tok, xattns, ctx_state, act_toks, mmlu_rows, device)
    m_agr = round(100.0 * sum(a == b for a, b in zip(m_bp, m_dp)) / len(m_bp), 2)

    arc_rows = _load_arc_challenge(500)
    a_base, a_bp = _eval_arc(llm, tok, None, ctx_state, None, arc_rows, device)
    a_dz, a_dp = _eval_arc(llm, tok, xattns, ctx_state, act_toks, arc_rows, device)
    a_agr = round(100.0 * sum(a == b for a, b in zip(a_bp, a_dp)) / len(a_bp), 2)

    print(f"  [Qwen2.5 Sym OOD] GSM8K-128: Base={gsm_b['acc']:.2f}% | DZ={gsm_d['acc']:.2f}% (agr={gsm_agr}%, g={gsm_d['g_read_mean']:.5f})", flush=True)
    print(f"                    MMLU-500:  Base={m_base['acc']:.2f}% | DZ={m_dz['acc']:.2f}% (agr={m_agr}%, g={m_dz['g_read_mean']:.5f})", flush=True)
    print(f"                    ARC-497:   Base={a_base['acc']:.2f}% | DZ={a_dz['acc']:.2f}% (agr={a_agr}%, g={a_dz['g_read_mean']:.5f})", flush=True)

    for h in hooks:
        h.remove()
    return {
        "train_s": train_s,
        "stage2": s2,
        "gsm8k_128": {"base": gsm_b, "dzmem": {**gsm_d, "exact_agree_base": gsm_agr}},
        "mmlu_500": {"base": m_base, "dzmem": {**m_dz, "exact_agree_base": m_agr}},
        "arc_497": {"base": a_base, "dzmem": {**a_dz, "exact_agree_base": a_agr}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/phase28b_symmetric_readgate_probe.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    res["gemma4_e2b"] = _run_gemma4_symmetric(device)
    _save(args.out, res)
    res["qwen25_7b_1m"] = _run_qwen25_symmetric(device)
    _save(args.out, res)
    print(f"\n=== Phase 28b COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
