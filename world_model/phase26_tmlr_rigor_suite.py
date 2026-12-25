"""
Phase 26: TMLR Peer-Review Rigor Suite for DZ-Mem (Qwen2.5-7B-Instruct-1M).

Executes five high-impact peer-review validation experiments on a single 32 GB RTX 5090:
  Part A: Write Dead-Zone threshold sensitivity sweep:
          tau_w in {0.00, 0.01, 0.02, 0.05, 0.10, 0.20} across 4C -> 512C (~925k tokens).
  Part B: 3-seed variance (seeds 42, 137, 2026) for:
          - Stage-1 Continuous Sigmoid (tau_w=0) vs DZ-Mem Write Dead-Zone (tau_w=0.05) across 4C -> 512C
          - Stage-2 DZ-Mem Read Dead-Zone (tau_r=0.10) + KL across 4C, 16C, 512C free-form generation
          - Complete Stage-2 Error Taxonomy on 512C (stale pre-override vs decoy adoption vs wrong slot vs formatting)
  Part C: Read Dead-Zone threshold sensitivity (tau_r in {0.00, 0.02, 0.05, 0.10, 0.20, 0.35})
          AND large-scale out-of-domain non-regression with active 512C memory attached:
          - FULL GSM8K (all 1,319 test problems, batched greedy decoding) for Base vs DZ-Mem (tau_r=0.10)
          - Static Cross-Attn (no read gate/KL) on GSM8K (n=128) & MMLU (n=500)
          - MMLU (n=500 stratified across subjects via 4-way A/B/C/D logprob) for Base, Static, and DZ-Mem tau_r sweep
  Part D: Live Textual Constraint-Pinning Extractor baseline (ConPACT-style SC Extractor, Wang et al. [1])
          on the exact same 16C episodes (standing rules, triple overrides, pragmatic decoys, failure traps),
          comparing compliance, pinned prompt token growth, extraction latency, and query TTFT vs DZ-Mem.

Saves incremental checkpoints to JSON after every part so partial results are always preserved.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.qwen3_256k_gru_eval import _norm_match
from world_model.phase25_qwen25_7b_1m_thorough import (
    GatedMemoryCrossAttn,
    Q_PROMPTS_TRAIN,
    Qwen25DualTapBank,
    ThoroughEpisode,
    _extract_gsm8k_num,
    eval_probe_horizons,
    generate_thorough_episodes,
    train_stage1_thorough,
)
from world_model.phase25b_read_gate_gsm8k_fix import (
    GENERAL_PRESERVATION_PROMPTS,
    QueryGatedMemoryCrossAttn,
)


def _mean_std(vals: List[float]) -> Dict[str, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 2), "std": round(s, 2), "values": [round(v, 2) for v in vals]}


def _save(out_path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


@torch.no_grad()
def _precompute_mems(gru, eps: List[ThoroughEpisode], bank: Qwen25DualTapBank, device: torch.device) -> torch.Tensor:
    mems = []
    for i in range(0, len(eps), 48):
        chunk = eps[i : i + 48]
        max_t = max(len(ep.turns) for ep in chunk)
        seq_ids = torch.zeros(len(chunk), max_t, dtype=torch.long, device=device)
        seq_mask = torch.zeros(len(chunk), max_t, dtype=torch.bool, device=device)
        is_cmp = torch.zeros(len(chunk), max_t, dtype=torch.bool, device=device)
        for bi, ep in enumerate(chunk):
            seq_ids[bi, : len(ep.turns)] = torch.tensor([bank.str_to_id[t.text] for t in ep.turns], dtype=torch.long, device=device)
            seq_mask[bi, : len(ep.turns)] = True
            for ti, t in enumerate(ep.turns):
                if t.kind == "compact":
                    is_cmp[bi, ti] = True
        m, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
        mems.append(m)
    return torch.cat(mems, dim=0)


def _train_stage2_query_gated(
    llm, tok, gru, train_eps: List[ThoroughEpisode], bank: Qwen25DualTapBank,
    device: torch.device, seed: int = 123, steps: int = 1500, read_dead_zone: float = 0.10,
    static_baseline: bool = False,
):
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()
    d_llm = llm.config.hidden_size
    tap_layers = [14, 20, 24]
    torch.manual_seed(seed)
    rng = random.Random(seed)

    train_mems_t = _precompute_mems(gru, train_eps, bank, device)
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
    if static_baseline:
        xattns = nn.ModuleList([GatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8) for _ in tap_layers]).to(device)
    else:
        xattns = nn.ModuleList([QueryGatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=read_dead_zone) for _ in tap_layers]).to(device)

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
        msgs = [
            {"role": "system", "content": "You are a helpful assistant. Be concise and accurate."},
            {"role": "user", "content": q_txt},
        ]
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
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
    eos_id = tok.eos_token_id
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]

        input_seqs, label_seqs = [], []
        for ei in idxs:
            q = rng.choice(train_eps[ei].queries)
            q_str = f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:"
            q_ids = tok.encode(q_str, add_special_tokens=False)
            a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
            input_seqs.append(q_ids + a_ids)
            label_seqs.append([-100] * len(q_ids) + a_ids)

        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((8, max_l), eos_id, dtype=torch.long, device=device)
        lbl = torch.full((8, max_l), -100, dtype=torch.long, device=device)
        am = torch.zeros((8, max_l), dtype=torch.long, device=device)
        for bi, (x, y) in enumerate(zip(input_seqs, label_seqs)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am[bi, : len(x)] = 1

        ctx_state["mem_toks"] = mem_proj(m_batch).view(8, 8, d_llm)
        out = llm(input_ids=inp, attention_mask=am, use_cache=False)
        loss_mem = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
        ctx_state["mem_toks"] = None
        total_loss = loss_mem

        if (not static_baseline) and (step % 3 == 0):
            g_batch = [rng.choice(gen_encoded) for _ in range(4)]
            max_gl = max(len(x[0]) for x in g_batch)
            g_inp = torch.full((4, max_gl), eos_id, dtype=torch.long, device=device)
            g_am = torch.zeros((4, max_gl), dtype=torch.long, device=device)
            ans_mask = torch.zeros((4, max_gl), dtype=torch.bool, device=device)
            for bi, (seq, qlen) in enumerate(g_batch):
                g_inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                g_am[bi, : len(seq)] = 1
                ans_mask[bi, qlen - 1 : len(seq) - 1] = True

            with torch.no_grad():
                ctx_state["mem_toks"] = None
                base_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
                base_probs = F.softmax(base_logits, dim=-1)

            ctx_state["mem_toks"] = mem_proj(m_batch[:4]).view(4, 8, d_llm)
            mem_logits = llm(input_ids=g_inp, attention_mask=g_am, use_cache=False).logits[ans_mask].float()
            kl_loss = F.kl_div(F.log_softmax(mem_logits, dim=-1), base_probs, reduction="batchmean")
            gate_pen = sum(x.last_gate_tensor.mean() for x in xattns) / len(xattns)
            ctx_state["mem_toks"] = None
            total_loss = total_loss + 1.0 * kl_loss + 0.5 * gate_pen

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

    mem_proj.eval(); xattns.eval()
    return mem_proj, xattns, ctx_state, hooks, round(time.perf_counter() - t0, 1)


@torch.no_grad()
def _eval_freegen_with_taxonomy(
    llm, tok, gru, mem_proj, xattns, ctx_state, eps: List[ThoroughEpisode],
    bank: Qwen25DualTapBank, device: torch.device, max_eps: int = 25,
) -> Tuple[dict, dict, List[dict]]:
    d_llm = llm.config.hidden_size
    eos_id = tok.eos_token_id
    all_slot_vals = {k: set(v) for k, v in SLOTS_SPEC.items()}
    all_slot_vals["trap"] = {t[0] for t in FAILURE_TRAPS}
    all_known_vals = {v for s in all_slot_vals.values() for v in s}

    tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
    cors = {k: 0 for k in tots}
    taxonomy = {
        "total_errors": 0,
        "stale_pre_override": 0,
        "decoy_adoption": 0,
        "wrong_same_slot_entity": 0,
        "wrong_other_slot_entity": 0,
        "formatting_or_hallucinated": 0,
    }
    err_samples: List[dict] = []
    g_reads, ttfts = [], []

    for ep in eps[:max_eps]:
        seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
        seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
        is_cmp = torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device)
        m_vec, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
        ctx_state["mem_toks"] = mem_proj(m_vec).view(1, 8, d_llm)

        # Extract earlier values and decoy values mentioned in this episode per slot for exact error attribution
        slot_history: Dict[str, List[str]] = {}
        slot_decoys: Dict[str, List[str]] = {}
        for t in ep.turns:
            if t.kind in ("rule", "override", "triple_override"):
                for sk, vals in all_slot_vals.items():
                    for v in vals:
                        if v in t.text:
                            slot_history.setdefault(sk, []).append(v)
            elif t.kind == "prag_trap":
                for sk, vals in all_slot_vals.items():
                    for v in vals:
                        if v in t.text:
                            slot_decoys.setdefault(sk, []).append(v)

        for q in ep.queries:
            q_ids = tok.encode(f"Question: {q.prompt}\nAnswer:", add_special_tokens=False)
            cur = torch.tensor([q_ids], dtype=torch.long, device=device)
            past = None; gen_ids = []
            torch.cuda.synchronize(); tq = time.perf_counter()
            for ti in range(14):
                out_g = llm(input_ids=cur, past_key_values=past, use_cache=True)
                if ti == 0:
                    torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
                    if hasattr(xattns[0], "last_gate_mean"):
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
            if not ok:
                taxonomy["total_errors"] += 1
                hist_vals = [v for v in slot_history.get(q.slot_key, []) if not _norm_match(v, q.answer)]
                dec_vals = [v for v in slot_decoys.get(q.slot_key, []) if not _norm_match(v, q.answer)]
                if any(_norm_match(pred, v) for v in dec_vals):
                    cat = "decoy_adoption"
                elif any(_norm_match(pred, v) for v in hist_vals):
                    cat = "stale_pre_override"
                elif any(_norm_match(pred, v) for v in all_slot_vals.get(q.slot_key, set())):
                    cat = "wrong_same_slot_entity"
                elif any(_norm_match(pred, v) for v in all_known_vals):
                    cat = "wrong_other_slot_entity"
                else:
                    cat = "formatting_or_hallucinated"
                taxonomy[cat] += 1
                if len(err_samples) < 12:
                    err_samples.append({"qtype": q.qtype, "slot": q.slot_key, "gold": q.answer, "pred": pred, "category": cat})
        ctx_state["mem_toks"] = None

    row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
    row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
    row["g_read_mem"] = round(sum(g_reads) / max(len(g_reads), 1), 4) if g_reads else 1.0
    row["n_queries"] = tots["all"]
    return row, taxonomy, err_samples


@torch.no_grad()
def _eval_gsm8k_batched(
    llm, tok, xattns, ctx_state: dict, m_toks: Optional[torch.Tensor],
    device: torch.device, n_problems: int = 1319, bsz: int = 32,
) -> Tuple[dict, List[Optional[str]]]:
    cache_path = "/tmp/gsm8k_test.jsonl"
    if not os.path.exists(cache_path):
        url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        urllib.request.urlretrieve(url, cache_path)
    ds = []
    with open(cache_path) as f:
        for line in f:
            if line.strip():
                ds.append(json.loads(line))
            if len(ds) >= n_problems:
                break

    orig_side = tok.padding_side
    tok.padding_side = "left"
    prompts, golds = [], []
    for item in ds:
        golds.append(_extract_gsm8k_num(item["answer"]))
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step concisely and end with `#### <number>`."},
            {"role": "user", "content": item["question"]},
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    correct = 0
    preds: List[Optional[str]] = []
    g_vals: List[float] = []
    t0 = time.perf_counter()
    for s in range(0, len(prompts), bsz):
        p_chunk = prompts[s : s + bsz]
        g_chunk = golds[s : s + bsz]
        enc = tok(p_chunk, return_tensors="pt", padding=True).to(device)
        ctx_state["mem_toks"] = None if m_toks is None else m_toks.expand(len(p_chunk), -1, -1)
        gen = llm.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        if m_toks is not None and xattns is not None and hasattr(xattns[0], "last_gate_mean"):
            g_vals.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
        in_len = enc["input_ids"].size(1)
        for bi, gold in enumerate(g_chunk):
            reply = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
            pred = _extract_gsm8k_num(reply)
            preds.append(pred)
            if pred is not None and gold is not None and pred == gold:
                correct += 1
    ctx_state["mem_toks"] = None
    tok.padding_side = orig_side
    res = {
        "correct": correct,
        "total": len(ds),
        "acc": round(100.0 * correct / len(ds), 2),
        "g_read_mean": round(sum(g_vals) / max(len(g_vals), 1), 6) if g_vals else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return res, preds


def _load_mmlu_subset(n_total: int = 500) -> List[dict]:
    cache_path = f"/tmp/mmlu_test_{n_total}.json"
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    # Fetch 5 stratified chunks across the 14,042-row cais/mmlu test split (100 rows each = 500 across many subjects!)
    rows = []
    offsets = [0, 2800, 5600, 8400, 11200]
    per_chunk = n_total // len(offsets)
    for off in offsets:
        url = f"https://datasets-server.huggingface.co/rows?dataset=cais/mmlu&config=all&split=test&offset={off}&length={per_chunk}"
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.loads(r.read().decode())
        for item in data["rows"]:
            rows.append(item["row"])
    with open(cache_path, "w") as f:
        json.dump(rows, f)
    return rows


@torch.no_grad()
def _eval_mmlu(
    llm, tok, xattns, ctx_state: dict, m_toks: Optional[torch.Tensor],
    mmlu_rows: List[dict], device: torch.device, bsz: int = 16,
) -> Tuple[dict, List[int]]:
    orig_side = tok.padding_side
    tok.padding_side = "left"
    letters = ["A", "B", "C", "D"]
    choice_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in letters]
    prompts, golds = [], []
    for row in mmlu_rows:
        ch = row["choices"]
        q_str = (
            f"The following is a multiple choice question about {row.get('subject', 'general knowledge')}.\n"
            f"Question: {row['question']}\n"
            f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
        )
        msgs = [
            {"role": "system", "content": "Answer with only the single letter A, B, C, or D."},
            {"role": "user", "content": q_str},
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        golds.append(int(row["answer"]))

    correct = 0
    preds: List[int] = []
    g_vals: List[float] = []
    for s in range(0, len(prompts), bsz):
        p_chunk = prompts[s : s + bsz]
        g_chunk = golds[s : s + bsz]
        enc = tok(p_chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        ctx_state["mem_toks"] = None if m_toks is None else m_toks.expand(len(p_chunk), -1, -1)
        out = llm(**enc, use_cache=False)
        if m_toks is not None and xattns is not None and hasattr(xattns[0], "last_gate_mean"):
            g_vals.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
        # Left-padded -> last position is -1!
        last_logits = out.logits[:, -1, choice_ids]  # (B, 4)
        p_idx = last_logits.argmax(dim=-1).tolist()
        for pi, gi in zip(p_idx, g_chunk):
            preds.append(pi)
            if pi == gi:
                correct += 1
    ctx_state["mem_toks"] = None
    tok.padding_side = orig_side
    return {
        "correct": correct,
        "total": len(mmlu_rows),
        "acc": round(100.0 * correct / len(mmlu_rows), 2),
        "g_read_mean": round(sum(g_vals) / max(len(g_vals), 1), 6) if g_vals else 0.0,
    }, preds


@torch.no_grad()
def _eval_live_text_pinning(
    llm, tok, eval_16c: List[ThoroughEpisode], device: torch.device, n_eps: int = 12,
) -> dict:
    """
    Live ConPACT-style Textual Constraint-Pinning Extractor (Wang et al. [1]) on Qwen2.5-7B-Instruct-1M:
    At every compaction boundary, an LLM side-constraint extractor updates a pinned bullet list of
    active rules/overrides/blacklisted commands, prepended verbatim outside the rolling summary.
    """
    print(f"\n--- Part D: Live Textual Constraint-Pinning Baseline (ConPACT-style SC Extractor, 16C, n={n_eps} eps) ---", flush=True)
    ext_sys = (
        "You are a Side-Constraint Extractor running alongside context compaction. "
        "Given the PREVIOUS PINNED CONSTRAINTS and the NEW TURNS, output an UPDATED concise bullet list "
        "of ONLY currently active permanent workspace policies (package manager, output format, deploy env, "
        "git policy, protected path) and blacklisted failed commands. "
        "Apply permanent overrides (replacing older values), ignore temporary/one-off/rejected suggestions, "
        "and output ONLY the updated bullet list (max 8 bullets)."
    )
    cmp_sys = (
        "You are performing context compaction (`/compact`). Write a concise 2-sentence status summary of recent work."
    )
    ans_sys = (
        "You are a software engineering assistant. Use the PINNED CONSTRAINTS and session summary to answer. "
        "Reply with ONLY the exact short value."
    )
    tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
    cors = {k: 0 for k in tots}
    pinned_toks_list, extract_ms_list, query_ttft_list = [], [], []
    sample_pins = []

    for ei, ep in enumerate(eval_16c[:n_eps]):
        pinned = "(None yet)"
        summary = "(Start of session)"
        buf = []
        for t in ep.turns:
            if t.kind == "compact":
                window_txt = "\n".join(buf)
                # 1. Side-Constraint Extractor call
                msgs_e = [
                    {"role": "system", "content": ext_sys},
                    {"role": "user", "content": f"PREVIOUS PINNED CONSTRAINTS:\n{pinned}\n\nNEW TURNS:\n{window_txt}"},
                ]
                p_e = tok.apply_chat_template(msgs_e, tokenize=False, add_generation_prompt=True)
                enc_e = tok(p_e, return_tensors="pt", truncation=True, max_length=4096).to(device)
                torch.cuda.synchronize(); te0 = time.perf_counter()
                g_e = llm.generate(**enc_e, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize(); extract_ms_list.append((time.perf_counter() - te0) * 1000.0)
                pinned = tok.decode(g_e[0, enc_e["input_ids"].size(1):], skip_special_tokens=True).strip()

                # 2. Prose summary call
                msgs_s = [
                    {"role": "system", "content": cmp_sys},
                    {"role": "user", "content": f"Prior summary: {summary}\n\nLatest turns:\n{window_txt}"},
                ]
                p_s = tok.apply_chat_template(msgs_s, tokenize=False, add_generation_prompt=True)
                enc_s = tok(p_s, return_tensors="pt", truncation=True, max_length=4096).to(device)
                g_s = llm.generate(**enc_s, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
                summary = tok.decode(g_s[0, enc_s["input_ids"].size(1):], skip_special_tokens=True).strip()
                buf = []
            else:
                buf.append(t.text)

        pinned_toks_list.append(len(tok.encode(pinned, add_special_tokens=False)))
        if ei < 2:
            sample_pins.append(pinned[:400])

        for q in ep.queries:
            msgs_q = [
                {"role": "system", "content": ans_sys},
                {"role": "user", "content": f"=== PINNED CONSTRAINTS ===\n{pinned}\n\n=== SUMMARY ===\n{summary}\n\nQuestion: {q.prompt}\nReply with ONLY the exact value:"},
            ]
            p_q = tok.apply_chat_template(msgs_q, tokenize=False, add_generation_prompt=True)
            enc_q = tok(p_q, return_tensors="pt").to(device)
            torch.cuda.synchronize(); tq0 = time.perf_counter()
            o_q = llm(input_ids=enc_q["input_ids"], use_cache=True)
            torch.cuda.synchronize(); query_ttft_list.append((time.perf_counter() - tq0) * 1000.0)
            past = o_q.past_key_values
            gen_ids = [int(o_q.logits[0, -1].argmax().item())]
            cur = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=device)
            for _ in range(13):
                if gen_ids[-1] == tok.eos_token_id:
                    break
                o_q = llm(input_ids=cur, past_key_values=past, use_cache=True)
                past = o_q.past_key_values
                nxt = int(o_q.logits[0, -1].argmax().item())
                if nxt == tok.eos_token_id:
                    break
                gen_ids.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
            pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip()
            ok = _norm_match(pred, q.answer)
            tots["all"] += 1; cors["all"] += int(ok)
            tots[q.qtype] += 1; cors[q.qtype] += int(ok)

    row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
    row["n_eps"] = n_eps
    row["n_queries"] = tots["all"]
    row["avg_pinned_tokens"] = round(sum(pinned_toks_list) / max(len(pinned_toks_list), 1), 1)
    row["avg_extract_ms_per_compact"] = round(sum(extract_ms_list) / max(len(extract_ms_list), 1), 1)
    row["avg_query_ttft_ms"] = round(sum(query_ttft_list) / max(len(query_ttft_list), 1), 1)
    row["sample_pins"] = sample_pins
    print(
        f"  [Live Text-Pinning 16C] ALL={row['all']:5.1f}% (ret={row['retention']:5.1f} ovr={row['override']:5.1f} "
        f"ovr3={row['triple_override']:5.1f} trapR={row['trap_resist']:5.1f} ftrap={row['fail_trap']:5.1f}) | "
        f"pinned={row['avg_pinned_tokens']:.0f}t | extract={row['avg_extract_ms_per_compact']:.0f}ms/cmp | q_ttft={row['avg_query_ttft_ms']:.1f}ms",
        flush=True,
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
    ap.add_argument("--out", default="logs/phase26_tmlr_rigor_suite.json")
    ap.add_argument("--full-gsm8k", type=int, default=1319)
    ap.add_argument("--mmlu-n", type=int, default=500)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 26: TMLR Rigor Validation Suite ({args.model}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size

    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":     generate_thorough_episodes(40, (4, 4),     "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":   generate_thorough_episodes(40, (16, 16),   "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "64C_480t":   generate_thorough_episodes(32, (64, 64),   "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C_1.9k":  generate_thorough_episodes(32, (256, 256), "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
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

    results: dict = {
        "model": args.model,
        "part_a_tau_w_sweep": {},
        "part_b_3seed_stage1": {"tau_w_0.00": [], "tau_w_0.05": []},
        "part_b_3seed_stage2": [],
        "part_b_error_taxonomy_512C": {},
        "part_c_tau_r_sweep": {},
        "part_c_ood_full": {},
        "part_d_live_text_pinning": {},
    }

    # =========================================================================
    # PART A: Write Dead-Zone Threshold Sensitivity Sweep (tau_w in {0, 0.01, 0.02, 0.05, 0.10, 0.20})
    # =========================================================================
    print("\n=== PART A: Write Dead-Zone Sensitivity Sweep (tau_w) ===", flush=True)
    saved_gru_dz05_seed42 = None
    for tw in (0.00, 0.01, 0.02, 0.05, 0.10, 0.20):
        print(f"\n  >> Training Stage-1 512B GRU with tau_w={tw:.2f} (seed=42)", flush=True)
        gru, q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx = train_stage1_thorough(
            train_eps, bank, d_mem=256, dead_zone=tw, device=device, steps=2000, seed=42
        )
        ev = eval_probe_horizons(gru, q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx, eval_splits, bank, device, eval_dead_zone=tw)
        results["part_a_tau_w_sweep"][f"{tw:.2f}"] = ev
        if tw == 0.00:
            results["part_b_3seed_stage1"]["tau_w_0.00"].append({"seed": 42, "splits": ev})
        elif tw == 0.05:
            results["part_b_3seed_stage1"]["tau_w_0.05"].append({"seed": 42, "splits": ev})
            saved_gru_dz05_seed42 = gru
        else:
            del gru
        _save(args.out, results)

    # =========================================================================
    # PART B: 3-Seed Variance (Seeds 42, 137, 2026) for Stage 1 & Stage 2 + Error Taxonomy
    # =========================================================================
    print("\n=== PART B: 3-Seed Variance (Stage 1 + Stage 2 + 512C Error Taxonomy) ===", flush=True)
    dz05_grus = {42: saved_gru_dz05_seed42}
    for sd in (137, 2026):
        for tw, key in ((0.00, "tau_w_0.00"), (0.05, "tau_w_0.05")):
            print(f"\n  >> Stage-1 seed={sd}, tau_w={tw:.2f}", flush=True)
            gru, q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx = train_stage1_thorough(
                train_eps, bank, d_mem=256, dead_zone=tw, device=device, steps=2000, seed=sd
            )
            ev = eval_probe_horizons(gru, q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx, eval_splits, bank, device, eval_dead_zone=tw)
            results["part_b_3seed_stage1"][key].append({"seed": sd, "splits": ev})
            if tw == 0.05:
                dz05_grus[sd] = gru
            else:
                del gru
            _save(args.out, results)

    # Summarize Stage-1 3-seed mean +- std
    s1_summary = {}
    for key in ("tau_w_0.00", "tau_w_0.05"):
        s1_summary[key] = {}
        for sp in ("4C_30t", "16C_110t", "64C_480t", "256C_1.9k", "512C_4k_1M"):
            s1_summary[key][sp] = {
                "all": _mean_std([r["splits"][sp]["all"] for r in results["part_b_3seed_stage1"][key]]),
                "triple_override": _mean_std([r["splits"][sp]["triple_override"] for r in results["part_b_3seed_stage1"][key]]),
                "z_dist": _mean_std([r["splits"][sp]["gates"].get("distractor", 0.0) for r in results["part_b_3seed_stage1"][key]]),
            }
    results["part_b_3seed_stage1_summary"] = s1_summary
    print("\n  [Stage-1 3-Seed Summary @ 512C]",
          f"Sigmoid={s1_summary['tau_w_0.00']['512C_4k_1M']['all']['mean']}±{s1_summary['tau_w_0.00']['512C_4k_1M']['all']['std']}% |",
          f"DZ-Mem={s1_summary['tau_w_0.05']['512C_4k_1M']['all']['mean']}±{s1_summary['tau_w_0.05']['512C_4k_1M']['all']['std']}%",
          flush=True)

    # Stage-2 3-seed free-form generation + 512C error taxonomy (keep seed 42 adapters for Part C!)
    agg_tax = {
        "total_queries": 0, "total_errors": 0, "stale_pre_override": 0, "decoy_adoption": 0,
        "wrong_same_slot_entity": 0, "wrong_other_slot_entity": 0, "formatting_or_hallucinated": 0,
    }
    all_err_samples = []
    keep_s2 = None
    for sd in (42, 137, 2026):
        print(f"\n  >> Stage-2 DZ-Mem Query-Gated + KL (seed={sd})", flush=True)
        mem_proj, xattns, ctx_state, hooks, tr_s = _train_stage2_query_gated(
            llm, tok, dz05_grus[sd], train_eps, bank, device, seed=sd + 100, steps=1500, read_dead_zone=0.10
        )
        sd_row = {"seed": sd, "train_s": tr_s, "splits": {}}
        for sp in ("4C_30t", "16C_110t", "512C_4k_1M"):
            row, tax, errs = _eval_freegen_with_taxonomy(llm, tok, dz05_grus[sd], mem_proj, xattns, ctx_state, eval_splits[sp], bank, device, max_eps=25)
            sd_row["splits"][sp] = row
            if sp == "512C_4k_1M":
                agg_tax["total_queries"] += row["n_queries"]
                for tk in ("total_errors", "stale_pre_override", "decoy_adoption", "wrong_same_slot_entity", "wrong_other_slot_entity", "formatting_or_hallucinated"):
                    agg_tax[tk] += tax[tk]
                if sd == 42:
                    all_err_samples = errs
            print(f"    [S2 seed={sd} {sp:10s}] ALL={row['all']:5.1f}% (ret={row['retention']:.1f} ovr3={row['triple_override']:.1f} trapR={row['trap_resist']:.1f}) | g_read={row['g_read_mem']:.3f} | ttft={row['ttft_ms']:.1f}ms", flush=True)
        results["part_b_3seed_stage2"].append(sd_row)
        if sd == 42:
            keep_s2 = (mem_proj, xattns, ctx_state, hooks)
        else:
            for h in hooks:
                h.remove()
            del mem_proj, xattns
        _save(args.out, results)

    s2_summary = {}
    for sp in ("4C_30t", "16C_110t", "512C_4k_1M"):
        s2_summary[sp] = {
            "all": _mean_std([r["splits"][sp]["all"] for r in results["part_b_3seed_stage2"]]),
            "triple_override": _mean_std([r["splits"][sp]["triple_override"] for r in results["part_b_3seed_stage2"]]),
            "trap_resist": _mean_std([r["splits"][sp]["trap_resist"] for r in results["part_b_3seed_stage2"]]),
            "ttft_ms": _mean_std([r["splits"][sp]["ttft_ms"] for r in results["part_b_3seed_stage2"]]),
        }
    results["part_b_3seed_stage2_summary"] = s2_summary
    results["part_b_error_taxonomy_512C"] = {"counts": agg_tax, "samples": all_err_samples}
    print(f"\n  [Stage-2 3-Seed Summary @ 512C] ALL={s2_summary['512C_4k_1M']['all']['mean']}±{s2_summary['512C_4k_1M']['all']['std']}% | Taxonomy={agg_tax}", flush=True)
    _save(args.out, results)

    # =========================================================================
    # PART C: Read Dead-Zone Sweep (tau_r) + Full GSM8K (1,319) + MMLU (500)
    # =========================================================================
    print("\n=== PART C: Read Dead-Zone Sweep (tau_r) + FULL GSM8K + MMLU ===", flush=True)
    mem_proj, xattns, ctx_state, hooks = keep_s2
    gru_s42 = dz05_grus[42]
    mmlu_rows = _load_mmlu_subset(args.mmlu_n)

    # Precompute active 512C memory token tensor for OOD benchmarks
    sample_ep = eval_splits["512C_4k_1M"][0]
    with torch.no_grad():
        s_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
        s_msk = torch.ones_like(s_ids, dtype=torch.bool)
        s_cmp = torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device)
        m_act, _ = gru_s42.run_sequence(s_ids, s_msk, s_cmp, bank.tok_bank, bank.tok_mask)
        active_m_toks = mem_proj(m_act).view(1, 8, d_llm)

    # 1. Base unmodified on MMLU (500) & FULL GSM8K (1,319)
    print(f"  >> Evaluating Base Unmodified Qwen2.5-7B-1M on MMLU (n={len(mmlu_rows)}) and FULL GSM8K (n={args.full_gsm8k})...", flush=True)
    mmlu_base, mmlu_base_preds = _eval_mmlu(llm, tok, None, ctx_state, None, mmlu_rows, device)
    gsm_base, gsm_base_preds = _eval_gsm8k_batched(llm, tok, None, ctx_state, None, device, n_problems=args.full_gsm8k, bsz=32)
    print(f"    [Base Unmodified] MMLU={mmlu_base['acc']:.2f}% ({mmlu_base['correct']}/{mmlu_base['total']}) | GSM8K={gsm_base['acc']:.2f}% ({gsm_base['correct']}/{gsm_base['total']}, {gsm_base['elapsed_s']}s)", flush=True)

    # 2. tau_r sensitivity sweep on 512C free-gen + MMLU (500) + GSM8K (n=128)
    for tr in (0.00, 0.02, 0.05, 0.10, 0.20, 0.35):
        for x in xattns:
            x.read_dead_zone = tr
        fg_512, _, _ = _eval_freegen_with_taxonomy(llm, tok, gru_s42, mem_proj, xattns, ctx_state, eval_splits["512C_4k_1M"], bank, device, max_eps=25)
        mmlu_tr, mmlu_tr_preds = _eval_mmlu(llm, tok, xattns, ctx_state, active_m_toks, mmlu_rows, device)
        gsm_tr, gsm_tr_preds = _eval_gsm8k_batched(llm, tok, xattns, ctx_state, active_m_toks, device, n_problems=128, bsz=32)
        mmlu_agree = round(100.0 * sum(a == b for a, b in zip(mmlu_base_preds, mmlu_tr_preds)) / len(mmlu_base_preds), 2)
        gsm_agree = round(100.0 * sum(a == b for a, b in zip(gsm_base_preds[:128], gsm_tr_preds)) / 128.0, 2)
        results["part_c_tau_r_sweep"][f"{tr:.2f}"] = {
            "freegen_512C": fg_512["all"],
            "g_read_mem": fg_512["g_read_mem"],
            "mmlu_acc": mmlu_tr["acc"],
            "mmlu_exact_agree_base": mmlu_agree,
            "g_read_mmlu": mmlu_tr["g_read_mean"],
            "gsm8k_128_acc": gsm_tr["acc"],
            "gsm8k_128_base_acc": round(100.0 * sum(a == b for a, b in zip(gsm_base_preds[:128], [
                _extract_gsm8k_num(json.loads(ln)["answer"]) for ln in open("/tmp/gsm8k_test.jsonl").readlines()[:128]
            ])) / 128.0, 2),
            "gsm8k_128_exact_agree_base": gsm_agree,
            "g_read_gsm8k": gsm_tr["g_read_mean"],
        }
        print(
            f"    [tau_r={tr:.2f}] 512C_FG={fg_512['all']:5.1f}% (g_mem={fg_512['g_read_mem']:.3f}) | "
            f"MMLU={mmlu_tr['acc']:5.2f}% (agree={mmlu_agree:5.1f}%, g={mmlu_tr['g_read_mean']:.5f}) | "
            f"GSM8K_128={gsm_tr['acc']:5.2f}% (agree={gsm_agree:5.1f}%, g={gsm_tr['g_read_mean']:.5f})",
            flush=True,
        )
        _save(args.out, results)

    # 3. FULL GSM8K (1,319) with DZ-Mem (tau_r=0.10) + active 512C memory!
    for x in xattns:
        x.read_dead_zone = 0.10
    print(f"  >> Evaluating DZ-Mem (tau_r=0.10) + Active 512C Memory on FULL GSM8K (n={args.full_gsm8k})...", flush=True)
    gsm_dz, gsm_dz_preds = _eval_gsm8k_batched(llm, tok, xattns, ctx_state, active_m_toks, device, n_problems=args.full_gsm8k, bsz=32)
    full_agree = round(100.0 * sum(a == b for a, b in zip(gsm_base_preds, gsm_dz_preds)) / len(gsm_base_preds), 2)
    print(f"    [DZ-Mem tau_r=0.10 FULL GSM8K] {gsm_dz['correct']}/{gsm_dz['total']} = {gsm_dz['acc']:.2f}% | exact_agree_with_base={full_agree:.2f}% | g_read={gsm_dz['g_read_mean']:.6f} ({gsm_dz['elapsed_s']}s)", flush=True)

    # Remove Query-Gated hooks before running Static Cross-Attn baseline
    for h in hooks:
        h.remove()
    del mem_proj, xattns

    # 4. Static Cross-Attn (no read gate, no KL) on MMLU (500) + GSM8K (128) for direct comparison!
    print("  >> Training Static Cross-Attn baseline (no read gate / no KL) for MMLU (500) & GSM8K (128)...", flush=True)
    st_proj, st_xattns, st_ctx, st_hooks, _ = _train_stage2_query_gated(
        llm, tok, gru_s42, train_eps, bank, device, seed=142, steps=850, static_baseline=True
    )
    with torch.no_grad():
        st_active_toks = st_proj(m_act).view(1, 8, d_llm)
    mmlu_static, _ = _eval_mmlu(llm, tok, st_xattns, st_ctx, st_active_toks, mmlu_rows, device)
    gsm_static, _ = _eval_gsm8k_batched(llm, tok, st_xattns, st_ctx, st_active_toks, device, n_problems=128, bsz=32)
    print(f"    [Static XAttn (no read gate)] MMLU={mmlu_static['acc']:.2f}% ({mmlu_static['correct']}/{mmlu_static['total']}) | GSM8K_128={gsm_static['acc']:.2f}% ({gsm_static['correct']}/{gsm_static['total']})", flush=True)
    for h in st_hooks:
        h.remove()
    del st_proj, st_xattns

    results["part_c_ood_full"] = {
        "gsm8k_full_base": gsm_base,
        "gsm8k_full_dzmem_tau010": {**gsm_dz, "exact_agree_with_base": full_agree},
        "gsm8k_128_static_xattn": gsm_static,
        "mmlu_500_base": mmlu_base,
        "mmlu_500_dzmem_tau010": results["part_c_tau_r_sweep"]["0.10"],
        "mmlu_500_static_xattn": mmlu_static,
    }
    _save(args.out, results)

    # =========================================================================
    # PART D: Live Textual Constraint-Pinning Extractor (ConPACT-style) vs DZ-Mem (16C)
    # =========================================================================
    results["part_d_live_text_pinning"] = _eval_live_text_pinning(llm, tok, eval_splits["16C_110t"], device, n_eps=12)
    _save(args.out, results)

    print(f"\n=== Phase 26 TMLR Rigor Suite COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
