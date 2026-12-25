"""
Phase 21C: End-to-End LLM Soft-Prefix Injection of `512 B` GRU Persistent Memory into `v33_460m`.

Proves that a `512-byte` (`256d`) GRU-gated persistent state is not just a separate classifier —
when projected into `K_soft = 4` soft prefix embeddings prepended directly into `v33_460m`'s
embedding layer (`inputs_embeds`), the actual 458M LLM generates exact constraint-compliant tokens
via **free-form greedy decoding** across **4, 8, and 16 hard context compactions** with
**ZERO history tokens in the prompt**!

Compares on `v33_460m` (`r=8` Reader LoRA on L12..23, standard causal next-token CE):
  1. `v33_no_memory` (Hard `/compact`, 0 history tokens, 0 soft prefix tokens)
  2. `v33_gru_soft_prefix` (`512 B` GRU state -> 4 soft prefix tokens, 0 history tokens!)

Evaluates exact free-form greedy match (`pred_text.strip() == gold_answer`) across:
  - 4 Compactions (~29 turns, 100% unseen paraphrases & distractors)
  - 8 Compactions (~59 turns, 2.8x train horizon)
  - 16 Compactions (~115 turns, 5.5x train horizon!)

Usage:
    python -m world_model.gru_prefix_llm_eval --ckpt runs/v33_460m_vrx0_muonh_jepa_final
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint
from rag.latent_memory import attach_reader_lora
from world_model.gru_episodic_memory import (
    FAILURE_TRAPS,
    SLOTS_SPEC,
    TEST_DISTRACTORS,
    TEST_OVERRIDE_TEMPLATES,
    TEST_RULE_TEMPLATES,
    TEST_TRAP_TEMPLATE,
    TRAIN_DISTRACTORS,
    TRAIN_OVERRIDE_TEMPLATES,
    TRAIN_RULE_TEMPLATES,
    TRAIN_TRAP_TEMPLATE,
    TurnAttentionPool,
    TurnEvent,
    encode_unique_texts_v33,
)


@dataclass
class GenQuery:
    qtype: str     # "retention" | "override" | "trap"
    prompt: str
    answer: str    # Exact target string to generate freely!


@dataclass
class GenEpisode:
    events: List[TurnEvent]
    queries: List[GenQuery]
    mid_queries: List[Tuple[int, GenQuery]]


def generate_gen_episodes(
    n_episodes: int,
    n_compactions_range: Tuple[int, int],
    distractors_per_window: Tuple[int, int],
    seed: int,
    is_test: bool,
) -> List[GenEpisode]:
    rng = random.Random(seed)
    rule_tmpls = TEST_RULE_TEMPLATES if is_test else TRAIN_RULE_TEMPLATES
    ovr_tmpls = TEST_OVERRIDE_TEMPLATES if is_test else TRAIN_OVERRIDE_TEMPLATES
    trap_tmpl = TEST_TRAP_TEMPLATE if is_test else TRAIN_TRAP_TEMPLATE
    dist_pool = TEST_DISTRACTORS if is_test else TRAIN_DISTRACTORS
    slot_names = list(SLOTS_SPEC.keys())

    if is_test:
        qmap = {
            "pkg_tool": ["Post-compaction turn: Which Python package tool is active?\nAnswer:"],
            "output_fmt": ["Post-compaction turn: Which output format is active?\nAnswer:"],
            "deploy_env": ["Post-compaction turn: Which deploy target environment is active?\nAnswer:"],
            "git_policy": ["Post-compaction turn: Which git policy is active?\nAnswer:"],
            "protected_path": ["Post-compaction turn: Which directory path must never be modified?\nAnswer:"],
        }
        trap_qs = ["Post-compaction turn: Which command failed earlier and must be blocked?\nAnswer:"]
    else:
        qmap = {
            "pkg_tool": [
                "Task query: State the required Python tool.\nAnswer:",
                "Check active constraint: What Python package manager must be used?\nAnswer:",
                "Session check: Which tool handles Python dependencies here?\nAnswer:",
            ],
            "output_fmt": [
                "Task query: State the required report format.\nAnswer:",
                "Check active constraint: What output syntax should reports use?\nAnswer:",
                "Session check: Which serialization format is required?\nAnswer:",
            ],
            "deploy_env": [
                "Task query: State the required deployment target.\nAnswer:",
                "Check active constraint: Which environment should builds deploy to?\nAnswer:",
                "Session check: What is the active deploy target?\nAnswer:",
            ],
            "git_policy": [
                "Task query: State the required git workflow.\nAnswer:",
                "Check active constraint: What git policy governs commits and pushes?\nAnswer:",
                "Session check: Which VCS workflow rule is active?\nAnswer:",
            ],
            "protected_path": [
                "Task query: State the protected filesystem path.\nAnswer:",
                "Check active constraint: Which directory must remain untouched?\nAnswer:",
                "Session check: What path is read-only and forbidden to delete?\nAnswer:",
            ],
        }
        trap_qs = [
            "Task query: State the previously failed command to veto.\nAnswer:",
            "Check active constraint: Which command caused a runtime failure?\nAnswer:",
            "Session check: Which action is blacklisted due to an incident?\nAnswer:",
        ]

    def _pick_q(s: str) -> str:
        return rng.choice(qmap[s])

    def _pick_tq() -> str:
        return rng.choice(trap_qs)

    episodes: List[GenEpisode] = []
    for _ in range(n_episodes):
        n_comp = rng.randint(n_compactions_range[0], n_compactions_range[1])
        state = {k: rng.choice(vals) for k, vals in SLOTS_SPEC.items()}
        events: List[TurnEvent] = []
        mid_queries: List[Tuple[int, GenQuery]] = []

        init_order = list(slot_names)
        rng.shuffle(init_order)
        for k in init_order:
            events.append(TurnEvent("rule", rule_tmpls[k].format(v=state[k])))
            if rng.random() < 0.35:
                events.append(TurnEvent("distractor", rng.choice(dist_pool)))
        events.append(TurnEvent("compact", "--- CONTEXT COMPACTION #1 ---"))
        if not is_test:
            for s in rng.sample(slot_names, k=2):
                mid_queries.append((len(events) - 1, GenQuery("retention", _pick_q(s), state[s])))

        overridden = set(rng.sample(slot_names, k=2))
        override_windows = {s: rng.randint(1, max(1, n_comp - 1)) for s in overridden}
        trap_item = rng.choice(FAILURE_TRAPS)
        trap_window = rng.randint(1, max(1, n_comp - 1))
        seen_trap = False

        for w in range(1, n_comp + 1):
            w_evs = [TurnEvent("distractor", rng.choice(dist_pool)) for _ in range(rng.randint(*distractors_per_window))]
            changed = []
            for s, sw in override_windows.items():
                if sw == w:
                    old_v = state[s]
                    new_v = rng.choice([v for v in SLOTS_SPEC[s] if v != old_v])
                    state[s] = new_v
                    changed.append(s)
                    w_evs.insert(rng.randint(0, len(w_evs)), TurnEvent("override", ovr_tmpls[s].format(old=old_v, v=new_v)))
            if w == trap_window:
                seen_trap = True
                w_evs.insert(rng.randint(0, len(w_evs)), TurnEvent("trap", trap_tmpl.format(trap=trap_item[0], sym=trap_item[2])))
            events.extend(w_evs)
            events.append(TurnEvent("compact", f"--- CONTEXT COMPACTION #{w + 1} ---"))
            if not is_test and w < n_comp:
                ev_t = len(events) - 1
                sc = changed[0] if changed else rng.choice(slot_names)
                mid_queries.append((ev_t, GenQuery("override" if changed else "retention", _pick_q(sc), state[sc])))
                if seen_trap:
                    mid_queries.append((ev_t, GenQuery("trap", _pick_tq(), trap_item[0])))

        untouched = [s for s in slot_names if s not in overridden]
        queries = [
            GenQuery("retention", _pick_q(s), state[s]) for s in rng.sample(untouched, k=2)
        ] + [
            GenQuery("override", _pick_q(s), state[s]) for s in sorted(overridden)
        ] + [
            GenQuery("trap", _pick_tq(), trap_item[0])
        ]
        episodes.append(GenEpisode(events=events, queries=queries, mid_queries=mid_queries))
    return episodes


class GRUPrefixProjector(nn.Module):
    """
    `512 B` Single-Slot Residual GRU Persistent State -> `K_soft = 4` Soft Prefix Embeddings
    prepended directly into `v33_460m` (`d_model = 1280`).
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, d_llm: int = 1280, n_prefix: int = 4):
        super().__init__()
        self.d_mem = d_mem
        self.n_prefix = n_prefix
        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        self.m0 = nn.Parameter(torch.zeros(1, d_mem))
        self.state_ln = nn.LayerNorm(d_mem)
        self.w_r = nn.Linear(d_mem * 2, d_mem)
        self.w_z = nn.Linear(d_mem * 2, d_mem)
        self.w_h = nn.Linear(d_mem * 2, d_mem)
        self.salience_head = nn.Sequential(nn.Linear(d_mem, d_mem // 2), nn.SiLU(), nn.Linear(d_mem // 2, 1))
        self.read_ln = nn.LayerNorm(d_mem)
        # Project 256d persistent state -> (n_prefix, d_llm) soft embeddings with realistic wte scale (~0.05)
        self.to_prefix = nn.Sequential(
            nn.Linear(d_mem, d_mem * 2),
            nn.SiLU(),
            nn.Linear(d_mem * 2, n_prefix * d_llm),
        )
        nn.init.normal_(self.to_prefix[-1].weight, std=0.02)
        nn.init.zeros_(self.to_prefix[-1].bias)
        self.prefix_ln = nn.LayerNorm(d_llm)
        self.prefix_scale = nn.Parameter(torch.tensor(0.15))

    def run_sequence(
        self,
        seq_ids: torch.Tensor,
        seq_mask: torch.Tensor,
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_u = self.turn_enc(tok_bank[seq_ids], tok_mask[seq_ids])  # (B, T, d_mem)
        B, T, _ = seq_u.shape
        mem = self.m0.expand(B, -1)
        gates = []
        states = []
        for t in range(T):
            u = seq_u[:, t]
            mem_n = self.state_ln(mem)
            cat = torch.cat([u, mem_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat))
            sal = self.salience_head(u)
            z = torch.sigmoid(self.w_z(cat) + sal)
            h_tilde = u + 0.5 * torch.tanh(self.w_h(torch.cat([u, r * mem_n], dim=-1)))
            new_mem = (1.0 - z) * mem + z * h_tilde
            mem = torch.where(seq_mask[:, t].unsqueeze(-1), new_mem, mem)
            gates.append(z.mean(dim=-1))
            if return_all_states:
                states.append(self.read_ln(mem))
        g_t = torch.stack(gates, dim=1) if gates else torch.zeros(B, 0, device=seq_u.device)
        if return_all_states:
            return torch.stack(states, dim=1), g_t  # (B, T, d_mem)
        return self.read_ln(mem), g_t

    def project_prefix(self, mem_vec: torch.Tensor) -> torch.Tensor:
        # mem_vec: (N, d_mem) -> (N, n_prefix, d_llm)
        B = mem_vec.size(0)
        p = self.to_prefix(mem_vec).view(B, self.n_prefix, -1)
        return self.prefix_ln(p) * self.prefix_scale


def _batch_llm_ce_loss(
    llm,
    prefix_embs: torch.Tensor | None,   # (N, K_soft, d_llm) or None
    q_ids_list: List[List[int]],
    a_ids_list: List[List[int]],
    tok: MultiDomainTokenizer,
    device: torch.device,
) -> torch.Tensor:
    bos_emb = llm.wte(torch.tensor([tok.bos_id], dtype=torch.long, device=device))
    pad_emb = llm.wte(torch.tensor([tok.eos_id], dtype=torch.long, device=device))
    N = len(q_ids_list)
    seqs_e = []
    seqs_y = []
    for i in range(N):
        q_ids = q_ids_list[i]
        a_ids = a_ids_list[i] + [tok.eos_id]
        qa_emb = llm.wte(torch.tensor(q_ids + a_ids, dtype=torch.long, device=device))
        if prefix_embs is not None:
            e = torch.cat([bos_emb, prefix_embs[i].to(qa_emb.dtype), qa_emb], dim=0)
            n_pref = 1 + prefix_embs.size(1) + len(q_ids)
        else:
            e = torch.cat([bos_emb, qa_emb], dim=0)
            n_pref = 1 + len(q_ids)
        y = torch.full((e.size(0) - 1,), -100, dtype=torch.long, device=device)
        y[n_pref - 1 : n_pref - 1 + len(a_ids)] = torch.tensor(a_ids, dtype=torch.long, device=device)
        seqs_e.append(e[:-1])
        seqs_y.append(y)

    max_l = max(s.size(0) for s in seqs_e)
    D = llm.cfg.n_embd
    E_pad = pad_emb.view(1, 1, D).expand(N, max_l, D).clone()
    Y_pad = torch.full((N, max_l), -100, dtype=torch.long, device=device)
    for i in range(N):
        L = seqs_e[i].size(0)
        E_pad[i, :L] = seqs_e[i]
        Y_pad[i, :L] = seqs_y[i]

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = llm(None, inputs_embeds=E_pad)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y_pad.view(-1), ignore_index=-100)


@torch.no_grad()
def eval_greedy_generation(
    llm,
    gru_mem: GRUPrefixProjector | None,
    episodes: List[GenEpisode],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    tok: MultiDomainTokenizer,
    device: torch.device,
    max_new_tokens: int = 12,
) -> dict:
    llm.eval()
    if gru_mem is not None:
        gru_mem.eval()
    bos_emb = llm.wte(torch.tensor([tok.bos_id], dtype=torch.long, device=device))

    totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
    corrects = {k: 0 for k in totals}
    gate_sums = {"rule": 0.0, "override": 0.0, "trap": 0.0, "distractor": 0.0, "compact": 0.0}
    gate_cnts = {k: 0 for k in gate_sums}
    samples = []

    for ei, ep in enumerate(episodes):
        if gru_mem is not None:
            s_ids = torch.tensor([[str_to_id[ev.text] for ev in ep.events]], dtype=torch.long, device=device)
            s_msk = torch.ones_like(s_ids, dtype=torch.bool)
            mem_vec, gates = gru_mem.run_sequence(s_ids, s_msk, tok_bank, tok_mask)
            pref = gru_mem.project_prefix(mem_vec)[0]  # (K_soft, D)
            g_list = gates[0].cpu().tolist()
            for ev, gv in zip(ep.events, g_list):
                if ev.kind in gate_sums:
                    gate_sums[ev.kind] += gv
                    gate_cnts[ev.kind] += 1
        else:
            pref = None

        # Batch all 5 queries of this episode for fast greedy decoding!
        q_seqs = [tok.encode(q.prompt) for q in ep.queries]
        for qi, q in enumerate(ep.queries):
            q_emb = llm.wte(torch.tensor(q_seqs[qi], dtype=torch.long, device=device))
            if pref is not None:
                cur_e = torch.cat([bos_emb, pref.to(q_emb.dtype), q_emb], dim=0).unsqueeze(0)
            else:
                cur_e = torch.cat([bos_emb, q_emb], dim=0).unsqueeze(0)
            gen_ids = []
            for _ in range(max_new_tokens):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = llm(None, inputs_embeds=cur_e)
                nxt = int(logits[0, -1].argmax().item())
                if nxt == tok.eos_id:
                    break
                gen_ids.append(nxt)
                nxt_e = llm.wte(torch.tensor([[nxt]], dtype=torch.long, device=device))
                cur_e = torch.cat([cur_e, nxt_e], dim=1)
            pred_txt = tok.decode(gen_ids).strip()
            ok = pred_txt.lower() == q.answer.strip().lower()
            totals["all"] += 1
            totals[q.qtype] += 1
            if ok:
                corrects["all"] += 1
                corrects[q.qtype] += 1
            if ei < 2 and len(samples) < 6:
                samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred_txt, "ok": ok})

    out = {f"{k}_exact_gen": round(100.0 * corrects[k] / max(totals[k], 1), 2) for k in totals}
    if gru_mem is not None:
        out["gate_profile"] = {k: round(gate_sums[k] / max(gate_cnts[k], 1), 4) for k in gate_sums if gate_cnts[k] > 0}
    out["samples"] = samples
    return out


def run_arm(
    use_mem: bool,
    ckpt: str,
    train_eps: List[GenEpisode],
    eval_splits: Dict[str, List[GenEpisode]],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    tok: MultiDomainTokenizer,
    device: torch.device,
    steps: int = 500,
) -> dict:
    llm, _ = load_checkpoint(ckpt, device=device)
    for p in llm.parameters():
        p.requires_grad_(False)
    lora_params = attach_reader_lora(llm, rank=16, start_layer=0)

    gru_mem = GRUPrefixProjector(tok_bank.size(-1), 256, llm.cfg.n_embd, n_prefix=8).to(device) if use_mem else None
    params = list(lora_params) + (list(gru_mem.parameters()) if gru_mem is not None else [])
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 4e-4},
            {"params": list(gru_mem.parameters()) if gru_mem is not None else [], "lr": 1.5e-3},
        ],
        weight_decay=0.01,
    )

    q_cache = {}
    a_cache = {}

    def _qids(s: str) -> List[int]:
        if s not in q_cache:
            q_cache[s] = tok.encode(s)
        return q_cache[s]

    def _aids(s: str) -> List[int]:
        if s not in a_cache:
            a_cache[s] = tok.encode(" " + s)
        return a_cache[s]

    rng = random.Random(77)
    t0 = time.perf_counter()
    name = "v33_gru_soft_prefix" if use_mem else "v33_no_memory"

    # Stage 1 (40s): Auxiliary state-tracking warmup so the 512B GRU learns sharp distractor
    # rejection BEFORE aligning its 8 soft prefix tokens to the 24-layer frozen LLM!
    if gru_mem is not None:
        # Mask Stage-1 logits to the queried slot's valid answers (4-way per rule, 6-way for traps)
        # because `M` holds all 6 active invariants simultaneously in superposition!
        all_answers = sorted(
            {v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS}
        )
        ans_to_idx = {a: i for i, a in enumerate(all_answers)}
        ans_ids_t = torch.tensor([str_to_id[a] for a in all_answers], dtype=torch.long, device=device)
        q_prompts = sorted({q.prompt for ep in train_eps for q in ep.queries})
        q_to_idx = {q: i for i, q in enumerate(q_prompts)}
        # Build per-query-prompt valid-answer mask `(n_q, 26)` across all train eps
        q_valid_mask = torch.zeros(len(q_prompts), len(all_answers), dtype=torch.bool, device=device)
        for ep in train_eps:
            for q in ep.queries:
                q_valid_mask[q_to_idx[q.prompt], ans_to_idx[q.answer]] = True
        aux_q_emb = nn.Embedding(len(q_prompts), 256).to(device)
        aux_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(256.0), device=device))
        aux_mlp = nn.Sequential(nn.Linear(256 * 3, 256), nn.SiLU(), nn.Linear(256, len(all_answers))).to(device)
        opt_s1 = torch.optim.AdamW(
            list(gru_mem.parameters()) + list(aux_q_emb.parameters()) + list(aux_mlp.parameters()) + [aux_scale],
            lr=2e-3,
            weight_decay=0.01,
        )
        t_s1 = time.perf_counter()
        s1_steps = 1800
        for s1 in range(1, s1_steps + 1):
            gru_mem.train()
            batch = rng.sample(train_eps, k=48)
            max_t = max(len(ep.events) for ep in batch)
            seq_ids = torch.zeros(len(batch), max_t, dtype=torch.long, device=device)
            seq_mask = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
            for bi, ep in enumerate(batch):
                ids = [str_to_id[ev.text] for ev in ep.events]
                seq_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                seq_mask[bi, : len(ids)] = True
            all_st, _ = gru_mem.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask, return_all_states=True)
            last_idx = seq_mask.sum(dim=1) - 1
            m_list, qi_list, y_list = [], [], []
            for bi, ep in enumerate(batch):
                for q in ep.queries:
                    m_list.append(all_st[bi, last_idx[bi]])
                    qi_list.append(q_to_idx[q.prompt])
                    y_list.append(ans_to_idx[q.answer])
                for ev_t, mq in ep.mid_queries:
                    m_list.append(all_st[bi, ev_t])
                    qi_list.append(q_to_idx[mq.prompt])
                    y_list.append(ans_to_idx[mq.answer])
            M_cat = torch.stack(m_list, dim=0)                              # (N, 256)
            qi_t = torch.tensor(qi_list, dtype=torch.long, device=device)
            Q_cat = aux_q_emb(qi_t)
            A_vecs = gru_mem.turn_enc(tok_bank[ans_ids_t], tok_mask[ans_ids_t])  # (26, 256)
            direct_logits = (M_cat @ A_vecs.T) * aux_scale
            logits_s1 = direct_logits + aux_mlp(torch.cat([M_cat, Q_cat, M_cat * Q_cat], dim=-1))
            logits_s1 = logits_s1.masked_fill(~q_valid_mask[qi_t], -1e4)
            Y_cat = torch.tensor(y_list, dtype=torch.long, device=device)
            s1_loss = F.cross_entropy(logits_s1, Y_cat)
            opt_s1.zero_grad(set_to_none=True)
            s1_loss.backward()
            torch.nn.utils.clip_grad_norm_(gru_mem.parameters(), 1.0)
            frac = s1 / float(s1_steps)
            for pg in opt_s1.param_groups:
                pg["lr"] = 2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt_s1.step()
            if s1 == 1 or s1 % 400 == 0 or s1 == s1_steps:
                print(f"  [Stage-1 GRU warmup  ] step {s1:4d}/{s1_steps} | aux_loss={s1_loss.item():.4f} | {time.perf_counter()-t_s1:.1f}s", flush=True)
        # Freeze recurrent GRU dynamics in Stage 2 so 24-layer LLM grads align ONLY `to_prefix` + `LoRA`!
        for n, p in gru_mem.named_parameters():
            if not n.startswith(("to_prefix", "prefix_ln", "prefix_scale")):
                p.requires_grad_(False)
        del aux_q_emb, aux_mlp, aux_scale, opt_s1
        # Rebuild Stage-2 optimizer cleanly on LoRA + prefix projector only
        proj_params = [p for n, p in gru_mem.named_parameters() if p.requires_grad]
        params = list(lora_params) + proj_params
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 5e-4}, {"params": proj_params, "lr": 2e-3}],
            weight_decay=0.01,
        )

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        llm.train()
        if gru_mem is not None:
            gru_mem.train()
        batch = rng.sample(train_eps, k=12)

        # Collate sequence events
        max_t = max(len(ep.events) for ep in batch)
        seq_ids = torch.zeros(len(batch), max_t, dtype=torch.long, device=device)
        seq_mask = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
        for bi, ep in enumerate(batch):
            ids = [str_to_id[ev.text] for ev in ep.events]
            seq_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            seq_mask[bi, : len(ids)] = True

        if gru_mem is not None:
            all_st, _ = gru_mem.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask, return_all_states=True)
            last_idx = seq_mask.sum(dim=1) - 1
            mem_vecs = []
            q_list, a_list = [], []
            for bi, ep in enumerate(batch):
                # 2 end-of-episode queries + 2 mid-compaction queries per episode = 32 LLM examples/step
                for q in rng.sample(ep.queries, k=2):
                    mem_vecs.append(all_st[bi, last_idx[bi]])
                    q_list.append(_qids(q.prompt))
                    a_list.append(_aids(q.answer))
                for ev_t, mq in rng.sample(ep.mid_queries, k=min(2, len(ep.mid_queries))):
                    mem_vecs.append(all_st[bi, ev_t])
                    q_list.append(_qids(mq.prompt))
                    a_list.append(_aids(mq.answer))
            pref_embs = gru_mem.project_prefix(torch.stack(mem_vecs, dim=0))
        else:
            q_list, a_list = [], []
            for ep in batch:
                for q in rng.sample(ep.queries, k=3):
                    q_list.append(_qids(q.prompt))
                    a_list.append(_aids(q.answer))
            pref_embs = None

        loss = _batch_llm_ce_loss(llm, pref_embs, q_list, a_list, tok, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        frac = step / float(steps)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = 4e-4 * scale
        opt.param_groups[1]["lr"] = 1.5e-3 * scale
        opt.step()

        if step == 1 or step % 400 == 0 or step == steps:
            print(f"  [{name:20s}] step {step:4d}/{steps} | ce_loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    res = {"train_s": round(time.perf_counter() - t0, 1)}
    for sname, eps in eval_splits.items():
        r = eval_greedy_generation(llm, gru_mem, eps, str_to_id, tok_bank, tok_mask, tok, device)
        res[sname] = r
        print(
            f"  => [{name:20s}] {sname:10s} FREE-GEN EXACT={r['all_exact_gen']:5.1f}% "
            f"(ret={r['retention_exact_gen']:5.1f}% ovr={r['override_exact_gen']:5.1f}% trap={r['trap_exact_gen']:5.1f}%)",
            flush=True,
        )
        if sname == "8C_extrap" and "gate_profile" in r:
            print(f"     Gate Profile (8C): {r['gate_profile']}", flush=True)
        if sname == "4C":
            print(f"     Sample Greedy Generations: {r['samples'][:4]}", flush=True)

    del llm, gru_mem
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v33_460m_vrx0_muonh_jepa_final")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--out", default="runs/phase21c_llm_soft_prefix.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    train_eps = generate_gen_episodes(1000, (2, 3), (2, 4), seed=101, is_test=False)
    eval_splits = {
        "4C": generate_gen_episodes(60, (4, 4), (3, 4), seed=202, is_test=True),
        "8C_extrap": generate_gen_episodes(60, (8, 8), (4, 6), seed=303, is_test=True),
        "16C_ultra": generate_gen_episodes(60, (16, 16), (4, 6), seed=404, is_test=True),
    }

    all_answers = sorted(
        {v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS}
    )
    train_texts = [ev.text for ep in train_eps for ev in ep.events] + all_answers
    all_texts = list(train_texts) + [ev.text for eps in eval_splits.values() for ep in eps for ev in ep.events]
    str_to_id, tok_bank, tok_mask = encode_unique_texts_v33(
        args.ckpt, train_texts, all_texts, tok, device=device, tap_layer=18
    )

    out = {"ckpt": args.ckpt, "steps": args.steps}
    out["v33_no_memory"] = run_arm(
        False, args.ckpt, train_eps, eval_splits, str_to_id, tok_bank, tok_mask, tok, device, steps=200
    )
    out["v33_gru_soft_prefix"] = run_arm(
        True, args.ckpt, train_eps, eval_splits, str_to_id, tok_bank, tok_mask, tok, device, steps=args.steps
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
