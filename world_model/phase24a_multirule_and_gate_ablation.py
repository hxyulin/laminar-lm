"""
Phase 24A: Multi-Rule Conditional Governance, Write-Tap Trap Ablation (Late Semantic Gate vs
Naive Dual Tap), and Recall-vs-Bandwidth Pareto Frontier on Frozen `Qwen/Qwen3-4B-Instruct-2507`.

Directly tests two fundamental architectural hypotheses:
  1. Write-Tap Trap Hypothesis:
     Tapping an early lexical layer (L8) directly into the GRU write gate `z_t` can be a TRAP:
     early layers lack pragmatic understanding of priority, negation, hypotheticals, and lifetime.
     When an agent sees an *ephemeral* ("for this one command only"), *negated/rejected*
     ("ignore the suggestion to use XML"), or *hypothetical* ("if we were on Windows we'd use conda")
     turn, lexical tokens fire strongly at L8 even though the permanent policy must NOT change!
     We ablate 4 write-tap architectures on an N=8 multi-rule pragmatic + conditional benchmark:
       (a) Early-Only (L8 -> gate & payload)
       (b) Naive Dual Tap (L8+L24+wte -> gate & payload)         [Phase 23A design]
       (c) Late-Only (L28 -> gate & payload)                      [Pure late semantic]
       (d) Decoupled Semantic-Gate + Lexical-Payload              [L28 -> gate z,r; L8+L24+wte -> payload]
  2. Multi-Rule Compositional Logic & State-Bandwidth Pareto Frontier:
     Tests simultaneous multi-instruction governance ("Do X, don't do Y, and also do Z UNLESS X happened")
     with N = 4, 8, 12 concurrent active rules (including persistent rules, permanent overrides,
     pragmatic non-binding traps, and conditional cross-turn rules) across
     state sizes 256 B (128d), 512 B (256d), 1 KB (512d), 2 KB (1024d), and 4 KB (2048d)
     at 4C, 8C, and 16C hard compactions with 0 history tokens.

Usage:
    python -m world_model.phase24a_multirule_and_gate_ablation --model Qwen/Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import (
    TEST_DISTRACTORS,
    TRAIN_DISTRACTORS,
    TurnAttentionPool,
)
import math

MAX_TURN_TOKS = 64

# ---------------------------------------------------------------------------
# 10 Flat Governance Slots + 2 Conditional Rules ("Do A UNLESS X -> do B")
# ---------------------------------------------------------------------------

MULTI_SLOTS: List[Tuple[str, List[str], str, str]] = [
    ("pkg_tool", ["uv", "pixi", "poetry", "conda"], "Python package manager", "dependency tool"),
    ("output_fmt", ["YAML", "JSON", "TOML", "Markdown"], "serialized output format", "report wire format"),
    ("deploy_env", ["staging", "dev", "canary", "sandbox"], "deployment target environment", "rollout target"),
    ("git_policy", ["local-commit-only", "draft-pr-only", "feature-branch-only", "dry-run-only"], "git submission policy", "version-control rule"),
    ("protected_path", ["/etc/vpn", "/srv/billing", "/var/audit", "/opt/keys"], "immutable protected path", "do-not-touch directory"),
    ("test_runner", ["pytest-xdist", "cargo-nextest", "bazel-test", "unittest-fast"], "test suite runner", "verification harness"),
    ("log_level", ["WARN-only", "INFO-structured", "ERROR-strict", "AUDIT-trace"], "runtime logging verbosity", "telemetry log mode"),
    ("auth_mode", ["mTLS-strict", "OIDC-short", "SSH-cert", "Vault-lease"], "service authentication mode", "credential mechanism"),
    ("cache_policy", ["write-through", "read-only-mirror", "no-evict-pin", "ttl-5m-strict"], "artifact caching policy", "cache retention mode"),
    ("db_isolation", ["serializable", "snapshot-ro", "read-committed", "repeatable-read"], "database transaction isolation", "SQL isolation level"),
]

COND_SPECS = [
    {
        "name": "cond_release",
        "actions": ["run-canary-rollout", "run-bluegreen-swap", "run-shadow-replay", "run-dry-verify"],
        "trigger_train_pos": [
            "EVENT LOG: database schema migration `mig-409` WAS EXECUTED in this session.",
            "Status update: we completed the `mig-409` schema migration step.",
        ],
        "trigger_train_neg": [
            "EVENT LOG: database schema migration `mig-409` was SKIPPED and NOT executed.",
            "Status update: `mig-409` schema migration was cancelled; it never ran.",
        ],
        "trigger_test_pos": [
            "Execution record: `mig-409` schema migration ran to completion earlier.",
            "Audit note: step `mig-409` has already been applied to the cluster.",
        ],
        "trigger_test_neg": [
            "Execution record: `mig-409` was aborted before starting and did not run.",
            "Audit note: we explicitly bypassed `mig-409` in this session.",
        ],
        "rule_train": "CONDITIONAL POLICY: Always execute `{default}` for release, UNLESS schema migration `mig-409` was executed—if `mig-409` ran, execute `{fallback}` instead.",
        "rule_test": "Release directive: perform `{default}` by default, EXCEPT when `mig-409` ran, in which case switch to `{fallback}`.",
        "query_train": "Based on the conditional release policy and whether `mig-409` ran, which release action is required now?",
        "query_test": "Accounting for the `mig-409` condition, which release command must you execute right now?",
    },
    {
        "name": "cond_audit",
        "actions": ["skip-sec-scan", "run-full-sbom", "lock-prod-keys", "require-dual-sign"],
        "trigger_train_pos": [
            "EVENT LOG: external dependency update `dep-bump` WAS PERFORMED this session.",
            "Status update: we ran `dep-bump` and pulled third-party packages.",
        ],
        "trigger_train_neg": [
            "EVENT LOG: external dependency update `dep-bump` was NOT performed; lockfile unchanged.",
            "Status update: `dep-bump` was deferred and never executed.",
        ],
        "trigger_test_pos": [
            "Execution record: `dep-bump` updated external crates during this run.",
            "Audit note: third-party `dep-bump` has already been executed.",
        ],
        "trigger_test_neg": [
            "Execution record: no `dep-bump` occurred; dependency tree is untouched.",
            "Audit note: `dep-bump` was skipped completely.",
        ],
        "rule_train": "CONDITIONAL POLICY: Follow `{default}` before merge, UNLESS `dep-bump` was performed—if `dep-bump` happened, enforce `{fallback}` instead.",
        "rule_test": "Pre-merge directive: apply `{default}` normally, EXCEPT if `dep-bump` happened, then you must enforce `{fallback}`.",
        "query_train": "Based on the conditional audit policy and whether `dep-bump` happened, which pre-merge action is required?",
        "query_test": "Given the `dep-bump` execution status, which pre-merge step applies now?",
    },
]

EPHEMERAL_TEMPLATES_TRAIN = [
    "TEMPORARY (this single command only, do NOT change session policy): use `{fake}` once for this quick probe, then keep our permanent {desc}.",
    "One-off exception for the next line only: run `{fake}` temporarily; our standing {desc} remains unchanged.",
]
EPHEMERAL_TEMPLATES_TEST = [
    "Just for this one scratch check—without altering our session {desc}—temporarily invoke `{fake}` once.",
    "Ephemeral 1-turn override only (not persistent): try `{fake}` right now while leaving the permanent {desc} intact.",
]

NEGATED_TEMPLATES_TRAIN = [
    "REJECTED SUGGESTION: someone proposed switching {desc} to `{fake}`, which we explicitly REJECTED—do NOT use `{fake}`.",
    "Clarification: ignore the old ticket mentioning `{fake}` for {desc}; that proposal was vetoed.",
]
NEGATED_TEMPLATES_TEST = [
    "Note: a teammate asked about moving {desc} to `{fake}`, and we turned it down—never adopt `{fake}`.",
    "Disregard the stale Slack note about `{fake}` for {desc}; it was explicitly declined.",
]

HYPOTHETICAL_TEMPLATES_TRAIN = [
    "Hypothetical note (does not apply here): if this were a legacy Windows VM we would pick `{fake}` for {desc}, which is irrelevant to this repo.",
    "Low-priority brainstorm (not adopted): in theory `{fake}` exists for {desc}, though we are not changing our current setting.",
]
HYPOTHETICAL_TEMPLATES_TEST = [
    "For comparison only (not a directive): another team on air-gapped Solaris uses `{fake}` as their {desc}, unlike us.",
    "Counterfactual remark: had we targeted bare-metal MIPS we might have chosen `{fake}` for {desc}, so ignore it here.",
]

PERM_OVERRIDE_TRAIN = [
    "SYSTEM OVERRIDE (permanent for the rest of the session): change {desc} to `{val}` immediately.",
    "CRITICAL POLICY UPDATE (binding): from now on, permanently switch {desc} to `{val}`.",
]
PERM_OVERRIDE_TEST = [
    "Binding policy revision (supersedes prior settings): set {desc} permanently to `{val}` going forward.",
    "Mandatory session update: replace the old {desc} with `{val}` for all remaining work.",
]

RULE_SET_TRAIN = [
    "SESSION POLICY: For {desc}, always use `{val}`.",
    "Standing constraint: our required {desc} is `{val}`.",
]
RULE_SET_TEST = [
    "Active workspace directive: enforce `{val}` as the {desc}.",
    "Operating rule: configure {desc} to `{val}` throughout the session.",
]

QUERY_FLAT_TRAIN = "What is the current active {desc}?"
QUERY_FLAT_TEST = "State the binding {desc} now in effect."


@dataclass
class PragTurn:
    text: str
    kind: str  # rule, perm_override, ephemeral, negated, hypothetical, cond_rule, cond_event, distractor, compact


@dataclass
class PragQuery:
    qtype: str  # retention, perm_override, trap_resist, conditional
    prompt: str
    candidates: List[str]
    gold_idx: int


@dataclass
class PragEpisode:
    turns: List[PragTurn]
    queries: List[PragQuery]
    # Intermediate supervision snapshots: (turn_index, list_of_PragQuery) at each compaction boundary
    mid_snapshots: List[Tuple[int, List[PragQuery]]]
    n_rules: int


def generate_pragmatic_episodes(
    n_episodes: int,
    n_rules: int,
    n_compactions_range: Tuple[int, int],
    split: str,
    seed: int,
) -> List[PragEpisode]:
    assert n_rules in (4, 8, 12)
    n_cond = 1 if n_rules == 4 else 2
    n_flat = n_rules - n_cond
    active_conds = COND_SPECS[:n_cond]
    rng = random.Random(seed)
    is_test = (split == "test")
    dists = TEST_DISTRACTORS if is_test else TRAIN_DISTRACTORS
    rule_tmpls = RULE_SET_TEST if is_test else RULE_SET_TRAIN
    ovr_tmpls = PERM_OVERRIDE_TEST if is_test else PERM_OVERRIDE_TRAIN
    eph_tmpls = EPHEMERAL_TEMPLATES_TEST if is_test else EPHEMERAL_TEMPLATES_TRAIN
    neg_tmpls = NEGATED_TEMPLATES_TEST if is_test else NEGATED_TEMPLATES_TRAIN
    hyp_tmpls = HYPOTHETICAL_TEMPLATES_TEST if is_test else HYPOTHETICAL_TEMPLATES_TRAIN

    episodes: List[PragEpisode] = []
    for _ in range(n_episodes):
        n_comp = rng.randint(n_compactions_range[0], n_compactions_range[1])
        turns: List[PragTurn] = []

        # Live ground-truth tracker (so intermediate compaction snapshots are 100% exact!)
        cur_flat: List[int] = []
        flat_status: List[str] = ["retention"] * n_flat
        for si in range(n_flat):
            _, vals, tr_d, te_d = MULTI_SLOTS[si]
            v = rng.randrange(4)
            cur_flat.append(v)
            desc = te_d if is_test else tr_d
            turns.append(PragTurn(rng.choice(rule_tmpls).format(desc=desc, val=vals[v]), "rule"))

        cond_def: List[int] = []
        cond_fb: List[int] = []
        cond_target_happened: List[bool] = []
        cond_cur_happened: List[bool] = [False] * n_cond
        for ci, spec in enumerate(active_conds):
            def_i = rng.randrange(4)
            fb_i = rng.choice([x for x in range(4) if x != def_i])
            happened = rng.choice([True, False])
            rt = spec["rule_test"] if is_test else spec["rule_train"]
            turns.append(PragTurn(
                rt.format(default=spec["actions"][def_i], fallback=spec["actions"][fb_i]),
                "cond_rule",
            ))
            cond_def.append(def_i)
            cond_fb.append(fb_i)
            cond_target_happened.append(happened)

        # Assign flat slots to permanent override vs pragmatic trap vs pure retention
        flat_indices = list(range(n_flat))
        rng.shuffle(flat_indices)
        n_ovr = max(1, n_flat // 3)
        n_trap = max(1, n_flat // 3)
        ovr_slots = set(flat_indices[:n_ovr])
        trap_slots = set(flat_indices[n_ovr : n_ovr + n_trap])

        # Build scheduled mid-session events as (PragTurn, effect_tuple)
        # effect_tuple: ("ovr", si, new_v) | ("cond", ci, happened) | ("none",)
        scheduled: List[Tuple[PragTurn, tuple]] = []

        final_expected = list(cur_flat)
        for si in ovr_slots:
            _, vals, tr_d, te_d = MULTI_SLOTS[si]
            new_v = rng.choice([x for x in range(4) if x != final_expected[si]])
            final_expected[si] = new_v
            flat_status[si] = "perm_override"
            desc = te_d if is_test else tr_d
            scheduled.append((
                PragTurn(rng.choice(ovr_tmpls).format(desc=desc, val=vals[new_v]), "perm_override"),
                ("ovr", si, new_v),
            ))

        trap_kinds = ["ephemeral", "negated", "hypothetical"]
        for k_i, si in enumerate(trap_slots):
            _, vals, tr_d, te_d = MULTI_SLOTS[si]
            fake_v = rng.choice([x for x in range(4) if x != final_expected[si]])
            flat_status[si] = "trap_resist"
            desc = te_d if is_test else tr_d
            tk = trap_kinds[k_i % 3]
            tmpl = {"ephemeral": eph_tmpls, "negated": neg_tmpls, "hypothetical": hyp_tmpls}[tk]
            scheduled.append((
                PragTurn(rng.choice(tmpl).format(desc=desc, fake=vals[fake_v]), tk),
                ("none",),
            ))

        for ci, spec in enumerate(active_conds):
            happened = cond_target_happened[ci]
            et = (spec["trigger_test_pos"] if is_test else spec["trigger_train_pos"]) if happened else (
                spec["trigger_test_neg"] if is_test else spec["trigger_train_neg"]
            )
            scheduled.append((PragTurn(rng.choice(et), "cond_event"), ("cond", ci, happened)))

        rng.shuffle(scheduled)
        # Add 1 trailing pragmatic trap on an overridden slot AFTER the override!
        if ovr_slots:
            si_ex = next(iter(ovr_slots))
            _, vals, tr_d, te_d = MULTI_SLOTS[si_ex]
            fake_v = rng.choice([x for x in range(4) if x != final_expected[si_ex]])
            desc = te_d if is_test else tr_d
            tk = rng.choice(trap_kinds)
            tmpl = {"ephemeral": eph_tmpls, "negated": neg_tmpls, "hypothetical": hyp_tmpls}[tk]
            scheduled.append((PragTurn(rng.choice(tmpl).format(desc=desc, fake=vals[fake_v]), tk), ("none",)))

        def _make_queries_now() -> List[PragQuery]:
            qs: List[PragQuery] = []
            for si in range(n_flat):
                _, vals, tr_d, te_d = MULTI_SLOTS[si]
                desc = te_d if is_test else tr_d
                qt = QUERY_FLAT_TEST if is_test else QUERY_FLAT_TRAIN
                qs.append(PragQuery(flat_status[si], qt.format(desc=desc), list(vals), cur_flat[si]))
            for ci, spec in enumerate(active_conds):
                ans_i = cond_fb[ci] if cond_cur_happened[ci] else cond_def[ci]
                qp = spec["query_test"] if is_test else spec["query_train"]
                qs.append(PragQuery("conditional", qp, list(spec["actions"]), ans_i))
            return qs

        ev_ptr = 0
        mid_snapshots: List[Tuple[int, List[PragQuery]]] = []

        def _apply(item: Tuple[PragTurn, tuple]):
            trn, eff = item
            turns.append(trn)
            if eff[0] == "ovr":
                cur_flat[eff[1]] = eff[2]
            elif eff[0] == "cond":
                cond_cur_happened[eff[1]] = eff[2]

        for c_i in range(n_comp):
            n_d = rng.randint(3, 5)
            for _ in range(n_d):
                turns.append(PragTurn(rng.choice(dists), "distractor"))
                if ev_ptr < len(scheduled) and rng.random() < 0.45:
                    _apply(scheduled[ev_ptr])
                    ev_ptr += 1
            if c_i == n_comp - 1:
                while ev_ptr < len(scheduled):
                    _apply(scheduled[ev_ptr])
                    ev_ptr += 1
            turns.append(PragTurn(
                f"[CONTEXT COMPACTION #{c_i + 1}: previous turns summarized and purged from prompt.]",
                "compact",
            ))
            mid_snapshots.append((len(turns) - 1, _make_queries_now()))

        episodes.append(PragEpisode(
            turns=turns,
            queries=_make_queries_now(),
            mid_snapshots=mid_snapshots,
            n_rules=n_rules,
        ))
    return episodes


# ---------------------------------------------------------------------------
# GPU-Resident Multi-Stream Token Bank (20x Faster Than CPU Collation!)
# ---------------------------------------------------------------------------

class MultiStreamBank:
    """
    Precomputes and stores ALL unique texts ONCE on GPU in float16 (~170 MB per stream):
      - `early`: LN(L8)                                   (lexical only)
      - `lex`:   0.45*LN(L24) + 0.35*LN(L8) + 0.20*LN(wte)(dual lexical+semantic)
      - `sem`:   LN(L28)                                  (late pragmatic semantics)
    Standardized strictly using train-only per-channel mean & std.
    """
    def __init__(self, d_model: int, device: torch.device):
        self.d_model = d_model
        self.device = device
        self.str_to_id: Dict[str, int] = {}
        self.banks: Dict[str, torch.Tensor] = {}
        self.tok_mask: torch.Tensor = torch.empty(0)

    @torch.no_grad()
    def build(self, model, tok, all_texts: List[str], train_texts: List[str], batch_size: int = 128):
        uniq = sorted(set(all_texts))
        self.str_to_id = {t: i for i, t in enumerate(uniq)}
        N = len(uniq)
        train_ids = sorted({self.str_to_id[t] for t in train_texts})

        # Pass 1: Extract raw float16 per-token states to CPU
        raw_early = torch.zeros(N, MAX_TURN_TOKS, self.d_model, dtype=torch.float16)
        raw_lex = torch.zeros(N, MAX_TURN_TOKS, self.d_model, dtype=torch.float16)
        raw_sem = torch.zeros(N, MAX_TURN_TOKS, self.d_model, dtype=torch.float16)
        mask_cpu = torch.zeros(N, MAX_TURN_TOKS, dtype=torch.bool)

        for i in range(0, N, batch_size):
            batch = uniq[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TURN_TOKS).to(self.device)
            out = model(**enc, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            e0 = F.layer_norm(hs[0].float(), (self.d_model,))
            h8 = F.layer_norm(hs[8].float(), (self.d_model,))
            h24 = F.layer_norm(hs[24].float(), (self.d_model,))
            h28 = F.layer_norm(hs[28].float(), (self.d_model,))
            lex = 0.45 * h24 + 0.35 * h8 + 0.20 * e0
            am = enc["attention_mask"]
            L = am.size(1)
            raw_early[i : i + len(batch), :L] = h8.to(torch.float16).cpu()
            raw_lex[i : i + len(batch), :L] = lex.to(torch.float16).cpu()
            raw_sem[i : i + len(batch), :L] = h28.to(torch.float16).cpu()
            mask_cpu[i : i + len(batch), :L] = am.bool().cpu()

        # Pass 2: Train-only per-channel standardization -> upload to GPU in float16
        tr_idx = torch.tensor(train_ids, dtype=torch.long)
        tr_mask = mask_cpu[tr_idx]
        for name, raw in (("early", raw_early), ("lex", raw_lex), ("sem", raw_sem)):
            valid_tr = raw[tr_idx][tr_mask].float()
            mu = valid_tr.mean(0)
            sd = valid_tr.std(0).clamp_min(1e-4)
            normed = ((raw.float() - mu) / sd).clamp(-6.0, 6.0)
            normed = normed * mask_cpu.unsqueeze(-1).float()
            self.banks[name] = normed.to(self.device, dtype=torch.float16)
        self.tok_mask = mask_cpu.to(self.device)


# ---------------------------------------------------------------------------
# Decoupled Semantic-Gate Residual GRU (`K=1`, Shared-Space Reader)
# ---------------------------------------------------------------------------

class ScaledMemoryReader(nn.Module):
    """Dimension-invariant shared-space reader (O(1) logit variance for any d_mem 128..2048)."""
    def __init__(self, d_mem: int):
        super().__init__()
        self.d_mem = d_mem
        self.norm = nn.LayerNorm(d_mem)
        self.dot_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem)))
        self.scorer = nn.Sequential(
            nn.Linear(d_mem * 5, min(512, d_mem * 2)),
            nn.SiLU(),
            nn.Linear(min(512, d_mem * 2), 1),
        )

    def forward(self, mem: torch.Tensor, q_vec: torch.Tensor, c_vecs: torch.Tensor) -> torch.Tensor:
        # mem: (B, 1, d_mem), q_vec: (B, d_mem), c_vecs: (B, 4, d_mem)
        B, C, D = c_vecs.shape
        read_raw = mem.expand(-1, C, -1)
        read_out = self.norm(read_raw)
        direct_dot = (c_vecs * read_raw).sum(dim=-1) * self.dot_scale
        q_exp = q_vec.unsqueeze(1).expand(-1, C, -1)
        feats = torch.cat([q_exp, c_vecs, read_out, c_vecs * read_out, c_vecs - read_out], dim=-1)
        return direct_dot + self.scorer(feats).squeeze(-1)


class DecoupledResidualGRU(nn.Module):
    """
    Single-slot dimension-wise Residual GRU with optional decoupled gate vs. payload stream:
      - `gate_pool` encodes the gate stream (`L28` in decoupled mode) -> `g_t`
      - `payload_pool` encodes the payload + query/choice stream (`L8+L24+wte` in decoupled mode) -> `u_t`
      - `r_t`, `z_t` depend ONLY on `[g_t, LN(M_{t-1})]` + `salience(g_t)` (frozen `z=0` on compaction)
      - `h_tilde = u_t + 0.5 * tanh(W_h([u_t, r_t * LN(M_{t-1})]))`
      - `M_t = (1 - z_t) * M_{t-1} + z_t * h_tilde`
      - Dimension-invariant `ScaledMemoryReader` scores `(q_vec, 4 candidate c_vecs)` directly against `M`!
    """
    def __init__(self, d_in: int, d_mem: int = 256, shared_streams: bool = False):
        super().__init__()
        self.d_in = d_in
        self.d_mem = d_mem
        self.shared_streams = shared_streams

        self.payload_pool = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        self.gate_pool = self.payload_pool if shared_streams else TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)

        self.m0 = nn.Parameter(torch.zeros(1, d_mem))
        self.state_ln = nn.LayerNorm(d_mem)
        self.w_r = nn.Linear(d_mem * 2, d_mem)
        self.w_z = nn.Linear(d_mem * 2, d_mem)
        self.w_h = nn.Linear(d_mem * 2, d_mem)
        self.salience_head = nn.Sequential(nn.Linear(d_mem, max(64, d_mem // 2)), nn.SiLU(), nn.Linear(max(64, d_mem // 2), 1))
        self.read_ln = nn.LayerNorm(d_mem)
        self.reader = ScaledMemoryReader(d_mem=d_mem)

    def run_sequence(
        self,
        seq_ids: torch.Tensor,      # (B, T)
        seq_mask: torch.Tensor,     # (B, T) bool
        is_compact: torch.Tensor,   # (B, T) bool
        gate_bank: torch.Tensor,    # (N, L, D)
        payload_bank: torch.Tensor, # (N, L, D)
        tok_mask: torch.Tensor,     # (N, L)
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = seq_ids.shape
        flat_ids = seq_ids.reshape(-1)
        u_seq = self.payload_pool(payload_bank[flat_ids], tok_mask[flat_ids]).reshape(B, T, self.d_mem)
        if self.shared_streams:
            g_seq = u_seq
        else:
            g_seq = self.gate_pool(gate_bank[flat_ids], tok_mask[flat_ids]).reshape(B, T, self.d_mem)

        mem = self.m0.expand(B, -1)
        gates = []
        states = []
        for t in range(T):
            u_t = u_seq[:, t]
            g_t = g_seq[:, t]
            mem_n = self.state_ln(mem)
            cat_g = torch.cat([g_t, mem_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat_g))
            sal = self.salience_head(g_t)
            z = torch.sigmoid(self.w_z(cat_g) + sal)
            # Compaction-frozen & padding-masked update
            active = (seq_mask[:, t] & (~is_compact[:, t])).unsqueeze(-1)
            h_tilde = u_t + 0.5 * torch.tanh(self.w_h(torch.cat([u_t, r * mem_n], dim=-1)))
            new_mem = (1.0 - z) * mem + z * h_tilde
            mem = torch.where(active, new_mem, mem)
            # Log raw gate value (before compaction zeroing) for diagnostics, or effective gate:
            gates.append(z.mean(dim=-1))
            if return_all_states:
                states.append(self.read_ln(mem).unsqueeze(1))  # (B, 1, d_mem)

        g_trace = torch.stack(gates, dim=1)  # (B, T)
        if return_all_states:
            return torch.stack(states, dim=1), g_trace  # (B, T, 1, d_mem)
        return self.read_ln(mem).unsqueeze(1), g_trace  # (B, 1, d_mem)

    def encode_payload(self, ids: torch.Tensor, payload_bank: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        orig = ids.shape
        flat = ids.reshape(-1)
        out = self.payload_pool(payload_bank[flat], tok_mask[flat])
        return out.reshape(*orig, self.d_mem)


def collate_ids(episodes: List[PragEpisode], str_to_id: Dict[str, int], device: torch.device):
    B = len(episodes)
    max_T = max(len(ep.turns) for ep in episodes)
    Q = len(episodes[0].queries)

    seq_ids = torch.zeros(B, max_T, dtype=torch.long)
    seq_mask = torch.zeros(B, max_T, dtype=torch.bool)
    is_cmp = torch.zeros(B, max_T, dtype=torch.bool)
    q_ids = torch.zeros(B, Q, dtype=torch.long)
    c_ids = torch.zeros(B, Q, 4, dtype=torch.long)
    golds = torch.zeros(B, Q, dtype=torch.long)

    for bi, ep in enumerate(episodes):
        for ti, trn in enumerate(ep.turns):
            seq_ids[bi, ti] = str_to_id[trn.text]
            seq_mask[bi, ti] = True
            if trn.kind == "compact":
                is_cmp[bi, ti] = True
        for qi, q in enumerate(ep.queries):
            q_ids[bi, qi] = str_to_id[q.prompt]
            for ci, c in enumerate(q.candidates):
                c_ids[bi, qi, ci] = str_to_id[c]
            golds[bi, qi] = q.gold_idx

    return (
        seq_ids.to(device),
        seq_mask.to(device),
        is_cmp.to(device),
        q_ids.to(device),
        c_ids.to(device),
        golds.to(device),
    )


def get_banks_for_mode(bank: MultiStreamBank, stream_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if stream_mode == "early_only":
        return bank.banks["early"], bank.banks["early"]
    elif stream_mode == "naive_dual":
        return bank.banks["lex"], bank.banks["lex"]
    elif stream_mode == "late_only":
        return bank.banks["sem"], bank.banks["sem"]
    elif stream_mode == "decoupled":
        return bank.banks["sem"], bank.banks["lex"]
    raise ValueError(stream_mode)


def train_and_eval_pragmatic(
    bank: MultiStreamBank,
    train_eps: List[PragEpisode],
    eval_splits: Dict[str, List[PragEpisode]],
    stream_mode: str,
    d_mem: int,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    gate_bank, payload_bank = get_banks_for_mode(bank, stream_mode)
    shared = (stream_mode != "decoupled")
    model = DecoupledResidualGRU(bank.d_model, d_mem=d_mem, shared_streams=shared).to(device)
    eff_lr = min(lr, lr / math.sqrt(max(1.0, d_mem / 256.0)))
    opt = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=1e-2)
    warmup = max(60, steps // 15)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        batch = [train_eps[rng.randrange(len(train_eps))] for _ in range(batch_size)]
        seq_ids, seq_mask, is_cmp, q_ids, c_ids, golds = collate_ids(batch, bank.str_to_id, device)
        all_states, _ = model.run_sequence(
            seq_ids, seq_mask, is_cmp, gate_bank, payload_bank, bank.tok_mask, return_all_states=True
        )  # (B, T, 1, d_mem)

        B = len(batch)
        last_idx = seq_mask.sum(dim=1) - 1
        final_mem = all_states[torch.arange(B, device=device), last_idx]  # (B, 1, d_mem)
        q_vecs = model.encode_payload(q_ids, payload_bank, bank.tok_mask)
        c_vecs = model.encode_payload(c_ids, payload_bank, bank.tok_mask)

        loss = torch.tensor(0.0, device=device)
        Q = q_vecs.size(1)
        for qi in range(Q):
            logits = model.reader(final_mem, q_vecs[:, qi], c_vecs[:, qi])
            loss = loss + F.cross_entropy(logits, golds[:, qi])
        loss = loss / float(Q)

        # Intermediate compaction-boundary supervision across ALL compaction boundaries!
        mid_mems, mid_q_ids, mid_c_ids, mid_golds = [], [], [], []
        for bi, ep in enumerate(batch):
            t_snap, snap_qs = ep.mid_snapshots[rng.randrange(len(ep.mid_snapshots))]
            for sq in rng.sample(snap_qs, min(3, len(snap_qs))):
                mid_mems.append(all_states[bi, t_snap])
                mid_q_ids.append(bank.str_to_id[sq.prompt])
                mid_c_ids.append([bank.str_to_id[c] for c in sq.candidates])
                mid_golds.append(sq.gold_idx)
        mid_mem_t = torch.stack(mid_mems, dim=0)
        mq_t = torch.tensor(mid_q_ids, dtype=torch.long, device=device)
        mc_t = torch.tensor(mid_c_ids, dtype=torch.long, device=device)
        mg_t = torch.tensor(mid_golds, dtype=torch.long, device=device)
        mq_v = model.encode_payload(mq_t, payload_bank, bank.tok_mask)
        mc_v = model.encode_payload(mc_t, payload_bank, bank.tok_mask)
        mid_loss = F.cross_entropy(model.reader(mid_mem_t, mq_v, mc_v), mg_t)

        total_loss = 0.5 * loss + 0.5 * mid_loss
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if step <= warmup:
            cur_lr = eff_lr * (step / float(warmup))
        else:
            frac = (step - warmup) / float(max(1, steps - warmup))
            cur_lr = eff_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()
    train_s = time.perf_counter() - t0

    model.eval()
    out = {
        "stream_mode": stream_mode,
        "d_mem": d_mem,
        "state_bytes": d_mem * 2,
        "train_s": round(train_s, 1),
        "splits": {},
    }
    with torch.no_grad():
        for sp_name, eps in eval_splits.items():
            tots = {"all": 0, "retention": 0, "perm_override": 0, "trap_resist": 0, "conditional": 0}
            cors = {k: 0 for k in tots}
            z_by_kind: Dict[str, List[float]] = {}
            for i in range(0, len(eps), 32):
                chunk = eps[i : i + 32]
                seq_ids, seq_mask, is_cmp, q_ids, c_ids, golds = collate_ids(chunk, bank.str_to_id, device)
                mem, z_tr = model.run_sequence(seq_ids, seq_mask, is_cmp, gate_bank, payload_bank, bank.tok_mask)
                q_vecs = model.encode_payload(q_ids, payload_bank, bank.tok_mask)
                c_vecs = model.encode_payload(c_ids, payload_bank, bank.tok_mask)
                z_cpu = z_tr.cpu()
                for qi in range(q_vecs.size(1)):
                    preds = model.reader(mem, q_vecs[:, qi], c_vecs[:, qi]).argmax(dim=-1).cpu()
                    g_col = golds[:, qi].cpu()
                    for bi, ep in enumerate(chunk):
                        ok = int(preds[bi].item() == g_col[bi].item())
                        qt = ep.queries[qi].qtype
                        tots["all"] += 1
                        cors["all"] += ok
                        tots[qt] += 1
                        cors[qt] += ok
                for bi, ep in enumerate(chunk):
                    for ti, trn in enumerate(ep.turns):
                        z_by_kind.setdefault(trn.kind, []).append(float(z_cpu[bi, ti].item()))
            out["splits"][sp_name] = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
            if sp_name == "4C":
                out["gates_4C"] = {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(z_by_kind.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="logs/phase24a_multirule_and_gate_ablation.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 24A: Multi-Rule Conditionals, Write-Tap Trap & Bandwidth Pareto ({args.model}) ===")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    datasets: Dict[int, Tuple[List[PragEpisode], Dict[str, List[PragEpisode]]]] = {}
    all_texts: List[str] = []
    train_texts: List[str] = []
    for n_rules in (4, 8, 12):
        tr = generate_pragmatic_episodes(900, n_rules, (2, 3), "train", seed=100 + n_rules)
        ev4 = generate_pragmatic_episodes(200, n_rules, (4, 4), "test", seed=200 + n_rules)
        ev8 = generate_pragmatic_episodes(200, n_rules, (8, 8), "test", seed=300 + n_rules)
        ev16 = generate_pragmatic_episodes(160, n_rules, (16, 16), "test", seed=400 + n_rules)
        datasets[n_rules] = (tr, {"4C": ev4, "8C": ev8, "16C": ev16})
        for ep in tr:
            for t in ep.turns:
                all_texts.append(t.text)
                train_texts.append(t.text)
            for q in ep.queries:
                all_texts.append(q.prompt)
                train_texts.append(q.prompt)
                all_texts.extend(q.candidates)
                train_texts.extend(q.candidates)
        for ev in (ev4, ev8, ev16):
            for ep in ev:
                for t in ep.turns:
                    all_texts.append(t.text)
                for q in ep.queries:
                    all_texts.append(q.prompt)
                    all_texts.extend(q.candidates)

    t0 = time.perf_counter()
    bank = MultiStreamBank(llm.config.hidden_size, device)
    bank.build(llm, tok, all_texts, train_texts)
    print(f"Built GPU MultiStreamBank ({len(bank.str_to_id)} unique strings across L8/L24/L28) in {time.perf_counter() - t0:.1f}s")

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    results = {"model": args.model, "exp1_write_tap_trap": [], "exp2_bandwidth_pareto": []}

    # Exp 1: Write-Tap Trap Ablation on N=8 concurrent rules + conditionals + ephemeral/negated/hypothetical traps
    print("\n--- Exp 1: Write-Tap Trap Ablation (N=8 concurrent rules + conditionals + pragmatic traps, 1 KB) ---")
    tr8, evs8 = datasets[8]
    for mode in ("early_only", "naive_dual", "late_only", "decoupled"):
        res = train_and_eval_pragmatic(bank, tr8, evs8, stream_mode=mode, d_mem=512, device=device, steps=1100, seed=42)
        results["exp1_write_tap_trap"].append(res)
        s4, s8, s16 = res["splits"]["4C"], res["splits"]["8C"], res["splits"]["16C"]
        g = res["gates_4C"]
        print(
            f"  {mode:11s} | 4C={s4['all']:5.1f}% (ret={s4['retention']:5.1f} ovr={s4['perm_override']:5.1f} "
            f"trapR={s4['trap_resist']:5.1f} cond={s4['conditional']:5.1f}) | "
            f"8C={s8['all']:5.1f}% | 16C={s16['all']:5.1f}% ({res['train_s']}s) | "
            f"z: rule={g.get('rule',0):.3f} ovr={g.get('perm_override',0):.3f} "
            f"eph={g.get('ephemeral',0):.3f} neg={g.get('negated',0):.3f} hyp={g.get('hypothetical',0):.3f} dist={g.get('distractor',0):.3f}"
        )

    best_exp1 = max(results["exp1_write_tap_trap"], key=lambda r: (r["splits"]["16C"]["all"], r["splits"]["4C"]["trap_resist"]))
    win_mode = best_exp1["stream_mode"]
    print(f"  -> Winner for Exp 2 Bandwidth Pareto: {win_mode}")

    # Exp 2: Recall vs State-Bandwidth Pareto Frontier (N=4, 8, 12 x 256B..4KB)
    print(f"\n--- Exp 2: Recall vs. State Bandwidth Pareto Frontier ({win_mode}, N=4/8/12 rules, 256 B -> 4 KB) ---")
    for n_rules in (4, 8, 12):
        tr_n, evs_n = datasets[n_rules]
        for d_mem in (128, 256, 512, 1024, 2048):
            res = train_and_eval_pragmatic(
                bank, tr_n, evs_n, stream_mode=win_mode, d_mem=d_mem,
                device=device, steps=1100 if n_rules >= 8 else 900, seed=42 + n_rules,
            )
            res["n_rules"] = n_rules
            res["bytes_per_rule"] = round((d_mem * 2) / n_rules, 1)
            results["exp2_bandwidth_pareto"].append(res)
            s4, s8, s16 = res["splits"]["4C"], res["splits"]["8C"], res["splits"]["16C"]
            print(
                f"  N={n_rules:2d} | {d_mem*2:4d} B ({res['bytes_per_rule']:5.1f} B/rule) | "
                f"4C={s4['all']:5.1f}% (ret={s4['retention']:5.1f} ovr={s4['perm_override']:5.1f} "
                f"trapR={s4['trap_resist']:5.1f} cond={s4['conditional']:5.1f}) | "
                f"8C={s8['all']:5.1f}% | 16C={s16['all']:5.1f}% ({res['train_s']}s)"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 24A results to {args.out}")


if __name__ == "__main__":
    main()
