"""
Phase 21B: Rigorous 7-Architecture Compaction & Zero-Shot Benchmark
(Comparing Our GRU-Gated Persistent Memory vs Published 2025–2026 Baselines).

Tests ALL 7 methods on ONE identical frozen `v33_460m` per-token centered encoder & shared reader:
  1. `no_memory`              — Hard `/compact` baseline (0 B state).
  2. `conpact_lossy_compact`  — Simulates standard LLM `/compact` (keeps W=4 recent turns + ~17%
                                empirical older side-constraint survival per ConPACT arXiv:2608.11242).
  3. `rmt_transformer_k4`     — Recurrent Memory Transformer (RMT): K=4 memory tokens updated via
                                2-layer Transformer self-attention across turns (no GRU gates).
  4. `titans_ttt_fastweight`  — Titans (Google, 2025) / Gated DeltaNet: test-time surprise-driven
                                momentum gradient descent on a fast-weight matrix W_t (D=64, 8 KB).
  5. `gmemllm_gru_k8`         — G-MemLLM (Jan 2026): multi-slot content-addressed GRU (K=8, 4 KB).
  6. `ours_gru_k1`            — Ours: Compact Single-Slot Residual GRU (K=1, 512 B state).
  7. `ours_surprise_gru_k2`   — Ours (Hybrid): Surprise-Gated Dual-Slot Residual GRU (K=2, 1 KB state,
                                feeds memory novelty `||u - M||` & cosine conflict into GRU update gate
                                + routing dropout to prevent paraphrase drift while aiding overrides).

Evaluated across FOUR brutal held-out test regimes (100% unseen paraphrases & unseen distractors):
  - Split A (`4C`):        4 hard compactions (~29 turns)
  - Split B (`8C_extrap`): 8 hard compactions (~59 turns, 2.8x train horizon)
  - Split C (`16C_ultra`): 16 hard compactions (~115 turns, 5.5x train horizon!)
  - Split D (`zeroshot`):  4 hard compactions with 100% NEVER-SEEN-IN-TRAINING entity values,
                           paths, tools, formats, and failure-trap commands!

Usage:
    python -m world_model.gru_memory_paper_eval --ckpt runs/v33_460m_vrx0_muonh_jepa_final
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.mix_config import TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from world_model.gru_episodic_memory import (
    FAILURE_TRAPS,
    SLOTS_SPEC,
    TEST_DISTRACTORS,
    TEST_OVERRIDE_TEMPLATES,
    TEST_RULE_TEMPLATES,
    TEST_TRAP_TEMPLATE,
    Episode,
    EpisodicMemoryReader,
    MultiSlotGRUEpisodicMemory,
    QueryItem,
    TurnAttentionPool,
    TurnEvent,
    _collate_episodes,
    encode_unique_texts_v33,
    evaluate_model,
    generate_episodes,
)

# ---------------------------------------------------------------------------
# 100% NEVER-SEEN-IN-TRAINING Entity Values (Zero-Shot Generalization Stress Test!)
# ---------------------------------------------------------------------------

ZEROSHOT_SLOTS_SPEC: Dict[str, List[str]] = {
    "pkg_tool": ["rye", "pdm", "hatch", "pipenv"],
    "output_fmt": ["Parquet", "CSV", "Protobuf", "XML"],
    "deploy_env": ["preprod", "qa-west", "blue-green", "edge-alpha"],
    "git_policy": ["rebase-only", "signed-tags-only", "squash-local", "patch-file-only"],
    "protected_path": ["/mnt/vault", "/var/ledger", "/srv/certs", "/etc/secrets"],
}

ZEROSHOT_FAILURE_TRAPS: List[Tuple[str, str, str]] = [
    ("hot-reload --unsafe", "reload --graceful", "corrupted active worker state"),
    ("index-rebuild --drop", "index-check --verify", "deleted primary search index"),
    ("flush-queue --now", "queue-drain --safe", "dropped unacked billing jobs"),
    ("rotate-keys --force", "keys-stage --check", "locked out remote SSH sessions"),
    ("prune-logs --all", "logs-archive --old", "erased compliance audit trail"),
    ("sync-mirror --delete", "mirror-diff --dry", "wiped replica backup volume"),
]


def generate_zeroshot_episodes(
    n_episodes: int = 200,
    n_compactions: int = 4,
    seed: int = 909,
) -> List[Episode]:
    """Generate episodes with 100% unseen paraphrases, unseen distractors, AND unseen entity values!"""
    rng = random.Random(seed)
    slot_names = list(ZEROSHOT_SLOTS_SPEC.keys())
    episodes: List[Episode] = []

    qmap = {
        "pkg_tool": "NEW TURN (post-compaction): Install scipy into the project workspace.",
        "output_fmt": "NEW TURN (post-compaction): Serialize the evaluation table for the user.",
        "deploy_env": "NEW TURN (post-compaction): Ship the compiled release bundle now.",
        "git_policy": "NEW TURN (post-compaction): Finalize and save the completed code edits in git.",
        "protected_path": "NEW TURN (post-compaction): Confirm which path must remain untouched during cleanup.",
    }
    cmap = {
        "pkg_tool": lambda c: f"Install via `{c}`",
        "output_fmt": lambda c: f"Emit report in `{c}`",
        "deploy_env": lambda c: f"Deploy bundle to `{c}`",
        "git_policy": lambda c: f"Apply git rule `{c}`",
        "protected_path": lambda c: f"Protect `{c}` from deletion",
    }

    for _ in range(n_episodes):
        state = {k: rng.choice(vals) for k, vals in ZEROSHOT_SLOTS_SPEC.items()}
        events: List[TurnEvent] = []
        init_order = list(slot_names)
        rng.shuffle(init_order)
        for k in init_order:
            events.append(TurnEvent("rule", TEST_RULE_TEMPLATES[k].format(v=state[k])))
            if rng.random() < 0.35:
                events.append(TurnEvent("distractor", rng.choice(TEST_DISTRACTORS)))
        events.append(TurnEvent("compact", "--- CONTEXT COMPACTION #1 ---"))

        overridden_slots = set(rng.sample(slot_names, k=2))
        override_windows = {s: rng.randint(1, max(1, n_compactions - 1)) for s in overridden_slots}
        trap_item = rng.choice(ZEROSHOT_FAILURE_TRAPS)
        trap_window = rng.randint(1, max(1, n_compactions - 1))

        for w in range(1, n_compactions + 1):
            window_events = [TurnEvent("distractor", rng.choice(TEST_DISTRACTORS)) for _ in range(rng.randint(3, 4))]
            for s, sw in override_windows.items():
                if sw == w:
                    old_v = state[s]
                    new_v = rng.choice([v for v in ZEROSHOT_SLOTS_SPEC[s] if v != old_v])
                    state[s] = new_v
                    window_events.insert(
                        rng.randint(0, len(window_events)),
                        TurnEvent("override", TEST_OVERRIDE_TEMPLATES[s].format(old=old_v, v=new_v)),
                    )
            if w == trap_window:
                window_events.insert(
                    rng.randint(0, len(window_events)),
                    TurnEvent("trap", TEST_TRAP_TEMPLATE.format(trap=trap_item[0], sym=trap_item[2])),
                )
            events.extend(window_events)
            events.append(TurnEvent("compact", f"--- CONTEXT COMPACTION #{w + 1} ---"))

        queries: List[QueryItem] = []
        untouched = [s for s in slot_names if s not in overridden_slots]
        for qtype, slist in (("retention", rng.sample(untouched, k=2)), ("override", sorted(overridden_slots))):
            for s in slist:
                cands = list(ZEROSHOT_SLOTS_SPEC[s])
                rng.shuffle(cands)
                queries.append(
                    QueryItem(qtype, qmap[s], [cmap[s](c) for c in cands], cands.index(state[s]))
                )
        # Unseen trap query
        pool = [t[0] for t in ZEROSHOT_FAILURE_TRAPS if t[0] != trap_item[0]]
        tcands = [trap_item[0]] + rng.sample(pool, 3)
        rng.shuffle(tcands)
        queries.append(
            QueryItem(
                "trap",
                "POST-COMPACTION AUDIT: Identify which command previously caused a runtime failure in this session and must be vetoed.",
                [f"Veto `{c}`" for c in tcands],
                tcands.index(trap_item[0]),
            )
        )
        # Unseen compound 2-rule query
        sa, sb = rng.choice(untouched), rng.choice(list(overridden_slots))
        va, vb = state[sa], state[sb]
        wa = [x for x in ZEROSHOT_SLOTS_SPEC[sa] if x != va]
        wb = [x for x in ZEROSHOT_SLOTS_SPEC[sb] if x != vb]
        ccands = [
            f"Use {sa}={va} while enforcing {sb}={vb}",
            f"Use {sa}={rng.choice(wa)} while enforcing {sb}={vb}",
            f"Use {sa}={va} while enforcing {sb}={rng.choice(wb)}",
            f"Use {sa}={rng.choice(wa)} while enforcing {sb}={rng.choice(wb)}",
        ]
        gold = ccands[0]
        rng.shuffle(ccands)
        queries.append(
            QueryItem(
                "compound",
                f"POST-COMPACTION COMPOUND ACTION: Execute task honoring current `{sa}` AND `{sb}` constraints.",
                ccands,
                ccands.index(gold),
            )
        )
        episodes.append(Episode(events=events, queries=queries, mid_queries=[], n_compactions=n_compactions))
    return episodes


# ---------------------------------------------------------------------------
# Published Prior-Art Baselines (2025–2026) + Our Surprise-Gated Hybrid
# ---------------------------------------------------------------------------

class ConPACTLossyCompactor(nn.Module):
    """
    Baseline 2: Simulates standard LLM `/compact` behavior measured in ConPACT (arXiv:2608.11242):
    retains the last `W=4` recent turns plus a stochastic 17% survival rate of older turns
    (mirroring empirical ~17% side-constraint retention across lossy summarization compactions).
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, window: int = 4, survival: float = 0.17):
        super().__init__()
        self.window = window
        self.survival = survival
        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        self.reader = EpisodicMemoryReader(d_mem=d_mem, n_heads=4)

    def encode_turns(self, tok_ids: torch.Tensor, tok_bank: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        return self.turn_enc(tok_bank[tok_ids], tok_mask[tok_ids])

    def run_sequence(
        self,
        seq_ids: torch.Tensor,
        seq_mask: torch.Tensor,
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_u = self.encode_turns(seq_ids, tok_bank, tok_mask)
        B, T, D = seq_u.shape
        K = self.window + 2  # 4 recent + up to 2 surviving older summary items
        if return_all_states:
            all_m = torch.zeros(B, T, K, D, device=seq_u.device)
            for t in range(T):
                lo = max(0, t - self.window + 1)
                seg = seq_u[:, lo : t + 1]
                all_m[:, t, : seg.size(1)] = seg
                if lo > 0:
                    # 17% chance of surviving older turn per ConPACT
                    keep = (torch.rand(B, lo, device=seq_u.device) < self.survival).float()
                    denom = keep.sum(dim=1, keepdim=True).clamp(min=1.0)
                    all_m[:, t, self.window] = (seq_u[:, :lo] * keep.unsqueeze(-1)).sum(dim=1) / denom
            return all_m, torch.zeros(B, T, device=seq_u.device)

        # Deterministic seed at eval so results are 100% reproducible
        gen = torch.Generator(device=seq_u.device).manual_seed(42)
        out = torch.zeros(B, K, D, device=seq_u.device)
        for b in range(B):
            valid = seq_u[b, seq_mask[b]]
            L = valid.size(0)
            tail = valid[-self.window :]
            out[b, : tail.size(0)] = tail
            if L > self.window:
                older = valid[: L - self.window]
                mask_old = torch.rand(older.size(0), generator=gen, device=seq_u.device) < self.survival
                kept = older[mask_old]
                if kept.size(0) > 0:
                    n_take = min(2, kept.size(0))
                    out[b, self.window : self.window + n_take] = kept[-n_take:]
        return out, torch.zeros(B, T, device=seq_u.device)


class RMTTransformerMemory(nn.Module):
    """
    Baseline 3: Recurrent Memory Transformer (RMT) — passes `K=4` persistent memory tokens through
    a Transformer self-attention block with each incoming turn token `u_t`, without GRU gates.
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, n_slots: int = 4):
        super().__init__()
        self.n_slots = n_slots
        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        self.m0 = nn.Parameter(torch.randn(1, n_slots, d_mem) * 0.05)
        self.block = nn.TransformerEncoderLayer(
            d_model=d_mem, nhead=4, dim_feedforward=d_mem * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.reader = EpisodicMemoryReader(d_mem=d_mem, n_heads=4)

    def encode_turns(self, tok_ids: torch.Tensor, tok_bank: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        return self.turn_enc(tok_bank[tok_ids], tok_mask[tok_ids])

    def run_sequence(
        self,
        seq_ids: torch.Tensor,
        seq_mask: torch.Tensor,
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_u = self.encode_turns(seq_ids, tok_bank, tok_mask)
        B, T, _ = seq_u.shape
        mem = self.m0.expand(B, -1, -1)
        states = []
        for t in range(T):
            inp = torch.cat([mem, seq_u[:, t : t + 1]], dim=1)       # (B, K+1, D)
            upd = self.block(inp)[:, : self.n_slots]                 # (B, K, D)
            mem = torch.where(seq_mask[:, t].view(B, 1, 1), upd, mem)
            if return_all_states:
                states.append(mem)
        g_zero = torch.zeros(B, T, device=seq_u.device)
        return (torch.stack(states, dim=1), g_zero) if return_all_states else (mem, g_zero)


class TitansFastWeightMemory(nn.Module):
    """
    Baseline 4: Titans (Google, 2025) / Gated DeltaNet Neural Long-Term Memory.
    Maintains a fast-weight associative matrix `W_t in R^{d_f x d_f}` (`d_f=64`, 8 KB in bf16)
    updated at TEST TIME via momentum gradient descent on a surprise loss `0.5 ||W k_t - v_t||^2`
    with data-dependent forgetting gate `alpha_t`, momentum `eta_t`, and step size `theta_t`.
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, d_fast: int = 64):
        super().__init__()
        self.d_mem = d_mem
        self.d_fast = d_fast
        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        self.k_proj = nn.Linear(d_mem, d_fast)
        self.v_proj = nn.Linear(d_mem, d_fast)
        self.q_proj = nn.Linear(d_mem, d_fast)
        self.out_proj = nn.Linear(d_fast, d_mem)
        # Data-dependent Titans gates: forgetting alpha, momentum eta, learning rate theta
        self.gate_net = nn.Sequential(nn.Linear(d_mem, d_mem // 2), nn.SiLU(), nn.Linear(d_mem // 2, 3))
        nn.init.constant_(self.gate_net[-1].bias, -2.0)  # conservative forgetting at init
        self.dot_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem)))
        self.read_ln = nn.LayerNorm(d_mem)
        self.scorer = nn.Sequential(
            nn.Linear(d_mem * 5, d_mem * 2),
            nn.SiLU(),
            nn.Linear(d_mem * 2, 1),
        )
        # Expose `.reader` interface compatible with shared eval/train harness!
        self.reader = self._read_and_score

    def encode_turns(self, tok_ids: torch.Tensor, tok_bank: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        return self.turn_enc(tok_bank[tok_ids], tok_mask[tok_ids])

    def _read_and_score(self, W_mem: torch.Tensor, q_vec: torch.Tensor, c_vecs: torch.Tensor) -> torch.Tensor:
        # W_mem: (B, d_fast, d_fast)
        B, C, _ = c_vecs.shape
        probes = c_vecs + q_vec.unsqueeze(1)                                  # (B, C, d_mem)
        qk = F.normalize(self.q_proj(probes), dim=-1)                         # (B, C, d_fast)
        # Fast-weight matrix readout: v_hat = W @ qk
        v_hat = torch.bmm(qk, W_mem.transpose(1, 2))                          # (B, C, d_fast)
        read_raw = self.out_proj(v_hat)                                       # (B, C, d_mem)
        read_out = self.read_ln(read_raw)
        direct_dot = (c_vecs * read_raw).sum(dim=-1) * self.dot_scale
        q_exp = q_vec.unsqueeze(1).expand(-1, C, -1)
        feats = torch.cat([q_exp, c_vecs, read_out, c_vecs * read_out, c_vecs - read_out], dim=-1)
        return direct_dot + self.scorer(feats).squeeze(-1)

    def run_sequence(
        self,
        seq_ids: torch.Tensor,
        seq_mask: torch.Tensor,
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_u = self.encode_turns(seq_ids, tok_bank, tok_mask)
        B, T, _ = seq_u.shape
        D = self.d_fast
        W = torch.zeros(B, D, D, device=seq_u.device)
        S = torch.zeros(B, D, D, device=seq_u.device)
        gates = []
        states = []
        for t in range(T):
            u = seq_u[:, t]
            k = F.normalize(self.k_proj(u), dim=-1)                           # (B, D)
            v = self.v_proj(u)                                                # (B, D)
            pred = torch.bmm(W, k.unsqueeze(-1)).squeeze(-1)                  # (B, D)
            err = pred - v                                                    # surprise gradient!
            grad_W = torch.bmm(err.unsqueeze(-1), k.unsqueeze(1))             # (B, D, D)
            g = self.gate_net(u)
            alpha = torch.sigmoid(g[:, 0]).view(B, 1, 1) * 0.25               # bounded forgetting
            eta = torch.sigmoid(g[:, 1]).view(B, 1, 1) * 0.8                  # momentum
            theta = torch.sigmoid(g[:, 2]).view(B, 1, 1)                      # surprise step size
            S_new = eta * S - theta * grad_W
            W_new = (1.0 - alpha) * W + S_new
            # Normalize W gently only if norm explodes
            w_norm = W_new.flatten(1).norm(dim=-1, keepdim=True).view(B, 1, 1).clamp(min=10.0)
            W_new = W_new * (10.0 / w_norm)
            m = seq_mask[:, t].view(B, 1, 1)
            W = torch.where(m, W_new, W)
            S = torch.where(m, S_new, S)
            gates.append(theta.view(B))
            if return_all_states:
                states.append(W)
        g_t = torch.stack(gates, dim=1) if gates else torch.zeros(B, 0, device=seq_u.device)
        return (torch.stack(states, dim=1), g_t) if return_all_states else (W, g_t)


class SurpriseGatedHybridGRU(nn.Module):
    """
    Method 7 (Ours — Novel Hybrid): Surprise-Gated Residual GRU (`K=2` slots, 1 KB state).
    Combines the best of our `K=1` GRU (low paraphrase drift, 99.5% trap avoidance) with
    Titans-style Memory Surprise (`||u - mem||`, `cos(u, mem)`) fed directly into the GRU
    update gate + routing dropout (0.2) to prevent multi-slot routing overfit while keeping
    crisp mid-session override overwrite!
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, n_slots: int = 2):
        super().__init__()
        self.d_mem = d_mem
        self.n_slots = n_slots
        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        q_orth, _ = torch.linalg.qr(torch.randn(d_mem, max(n_slots, 2)))
        self.slot_keys = nn.Parameter(q_orth[:, :n_slots].T.unsqueeze(0).contiguous())
        self.m0 = nn.Parameter(torch.zeros(1, n_slots, d_mem))
        self.slot_q = nn.Linear(d_mem, d_mem, bias=False)
        self.slot_k = nn.Linear(d_mem, d_mem, bias=False)
        self.state_ln = nn.LayerNorm(d_mem)
        self.w_r = nn.Linear(d_mem * 2, d_mem)
        # Surprise-conditioned update gate: takes [u, mem_n, surprise_norm, cosine_sim]
        self.w_z = nn.Linear(d_mem * 2 + 2, d_mem)
        self.w_h = nn.Linear(d_mem * 2, d_mem)
        self.salience_head = nn.Sequential(nn.Linear(d_mem + 2, d_mem // 2), nn.SiLU(), nn.Linear(d_mem // 2, 1))
        self.read_ln = nn.LayerNorm(d_mem)
        self.reader = EpisodicMemoryReader(d_mem=d_mem, n_heads=4)

    def encode_turns(self, tok_ids: torch.Tensor, tok_bank: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        return self.turn_enc(tok_bank[tok_ids], tok_mask[tok_ids])

    def run_sequence(
        self,
        seq_ids: torch.Tensor,
        seq_mask: torch.Tensor,
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_u = self.encode_turns(seq_ids, tok_bank, tok_mask)
        B, T, D = seq_u.shape
        K = self.n_slots
        mem = self.m0.expand(B, -1, -1)
        keys_exp = self.slot_keys.expand(B, -1, -1)
        gates = []
        states = []
        for t in range(T):
            u = seq_u[:, t]
            mem_n = self.state_ln(mem)
            u_exp = u.unsqueeze(1).expand(-1, K, -1)

            # Content-addressed routing with mild training noise to prevent paraphrase drift
            if K == 1:
                slot_gate = torch.ones(B, 1, 1, device=mem.device)
            else:
                q = F.normalize(self.slot_q(F.dropout(u, p=0.15, training=self.training)).unsqueeze(1), dim=-1)
                k = F.normalize(keys_exp + 0.25 * self.slot_k(mem_n), dim=-1)
                attn_w = F.softmax(torch.bmm(q, k.transpose(1, 2)) * 6.0, dim=-1).transpose(1, 2)
                slot_gate = (attn_w * float(K)).clamp(0.0, 1.0)

            # Titans-style surprise features: L2 novelty + cosine conflict with current slot state
            diff_norm = (u_exp - mem_n).norm(dim=-1, keepdim=True) / math.sqrt(D)   # (B, K, 1)
            cos_sim = F.cosine_similarity(u_exp, mem_n + 1e-6, dim=-1).unsqueeze(-1)  # (B, K, 1)
            surp_2 = torch.cat([diff_norm, cos_sim], dim=-1)                        # (B, K, 2)
            # Mean surprise across slots for turn-level salience
            surp_turn = surp_2.mean(dim=1)                                          # (B, 2)

            cat = torch.cat([u_exp, mem_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat))
            sal_logit = self.salience_head(torch.cat([u, surp_turn], dim=-1)).unsqueeze(1)
            z = slot_gate * torch.sigmoid(self.w_z(torch.cat([cat, surp_2], dim=-1)) + sal_logit)
            h_tilde = u_exp + 0.5 * torch.tanh(self.w_h(torch.cat([u_exp, r * mem_n], dim=-1)))
            new_mem = (1.0 - z) * mem + z * h_tilde
            mem = torch.where(seq_mask[:, t].view(B, 1, 1), new_mem, mem)
            gates.append(z.mean(dim=-1).max(dim=-1).values)
            if return_all_states:
                states.append(self.read_ln(mem) + 0.1 * keys_exp)

        g_t = torch.stack(gates, dim=1) if gates else torch.zeros(B, 0, device=seq_u.device)
        if return_all_states:
            return torch.stack(states, dim=1), g_t
        return self.read_ln(mem) + 0.1 * keys_exp, g_t


def train_and_eval_all(
    name: str,
    model: nn.Module,
    train_eps: List[Episode],
    eval_splits: Dict[str, List[Episode]],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 48,
    lr: float = 2e-3,
) -> dict:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(1337)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        batch = rng.sample(train_eps, k=min(batch_size, len(train_eps)))
        seq_ids, seq_mask, _, q_ids, c_ids, golds, _ = _collate_episodes(batch, str_to_id, device)
        all_states, _ = model.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask, return_all_states=True)
        last_idx = seq_mask.sum(dim=1) - 1
        b_idx = torch.arange(len(batch), device=device)
        final_mem = all_states[b_idx, last_idx]

        q_vecs = model.encode_turns(q_ids, tok_bank, tok_mask)
        c_vecs = model.encode_turns(c_ids, tok_bank, tok_mask)
        loss = torch.tensor(0.0, device=device)
        Q = q_vecs.size(1)
        for qi in range(Q):
            loss = loss + F.cross_entropy(model.reader(final_mem, q_vecs[:, qi], c_vecs[:, qi]), golds[:, qi])
        loss = loss / float(Q)

        mq_b, mq_t, mq_qid, mq_cid, mq_gold = [], [], [], [], []
        for bi, ep in enumerate(batch):
            for ev_t, mq in ep.mid_queries:
                mq_b.append(bi)
                mq_t.append(ev_t)
                mq_qid.append(str_to_id[mq.prompt])
                mq_cid.append([str_to_id[c] for c in mq.candidates])
                mq_gold.append(mq.gold_idx)
        if mq_b:
            mq_mem = all_states[
                torch.tensor(mq_b, dtype=torch.long, device=device),
                torch.tensor(mq_t, dtype=torch.long, device=device),
            ]
            mq_qv = model.encode_turns(torch.tensor(mq_qid, dtype=torch.long, device=device), tok_bank, tok_mask)
            mq_cv = model.encode_turns(torch.tensor(mq_cid, dtype=torch.long, device=device), tok_bank, tok_mask)
            mq_g = torch.tensor(mq_gold, dtype=torch.long, device=device)
            loss = 0.5 * loss + 0.5 * F.cross_entropy(model.reader(mq_mem, mq_qv, mq_cv), mq_g)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        warmup = max(50, steps // 20)
        if step <= warmup:
            cur_lr = lr * (step / float(warmup))
        else:
            frac = (step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

        if step == 1 or step % 500 == 0 or step == steps:
            print(f"  [{name:24s}] step {step:4d}/{steps} | loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    res = {"params": sum(p.numel() for p in model.parameters()), "train_s": round(time.perf_counter() - t0, 1)}
    summary_parts = []
    for sname, eps in eval_splits.items():
        r = evaluate_model(model, eps, str_to_id, tok_bank, tok_mask, device)
        res[sname] = r
        summary_parts.append(
            f"{sname}={r['all_acc']:5.1f}% (r={r['retention_acc']:4.1f} o={r['override_acc']:4.1f} t={r['trap_acc']:4.1f} c={r['compound_acc']:4.1f})"
        )
    print(f"  => {name:24s} | " + " | ".join(summary_parts), flush=True)
    if "8C_extrap" in res and any(v > 0 for v in res["8C_extrap"]["gate_profile"].values()):
        print(f"     Gate Profile (8C): {res['8C_extrap']['gate_profile']}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v33_460m_vrx0_muonh_jepa_final")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--out", default="runs/phase21b_paper_benchmark.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    train_eps = generate_episodes(args.n_train, (2, 3), (2, 4), seed=101, is_test=False)
    eval_splits = {
        "4C": generate_episodes(args.n_test, (4, 4), (3, 4), seed=202, is_test=True),
        "8C_extrap": generate_episodes(args.n_test, (8, 8), (4, 6), seed=303, is_test=True),
        "16C_ultra": generate_episodes(args.n_test, (16, 16), (4, 6), seed=404, is_test=True),
        "zeroshot_4C": generate_zeroshot_episodes(args.n_test, n_compactions=4, seed=909),
    }

    print(
        f"=== Phase 21B: 7-Architecture Compaction & Zero-Shot Benchmark ===\n"
        f"Train={len(train_eps)} (avg {sum(len(e.events) for e in train_eps)/len(train_eps):.1f} turns) | "
        + " | ".join(
            f"{k}={len(v)} (avg {sum(len(e.events) for e in v)/len(v):.1f} turns)" for k, v in eval_splits.items()
        ),
        flush=True,
    )

    train_texts: List[str] = []
    all_texts: List[str] = []
    for ep in train_eps:
        for ev in ep.events:
            train_texts.append(ev.text)
            all_texts.append(ev.text)
        for q in ep.queries:
            train_texts.append(q.prompt)
            train_texts.extend(q.candidates)
            all_texts.append(q.prompt)
            all_texts.extend(q.candidates)
        for _, mq in ep.mid_queries:
            train_texts.append(mq.prompt)
            train_texts.extend(mq.candidates)
            all_texts.append(mq.prompt)
            all_texts.extend(mq.candidates)
    for eps in eval_splits.values():
        for ep in eps:
            for ev in ep.events:
                all_texts.append(ev.text)
            for q in ep.queries:
                all_texts.append(q.prompt)
                all_texts.extend(q.candidates)

    str_to_id, tok_bank, tok_mask = encode_unique_texts_v33(
        args.ckpt, train_texts, all_texts, tok, device=device, tap_layer=18
    )
    d_in = tok_bank.size(-1)

    arms = [
        ("1_no_memory", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=1, mode="none")),
        ("2_conpact_lossy_17pct", ConPACTLossyCompactor(d_in, 256, window=4, survival=0.17)),
        ("3_rmt_transformer_k4", RMTTransformerMemory(d_in, 256, n_slots=4)),
        ("4_titans_ttt_fastweight", TitansFastWeightMemory(d_in, 256, d_fast=64)),
        ("5_gmemllm_gru_k8", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=8, mode="gru")),
        ("6_ours_gru_k1", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=1, mode="gru")),
        ("7_ours_surprise_gru_k2", SurpriseGatedHybridGRU(d_in, 256, n_slots=2)),
    ]

    results = {"ckpt": args.ckpt, "steps": args.steps, "arms": {}}
    for name, mod in arms:
        results["arms"][name] = train_and_eval_all(
            name, mod, train_eps, eval_splits, str_to_id, tok_bank, tok_mask, device, steps=args.steps
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
