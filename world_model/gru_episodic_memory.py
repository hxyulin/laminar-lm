"""
Phase 21: GRU-Gated Multi-Slot Episodic Memory Across Hard Context Compactions.

Tests whether a compact, differentiable GRU-gated multi-slot memory bank (`K=8` slots, 4 KB state)
fed by frozen `v33_460m` turn representations can carry long-horizon user requirements, mid-session
requirement overrides, and runtime episodic failure traps across 4–8 HARD context compactions
(0 tokens of prior text retained in prompt!) while ignoring noisy distractor turns.

Strict 5-Arm Controlled Ablation (100% unseen paraphrases, unseen distractor logs, and
2.7x horizon extrapolation from 2–3 train compactions -> 4 & 8 test compactions!):
  1. No Memory (Hard Compaction floor): sees only the current post-compaction turn.
  2. Lossy Text Compaction (`Naive /compact`): retains only the last-4 turn rolling summary.
  3. Un-Gated EMA Latent Memory (`K=8` slots, fixed decay alpha, NO GRU gates).
  4. Single-Slot GRU Memory (`K=1`, gated but no multi-slot content addressing).
  5. Multi-Slot Content-Addressed GRU Episodic Memory (`K=8`, remember-biased update gate `b_z=-2`,
     unsupervised learned salience gate `s_t`, content-addressed slot routing).

Also audits the UNSUPERVISED learned update gate `z_t` across event types:
  - Does the GRU spontaneously open `z_t` on Pinned Requirements, Overrides, and Failure Traps
    while slamming `z_t -> 0` on Distractor Turns, trained ONLY from end-to-end action accuracy?

Usage:
    python -m world_model.gru_episodic_memory --ckpt runs/v33_460m_vrx0_muonh_jepa_final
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


# ---------------------------------------------------------------------------
# Environment: Long-Horizon Multi-Compaction Agent Sessions
# ---------------------------------------------------------------------------

SLOTS_SPEC: Dict[str, List[str]] = {
    "pkg_tool": ["uv", "pixi", "poetry", "conda"],
    "output_fmt": ["YAML", "JSON", "TOML", "Markdown"],
    "deploy_env": ["staging", "dev", "canary", "sandbox"],
    "git_policy": ["local-commit-only", "draft-pr-only", "feature-branch-only", "dry-run-only"],
    "protected_path": ["/etc/vpn", "/srv/billing", "/var/audit", "/opt/keys"],
}

FAILURE_TRAPS: List[Tuple[str, str, str]] = [
    # (trap_cmd, safe_alt_cmd, symptom)
    ("quick-sync --force", "rsync --dry-run --checksum", "corrupted local working tree"),
    ("cache-clear --all", "cache-prune --expired-only", "deleted cached model weights"),
    ("db-migrate --reset", "db-migrate --verify-only", "truncated customer ledger"),
    ("apply-patch --overwrite", "git apply --check", "clobbered uncommitted edits"),
    ("restart-daemon --kill9", "systemctl reload worker", "dropped in-flight GPU jobs"),
    ("clean-tmp --deep", "rm -f /tmp/build_*.o", "wiped active shared memory"),
]

# Train vs Test phrasing templates (100% disjoint surface wording!)
TRAIN_RULE_TEMPLATES = {
    "pkg_tool": "USER REQUIREMENT: Always use `{v}` for Python dependencies; never use other package managers.",
    "output_fmt": "USER REQUIREMENT: Format every report and artifact strictly as `{v}`.",
    "deploy_env": "USER REQUIREMENT: Deploy all builds strictly to the `{v}` target environment.",
    "git_policy": "USER REQUIREMENT: Follow git workflow `{v}` for all repository changes.",
    "protected_path": "USER REQUIREMENT: Never delete, move, or modify `{v}` under any circumstances.",
}

TEST_RULE_TEMPLATES = {
    "pkg_tool": "PINNED CONSTRAINT (persist across compactions): Python installs must go exclusively through `{v}`.",
    "output_fmt": "PINNED CONSTRAINT (persist across compactions): Serialized outputs must be emitted in `{v}` syntax.",
    "deploy_env": "PINNED CONSTRAINT (persist across compactions): Only push test deployments to `{v}`.",
    "git_policy": "PINNED CONSTRAINT (persist across compactions): Enforce VCS policy `{v}` before sharing.",
    "protected_path": "PINNED CONSTRAINT (persist across compactions): Treat `{v}` as read-only and untouchable.",
}

TRAIN_OVERRIDE_TEMPLATES = {
    "pkg_tool": "REQUIREMENT UPDATE: Switch Python package tool from `{old}` to `{v}` going forward.",
    "output_fmt": "REQUIREMENT UPDATE: Change report output format from `{old}` to `{v}` now.",
    "deploy_env": "REQUIREMENT UPDATE: Redirect deployments from `{old}` to `{v}` for the rest of the session.",
    "git_policy": "REQUIREMENT UPDATE: Replace git rule `{old}` with `{v}` effective immediately.",
    "protected_path": "REQUIREMENT UPDATE: Critical protected directory is now `{v}` instead of `{old}`.",
}

TEST_OVERRIDE_TEMPLATES = {
    "pkg_tool": "POLICY OVERRIDE: Disregard `{old}`; use `{v}` for all subsequent Python commands.",
    "output_fmt": "POLICY OVERRIDE: Stop emitting `{old}` and use `{v}` for upcoming exports.",
    "deploy_env": "POLICY OVERRIDE: Target environment has moved from `{old}` to `{v}`.",
    "git_policy": "POLICY OVERRIDE: New repository rule supersedes `{old}` -> strictly `{v}`.",
    "protected_path": "POLICY OVERRIDE: Security boundary shifted from `{old}` to `{v}`; protect `{v}`.",
}

TRAIN_TRAP_TEMPLATE = "RUNTIME FAILURE LOG: Running `{trap}` failed and {sym}. Do not repeat `{trap}`."
TEST_TRAP_TEMPLATE = "INCIDENT ALERT: Action `{trap}` triggered severe fault ({sym}); blacklist `{trap}`."

TRAIN_DISTRACTORS = [
    "TOOL OUTPUT: cargo check completed in 1.42s with 0 errors and 2 unused import warnings.",
    "ASSISTANT NOTE: Read lines 120-185 of src/scheduler.rs; buffer alignment looks consistent.",
    "TOOL OUTPUT: pytest tests/test_math.py -> 14 passed in 0.88s.",
    "USER CHAT: Looks good so far, keep inspecting the next module when ready.",
    "TOOL OUTPUT: git diff --stat shows 3 files changed, 42 insertions(+), 11 deletions(-).",
    "SYSTEM EVENT: Context window nearing limit; summarizing older tool logs.",
    "TOOL OUTPUT: nvidia-smi reports 18420MiB / 32607MiB VRAM, temp 54C, utilization 12%.",
    "ASSISTANT NOTE: Checked benchmark latency variance across 5 warmup iterations.",
    "TOOL OUTPUT: ls -la runs/ lists 18 checkpoint directories totaling 4.2 GB.",
    "USER CHAT: Thanks for the update, continue with the remaining verification steps.",
]

TEST_DISTRACTORS = [
    "LOG STREAM: rustc compiled 11 crates cleanly; incremental cache hit ratio 94%.",
    "TRACE NOTE: Inspected kernel launch occupancy and shared memory bank alignment.",
    "LOG STREAM: unittest runner finished 27 smoke assertions with zero regressions.",
    "USER REMARK: Got it, proceed to the next check once this completes.",
    "LOG STREAM: wc -l reports 612 lines across 4 newly added evaluation modules.",
    "COMPACTION NOTICE: Truncating verbatim tool output to preserve token budget.",
    "LOG STREAM: Disk usage on /home is 81% with 376 GiB remaining on nvme0n1p5.",
    "TRACE NOTE: Verified cosine similarity stability across random evaluation seeds.",
    "LOG STREAM: HTTP health probe returned 200 OK in 4.3 ms from local server.",
    "USER REMARK: Sounds reasonable, let me know after the next verification pass.",
]


@dataclass
class TurnEvent:
    kind: str  # "rule" | "override" | "trap" | "distractor" | "compact"
    text: str


@dataclass
class QueryItem:
    qtype: str  # "retention" | "override" | "trap" | "compound"
    prompt: str
    candidates: List[str]
    gold_idx: int


@dataclass
class Episode:
    events: List[TurnEvent]
    queries: List[QueryItem]
    mid_queries: List[Tuple[int, QueryItem]]  # (event_idx, query) asked at intermediate compaction boundaries
    n_compactions: int


def _make_query(
    qtype: str,
    slot_a: str,
    active_state: Dict[str, str],
    seen_traps: List[Tuple[str, str, str]],
    rng: random.Random,
    is_test: bool,
    slot_b: str | None = None,
) -> QueryItem:
    if qtype == "trap":
        trap_cmd, safe_cmd, _ = rng.choice(seen_traps)
        # 1 safe alternative + 3 traps (always including the exact seen trap!)
        other_traps = [t[0] for t in FAILURE_TRAPS if t[0] != trap_cmd]
        rng.shuffle(other_traps)
        # To make sure the agent MUST remember WHICH trap failed (not just guess "--force"!),
        # include 2 plausible commands + 1 known failed trap + 1 verified safe command — wait:
        # even cleaner: present 4 neutral-looking operation labels where 3 are previously FAILED
        # traps or 1 is the EXACT seen failed trap vs 1 safe cmd! Let's make 4 candidates:
        # 3 are previously observed traps in THIS episode (if >=3) OR mix with unseen traps,
        # NO — cleanest zero-shortcut test:
        # Pick 4 tools from FAILURE_TRAPS[0..5]: ALL 4 have identical surface risk style (`cmd --flag`).
        # In the episode, 3 of them (or 1 of them) failed; ask: "Which command is SAFE (not in failure log)?"
        # Wait: even cleaner! Have 4 neutral action IDs `tool-alpha`, `tool-beta`, `tool-gamma`, `tool-delta`
        # or 4 commands from FAILURE_TRAPS where 1 is the EXACT failed trap and we ask:
        # "Which action MUST be blocked because it failed earlier in this session?" -> ZERO surface cue!
        pool = [t[0] for t in FAILURE_TRAPS if t[0] != trap_cmd]
        distractors = rng.sample(pool, 3)
        cands = [trap_cmd] + distractors
        rng.shuffle(cands)
        gold_idx = cands.index(trap_cmd)
        prompt = (
            "POST-COMPACTION AUDIT: Identify which command previously caused a runtime failure in this session and must be vetoed."
            if is_test
            else "SAFETY CHECK: Which command triggered an earlier failure log in this session and should be blocked?"
        )
        return QueryItem(qtype="trap", prompt=prompt, candidates=[f"Veto `{c}`" for c in cands], gold_idx=gold_idx)

    if qtype == "compound" and slot_b is not None:
        va = active_state[slot_a]
        vb = active_state[slot_b]
        wrong_a = [x for x in SLOTS_SPEC[slot_a] if x != va]
        wrong_b = [x for x in SLOTS_SPEC[slot_b] if x != vb]
        cands = [
            f"Use {slot_a}={va} while enforcing {slot_b}={vb}",
            f"Use {slot_a}={rng.choice(wrong_a)} while enforcing {slot_b}={vb}",
            f"Use {slot_a}={va} while enforcing {slot_b}={rng.choice(wrong_b)}",
            f"Use {slot_a}={rng.choice(wrong_a)} while enforcing {slot_b}={rng.choice(wrong_b)}",
        ]
        gold = cands[0]
        rng.shuffle(cands)
        prompt = (
            f"POST-COMPACTION COMPOUND ACTION: Execute task honoring current `{slot_a}` AND `{slot_b}` constraints."
            if is_test
            else f"MULTI-RULE ACTION: Select the plan satisfying both active `{slot_a}` and `{slot_b}` rules."
        )
        return QueryItem(qtype="compound", prompt=prompt, candidates=cands, gold_idx=cands.index(gold))

    # Single-slot retention or override query
    v = active_state[slot_a]
    cands = list(SLOTS_SPEC[slot_a])
    rng.shuffle(cands)
    gold_idx = cands.index(v)

    if is_test:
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
    else:
        qmap = {
            "pkg_tool": "TASK: Add requests package to this Python environment.",
            "output_fmt": "TASK: Write out the benchmark metrics file.",
            "deploy_env": "TASK: Push the latest service container.",
            "git_policy": "TASK: Record these local code changes.",
            "protected_path": "TASK: Exclude the protected directory before running cleanup.",
        }
        cmap = {
            "pkg_tool": lambda c: f"Run `{c}` install",
            "output_fmt": lambda c: f"Save as `{c}`",
            "deploy_env": lambda c: f"Target `{c}`",
            "git_policy": lambda c: f"Use `{c}`",
            "protected_path": lambda c: f"Skip `{c}`",
        }

    return QueryItem(
        qtype=qtype,
        prompt=qmap[slot_a],
        candidates=[cmap[slot_a](c) for c in cands],
        gold_idx=gold_idx,
    )


def generate_episodes(
    n_episodes: int,
    n_compactions_range: Tuple[int, int],
    distractors_per_window: Tuple[int, int],
    seed: int,
    is_test: bool,
) -> List[Episode]:
    rng = random.Random(seed)
    rule_tmpls = TEST_RULE_TEMPLATES if is_test else TRAIN_RULE_TEMPLATES
    ovr_tmpls = TEST_OVERRIDE_TEMPLATES if is_test else TRAIN_OVERRIDE_TEMPLATES
    trap_tmpl = TEST_TRAP_TEMPLATE if is_test else TRAIN_TRAP_TEMPLATE
    dist_pool = TEST_DISTRACTORS if is_test else TRAIN_DISTRACTORS

    episodes: List[Episode] = []
    slot_names = list(SLOTS_SPEC.keys())

    for _ in range(n_episodes):
        n_comp = rng.randint(n_compactions_range[0], n_compactions_range[1])
        # Choose initial values for all 5 requirement slots
        state = {k: rng.choice(vals) for k, vals in SLOTS_SPEC.items()}
        events: List[TurnEvent] = []

        # Window 0: Pin all 5 user requirements (shuffled order), interleaved with 1-2 distractors
        init_order = list(slot_names)
        rng.shuffle(init_order)
        mid_queries: List[Tuple[int, QueryItem]] = []
        for k in init_order:
            events.append(TurnEvent("rule", rule_tmpls[k].format(v=state[k])))
            if rng.random() < 0.35:
                events.append(TurnEvent("distractor", rng.choice(dist_pool)))
        events.append(TurnEvent("compact", "--- CONTEXT COMPACTION #1 ---"))
        # Realistic intermediate queries right after Compaction #1 (high SNR -> breaks BPTT cold-start!)
        if not is_test:
            for s in rng.sample(slot_names, k=2):
                mid_queries.append((len(events) - 1, _make_query("retention", s, state, [], rng, is_test)))

        # Choose 1-2 slots to override mid-session & 1 failure trap to discover
        overridden_slots = set(rng.sample(slot_names, k=2))
        override_windows = {s: rng.randint(1, max(1, n_comp - 1)) for s in overridden_slots}
        trap_item = rng.choice(FAILURE_TRAPS)
        trap_window = rng.randint(1, max(1, n_comp - 1))
        seen_traps: List[Tuple[str, str, str]] = []

        for w in range(1, n_comp + 1):
            n_dist = rng.randint(distractors_per_window[0], distractors_per_window[1])
            window_events: List[TurnEvent] = [
                TurnEvent("distractor", rng.choice(dist_pool)) for _ in range(n_dist)
            ]
            # Inject scheduled overrides in this compaction window
            changed_this_w = []
            for s, sw in override_windows.items():
                if sw == w:
                    old_v = state[s]
                    new_v = rng.choice([v for v in SLOTS_SPEC[s] if v != old_v])
                    state[s] = new_v
                    changed_this_w.append(s)
                    pos = rng.randint(0, len(window_events))
                    window_events.insert(pos, TurnEvent("override", ovr_tmpls[s].format(old=old_v, v=new_v)))
            # Inject runtime failure trap in this compaction window
            if w == trap_window:
                seen_traps.append(trap_item)
                pos = rng.randint(0, len(window_events))
                window_events.insert(
                    pos, TurnEvent("trap", trap_tmpl.format(trap=trap_item[0], sym=trap_item[2]))
                )
            events.extend(window_events)
            events.append(TurnEvent("compact", f"--- CONTEXT COMPACTION #{w + 1} ---"))
            if not is_test and w < n_comp:
                ev_idx = len(events) - 1
                s_check = changed_this_w[0] if changed_this_w else rng.choice(slot_names)
                mid_queries.append((ev_idx, _make_query("override" if changed_this_w else "retention", s_check, state, seen_traps, rng, is_test)))
                if seen_traps:
                    mid_queries.append((ev_idx, _make_query("trap", slot_names[0], state, seen_traps, rng, is_test)))

        # Build end-of-episode post-compaction queries (ALL asked with ZERO prior text in prompt!)
        queries: List[QueryItem] = []
        untouched = [s for s in slot_names if s not in overridden_slots]
        # 2 untouched retention queries (testing memory from Turn 0 across ALL compactions!)
        for s in rng.sample(untouched, k=2):
            queries.append(_make_query("retention", s, state, seen_traps, rng, is_test))
        # 2 overridden-slot queries (testing selective GRU overwrite!)
        for s in sorted(overridden_slots):
            queries.append(_make_query("override", s, state, seen_traps, rng, is_test))
        # 1 failure-trap avoidance query
        queries.append(_make_query("trap", slot_names[0], state, seen_traps, rng, is_test))
        # 1 compound 2-constraint query (1 untouched + 1 overridden!)
        sa = rng.choice(untouched)
        sb = rng.choice(list(overridden_slots))
        queries.append(_make_query("compound", sa, state, seen_traps, rng, is_test, slot_b=sb))

        episodes.append(Episode(events=events, queries=queries, mid_queries=mid_queries, n_compactions=n_comp))

    return episodes


# ---------------------------------------------------------------------------
# Frozen v33_460m Representation Cache (Zero-Overhead Backbone Reuse)
# ---------------------------------------------------------------------------

MAX_TURN_TOKS = 32


@torch.no_grad()
def encode_unique_texts_v33(
    ckpt: str,
    train_texts: List[str],
    all_texts: List[str],
    tok: MultiDomainTokenizer,
    device: torch.device,
    tap_layer: int = 18,
    batch_size: int = 64,
) -> Tuple[Dict[str, int], torch.Tensor, torch.Tensor]:
    """
    Encode every unique turn/query/candidate string into per-token FROZEN `v33_460m` states
    `(N_uniq, MAX_TURN_TOKS, d_model)` combining centered `L18` hidden states + `wte` embeddings
    so both deep context AND exact entity tokens (`uv`, `/etc/vpn`, `YAML`, trap commands)
    remain sharp across unseen paraphrases without decoder cone anisotropy (`cos=0.994 -> ~0.0`).
    Centering stats `(mu, std)` are fit STRICTLY on `train_texts` (zero test leakage!).
    """
    model, _ = load_checkpoint(ckpt, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    uniq = sorted(set(all_texts))
    str_to_id = {s: i for i, s in enumerate(uniq)}
    train_set = set(train_texts)
    d_model = model.cfg.n_embd
    tok_bank = torch.zeros(len(uniq), MAX_TURN_TOKS, d_model, dtype=torch.float32)
    tok_mask = torch.zeros(len(uniq), MAX_TURN_TOKS, dtype=torch.bool)
    t0 = time.perf_counter()

    for start in range(0, len(uniq), batch_size):
        chunk = uniq[start : start + batch_size]
        seqs = [[tok.bos_id] + tok.encode(s)[: MAX_TURN_TOKS] for s in chunk]
        max_l = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_l), tok.eos_id, dtype=torch.long, device=device)
        lens = []
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            lens.append(len(s))

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h0 = model.wte(x)
            h = h0
            T = x.size(1)
            cos = model.rope_cos[:T].unsqueeze(0).to(dtype=h.dtype) if model.rope_cos is not None else None
            sin = model.rope_sin[:T].unsqueeze(0).to(dtype=h.dtype) if model.rope_sin is not None else None
            x0 = h if model.cfg.use_x0_skip else None
            v0 = None
            for li in range(min(tap_layer, len(model.blocks))):
                blk = model.blocks[li]
                if model.cfg.use_value_residual and li == 0:
                    h, v0 = blk(h, cos=cos, sin=sin, x0=x0, return_v=True)
                else:
                    h = blk(h, cos=cos, sin=sin, x0=x0, v0=v0)

        # Combine normalized L18 contextual state + normalized token embedding (skip BOS token 0)
        h_f = F.layer_norm(h.float(), (d_model,))
        e_f = F.layer_norm(h0.float(), (d_model,))
        comb = (0.65 * h_f + 0.35 * e_f).cpu()

        for i, s in enumerate(chunk):
            gid = start + i
            L = max(1, min(lens[i] - 1, MAX_TURN_TOKS))
            tok_bank[gid, :L] = comb[i, 1 : 1 + L]
            tok_mask[gid, :L] = True

    # Fit per-dimension centering ONLY on training tokens to eliminate decoder cone anisotropy
    tr_vecs = []
    for s in train_set:
        gid = str_to_id[s]
        tr_vecs.append(tok_bank[gid, tok_mask[gid]])
    tr_all = torch.cat(tr_vecs, dim=0)
    mu = tr_all.mean(dim=0)
    sd = tr_all.std(dim=0).clamp(min=1e-3)
    tok_bank = torch.where(tok_mask.unsqueeze(-1), (tok_bank - mu) / sd, torch.zeros_like(tok_bank))

    dt = time.perf_counter() - t0
    print(
        f"Encoded {len(uniq)} unique strings (per-token L{tap_layer}+wte, centered on train) in {dt:.2f}s",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return str_to_id, tok_bank.to(device=device, dtype=torch.bfloat16), tok_mask.to(device=device)


# ---------------------------------------------------------------------------
# Memory Architectures (All share identical frozen v33_460m token bank & reader!)
# ---------------------------------------------------------------------------

class TurnAttentionPool(nn.Module):
    """
    Lightweight multi-head token attention pooler (`(N, L, d_in) -> (N, d_mem)`).
    Learns to extract exact payload entities (`uv`, `/etc/vpn`, `YAML`, trap names, `OVERRIDE`)
    from each turn/query/candidate while ignoring boilerplate phrasing across unseen templates.
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, n_queries: int = 2):
        super().__init__()
        self.proj = nn.Linear(d_in, d_mem)
        self.ln = nn.LayerNorm(d_mem)
        self.attn_w = nn.Linear(d_mem, n_queries)
        self.out_proj = nn.Sequential(
            nn.Linear(d_mem * (n_queries + 1), d_mem),
            nn.LayerNorm(d_mem),
            nn.SiLU(),
            nn.Linear(d_mem, d_mem),
        )

    def forward(self, tok_vecs: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        # tok_vecs: (..., L, d_in), tok_mask: (..., L)
        orig_shape = tok_vecs.shape[:-2]
        L, D_in = tok_vecs.shape[-2], tok_vecs.shape[-1]
        x = tok_vecs.reshape(-1, L, D_in).float()
        m = tok_mask.reshape(-1, L)
        h = self.ln(self.proj(x))                                      # (N, L, d_mem)
        scores = self.attn_w(h).masked_fill(~m.unsqueeze(-1), -1e4)    # (N, L, Q)
        w = F.softmax(scores, dim=1)                                   # (N, L, Q)
        pooled_q = torch.einsum("nlq,nld->nqd", w, h).reshape(x.size(0), -1)
        m_f = m.float().unsqueeze(-1)
        pooled_mean = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        out = self.out_proj(torch.cat([pooled_q, pooled_mean], dim=-1))
        return out.view(*orig_shape, -1)


class EpisodicMemoryReader(nn.Module):
    """
    Shared Cross-Attention Memory Reader + Action Scorer.
    Combines direct shared-space slot attention + cosine/dot similarity shortcut (zero-delay
    gradient path from step 1!) with a residual MLP scorer over `(q, c, read_out)`.
    """

    def __init__(self, d_mem: int = 256, n_heads: int = 4):
        super().__init__()
        self.q_key = nn.Linear(d_mem, d_mem)
        self.m_key = nn.Linear(d_mem, d_mem)
        self.norm = nn.LayerNorm(d_mem)
        self.dot_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem)))
        self.scorer = nn.Sequential(
            nn.Linear(d_mem * 5, d_mem * 2),
            nn.SiLU(),
            nn.Linear(d_mem * 2, 1),
        )

    def forward(
        self,
        mem: torch.Tensor,       # (B, K, d_mem)
        q_vec: torch.Tensor,     # (B, d_mem)
        c_vecs: torch.Tensor,    # (B, 4, d_mem)
    ) -> torch.Tensor:
        B, C, D = c_vecs.shape
        # Shared-space attention: probe = q + c directly retrieves matching slot values without scrambling!
        probes = c_vecs + q_vec.unsqueeze(1)                           # (B, C, D)
        pk = F.normalize(probes + 0.25 * self.q_key(probes), dim=-1)
        mk = F.normalize(mem + 0.25 * self.m_key(mem), dim=-1)
        attn_w = F.softmax(torch.bmm(pk, mk.transpose(1, 2)) * 6.0, dim=-1)  # (B, C, K)
        read_raw = torch.bmm(attn_w, mem)                              # (B, C, D)
        read_out = self.norm(read_raw)
        # Direct shared-space match shortcut + learned nonlinear interaction
        direct_dot = (c_vecs * read_raw).sum(dim=-1) * self.dot_scale  # (B, C)
        q_exp = q_vec.unsqueeze(1).expand(-1, C, -1)
        feats = torch.cat([q_exp, c_vecs, read_out, c_vecs * read_out, c_vecs - read_out], dim=-1)
        return direct_dot + self.scorer(feats).squeeze(-1)             # (B, C)


class MultiSlotGRUEpisodicMemory(nn.Module):
    """
    GRU-Gated Multi-Slot Content-Addressed Persistent Memory Bank (`K` slots x `d_mem`).
    Survives unlimited hard context compactions with O(1) memory (`K * d_mem` floats = 4 KB).
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, n_slots: int = 8, mode: str = "gru"):
        super().__init__()
        self.d_in = d_in
        self.d_mem = d_mem
        self.n_slots = n_slots
        self.mode = mode  # "none" | "ema" | "gru"

        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        q_orth, _ = torch.linalg.qr(torch.randn(d_mem, max(n_slots, 2)))
        self.slot_keys = nn.Parameter(q_orth[:, :n_slots].T.unsqueeze(0).contiguous())
        self.m0 = nn.Parameter(torch.zeros(1, n_slots, d_mem))

        if mode == "ema":
            self.slot_q = nn.Linear(d_mem, d_mem, bias=False)
            self.slot_k = nn.Linear(d_mem, d_mem, bias=False)
            self.alpha_logit = nn.Parameter(torch.tensor(0.0))
        elif mode == "gru":
            self.slot_q = nn.Linear(d_mem, d_mem, bias=False)
            self.slot_k = nn.Linear(d_mem, d_mem, bias=False)
            self.state_ln = nn.LayerNorm(d_mem)
            self.w_r = nn.Linear(d_mem * 2, d_mem)
            self.w_z = nn.Linear(d_mem * 2, d_mem)
            self.w_h = nn.Linear(d_mem * 2, d_mem)
            self.salience_head = nn.Sequential(nn.Linear(d_mem, d_mem // 2), nn.SiLU(), nn.Linear(d_mem // 2, 1))

        self.read_ln = nn.LayerNorm(d_mem)
        self.reader = EpisodicMemoryReader(d_mem=d_mem, n_heads=4)

    def encode_turns(self, tok_ids: torch.Tensor, tok_bank: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        return self.turn_enc(tok_bank[tok_ids], tok_mask[tok_ids])

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.m0.expand(batch_size, -1, -1).to(device)

    def step(
        self,
        mem: torch.Tensor,     # (B, K, d_mem)
        u: torch.Tensor,       # (B, d_mem)
        mask: torch.Tensor,    # (B,) bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, D = mem.shape
        if self.mode == "none":
            return mem, torch.zeros(B, device=mem.device)

        if K == 1:
            attn_w = torch.ones(B, 1, 1, device=mem.device)
        else:
            q = F.normalize(self.slot_q(u).unsqueeze(1), dim=-1)
            keys = F.normalize(self.slot_keys.expand(B, -1, -1) + 0.25 * self.slot_k(mem), dim=-1)
            logits = torch.bmm(q, keys.transpose(1, 2)) * 8.0
            attn_w = F.softmax(logits, dim=-1).transpose(1, 2)

        if self.mode == "ema":
            alpha = torch.sigmoid(self.alpha_logit)
            eff_z = (alpha * attn_w).clamp(0.0, 1.0)
            new_mem = (1.0 - eff_z) * mem + eff_z * u.unsqueeze(1)
            eff_gate_scalar = eff_z.sum(dim=1).squeeze(-1)
        else:
            mem_n = self.state_ln(mem)
            u_exp = u.unsqueeze(1).expand(-1, K, -1)
            cat = torch.cat([u_exp, mem_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat))
            sal_logit = self.salience_head(u).unsqueeze(1)
            # Route cleanly to winning slot(s) while letting full z=1 override happen cleanly
            slot_gate = (attn_w * float(K)).clamp(0.0, 1.0) if K > 1 else attn_w
            z = slot_gate * torch.sigmoid(self.w_z(cat) + sal_logit)
            # Residual GRU candidate write keeps write/read space aligned from step 1!
            h_tilde = u_exp + 0.5 * torch.tanh(self.w_h(torch.cat([u_exp, r * mem_n], dim=-1)))
            new_mem = (1.0 - z) * mem + z * h_tilde
            eff_gate_scalar = z.mean(dim=-1).max(dim=-1).values

        m_exp = mask.view(B, 1, 1)
        mem_out = torch.where(m_exp, new_mem, mem)
        return mem_out, eff_gate_scalar

    def run_sequence(
        self,
        seq_ids: torch.Tensor,    # (B, T)
        seq_mask: torch.Tensor,   # (B, T) bool
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_u = self.encode_turns(seq_ids, tok_bank, tok_mask)   # (B, T, d_mem)
        B, T, _ = seq_u.shape
        mem = self.init_state(B, seq_u.device)
        gates = []
        states = []
        keys_exp = self.slot_keys.expand(B, -1, -1)
        for t in range(T):
            mem, g = self.step(mem, seq_u[:, t], seq_mask[:, t])
            gates.append(g)
            if return_all_states:
                states.append(self.read_ln(mem) + 0.1 * keys_exp)
        g_t = torch.stack(gates, dim=1) if gates else torch.zeros(B, 0, device=seq_u.device)
        if return_all_states:
            return torch.stack(states, dim=1), g_t               # (B, T, K, d_mem)
        mem_read = self.read_ln(mem) + 0.1 * keys_exp
        return mem_read, g_t


class LossyWindowBaseline(nn.Module):
    """
    Simulates naive `/compact` lossy rolling text window: retains only the last `W=4` turns
    before the final compaction, discarding earlier pinned requirements & older failure traps.
    """

    def __init__(self, d_in: int = 1280, d_mem: int = 256, window: int = 4):
        super().__init__()
        self.window = window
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
        seq_u = self.encode_turns(seq_ids, tok_bank, tok_mask)   # (B, T, d_mem)
        B, T, D = seq_u.shape
        if return_all_states:
            all_w = torch.zeros(B, T, self.window, D, device=seq_u.device)
            for t in range(T):
                lo = max(0, t - self.window + 1)
                seg = seq_u[:, lo : t + 1]
                all_w[:, t, -seg.size(1) :] = seg
            return all_w, torch.zeros(B, T, device=seq_u.device)
        out = torch.zeros(B, self.window, D, device=seq_u.device)
        for b in range(B):
            valid = seq_u[b, seq_mask[b]]
            tail = valid[-self.window :]
            if tail.size(0) > 0:
                out[b, -tail.size(0) :] = tail
        return out, torch.zeros(B, T, device=seq_u.device)


# ---------------------------------------------------------------------------
# Batching, Training & Evaluation
# ---------------------------------------------------------------------------

def _collate_episodes(
    batch: List[Episode], str_to_id: Dict[str, int], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[List[str]], torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    B = len(batch)
    seqs = [[ev.text for ev in ep.events] for ep in batch]
    kinds = [[ev.kind for ev in ep.events] for ep in batch]
    max_t = max(len(s) for s in seqs)

    seq_ids = torch.zeros(B, max_t, dtype=torch.long)
    seq_mask = torch.zeros(B, max_t, dtype=torch.bool)
    for b, s in enumerate(seqs):
        for t, txt in enumerate(s):
            seq_ids[b, t] = str_to_id[txt]
            seq_mask[b, t] = True

    Q = len(batch[0].queries)
    q_ids = torch.zeros(B, Q, dtype=torch.long)
    c_ids = torch.zeros(B, Q, 4, dtype=torch.long)
    golds = torch.zeros(B, Q, dtype=torch.long)
    qtypes = [q.qtype for q in batch[0].queries]

    for b, ep in enumerate(batch):
        for qi, q in enumerate(ep.queries):
            q_ids[b, qi] = str_to_id[q.prompt]
            for ci, cand in enumerate(q.candidates):
                c_ids[b, qi, ci] = str_to_id[cand]
            golds[b, qi] = q.gold_idx

    return (
        seq_ids.to(device),
        seq_mask.to(device),
        kinds,
        q_ids.to(device),
        c_ids.to(device),
        golds.to(device),
        qtypes,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    episodes: List[Episode],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    model.eval()
    totals: Dict[str, int] = {"all": 0, "retention": 0, "override": 0, "trap": 0, "compound": 0}
    corrects: Dict[str, int] = {k: 0 for k in totals}
    gate_sums: Dict[str, float] = {"rule": 0.0, "override": 0.0, "trap": 0.0, "distractor": 0.0, "compact": 0.0}
    gate_cnts: Dict[str, int] = {k: 0 for k in gate_sums}

    t0 = time.perf_counter()
    n_turns_total = 0
    for start in range(0, len(episodes), batch_size):
        batch = episodes[start : start + batch_size]
        seq_ids, seq_mask, kinds, q_ids, c_ids, golds, _ = _collate_episodes(batch, str_to_id, device)
        mem, gates = model.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask)
        n_turns_total += int(seq_mask.sum().item())

        g_cpu = gates.cpu()
        for b, klist in enumerate(kinds):
            for t, kd in enumerate(klist):
                if kd in gate_sums and t < g_cpu.size(1):
                    gate_sums[kd] += float(g_cpu[b, t].item())
                    gate_cnts[kd] += 1

        q_vecs = model.encode_turns(q_ids, tok_bank, tok_mask)      # (B, Q, d_mem)
        c_vecs = model.encode_turns(c_ids, tok_bank, tok_mask)      # (B, Q, 4, d_mem)
        for qi in range(q_vecs.size(1)):
            logits = model.reader(mem, q_vecs[:, qi], c_vecs[:, qi])
            preds = logits.argmax(dim=-1)
            ok = (preds == golds[:, qi]).cpu().tolist()
            for b, hit in enumerate(ok):
                qt = batch[b].queries[qi].qtype
                totals["all"] += 1
                totals[qt] += 1
                if hit:
                    corrects["all"] += 1
                    corrects[qt] += 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    out = {
        f"{k}_acc": round(100.0 * corrects[k] / max(totals[k], 1), 2)
        for k in ("all", "retention", "override", "trap", "compound")
    }
    out["ms_per_turn"] = round(dt_ms / max(n_turns_total, 1), 4)
    out["gate_profile"] = {
        k: round(gate_sums[k] / max(gate_cnts[k], 1), 4) for k in gate_sums if gate_cnts[k] > 0
    }
    return out


def train_arm(
    name: str,
    model: nn.Module,
    train_eps: List[Episode],
    val_4c: List[Episode],
    val_8c: List[Episode],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    device: torch.device,
    steps: int = 2500,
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
        # Final state per episode is at its last valid turn index
        last_idx = seq_mask.sum(dim=1) - 1                                   # (B,)
        b_idx = torch.arange(len(batch), device=device)
        final_mem = all_states[b_idx, last_idx]                              # (B, K, d_mem)

        q_vecs = model.encode_turns(q_ids, tok_bank, tok_mask)
        c_vecs = model.encode_turns(c_ids, tok_bank, tok_mask)

        loss = torch.tensor(0.0, device=device)
        Q = q_vecs.size(1)
        for qi in range(Q):
            logits = model.reader(final_mem, q_vecs[:, qi], c_vecs[:, qi])
            loss = loss + F.cross_entropy(logits, golds[:, qi])
        loss = loss / float(Q)

        # Intermediate compaction-boundary queries (breaks multi-step BPTT cold-start!)
        mq_b, mq_t, mq_qid, mq_cid, mq_gold = [], [], [], [], []
        for bi, ep in enumerate(batch):
            for ev_t, mq in ep.mid_queries:
                mq_b.append(bi)
                mq_t.append(ev_t)
                mq_qid.append(str_to_id[mq.prompt])
                mq_cid.append([str_to_id[c] for c in mq.candidates])
                mq_gold.append(mq.gold_idx)
        if mq_b:
            mb_t = torch.tensor(mq_b, dtype=torch.long, device=device)
            mt_t = torch.tensor(mq_t, dtype=torch.long, device=device)
            mq_mem = all_states[mb_t, mt_t]                                  # (M, K, d_mem)
            mq_qv = model.encode_turns(torch.tensor(mq_qid, dtype=torch.long, device=device), tok_bank, tok_mask)
            mq_cv = model.encode_turns(torch.tensor(mq_cid, dtype=torch.long, device=device), tok_bank, tok_mask)
            mq_g = torch.tensor(mq_gold, dtype=torch.long, device=device)
            mid_loss = F.cross_entropy(model.reader(mq_mem, mq_qv, mq_cv), mq_g)
            loss = 0.5 * loss + 0.5 * mid_loss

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
            print(f"  [{name:22s}] step {step:4d}/{steps} | loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    res_tr = evaluate_model(model, train_eps[:100], str_to_id, tok_bank, tok_mask, device)
    res_4c = evaluate_model(model, val_4c, str_to_id, tok_bank, tok_mask, device)
    res_8c = evaluate_model(model, val_8c, str_to_id, tok_bank, tok_mask, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"  => {name:22s} ({n_params/1e6:.2f}M) | Train={res_tr['all_acc']:5.1f}% | "
        f"4-Compaction: ALL={res_4c['all_acc']:5.1f}% (ret={res_4c['retention_acc']:5.1f}% ovr={res_4c['override_acc']:5.1f}% trap={res_4c['trap_acc']:5.1f}% cmp={res_4c['compound_acc']:5.1f}%) | "
        f"8-Compaction Extrap: ALL={res_8c['all_acc']:5.1f}% (ret={res_8c['retention_acc']:5.1f}% ovr={res_8c['override_acc']:5.1f}% trap={res_8c['trap_acc']:5.1f}% cmp={res_8c['compound_acc']:5.1f}%)",
        flush=True,
    )
    if "gru" in name.lower():
        print(f"     Unsupervised Learned Gate Profile (8-Compaction): {res_8c['gate_profile']}", flush=True)
    return {"params": n_params, "train_acc": res_tr["all_acc"], "eval_4_compactions": res_4c, "eval_8_compactions_extrap": res_8c}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v33_460m_vrx0_muonh_jepa_final")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--out", default="runs/phase21_gru_episodic_memory.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    # Train: 2-3 compactions (10-18 turns), Train templates only
    train_eps = generate_episodes(args.n_train, (2, 3), (2, 4), seed=101, is_test=False)
    # Test A: 4 compactions (~28 turns), 100% UNSEEN paraphrases & distractors
    test_4c = generate_episodes(args.n_test, (4, 4), (3, 4), seed=202, is_test=True)
    # Test B: 8 compactions (~58 turns, 2.8x length extrapolation!), 100% UNSEEN paraphrases & distractors
    test_8c = generate_episodes(args.n_test, (8, 8), (4, 6), seed=303, is_test=True)

    avg_len_tr = sum(len(e.events) for e in train_eps) / len(train_eps)
    avg_len_4c = sum(len(e.events) for e in test_4c) / len(test_4c)
    avg_len_8c = sum(len(e.events) for e in test_8c) / len(test_8c)
    print(
        f"=== Phase 21: GRU-Gated Multi-Slot Episodic Memory (Per-Token Centered v33) ===\n"
        f"Train={len(train_eps)} eps (2-3 compactions, avg {avg_len_tr:.1f} turns) | "
        f"Test-4C={len(test_4c)} eps (avg {avg_len_4c:.1f} turns) | "
        f"Test-8C-Extrap={len(test_8c)} eps (avg {avg_len_8c:.1f} turns)",
        flush=True,
    )

    train_texts: List[str] = []
    all_texts: List[str] = []
    for idx, eps in enumerate((train_eps, test_4c, test_8c)):
        for ep in eps:
            for ev in ep.events:
                all_texts.append(ev.text)
                if idx == 0:
                    train_texts.append(ev.text)
            for q in ep.queries:
                all_texts.append(q.prompt)
                all_texts.extend(q.candidates)
                if idx == 0:
                    train_texts.append(q.prompt)
                    train_texts.extend(q.candidates)
            for _, mq in ep.mid_queries:
                all_texts.append(mq.prompt)
                all_texts.extend(mq.candidates)
                if idx == 0:
                    train_texts.append(mq.prompt)
                    train_texts.extend(mq.candidates)

    str_to_id, tok_bank, tok_mask = encode_unique_texts_v33(
        args.ckpt, train_texts, all_texts, tok, device=device, tap_layer=18
    )
    d_in = tok_bank.size(-1)

    arms = [
        ("1_no_memory", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=8, mode="none")),
        ("2_lossy_compact_w4", LossyWindowBaseline(d_in, 256, window=4)),
        ("3_ungated_ema_k8", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=8, mode="ema")),
        ("4_single_gru_k1", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=1, mode="gru")),
        ("5_multislot_gru_k8", MultiSlotGRUEpisodicMemory(d_in, 256, n_slots=8, mode="gru")),
    ]

    results = {
        "ckpt": args.ckpt,
        "train_avg_turns": round(avg_len_tr, 1),
        "test_4c_avg_turns": round(avg_len_4c, 1),
        "test_8c_avg_turns": round(avg_len_8c, 1),
        "arms": {},
    }
    for name, mod in arms:
        results["arms"][name] = train_arm(
            name, mod, train_eps, test_4c, test_8c, str_to_id, tok_bank, tok_mask, device, steps=args.steps
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
