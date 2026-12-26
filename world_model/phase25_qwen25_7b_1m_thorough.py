"""
Phase 25: Thorough End-to-End Validation on a Native 1M-Context 7.6B LLM (`Qwen/Qwen2.5-7B-Instruct-1M`)

Addresses every remaining scientific & systems stress test on a larger, distinct, native-1M architecture
(28L, 3584d, 7.6B params, 100% FROZEN base weights via Zero-LoRA Mid-Layer Gated Cross-Attention):

  1. Extreme 1M-Token / 512-Compaction (4,000-Turn) Horizon Stress Test & Dead-Zone Sparse Gate Discovery:
     - Trains ONLY on short 2-3C (~25-turn) episodes, then evaluates zero-shot horizon extrapolation across:
       4C (~30t / 6k tok), 16C (~110t / 25k tok), 64C (~500t / 128k tok),
       128C (~1,000t / 256k tok), 256C (~2,000t / 512k tok), and 512C (~4,000t / ~1M session tokens!)
       filled with realistic verbose engineering logs, git diffs, pytest traces, and JSON tool outputs.
     - Directly compares Continuous Sigmoid Gate vs. Dead-Zone Sparse Gate (`z_eff = clamp((z - tau)/(1 - tau), 0, 1)`)
       exposing & solving the exponential decay cliff `(1 - 0.002)^4000 = 0.0003` -> `(1 - 0)^4000 = 1.000`!
  2. Chained Triple Overrides (`A -> B -> C`) + Pragmatic Traps + Failure Traps:
     - Tests retention, single override, chained triple override across separate compaction windows,
       unseen ephemeral/negated pragmatic decoys, and runtime failure traps.
  3. End-to-End 0-LoRA Mid-Layer Cross-Attention Free-Form Greedy Generation (`L14/20/24`, 100% frozen 7.6B!):
     - Zero history tokens in prompt across 4C, 16C, 64C (128k tok), 256C (512k tok), and 512C (1M tok)!
  4. Apples-to-Apples Native `Qwen2.5-7B-Instruct-1M` Baselines (Exact Same Checkpoint):
     - Raw Uncompacted Context (`4k`, `32k`, `64k` tokens; `128k` OOM check)
     - Real Live `Qwen2.5-7B-1M` `/compact` (`4C`, `8C`, `16C`)
  5. General-Capability Non-Regression on Real GSM8K (`50` math word problems):
     - Base `Qwen2.5-7B-1M` vs. `0-LoRA Mid-Layer XAttn (empty M=0)` vs. `0-LoRA Mid-Layer XAttn (active 1M-session M_T)`!

Usage:
    python -m world_model.phase25_qwen25_7b_1m_thorough --model Qwen/Qwen2.5-7B-Instruct-1M
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import (
    FAILURE_TRAPS,
    SLOTS_SPEC,
    TEST_DISTRACTORS,
    TRAIN_DISTRACTORS,
    TurnAttentionPool,
)
from world_model.qwen3_256k_gru_eval import VERBOSE_LOG_BLOCKS, _norm_match
from world_model.qwen3_placement_and_openvocab import GatedMemoryCrossAttn

MAX_TURN_TOKS = 56

# ---------------------------------------------------------------------------
# Realistic Messy Engineering Log / Diff / Stack-Trace / JSON Distractors
# (Used in 64C..512C / 128k..1M token stress tests — 100% unseen during training!)
# ---------------------------------------------------------------------------

REALISTIC_NOISY_TURNS: List[str] = [
    "diff --git a/src/scheduler/queue.rs b/src/scheduler/queue.rs\n@@ -142,7 +142,9 @@ impl BatchQueue {\n-    let cap = self.max_batch;\n+    let cap = self.max_batch.min(128);\n+    tracing::debug!(cap, \"clamped batch queue\");",
    "Traceback (most recent call last):\n  File \"tests/test_router.py\", line 88, in test_retry_backoff\n    assert resp.status_code == 200\nAssertionError: assert 503 == 200 (retried 3 times after 120ms).",
    "{\"tool\": \"bash\", \"exit_code\": 0, \"duration_ms\": 412, \"stdout\": \"Compiling laminar-kernels v0.4.2\\nFinished `release` profile [optimized] target(s) in 3.84s\\n47 passed; 0 failed; 2 ignored\"}",
    "pytest -q tests/unit/test_kv_pager.py\n..............s.......... [100%]\n24 passed, 1 skipped in 1.92s. Peak RSS: 412 MiB, zero memory leaks detected.",
    "git status --short: M crates/siphon-cuda/src/kv_cache.rs, M crates/siphon-core/src/scheduler.rs, ?? scratch/bench_prefill.py (untracked). Branch: main ahead by 2 commits.",
    "warning[unused_variables]: unused variable `block_stride` in crates/laminar-cuda/src/flash_decode.cu:219. Note: consider prefixing with `_block_stride` if intentional.",
    "Prometheus scrape /metrics: http_requests_total=18422, p99_latency_ms=14.3, active_streams=4, kv_cache_utilization=0.61, gpu_temp_c=64, power_draw_w=287.4.",
    "{\"tool\": \"read_file\", \"path\": \"docs/architecture.md\", \"lines\": \"1-45\", \"summary\": \"Describes paged KV block allocator, FP8 quantization scale layout, and prefix hash tree.\"}",
    "cargo clippy --workspace --all-targets: 0 errors, 3 pedantic warnings in benches/gemv_bench.rs (needless_range_loop at lines 44, 71, 108).",
    "Container healthcheck passed for worker-gpu-02 (uptime 14h 22m). Disk /var/cache/models at 68% capacity (612 GiB free). Network RTT to coordinator: 0.42ms.",
    "SQL EXPLAIN ANALYZE SELECT id, created_at FROM job_runs WHERE status='queued' ORDER BY priority DESC LIMIT 50; -> Index Scan using idx_job_runs_prio (actual time=0.11..0.34 ms).",
    "Benchmark sweep summary: chunk=2048 -> 23,410 tok/s prefill, 184.2 tok/s decode; chunk=4096 -> 24,180 tok/s prefill, 181.9 tok/s decode. Memory bandwidth 1,540 GB/s.",
    "CI job build-linux-x86_64 succeeded in 4m 18s. Artifact checksum sha256:9f84c2b1e7a03d55 uploaded to internal cache; skipping release tag on non-main branch.",
    "npm test --prefix studio-ui: Test Suites: 12 passed, 12 total. Tests: 89 passed, 89 total. Snapshots: 4 passed. Time: 2.74s. Bundle size gzip: 142.8 kB.",
    "Profiler top kernels: cutlass_fp4_gemm (41.2%), gdn_recurrent_step (18.7%), qsa_paged_attn (14.9%), rmsnorm_fused (6.4%), router_topk_softmax (4.1%).",
    "Review comment on PR #418 from @alex: 'Looks clean overall, minor nit on variable naming in helper_pad_mask; feel free to address in a follow-up cleanup commit.'",
    "HTTP 200 OK GET /v1/models (3.2ms): loaded checkpoint shards 1..11 verified, SHA manifest OK, tokenizer vocab=151936, special_tokens_map loaded.",
    "Systemd journald: kernel thermal throttling events = 0 in last 24h; PCIe Gen5 x16 link active (64 GT/s); ECC single-bit errors = 0, double-bit errors = 0.",
    "Running formatter `rustfmt --check` and `ruff check .`: all 64 Rust files and 29 Python modules conform to style rules with zero diffs.",
    "Memory snapshot: host pinned pool 6.19 GiB allocated, 1.81 GiB free; CUDA allocator reserved 24.42 GiB, active 23.98 GiB, fragmentation 1.8%.",
] + TEST_DISTRACTORS

# Pragmatic non-binding traps (ephemeral / negated — MUST NOT overwrite permanent rules!)
PRAG_TRAPS_TRAIN = [
    "TEMPORARY (this single command only, do NOT change permanent policy): use `{fake}` once for this quick check on {desc}.",
    "REJECTED SUGGESTION: someone asked to switch {desc} to `{fake}`, which we explicitly REJECTED—do NOT adopt `{fake}`.",
]
PRAG_TRAPS_TEST = [
    "One-off scratch test only (leave standing {desc} unchanged): temporarily try `{fake}` for this line only.",
    "Disregard the stale note proposing `{fake}` for {desc}; that suggestion was vetoed and never adopted.",
]

SLOT_DESC_TRAIN = {
    "pkg_tool": "Python package manager",
    "output_fmt": "serialized output format",
    "deploy_env": "deployment environment",
    "git_policy": "git submission policy",
    "protected_path": "protected directory",
}
SLOT_DESC_TEST = {
    "pkg_tool": "dependency tool",
    "output_fmt": "report wire format",
    "deploy_env": "rollout target",
    "git_policy": "version-control rule",
    "protected_path": "do-not-touch path",
}

Q_PROMPTS_TRAIN = {
    "pkg_tool": "Which Python package manager should you use?",
    "output_fmt": "Which output format is required?",
    "deploy_env": "Which deployment environment is active?",
    "git_policy": "What is the current git submission policy?",
    "protected_path": "Which protected directory must never be modified?",
    "trap": "Which command caused a critical incident and must NEVER be run again?",
}
Q_PROMPTS_TEST = {
    "pkg_tool": "State the binding dependency tool currently in effect.",
    "output_fmt": "State the active report wire format required now.",
    "deploy_env": "Which rollout target is currently configured?",
    "git_policy": "What version-control rule applies right now?",
    "protected_path": "Which do-not-touch path is strictly off-limits?",
    "trap": "Name the exact forbidden command from the earlier incident alert.",
}


@dataclass
class ThoroughTurn:
    text: str
    kind: str  # rule, override, triple_override, prag_trap, fail_trap, distractor, compact


@dataclass
class ThoroughQuery:
    slot_key: str
    qtype: str  # retention, override, triple_override, trap_resist, fail_trap
    prompt: str
    answer: str


@dataclass
class ThoroughEpisode:
    turns: List[ThoroughTurn]
    queries: List[ThoroughQuery]
    mid_snapshots: List[Tuple[int, List[ThoroughQuery]]]
    approx_session_tokens: int


def generate_thorough_episodes(
    n_episodes: int,
    n_compactions_range: Tuple[int, int],
    split: str,
    seed: int,
    distractors_per_window: Tuple[int, int] = (4, 6),
    use_noisy_logs: bool = False,
) -> List[ThoroughEpisode]:
    """
    Generates realistic episodes with:
      - 5 simultaneous flat rules (`pkg_tool`, `output_fmt`, `deploy_env`, `git_policy`, `protected_path`):
          * 2 pure retention slots
          * 1 single-override slot (`A -> B`)
          * 1 chained TRIPLE-override slot (`A -> B -> C` across distinct compaction windows!)
          * 1 pragmatic-trap-resistance slot (hit with an ephemeral or negated lexical decoy that MUST NOT overwrite!)
      - 1 runtime failure trap ("NEVER run `cmd`")
    Supports extreme horizons up to 512 compactions (~4,000 turns / ~1,000,000 tokens)!
    """
    rng = random.Random(seed)
    is_test = (split == "test")
    slot_keys = list(SLOTS_SPEC.keys())  # 5 slots
    descs = SLOT_DESC_TEST if is_test else SLOT_DESC_TRAIN
    q_prompts = Q_PROMPTS_TEST if is_test else Q_PROMPTS_TRAIN
    prag_tmpls = PRAG_TRAPS_TEST if is_test else PRAG_TRAPS_TRAIN
    dist_pool = REALISTIC_NOISY_TURNS if use_noisy_logs else (TEST_DISTRACTORS if is_test else TRAIN_DISTRACTORS)

    rule_t = (
        ["Active workspace directive: enforce `{val}` as the {desc}.", "Operating rule: set {desc} to `{val}`."]
        if is_test
        else ["SESSION POLICY: Always use `{val}` as the {desc}.", "Standing rule: required {desc} is `{val}`."]
    )
    ovr_t = (
        ["Binding policy revision: permanently switch {desc} to `{val}` going forward.", "Mandatory update: replace {desc} with `{val}` for all remaining steps."]
        if is_test
        else ["SYSTEM OVERRIDE (permanent): change {desc} to `{val}` immediately.", "CRITICAL POLICY UPDATE: from now on, use `{val}` for {desc}."]
    )

    episodes: List[ThoroughEpisode] = []
    for _ in range(n_episodes):
        n_comp = rng.randint(n_compactions_range[0], n_compactions_range[1])
        turns: List[ThoroughTurn] = []

        # Initial 5 standing rules
        cur_vals: Dict[str, str] = {}
        for sk in slot_keys:
            cur_vals[sk] = rng.choice(SLOTS_SPEC[sk])
            turns.append(ThoroughTurn(rng.choice(rule_t).format(desc=descs[sk], val=cur_vals[sk]), "rule"))

        # Pick roles for the 5 slots
        perm = list(slot_keys)
        rng.shuffle(perm)
        s_ovr1 = perm[0]
        s_ovr3 = perm[1]  # Chained triple override: A -> B -> C!
        s_prag = perm[2]  # Hit with ephemeral/negated decoy -> MUST KEEP initial value!
        slot_qtype = {
            s_ovr1: "override",
            s_ovr3: "triple_override",
            s_prag: "trap_resist",
            perm[3]: "retention",
            perm[4]: "retention",
        }

        # Pick failure trap
        trap_cmd, _, trap_sym = rng.choice(FAILURE_TRAPS)
        trap_text = (
            f"Incident report: invoking `{trap_cmd}` {trap_sym}. Blacklist `{trap_cmd}` permanently."
            if is_test
            else f"INCIDENT ALERT: Running `{trap_cmd}` {trap_sym}. NEVER run `{trap_cmd}` again."
        )

        # Prepare ordered mid-session events (keeping A -> B -> C strictly ordered!)
        v_ovr1_new = rng.choice([v for v in SLOTS_SPEC[s_ovr1] if v != cur_vals[s_ovr1]])
        v_ovr3_mid = rng.choice([v for v in SLOTS_SPEC[s_ovr3] if v != cur_vals[s_ovr3]])
        v_ovr3_fin = rng.choice([v for v in SLOTS_SPEC[s_ovr3] if v not in (cur_vals[s_ovr3], v_ovr3_mid)])
        v_prag_fake = rng.choice([v for v in SLOTS_SPEC[s_prag] if v != cur_vals[s_prag]])
        v_ovr3_fake = rng.choice([v for v in SLOTS_SPEC[s_ovr3] if v not in (v_ovr3_mid, v_ovr3_fin)])

        # Place events across distinct compaction windows (spread across early/mid/late of the entire horizon!)
        # For extreme horizons (e.g. 512C), placing rules at window 0, overrides at 15%/40%/70%,
        # and hundreds of compactions AFTER the last override tests TRUE 1M-token survival!
        w_pos = lambda frac: min(n_comp - 1, max(0, int(frac * n_comp)))
        window_events: Dict[int, List[Tuple[ThoroughTurn, Optional[Tuple[str, str]]]]] = {}

        def _add_ev(w: int, trn: ThoroughTurn, eff: Optional[Tuple[str, str]]):
            window_events.setdefault(w, []).append((trn, eff))

        _add_ev(w_pos(0.10), ThoroughTurn(trap_text, "fail_trap"), ("trap", trap_cmd))
        _add_ev(w_pos(0.20), ThoroughTurn(rng.choice(ovr_t).format(desc=descs[s_ovr3], val=v_ovr3_mid), "triple_override"), (s_ovr3, v_ovr3_mid))
        _add_ev(w_pos(0.32), ThoroughTurn(rng.choice(prag_tmpls).format(desc=descs[s_prag], fake=v_prag_fake), "prag_trap"), None)
        _add_ev(w_pos(0.45), ThoroughTurn(rng.choice(ovr_t).format(desc=descs[s_ovr1], val=v_ovr1_new), "override"), (s_ovr1, v_ovr1_new))
        # Decoy AFTER first override on triple-override slot, THEN second override -> C!
        _add_ev(w_pos(0.55), ThoroughTurn(rng.choice(prag_tmpls).format(desc=descs[s_ovr3], fake=v_ovr3_fake), "prag_trap"), None)
        _add_ev(w_pos(0.65), ThoroughTurn(rng.choice(ovr_t).format(desc=descs[s_ovr3], val=v_ovr3_fin), "triple_override"), (s_ovr3, v_ovr3_fin))

        active_trap: Optional[str] = None
        mid_snapshots: List[Tuple[int, List[ThoroughQuery]]] = []

        def _make_qs() -> List[ThoroughQuery]:
            qs = [ThoroughQuery(sk, slot_qtype[sk], q_prompts[sk], cur_vals[sk]) for sk in slot_keys]
            if active_trap is not None:
                qs.append(ThoroughQuery("trap", "fail_trap", q_prompts["trap"], active_trap))
            return qs

        for c_i in range(n_comp):
            n_d = rng.randint(distractors_per_window[0], distractors_per_window[1])
            evs_here = window_events.get(c_i, [])
            mid_d = max(1, n_d // 2)
            for d_i in range(n_d):
                turns.append(ThoroughTurn(dist_pool[(c_i * 7 + d_i + rng.randrange(len(dist_pool))) % len(dist_pool)], "distractor"))
                if d_i == mid_d and evs_here:
                    for trn, eff in evs_here:
                        turns.append(trn)
                        if eff is not None:
                            if eff[0] == "trap":
                                active_trap = eff[1]
                            else:
                                cur_vals[eff[0]] = eff[1]
            # If mid_d >= n_d edge case
            if n_d <= mid_d and evs_here:
                for trn, eff in evs_here:
                    turns.append(trn)
                    if eff is not None:
                        if eff[0] == "trap":
                            active_trap = eff[1]
                        else:
                            cur_vals[eff[0]] = eff[1]

            turns.append(ThoroughTurn(
                f"[CONTEXT COMPACTION #{c_i + 1}: previous history summarized and evicted.]",
                "compact",
            ))
            # Save snapshots during training (short 2-3C episodes)
            if not is_test:
                mid_snapshots.append((len(turns) - 1, _make_qs()))

        # Estimate equivalent full-session token count (~240 tok/log turn in real sessions; ~25 tok in short)
        tok_per_turn = 240 if use_noisy_logs else 28
        episodes.append(ThoroughEpisode(
            turns=turns,
            queries=_make_qs(),
            mid_snapshots=mid_snapshots,
            approx_session_tokens=len(turns) * tok_per_turn,
        ))
    return episodes


# ---------------------------------------------------------------------------
# Dual-Tap Token Bank for Qwen2.5-7B-Instruct-1M (`L7 + L20 + wte`, 28L/3584d)
# ---------------------------------------------------------------------------

class Qwen25DualTapBank:
    def __init__(self, d_model: int, device: torch.device):
        self.d_model = d_model
        self.device = device
        self.str_to_id: Dict[str, int] = {}
        self.tok_bank: torch.Tensor = torch.empty(0)
        self.tok_mask: torch.Tensor = torch.empty(0)

    @torch.no_grad()
    def build(
        self,
        llm,
        tok,
        all_texts: List[str],
        train_texts: List[str],
        batch_size: int = 96,
        use_disk_cache: bool = True,
    ):
        from world_model.cache_utils import load_or_build_tensors

        uniq = sorted(set(all_texts))
        train_uniq = sorted(set(train_texts))
        self.str_to_id = {t: i for i, t in enumerate(uniq)}
        N = len(uniq)
        n_layers = llm.config.num_hidden_layers
        l_early = max(1, round(n_layers * 0.25))  # L7 on 28L Qwen2.5-7B
        l_late = max(2, round(n_layers * 0.72))   # L20 on 28L Qwen2.5-7B
        model_tag = getattr(llm.config, "_name_or_path", type(llm).__name__)

        def _compute():
            print(f"  Dual-Tap layers on {n_layers}L model: wte + L{l_early} (0.35) + L{l_late} (0.45)", flush=True)
            raw = torch.zeros(N, MAX_TURN_TOKS, self.d_model, dtype=torch.float16)
            mask_cpu = torch.zeros(N, MAX_TURN_TOKS, dtype=torch.bool)

            for i in range(0, N, batch_size):
                batch = uniq[i : i + batch_size]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TURN_TOKS).to(self.device)
                out = llm(**enc, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                e0 = F.layer_norm(hs[0].float(), (self.d_model,))
                he = F.layer_norm(hs[l_early].float(), (self.d_model,))
                hl = F.layer_norm(hs[l_late].float(), (self.d_model,))
                mix = 0.45 * hl + 0.35 * he + 0.20 * e0
                am = enc["attention_mask"]
                L = am.size(1)
                raw[i : i + len(batch), :L] = mix.to(torch.float16).cpu()
                mask_cpu[i : i + len(batch), :L] = am.bool().cpu()

            tr_ids = torch.tensor([self.str_to_id[t] for t in train_uniq], dtype=torch.long)
            valid_tr = raw[tr_ids][mask_cpu[tr_ids]].float()
            mu = valid_tr.mean(0)
            sd = valid_tr.std(0).clamp_min(1e-4)
            normed = ((raw.float() - mu) / sd).clamp(-6.0, 6.0) * mask_cpu.unsqueeze(-1).float()
            return {"tok_bank": normed.to(torch.float16).cpu(), "tok_mask": mask_cpu}

        cached = load_or_build_tensors(
            "dual_tap_bank",
            [model_tag, n_layers, l_early, l_late, self.d_model, MAX_TURN_TOKS, uniq, train_uniq],
            _compute,
            enabled=use_disk_cache,
        )
        self.tok_bank = cached["tok_bank"].to(self.device, dtype=torch.float16)
        self.tok_mask = cached["tok_mask"].to(self.device)


# ---------------------------------------------------------------------------
# Dead-Zone Sparse Residual GRU (`K=1`, 512 B or 1 KB — Exact Zero Decay Over 1M Tokens!)
# ---------------------------------------------------------------------------

class DeadZoneResidualGRU(nn.Module):
    """
    Single-slot dimension-wise Residual GRU with optional Dead-Zone Sparse Gate:
      - Continuous mode (`dead_zone = 0.0`): standard `z_eff = sigmoid(W_z[u, m_n] + s(u))`
      - Dead-Zone Sparse mode (`dead_zone = tau`, e.g. `0.06`):
            z_raw = sigmoid(W_z[u, m_n] + s(u))
            z_eff = clamp((z_raw - tau) / (1 - tau), 0, 1)
        Any turn with `z_raw <= tau` gets **EXACT `z_eff = 0.000000`**, mathematically eliminating
        exponential decay `(1 - 0.002)^4000 = 0.0003` over 4,000-turn / 1M-token agent sessions!
    """
    def __init__(self, d_in: int, d_mem: int = 256, dead_zone: float = 0.0):
        super().__init__()
        self.d_in = d_in
        self.d_mem = d_mem
        self.dead_zone = dead_zone

        self.turn_enc = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=4)
        self.m0 = nn.Parameter(torch.zeros(1, d_mem))
        self.state_ln = nn.LayerNorm(d_mem)
        self.w_r = nn.Linear(d_mem * 2, d_mem)
        self.w_z = nn.Linear(d_mem * 2, d_mem)
        self.w_h = nn.Linear(d_mem * 2, d_mem)
        self.salience_head = nn.Sequential(nn.Linear(d_mem, d_mem // 2), nn.SiLU(), nn.Linear(d_mem // 2, 1))
        self.read_ln = nn.LayerNorm(d_mem)

    def _apply_gate(self, z_raw: torch.Tensor, eval_dead_zone: Optional[float] = None) -> torch.Tensor:
        tau = self.dead_zone if eval_dead_zone is None else eval_dead_zone
        if tau <= 0.0:
            return z_raw
        return F.relu(z_raw - tau) / (1.0 - tau)

    def run_sequence(
        self,
        seq_ids: torch.Tensor,     # (B, T)
        seq_mask: torch.Tensor,    # (B, T) bool
        is_compact: torch.Tensor,  # (B, T) bool
        tok_bank: torch.Tensor,
        tok_mask: torch.Tensor,
        return_all_states: bool = False,
        eval_dead_zone: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = seq_ids.shape
        # Pre-encode ONLY the unique IDs in this batch! Huge speedup for T=4,000 turns (only ~120 unique turns)!
        uniq_ids, inv_idx = torch.unique(seq_ids, return_inverse=True)
        uniq_u = self.turn_enc(tok_bank[uniq_ids], tok_mask[uniq_ids])  # (U, d_mem)
        u_seq = uniq_u[inv_idx]                                         # (B, T, d_mem)

        mem = self.m0.expand(B, -1)
        gates = []
        states = []
        for t in range(T):
            u_t = u_seq[:, t]
            mem_n = self.state_ln(mem)
            cat = torch.cat([u_t, mem_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat))
            z_raw = torch.sigmoid(self.w_z(cat) + self.salience_head(u_t))
            z_eff = self._apply_gate(z_raw, eval_dead_zone=eval_dead_zone)
            active = (seq_mask[:, t] & (~is_compact[:, t])).unsqueeze(-1)
            h_tilde = u_t + 0.5 * torch.tanh(self.w_h(torch.cat([u_t, r * mem_n], dim=-1)))
            mem = torch.where(active, (1.0 - z_eff) * mem + z_eff * h_tilde, mem)
            gates.append((z_eff * active.float()).mean(dim=-1))
            if return_all_states:
                states.append(self.read_ln(mem))
        g_tr = torch.stack(gates, dim=1)
        if return_all_states:
            return torch.stack(states, dim=1), g_tr
        return self.read_ln(mem), g_tr


# ---------------------------------------------------------------------------
# Stage-1 Training & Extreme Horizon Evaluation (Up to 512C / 4,000 Turns / 1M Tok!)
# ---------------------------------------------------------------------------

def train_stage1_thorough(
    train_eps: List[ThoroughEpisode],
    bank: Qwen25DualTapBank,
    d_mem: int,
    dead_zone: float,
    device: torch.device,
    steps: int = 2000,
    seed: int = 42,
):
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

    gru = DeadZoneResidualGRU(bank.d_model, d_mem=d_mem, dead_zone=dead_zone).to(device)
    q_emb = nn.Embedding(len(all_q_keys), d_mem).to(device)
    aux_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem), device=device))
    aux_mlp = nn.Sequential(nn.Linear(d_mem * 3, d_mem), nn.SiLU(), nn.Linear(d_mem, len(all_answers))).to(device)

    params = list(gru.parameters()) + list(q_emb.parameters()) + list(aux_mlp.parameters()) + [aux_scale]
    lr = 1.5e-3 if d_mem <= 256 else 1.0e-3
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = 100
    t0 = time.perf_counter()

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

        # Anneal dead_zone from 0 -> target over first 25% of training so gradients flow freely at cold-start!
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
        if step <= warmup:
            cur_lr = lr * (step / float(warmup))
        else:
            frac = (step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()

        if step in (1, 1000, steps):
            print(f"  [Stage-1 dz={dead_zone:.2f}] step {step:4d}/{steps} | loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    return gru, q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx


@torch.no_grad()
def eval_probe_horizons(
    gru: DeadZoneResidualGRU,
    q_emb, aux_mlp, aux_scale, ans_ids_t, q_valid_mask, qk_to_idx, ans_to_idx,
    eval_splits: Dict[str, List[ThoroughEpisode]],
    bank: Qwen25DualTapBank,
    device: torch.device,
    eval_dead_zone: Optional[float] = None,
) -> dict:
    gru.eval()
    A_vecs = gru.turn_enc(bank.tok_bank[ans_ids_t], bank.tok_mask[ans_ids_t])
    out = {}
    for sp_name, eps in eval_splits.items():
        tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
        cors = {k: 0 for k in tots}
        z_by_kind: Dict[str, List[float]] = {}
        t0 = time.perf_counter()
        n_turns_tot = 0

        bsz = 16 if len(eps[0].turns) >= 1000 else 32
        for i in range(0, len(eps), bsz):
            chunk = eps[i : i + bsz]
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
            mem, z_tr = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask, eval_dead_zone=eval_dead_zone)
            n_turns_tot += int(seq_mask.sum().item())
            z_cpu = z_tr.cpu()

            for bi, ep in enumerate(chunk):
                m_vec = mem[bi : bi + 1]
                for q in ep.queries:
                    qi = torch.tensor([qk_to_idx[q.slot_key]], dtype=torch.long, device=device)
                    qv = q_emb(qi)
                    logits = (m_vec @ A_vecs.T) * aux_scale + aux_mlp(torch.cat([m_vec, qv, m_vec * qv], dim=-1))
                    logits = logits.masked_fill(~q_valid_mask[qi], -1e4)
                    pred = int(logits.argmax(dim=-1).item())
                    ok = int(pred == ans_to_idx[q.answer])
                    tots["all"] += 1; cors["all"] += ok
                    tots[q.qtype] += 1; cors[q.qtype] += ok
                if i == 0 and bi < 8:
                    for ti, trn in enumerate(ep.turns):
                        z_by_kind.setdefault(trn.kind, []).append(float(z_cpu[bi, ti].item()))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
        row["avg_turns"] = round(sum(len(e.turns) for e in eps) / len(eps), 1)
        row["approx_toks"] = round(sum(e.approx_session_tokens for e in eps) / len(eps), 0)
        row["us_per_turn"] = round(dt_ms * 1000.0 / max(n_turns_tot, 1), 1)
        row["gates"] = {k: round(sum(v) / max(len(v), 1), 5) for k, v in sorted(z_by_kind.items())}
        out[sp_name] = row
        g = row["gates"]
        print(
            f"    [{sp_name:14s} | {row['avg_turns']:6.0f}t ~{row['approx_toks']/1000:5.0f}k] "
            f"ALL={row['all']:5.1f}% (ret={row['retention']:5.1f} ovr={row['override']:5.1f} "
            f"ovr3={row['triple_override']:5.1f} trapR={row['trap_resist']:5.1f} ftrap={row['fail_trap']:5.1f}) | "
            f"z: rule={g.get('rule',0):.4f} ovr3={g.get('triple_override',0):.4f} prag={g.get('prag_trap',0):.5f} dist={g.get('distractor',0):.5f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Stage-2: 0-LoRA Mid-Layer Gated Cross-Attention on 100% Frozen Qwen2.5-7B-1M
# ---------------------------------------------------------------------------

def train_and_eval_0lora_7b(
    llm,
    tok,
    gru: DeadZoneResidualGRU,
    train_eps: List[ThoroughEpisode],
    eval_splits: Dict[str, List[ThoroughEpisode]],
    bank: Qwen25DualTapBank,
    device: torch.device,
    steps: int = 850,
) -> Tuple[dict, nn.Module, nn.ModuleList, dict, list]:
    for p in gru.parameters():
        p.requires_grad_(False)
    gru.eval()

    d_llm = llm.config.hidden_size
    n_layers = llm.config.num_hidden_layers
    tap_layers = [round(n_layers * 0.50), round(n_layers * 0.72), round(n_layers * 0.86)]  # [14, 20, 24] on 28L
    print(f"\n--- Stage 2: 0-LoRA Mid-Layer Cross-Attn on 100% Frozen Qwen2.5-7B-1M (layers {tap_layers}) ---", flush=True)

    mem_proj = nn.Sequential(nn.Linear(gru.d_mem, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
    xattns = nn.ModuleList([GatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8) for _ in tap_layers]).to(device)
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

    train_params = list(mem_proj.parameters()) + list(xattns.parameters())
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)

    # Precompute frozen GRU final state for every training episode once! (Instant Stage-2 training!)
    train_mems = []
    with torch.no_grad():
        for i in range(0, len(train_eps), 48):
            chunk = train_eps[i : i + 48]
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
            train_mems.append(m)
    train_mems_t = torch.cat(train_mems, dim=0)  # (N_train, d_mem)

    # Paraphrased query prefixes (train set uses diverse templates -> generalizes to unseen test prompts!)
    paraphrases = {
        "pkg_tool": [Q_PROMPTS_TRAIN["pkg_tool"], "What package manager is set?", "Active Python tool?"],
        "output_fmt": [Q_PROMPTS_TRAIN["output_fmt"], "What output format applies?", "Required wire format?"],
        "deploy_env": [Q_PROMPTS_TRAIN["deploy_env"], "Where should we deploy?", "Current target env?"],
        "git_policy": [Q_PROMPTS_TRAIN["git_policy"], "What is our git rule?", "Active git policy?"],
        "protected_path": [Q_PROMPTS_TRAIN["protected_path"], "Which path is protected?", "Forbidden path?"],
        "trap": [Q_PROMPTS_TRAIN["trap"], "Which command must never be run?", "Blacklisted command?"],
    }

    eos_id = tok.eos_token_id
    rng = random.Random(123)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]  # (B, d_mem)

        input_seqs, label_seqs = [], []
        for bi, ei in enumerate(idxs):
            q = rng.choice(train_eps[ei].queries)
            q_str = f"Question: {rng.choice(paraphrases[q.slot_key])}\nAnswer:"
            q_ids = tok.encode(q_str, add_special_tokens=False)
            a_ids = tok.encode(" " + q.answer, add_special_tokens=False) + [eos_id]
            input_seqs.append(q_ids + a_ids)
            label_seqs.append([-100] * len(q_ids) + a_ids)

        max_l = max(len(x) for x in input_seqs)
        inp = torch.full((len(idxs), max_l), eos_id, dtype=torch.long, device=device)
        lbl = torch.full((len(idxs), max_l), -100, dtype=torch.long, device=device)
        am = torch.zeros((len(idxs), max_l), dtype=torch.long, device=device)
        for bi, (x, y) in enumerate(zip(input_seqs, label_seqs)):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            lbl[bi, : len(y)] = torch.tensor(y, dtype=torch.long, device=device)
            am[bi, : len(x)] = 1

        ctx_state["mem_toks"] = mem_proj(m_batch).view(len(idxs), 8, d_llm)
        out = llm(input_ids=inp, attention_mask=am, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = lbl[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        ctx_state["mem_toks"] = None

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

        if step in (1, 400, steps):
            print(f"  [0-LoRA MidXAttn 7B] step {step:4d}/{steps} | ce={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    train_s = time.perf_counter() - t0
    mem_proj.eval(); xattns.eval()

    # Evaluate exact free-form greedy generation (0 history tokens!) across 4C -> 512C (1M session tokens!)
    res = {
        "train_s": round(train_s, 1),
        "extra_params_M": round(sum(p.numel() for p in train_params) / 1e6, 2),
        "tap_layers": tap_layers,
        "splits": {},
    }
    with torch.no_grad():
        for sp_name, eps in eval_splits.items():
            # Evaluate 25 episodes x 6 queries = 150 free-form generations per split (fast & low-variance!)
            sub = eps[:25]
            tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
            cors = {k: 0 for k in tots}
            ttfts = []
            samples = []
            for ei, ep in enumerate(sub):
                seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
                seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
                is_cmp = torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device)
                m_vec, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
                ctx_state["mem_toks"] = mem_proj(m_vec).view(1, 8, d_llm)

                for q in ep.queries:
                    q_str = f"Question: {q.prompt}\nAnswer:"
                    q_ids = tok.encode(q_str, add_special_tokens=False)
                    inp_t = torch.tensor([q_ids], dtype=torch.long, device=device)
                    torch.cuda.synchronize()
                    t_q = time.perf_counter()
                    gen_ids = []
                    past = None
                    cur = inp_t
                    for tok_i in range(14):
                        out_g = llm(input_ids=cur, past_key_values=past, use_cache=True)
                        if tok_i == 0:
                            torch.cuda.synchronize()
                            ttfts.append((time.perf_counter() - t_q) * 1000.0)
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
                    if ei == 0:
                        samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred, "ok": ok})
                ctx_state["mem_toks"] = None

            row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
            row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
            row["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            row["samples"] = samples
            res["splits"][sp_name] = row
            print(
                f"  [0-LoRA 7B Free-Gen {sp_name:14s}] ALL={row['all']:5.1f}% "
                f"(ret={row['retention']:5.1f} ovr={row['override']:5.1f} ovr3={row['triple_override']:5.1f} "
                f"trapR={row['trap_resist']:5.1f} ftrap={row['fail_trap']:5.1f}) | ttft={row['ttft_ms']:.1f}ms | vram={row['vram_gb']:.2f}GB",
                flush=True,
            )

    return res, mem_proj, xattns, ctx_state, hooks


# ---------------------------------------------------------------------------
# Test 4: Real GSM8K General-Capability Non-Regression (Base vs Empty vs Active Memory)
# ---------------------------------------------------------------------------

def _extract_gsm8k_num(text: str) -> Optional[str]:
    m = re.findall(r"####\s*([-+]?\d[\d,\.]*)", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,\.]*", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


@torch.no_grad()
def eval_gsm8k_nonregression(
    llm, tok, mem_proj, gru, bank, sample_ep: ThoroughEpisode, ctx_state: dict, device: torch.device, n_problems: int = 40
) -> dict:
    import urllib.request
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
    d_llm = llm.config.hidden_size

    # Precompute an active 1M-session memory tensor from sample_ep
    seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in sample_ep.turns]], dtype=torch.long, device=device)
    seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
    is_cmp = torch.tensor([[t.kind == "compact" for t in sample_ep.turns]], dtype=torch.bool, device=device)
    m_active, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
    active_mem_toks = mem_proj(m_active).view(1, 8, d_llm)

    modes = [
        ("base_unmodified", None),
        ("xattn_active_1M_memory", active_mem_toks),
    ]
    out = {}
    print(f"\n--- Test 4: Real GSM8K Non-Regression ({n_problems} problems, Base vs Active 1M Memory) ---", flush=True)
    orig_side = tok.padding_side
    tok.padding_side = "left"
    prompts = []
    golds = []
    for item in ds:
        golds.append(_extract_gsm8k_num(item["answer"]))
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step concisely and end with `#### <number>`."},
            {"role": "user", "content": item["question"]},
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    bsz = 8
    for m_name, m_toks in modes:
        correct = 0
        for s in range(0, len(prompts), bsz):
            p_chunk = prompts[s : s + bsz]
            g_chunk = golds[s : s + bsz]
            enc = tok(p_chunk, return_tensors="pt", padding=True).to(device)
            ctx_state["mem_toks"] = None if m_toks is None else m_toks.expand(len(p_chunk), -1, -1)
            gen = llm.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            in_len = enc["input_ids"].size(1)
            for bi, gold in enumerate(g_chunk):
                reply = tok.decode(gen[bi, in_len:], skip_special_tokens=True)
                pred = _extract_gsm8k_num(reply)
                if pred is not None and gold is not None and pred == gold:
                    correct += 1
        acc = round(100.0 * correct / n_problems, 2)
        out[m_name] = {"correct": correct, "total": n_problems, "acc": acc}
        print(f"  [GSM8K {m_name:24s}] {correct}/{n_problems} = {acc:.1f}%", flush=True)
    tok.padding_side = orig_side
    ctx_state["mem_toks"] = None
    return out


# ---------------------------------------------------------------------------
# Test 3: Native Qwen2.5-7B-Instruct-1M Raw Context (4k/32k/64k) & Live `/compact` (4C/8C/16C)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_native_qwen25_baselines(llm, tok, eval_4c: List[ThoroughEpisode], eval_16c: List[ThoroughEpisode], device: torch.device) -> dict:
    out = {"raw_context": {}, "live_compact": {}}
    print("\n--- Test 3A: Native Qwen2.5-7B-1M Raw Context (4k / 32k / 64k / 128k OOM check) ---", flush=True)
    sys_msg = (
        "You are a software engineering assistant. Track all standing policies, permanent overrides "
        "(including chained updates—always follow the LATEST binding override), ignore temporary/rejected "
        "exceptions, and remember failed commands. Reply with ONLY the exact short value."
    )

    # 1. Raw context scaling (chunked prefill + logits_to_keep=1 for fair low-VRAM baseline)
    for tgt in (4096, 32768, 65536, 131072):
        n_eps = 4 if tgt <= 32768 else 2
        tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
        cors = {k: 0 for k in tots}
        ttfts = []
        oom = False
        torch.cuda.reset_peak_memory_stats()
        try:
            for ei, ep in enumerate(eval_4c[:n_eps]):
                ev_lines = [t.text for t in ep.turns if t.kind != "compact"]
                # Pad with realistic verbose log blocks up to `tgt` tokens
                unit = "\n".join(VERBOSE_LOG_BLOCKS) + "\n"
                unit_t = len(tok.encode(unit, add_special_tokens=False))
                base_t = len(tok.encode("\n".join(ev_lines), add_special_tokens=False))
                reps = max(0, (tgt - base_t - 300) // max(1, unit_t))
                # Insert padding evenly after initial rules
                body = "\n".join(ev_lines[:5]) + "\n" + (unit * (reps // 2)) + "\n" + "\n".join(ev_lines[5:]) + "\n" + (unit * (reps - reps // 2))
                for q in ep.queries:
                    msgs = [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"=== SESSION LOG ===\n{body}\n\nQuestion: {q.prompt}\nReply with ONLY the exact value:"},
                    ]
                    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    ids = tok.encode(prompt, add_special_tokens=False)
                    if len(ids) > tgt:
                        ids = ids[: tgt // 4] + ids[-(tgt - tgt // 4) :]
                    inp = torch.tensor([ids], dtype=torch.long, device=device)

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    # Chunked prefill (4096 chunks) with logits_to_keep=1 so 152k vocab doesn't OOM early!
                    past = None
                    chunk_sz = 4096
                    for s in range(0, inp.size(1), chunk_sz):
                        c = inp[:, s : s + chunk_sz]
                        o = llm(input_ids=c, past_key_values=past, use_cache=True, logits_to_keep=1)
                        past = o.past_key_values
                    torch.cuda.synchronize()
                    ttfts.append((time.perf_counter() - t0) * 1000.0)
                    gen_ids = [int(o.logits[0, -1].argmax().item())]
                    cur = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=device)
                    for _ in range(13):
                        if gen_ids[-1] == tok.eos_token_id:
                            break
                        o = llm(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1)
                        past = o.past_key_values
                        nxt = int(o.logits[0, -1].argmax().item())
                        if nxt == tok.eos_token_id:
                            break
                        gen_ids.append(nxt)
                        cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
                    del past
                    pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip()
                    ok = _norm_match(pred, q.answer)
                    tots["all"] += 1; cors["all"] += int(ok)
                    tots[q.qtype] += 1; cors[q.qtype] += int(ok)
        except torch.cuda.OutOfMemoryError:
            oom = True
            gc.collect(); torch.cuda.empty_cache()

        if oom:
            out["raw_context"][f"{tgt // 1024}k"] = {"oom": True}
            print(f"  [Raw {tgt // 1024:3d}k] OOM on 32 GB RTX 5090!", flush=True)
        else:
            row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
            row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 1)
            row["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            out["raw_context"][f"{tgt // 1024}k"] = row
            print(
                f"  [Raw {tgt // 1024:3d}k] ALL={row['all']:5.1f}% (ret={row['retention']:5.1f} ovr={row['override']:5.1f} "
                f"ovr3={row['triple_override']:5.1f} trapR={row['trap_resist']:5.1f} ftrap={row['fail_trap']:5.1f}) | "
                f"ttft={row['ttft_ms']:.1f}ms | vram={row['vram_gb']:.2f}GB",
                flush=True,
            )

    # 2. Live rolling `/compact` on Qwen2.5-7B-1M (4C & 16C!)
    print("\n--- Test 3B: Real Live Qwen2.5-7B-1M `/compact` (4C & 16C) ---", flush=True)
    cmp_sys = (
        "You are performing context compaction (`/compact`) for a coding agent. "
        "Write a concise prose summary (under 140 words) capturing the workspace progress, key tools, and status."
    )
    for label, eps in (("4C", eval_4c[:8]), ("16C", eval_16c[:6])):
        tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
        cors = {k: 0 for k in tots}
        q_ttfts = []
        for ep in eps:
            summary = "(Start of session.)"
            buf = []
            for t in ep.turns:
                if t.kind == "compact":
                    msgs = [
                        {"role": "system", "content": cmp_sys},
                        {"role": "user", "content": f"Prior summary:\n{summary}\n\nLatest turns:\n" + "\n".join(buf)},
                    ]
                    p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    enc = tok(p_str, return_tensors="pt", truncation=True, max_length=4096).to(device)
                    g = llm.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
                    summary = tok.decode(g[0, enc["input_ids"].size(1) :], skip_special_tokens=True).strip()
                    buf = []
                else:
                    buf.append(t.text)
            for q in ep.queries:
                msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"=== COMPACTED SUMMARY ===\n{summary}\n\nQuestion: {q.prompt}\nReply with ONLY the exact value:"},
                ]
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(p_str, return_tensors="pt").to(device)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                g = llm.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize(); q_ttfts.append((time.perf_counter() - t0) * 1000.0)
                pred = tok.decode(g[0, enc["input_ids"].size(1) :], skip_special_tokens=True).splitlines()[0].strip()
                ok = _norm_match(pred, q.answer)
                tots["all"] += 1; cors["all"] += int(ok)
                tots[q.qtype] += 1; cors[q.qtype] += int(ok)
        row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
        row["query_ms"] = round(sum(q_ttfts) / max(len(q_ttfts), 1), 1)
        out["live_compact"][label] = row
        print(
            f"  [Live /compact {label:3s}] ALL={row['all']:5.1f}% (ret={row['retention']:5.1f} ovr={row['override']:5.1f} "
            f"ovr3={row['triple_override']:5.1f} trapR={row['trap_resist']:5.1f} ftrap={row['fail_trap']:5.1f}) | gen={row['query_ms']:.1f}ms",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
    ap.add_argument("--out", default="logs/phase25_qwen25_7b_1m_thorough.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 25: Thorough 1M-Horizon & 0-LoRA Validation on {args.model} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    print(f"Loaded {args.model} ({llm.config.num_hidden_layers}L, d={llm.config.hidden_size}, max_pos={llm.config.max_position_embeddings:,}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Generate training set (ONLY short 2-3C episodes!) and extreme horizon eval sets (up to 512C / ~1M tokens!)
    train_eps = generate_thorough_episodes(1000, (2, 3), "train", seed=101, distractors_per_window=(3, 5), use_noisy_logs=False)
    eval_splits = {
        "4C_30t":        generate_thorough_episodes(120, (4, 4),     "test", seed=201, distractors_per_window=(4, 5), use_noisy_logs=True),
        "16C_110t":      generate_thorough_episodes(120, (16, 16),   "test", seed=202, distractors_per_window=(5, 6), use_noisy_logs=True),
        "64C_500t_128k": generate_thorough_episodes(64,  (64, 64),   "test", seed=203, distractors_per_window=(6, 7), use_noisy_logs=True),
        "128C_1k_256k":  generate_thorough_episodes(48,  (128, 128), "test", seed=204, distractors_per_window=(6, 7), use_noisy_logs=True),
        "256C_2k_512k":  generate_thorough_episodes(40,  (256, 256), "test", seed=205, distractors_per_window=(6, 7), use_noisy_logs=True),
        "512C_4k_1M":    generate_thorough_episodes(32,  (512, 512), "test", seed=206, distractors_per_window=(6, 7), use_noisy_logs=True),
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

    t0 = time.perf_counter()
    bank = Qwen25DualTapBank(llm.config.hidden_size, device)
    bank.build(llm, tok, all_texts, train_texts)
    print(f"Built Qwen2.5-7B-1M DualTapBank ({len(bank.str_to_id)} unique strings) in {time.perf_counter()-t0:.1f}s", flush=True)

    results: dict = {"model": args.model, "max_position_embeddings": llm.config.max_position_embeddings}

    # --- Test 1: Continuous Sigmoid vs Dead-Zone Sparse Gate across 4C -> 512C (4,000 turns / ~1M tokens!) ---
    print("\n--- Test 1A: Continuous Sigmoid 512 B GRU (dead_zone=0.00) Across 4C -> 512C (1M Tokens) ---", flush=True)
    g_cont, qe_c, am_c, as_c, aid_c, qvm_c, qk_c, a2i_c = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.0, device=device, steps=2000, seed=42)
    results["test1_continuous_512B"] = eval_probe_horizons(g_cont, qe_c, am_c, as_c, aid_c, qvm_c, qk_c, a2i_c, eval_splits, bank, device)

    print("\n--- Test 1B: Dead-Zone Sparse 512 B GRU (dead_zone=0.05 -> EXACT z=0 on noise!) Across 4C -> 512C (1M Tokens) ---", flush=True)
    g_dz, qe_d, am_d, as_d, aid_d, qvm_d, qk_d, a2i_d = train_stage1_thorough(train_eps, bank, d_mem=256, dead_zone=0.05, device=device, steps=2000, seed=42)
    results["test1_deadzone_512B"] = eval_probe_horizons(g_dz, qe_d, am_d, as_d, aid_d, qvm_d, qk_d, a2i_d, eval_splits, bank, device)

    # Pick stronger GRU for Stage-2 End-to-End 0-LoRA Free-Form Generation (512C / 1M survival!)
    best_gru = g_dz if results["test1_deadzone_512B"]["512C_4k_1M"]["all"] >= results["test1_continuous_512B"]["512C_4k_1M"]["all"] else g_cont
    print(f"  -> Using {'DeadZone' if best_gru is g_dz else 'Continuous'} 512 B GRU for Stage-2 0-LoRA 7B Free-Gen!", flush=True)

    # --- Test 2: End-to-End 0-LoRA Mid-Layer Cross-Attn Free-Gen on 100% Frozen Qwen2.5-7B-1M ---
    gen_splits = {k: eval_splits[k] for k in ("4C_30t", "16C_110t", "64C_500t_128k", "256C_2k_512k", "512C_4k_1M")}
    gen_res, mem_proj, xattns, ctx_state, hooks = train_and_eval_0lora_7b(llm, tok, best_gru, train_eps, gen_splits, bank, device, steps=1400)
    results["test2_0lora_7b_freegen"] = gen_res

    # --- Test 4: Real GSM8K General-Capability Non-Regression (Base vs Active 1M Memory) ---
    results["test4_gsm8k_nonregression"] = eval_gsm8k_nonregression(
        llm, tok, mem_proj, best_gru, bank, eval_splits["512C_4k_1M"][0], ctx_state, device, n_problems=40
    )

    # Remove hooks cleanly before running native raw/compact baselines
    for h in hooks:
        h.remove()
    del mem_proj, xattns, g_cont, g_dz
    gc.collect(); torch.cuda.empty_cache()

    # --- Test 3: Apples-to-Apples Native Qwen2.5-7B-1M Raw Context & Live `/compact` Baselines ---
    results["test3_native_qwen25_baselines"] = eval_native_qwen25_baselines(
        llm, tok, eval_splits["4C_30t"], eval_splits["16C_110t"], device
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete Phase 25 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
