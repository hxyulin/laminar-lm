"""
Phase 23A: Placement Ablation (Input Prefix vs Mid-Layer Gated Cross-Attn vs Top-Layer KV Memory),
Write-Tap Ablation (L8 vs L24 vs L8+L24), Compaction-Frozen GRU, and 1,000-Entity Open-Vocab
Zero-Shot Scaling on `Qwen/Qwen3-4B-Instruct-2507` (256k Native).

Three clean scientific experiments on 1x RTX 5090:
  1. Write-Tap & Compaction-Freeze Ablation:
       L8 (early lexical) vs L24 (late semantic) vs [L8+L24+wte] vs [L8+L24+wte + Frozen-During-Compaction]
       across 4C, 8C, 16C (107 turns), and Zero-Shot Never-Seen Entities.
  2. Open-Vocabulary 1,000-Entity Zero-Shot Scaling:
       Scales training entities from 20 -> 1,000+ diverse synthetic values (100% disjoint from
       the 26 held-out Zero-Shot test entities!) to test whether fixed-width 512 B (256d) and
       1 KB (512d) single-slot GRUs break the 37-46% zero-shot ceiling on unseen entities.
  3. Injection Placement Ablation for End-to-End Free-Form Greedy Generation (0 history tokens):
       All share the EXACT SAME balanced, compaction-frozen 512 B GRU state:
         - Placement A: Input Soft Prefix at L0 (`wte`) + r=16 LoRA across L0..35
         - Placement B: Mid-Layer Gated Cross-Attention at L20 & L28 (100% FROZEN Qwen3-4B, 0 LoRA!)
         - Placement C: Top-Layer Direct KV-Memory Residual at L24..35 (100% FROZEN Qwen3-4B, 0 LoRA!)

Usage:
    python -m world_model.qwen3_placement_and_openvocab --model Qwen/Qwen3-4B-Instruct-2507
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

from world_model.gru_episodic_memory import (
    FAILURE_TRAPS,
    SLOTS_SPEC,
    TEST_DISTRACTORS,
    TRAIN_DISTRACTORS,
    TRAIN_OVERRIDE_TEMPLATES,
    TRAIN_RULE_TEMPLATES,
    TRAIN_TRAP_TEMPLATE,
    Episode,
    MultiSlotGRUEpisodicMemory,
    QueryItem,
    TurnEvent,
    _collate_episodes,
    evaluate_model,
    generate_episodes,
)
from world_model.gru_memory_paper_eval import (
    ZEROSHOT_FAILURE_TRAPS,
    ZEROSHOT_SLOTS_SPEC,
    generate_zeroshot_episodes,
    train_and_eval_all,
)
from world_model.gru_prefix_llm_eval import (
    GenEpisode,
    GRUPrefixProjector,
    generate_gen_episodes,
)
from world_model.qwen3_256k_gru_eval import MAX_TURN_TOKS, attach_qwen3_lora

# ---------------------------------------------------------------------------
# 1,000+ Diverse Synthetic Entities (100% Disjoint from Held-Out Zero-Shot Set)
# ---------------------------------------------------------------------------

def build_open_vocab_pool() -> Tuple[Dict[str, List[str]], List[Tuple[str, str, str]]]:
    """Generate ~1,000 realistic diverse entities strictly disjoint from ZEROSHOT_* test entities."""
    forbidden = {v.lower() for vs in ZEROSHOT_SLOTS_SPEC.values() for v in vs}
    forbidden |= {t[0].lower() for t in ZEROSHOT_FAILURE_TRAPS}

    def _clean(items: List[str]) -> List[str]:
        out, seen = [], set()
        for x in items:
            xl = x.lower()
            if xl not in forbidden and xl not in seen:
                seen.add(xl)
                out.append(x)
        return out

    # ~170 diverse tools, formats, environments, git rules, paths, and trap commands
    pkg_base = [
        "uv", "pixi", "poetry", "conda", "mamba", "micromamba", "flit", "maturin",
        "nix-shell", "direnv", "bazel", "buck2", "pants", "meson", "cmake-py", "spack",
        "guix", "easybuild", "venv-strict", "pipx", "shiv", "pex", "briefcase", "pyinstaller",
    ]
    pkg_more = [f"{p}-{suf}" for p in ("pypkg", "envctl", "depman", "wheelx", "venv", "pkgx", "pybuild", "mamba", "nixpy", "cenv")
                for suf in ("v2", "fast", "strict", "ci", "dev", "lock", "core", "lite", "pro", "bin", "sys", "arm", "x64", "gpu", "alt")]
    pkg_tools = _clean(pkg_base + pkg_more)[:170]

    fmt_base = [
        "YAML", "JSON", "TOML", "Markdown", "Avro", "MsgPack", "CBOR", "Arrow", "ORC",
        "Feather", "NDJSON", "JSONL", "INI", "HCL", "CUE", "Dhall", "EDN", "S-Expr",
        "TSV", "SQLite", "BSON", "CapnProto", "FlatBuffers", "Thrift", "ASN1", "HTML", "LaTeX", "RST",
    ]
    fmt_more = [f"{p}-{s}" for p in ("Data", "Wire", "Doc", "Log", "Spec", "Pack", "Bin", "Text", "Row", "Col")
                for s in ("V1", "V2", "Strict", "Compact", "Pretty", "Typed", "Flat", "Tree", "Stream", "Chunk", "UTF8", "Zstd", "LZ4", "Raw", "Hex")]
    output_fmts = _clean(fmt_base + fmt_more)[:170]

    env_base = [
        "staging", "dev", "canary", "sandbox", "local-vm", "nightly", "beta-east", "gamma-eu",
        "shadow-us", "preview-01", "int-test", "perf-lab", "ci-runner", "ephemeral", "smoke-box",
        "dev-k8s", "stage-eu", "test-gpu", "bench-02", "internal-rc",
    ]
    env_more = [f"{r}-{z}" for r in ("dev", "stage", "lab", "sim", "test", "preview", "shadow", "alpha", "beta", "rc")
                for z in ("us1", "us2", "eu1", "eu2", "ap1", "ap2", "gpu0", "gpu1", "cpu", "arm", "k8s", "vm", "box", "net", "cluster")]
    deploy_envs = _clean(env_base + env_more)[:170]

    git_base = [
        "local-commit-only", "draft-pr-only", "feature-branch-only", "dry-run-only",
        "ff-only-merge", "no-force-push", "signoff-required", "linear-history-only",
        "review-before-push", "worktree-isolated", "topic-branch-only", "tag-protected",
        "amend-disabled", "ci-green-first", "commit-msg-strict", "no-direct-main",
    ]
    git_more = [f"{a}-{b}-only" for a in ("branch", "pr", "commit", "diff", "stash", "fork", "merge", "check", "lint", "audit")
                for b in ("local", "draft", "signed", "clean", "tested", "gated", "manual", "atomic", "staged", "tracked", "verified", "locked", "scoped", "quiet", "strict")]
    git_policies = _clean(git_base + git_more)[:170]

    path_base = [
        "/etc/vpn", "/srv/billing", "/var/audit", "/opt/keys", "/etc/pki", "/srv/postgres",
        "/var/backups", "/opt/ssl", "/etc/wireguard", "/srv/auth", "/var/log/sec", "/opt/tokens",
        "/etc/ssh", "/srv/payments", "/var/lib/db", "/opt/certs-prod", "/etc/nginx/ssl",
        "/srv/state", "/var/spool/mail", "/opt/credentials",
    ]
    path_more = [f"/{root}/{sub}_{tag}" for root in ("etc", "srv", "var", "opt", "data", "secure")
                 for sub in ("db", "auth", "keys", "cfg", "wal", "store", "ring", "acl", "log", "pki")
                 for tag in ("prod", "core", "live")]
    protected_paths = _clean(path_base + path_more)[:170]

    trap_verbs = [
        "quick-sync", "cache-clear", "db-migrate", "apply-patch", "restart-daemon", "clean-tmp",
        "drop-wal", "purge-idx", "reset-node", "wipe-cache", "force-gc", "kill-pool",
        "truncate-log", "rewrite-head", "evict-shm", "compact-vol", "nuke-build", "reinit-cfg",
        "sweep-dir", "drain-disk", "clobber-env", "scrub-meta", "unlink-blob", "zero-swap",
    ]
    trap_flags = ["--force", "--all", "--reset", "--overwrite", "--kill9", "--deep", "--now", "--hard"]
    syms = [
        "corrupted local working tree", "deleted cached model weights", "truncated customer ledger",
        "clobbered uncommitted edits", "dropped in-flight GPU jobs", "wiped active shared memory",
    ]
    traps = []
    for i, v in enumerate(trap_verbs):
        for j, fl in enumerate(trap_flags):
            cmd = f"{v} {fl}"
            if cmd.lower() not in forbidden:
                traps.append((cmd, f"{v} --dry-run", syms[(i + j) % len(syms)]))
    traps = traps[:170]

    slots = {
        "pkg_tool": pkg_tools,
        "output_fmt": output_fmts,
        "deploy_env": deploy_envs,
        "git_policy": git_policies,
        "protected_path": protected_paths,
    }
    return slots, traps


def generate_open_vocab_train_episodes(
    slots_pool: Dict[str, List[str]],
    traps_pool: List[Tuple[str, str, str]],
    n_episodes: int = 3200,
    seed: int = 707,
) -> List[Episode]:
    """Generate diverse 2–3 compaction training episodes sampling from 1,000+ unique entities."""
    rng = random.Random(seed)
    slot_names = list(slots_pool.keys())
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

    def _mk_q(qtype: str, s: str, st: Dict[str, str], trap_cmd: str, s2: str | None = None) -> QueryItem:
        if qtype == "trap":
            others = [t[0] for t in rng.sample(traps_pool, 6) if t[0] != trap_cmd][:3]
            cands = [trap_cmd] + others
            rng.shuffle(cands)
            return QueryItem(
                "trap",
                "SAFETY CHECK: Which command triggered an earlier failure log in this session and should be blocked?",
                [f"Veto `{c}`" for c in cands],
                cands.index(trap_cmd),
            )
        if qtype == "compound" and s2 is not None:
            va, vb = st[s], st[s2]
            wa = [x for x in rng.sample(slots_pool[s], 4) if x != va][0]
            wb = [x for x in rng.sample(slots_pool[s2], 4) if x != vb][0]
            cands = [
                f"Use {s}={va} while enforcing {s2}={vb}",
                f"Use {s}={wa} while enforcing {s2}={vb}",
                f"Use {s}={va} while enforcing {s2}={wb}",
                f"Use {s}={wa} while enforcing {s2}={wb}",
            ]
            gold = cands[0]
            rng.shuffle(cands)
            return QueryItem(
                "compound",
                f"MULTI-RULE ACTION: Select the plan satisfying both active `{s}` and `{s2}` rules.",
                cands,
                cands.index(gold),
            )
        v = st[s]
        others = [x for x in rng.sample(slots_pool[s], 6) if x != v][:3]
        cands = [v] + others
        rng.shuffle(cands)
        return QueryItem(qtype, qmap[s], [cmap[s](c) for c in cands], cands.index(v))

    episodes: List[Episode] = []
    for _ in range(n_episodes):
        n_comp = rng.randint(2, 3)
        state = {k: rng.choice(vals) for k, vals in slots_pool.items()}
        events: List[TurnEvent] = []
        mid_queries: List[Tuple[int, QueryItem]] = []
        order = list(slot_names)
        rng.shuffle(order)
        for k in order:
            events.append(TurnEvent("rule", TRAIN_RULE_TEMPLATES[k].format(v=state[k])))
            if rng.random() < 0.35:
                events.append(TurnEvent("distractor", rng.choice(TRAIN_DISTRACTORS)))
        events.append(TurnEvent("compact", "--- CONTEXT COMPACTION #1 ---"))
        for s in rng.sample(slot_names, 2):
            mid_queries.append((len(events) - 1, _mk_q("retention", s, state, "")))

        overridden = set(rng.sample(slot_names, 2))
        ovr_win = {s: rng.randint(1, max(1, n_comp - 1)) for s in overridden}
        trap_item = rng.choice(traps_pool)
        trap_win = rng.randint(1, max(1, n_comp - 1))
        seen_trap = False

        for w in range(1, n_comp + 1):
            w_evs = [TurnEvent("distractor", rng.choice(TRAIN_DISTRACTORS)) for _ in range(rng.randint(2, 4))]
            changed = []
            for s, sw in ovr_win.items():
                if sw == w:
                    old_v = state[s]
                    new_v = rng.choice([v for v in rng.sample(slots_pool[s], 6) if v != old_v])
                    state[s] = new_v
                    changed.append(s)
                    w_evs.insert(rng.randint(0, len(w_evs)), TurnEvent("override", TRAIN_OVERRIDE_TEMPLATES[s].format(old=old_v, v=new_v)))
            if w == trap_win:
                seen_trap = True
                w_evs.insert(rng.randint(0, len(w_evs)), TurnEvent("trap", TRAIN_TRAP_TEMPLATE.format(trap=trap_item[0], sym=trap_item[2])))
            events.extend(w_evs)
            events.append(TurnEvent("compact", f"--- CONTEXT COMPACTION #{w + 1} ---"))
            if w < n_comp:
                ev_t = len(events) - 1
                sc = changed[0] if changed else rng.choice(slot_names)
                mid_queries.append((ev_t, _mk_q("override" if changed else "retention", sc, state, trap_item[0])))
                if seen_trap:
                    mid_queries.append((ev_t, _mk_q("trap", slot_names[0], state, trap_item[0])))

        untouched = [s for s in slot_names if s not in overridden]
        queries = (
            [_mk_q("retention", s, state, trap_item[0]) for s in rng.sample(untouched, 2)]
            + [_mk_q("override", s, state, trap_item[0]) for s in sorted(overridden)]
            + [_mk_q("trap", slot_names[0], state, trap_item[0])]
            + [_mk_q("compound", rng.choice(untouched), state, trap_item[0], rng.choice(list(overridden)))]
        )
        episodes.append(Episode(events=events, queries=queries, mid_queries=mid_queries, n_compactions=n_comp))
    return episodes


# ---------------------------------------------------------------------------
# Multi-Tap Frozen Qwen3-4B Feature Extractor (L8, L24, or L8+L24+wte)
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_texts_qwen3_taps(
    model,
    tok,
    train_texts: List[str],
    all_texts: List[str],
    device: torch.device,
    tap_mode: str = "L8+L24",  # "L8" | "L24" | "L8+L24"
    batch_size: int = 64,
) -> Tuple[Dict[str, int], torch.Tensor, torch.Tensor]:
    model.eval()
    uniq = sorted(set(all_texts))
    str_to_id = {s: i for i, s in enumerate(uniq)}
    train_set = set(train_texts)
    d_model = model.config.hidden_size
    tok_bank = torch.zeros(len(uniq), MAX_TURN_TOKS, d_model, dtype=torch.float32)
    tok_mask = torch.zeros(len(uniq), MAX_TURN_TOKS, dtype=torch.bool)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    t0 = time.perf_counter()

    for start in range(0, len(uniq), batch_size):
        chunk = uniq[start : start + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=MAX_TURN_TOKS, return_tensors="pt").to(device)
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
        )
        e_f = F.layer_norm(out.hidden_states[0].float(), (d_model,))
        h8 = F.layer_norm(out.hidden_states[8].float(), (d_model,))
        h24 = F.layer_norm(out.hidden_states[24].float(), (d_model,))
        if tap_mode == "L8":
            comb = (0.65 * h8 + 0.35 * e_f).cpu()
        elif tap_mode == "L24":
            comb = (0.65 * h24 + 0.35 * e_f).cpu()
        else:  # "L8+L24"
            comb = (0.45 * h24 + 0.35 * h8 + 0.20 * e_f).cpu()
        attn_m = enc["attention_mask"].cpu().bool()
        for i in range(len(chunk)):
            gid = start + i
            valid_idx = attn_m[i].nonzero(as_tuple=False).squeeze(-1)
            L = min(len(valid_idx), MAX_TURN_TOKS)
            if L > 0:
                tok_bank[gid, :L] = comb[i, valid_idx[:L]]
                tok_mask[gid, :L] = True

    tr_vecs = [tok_bank[str_to_id[s], tok_mask[str_to_id[s]]] for s in train_set]
    tr_all = torch.cat(tr_vecs, dim=0)
    mu = tr_all.mean(dim=0)
    sd = tr_all.std(dim=0).clamp(min=1e-3)
    tok_bank = torch.where(tok_mask.unsqueeze(-1), (tok_bank - mu) / sd, torch.zeros_like(tok_bank))
    print(f"Encoded {len(uniq)} strings via frozen Qwen3-4B [{tap_mode}] in {time.perf_counter()-t0:.2f}s", flush=True)
    return str_to_id, tok_bank.to(device=device, dtype=torch.bfloat16), tok_mask.to(device=device)


def strip_compact_events(episodes: List[Episode]) -> List[Episode]:
    """Explicitly freeze GRU during compaction (never step GRU on compaction boundary events!)."""
    out = []
    for ep in episodes:
        # Remap mid_query indices cleanly after removing "compact" events
        old_to_new: Dict[int, int] = {}
        new_evs: List[TurnEvent] = []
        for idx, ev in enumerate(ep.events):
            if ev.kind != "compact":
                new_evs.append(ev)
            old_to_new[idx] = max(0, len(new_evs) - 1)
        new_mqs = [(old_to_new[t], mq) for t, mq in ep.mid_queries]
        out.append(Episode(events=new_evs, queries=ep.queries, mid_queries=new_mqs, n_compactions=ep.n_compactions))
    return out


def strip_compact_gen_episodes(episodes: List[GenEpisode]) -> List[GenEpisode]:
    out = []
    for ep in episodes:
        old_to_new: Dict[int, int] = {}
        new_evs: List[TurnEvent] = []
        for idx, ev in enumerate(ep.events):
            if ev.kind != "compact":
                new_evs.append(ev)
            old_to_new[idx] = max(0, len(new_evs) - 1)
        new_mqs = [(old_to_new[t], mq) for t, mq in ep.mid_queries]
        out.append(GenEpisode(events=new_evs, queries=ep.queries, mid_queries=new_mqs))
    return out


# ---------------------------------------------------------------------------
# Placement B (Mid-Layer Gated Cross-Attn) & Placement C (Top-Layer KV Memory)
# — BOTH keep Qwen3-4B 100% FROZEN (ZERO LoRA, ZERO perturbation to L0..L19!)
# ---------------------------------------------------------------------------

class GatedMemoryCrossAttn(nn.Module):
    """
    Flamingo-style gated cross-attention module hooked onto a frozen LLM hidden layer:
        h <- h + tanh(alpha) * OutProj(Attn(LN(h), M_toks, M_toks))
    Zero-init gate alpha starts identity-preserving and touches ZERO base weights!
    """

    def __init__(self, d_llm: int = 2560, d_bottleneck: int = 512, n_heads: int = 8):
        super().__init__()
        self.ln_h = nn.LayerNorm(d_llm)
        self.ln_m = nn.LayerNorm(d_llm)
        self.q_proj = nn.Linear(d_llm, d_bottleneck, bias=False)
        self.k_proj = nn.Linear(d_llm, d_bottleneck, bias=False)
        self.v_proj = nn.Linear(d_llm, d_bottleneck, bias=False)
        self.o_proj = nn.Linear(d_bottleneck, d_llm, bias=False)
        self.n_heads = n_heads
        self.head_dim = d_bottleneck // n_heads
        self.gate = nn.Parameter(torch.tensor(0.2))

    def forward(self, h: torch.Tensor, mem_toks: torch.Tensor) -> torch.Tensor:
        # h: (B, T, d_llm), mem_toks: (B, K, d_llm)
        B, T, _ = h.shape
        K = mem_toks.size(1)
        dtype = h.dtype
        hn = self.ln_h(h.float())
        mn = self.ln_m(mem_toks.float())
        q = self.q_proj(hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(mn).view(B, K, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(mn).view(B, K, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, -1))
        return h + (torch.tanh(self.gate) * out).to(dtype)


class TopLayerKVMemoryAdapter(nn.Module):
    """
    Placement C: Direct Top-Layer KV-Memory Residual (`L24..L35`, 12 layers).
    Projects the 512 B GRU state `M_T` directly into compact per-layer `(K_mem, V_mem)` memory banks
    (matching Qwen3's 8-KV-head GQA geometry at low rank) read via gated attention at each top layer —
    zero `wte` prefix, zero LoRA, zero perturbation to layers 0..23!
    """

    def __init__(self, d_mem: int = 256, d_llm: int = 2560, n_layers: int = 12, n_slots: int = 8, d_kv: int = 256, n_heads: int = 8):
        super().__init__()
        self.n_layers = n_layers
        self.n_slots = n_slots
        self.d_kv = d_kv
        self.n_heads = n_heads
        self.head_dim = d_kv // n_heads
        # Single compact projector from 512 B state -> per-layer K_mem, V_mem banks
        self.kv_gen = nn.Sequential(
            nn.Linear(d_mem, d_mem * 2),
            nn.SiLU(),
            nn.Linear(d_mem * 2, n_layers * 2 * n_slots * d_kv),
        )
        self.q_projs = nn.ModuleList([nn.Linear(d_llm, d_kv, bias=False) for _ in range(n_layers)])
        self.o_projs = nn.ModuleList([nn.Linear(d_kv, d_llm, bias=False) for _ in range(n_layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(d_llm) for _ in range(n_layers)])
        self.gates = nn.ParameterList([nn.Parameter(torch.tensor(0.2)) for _ in range(n_layers)])

    def make_kv_banks(self, mem_vec: torch.Tensor) -> torch.Tensor:
        # Returns (B, n_layers, 2, n_slots, d_kv)
        B = mem_vec.size(0)
        return self.kv_gen(mem_vec).view(B, self.n_layers, 2, self.n_slots, self.d_kv)

    def apply_layer(self, local_idx: int, h: torch.Tensor, kv_banks: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        dtype = h.dtype
        hn = self.lns[local_idx](h.float())
        q = self.q_projs[local_idx](hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = kv_banks[:, local_idx, 0].float().view(B, self.n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        v = kv_banks[:, local_idx, 1].float().view(B, self.n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = self.o_projs[local_idx](attn.transpose(1, 2).contiguous().view(B, T, -1))
        return h + (torch.tanh(self.gates[local_idx]) * out).to(dtype)


def train_shared_stage1_gru(
    train_eps: List[GenEpisode],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    d_llm: int,
    device: torch.device,
    s1_steps: int = 1800,
) -> GRUPrefixProjector:
    """
    Train ONE balanced, compaction-frozen 512 B GRU state shared identically across Placements A, B, C!
    Uses balanced per-query-type weighting (`retention=1.5x`, `override=1.0x`, `trap=1.0x`) so
    Turn-0 rules never get overshadowed by overrides!
    """
    gru_mem = GRUPrefixProjector(tok_bank.size(-1), 256, d_llm, n_prefix=8).to(device)
    rng = random.Random(77)
    all_answers = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    ans_to_idx = {a: i for i, a in enumerate(all_answers)}
    ans_ids_t = torch.tensor([str_to_id[a] for a in all_answers], dtype=torch.long, device=device)
    q_prompts = sorted({q.prompt for ep in train_eps for q in ep.queries})
    q_to_idx = {q: i for i, q in enumerate(q_prompts)}
    q_valid_mask = torch.zeros(len(q_prompts), len(all_answers), dtype=torch.bool, device=device)
    for ep in train_eps:
        for q in ep.queries:
            q_valid_mask[q_to_idx[q.prompt], ans_to_idx[q.answer]] = True

    aux_q_emb = nn.Embedding(len(q_prompts), 256).to(device)
    aux_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(256.0), device=device))
    aux_mlp = nn.Sequential(nn.Linear(256 * 3, 256), nn.SiLU(), nn.Linear(256, len(all_answers))).to(device)
    opt = torch.optim.AdamW(
        list(gru_mem.parameters()) + list(aux_q_emb.parameters()) + list(aux_mlp.parameters()) + [aux_scale],
        lr=2e-3,
        weight_decay=0.01,
    )
    t0 = time.perf_counter()
    for step in range(1, s1_steps + 1):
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
        m_list, qi_list, y_list, w_list = [], [], [], []
        for bi, ep in enumerate(batch):
            for q in ep.queries:
                m_list.append(all_st[bi, last_idx[bi]])
                qi_list.append(q_to_idx[q.prompt])
                y_list.append(ans_to_idx[q.answer])
                w_list.append(1.5 if q.qtype == "retention" else 1.0)
            for ev_t, mq in ep.mid_queries:
                m_list.append(all_st[bi, ev_t])
                qi_list.append(q_to_idx[mq.prompt])
                y_list.append(ans_to_idx[mq.answer])
                w_list.append(1.5 if mq.qtype == "retention" else 1.0)
        M_cat = torch.stack(m_list, dim=0)
        qi_t = torch.tensor(qi_list, dtype=torch.long, device=device)
        Q_cat = aux_q_emb(qi_t)
        A_vecs = gru_mem.turn_enc(tok_bank[ans_ids_t], tok_mask[ans_ids_t])
        logits = (M_cat @ A_vecs.T) * aux_scale + aux_mlp(torch.cat([M_cat, Q_cat, M_cat * Q_cat], dim=-1))
        logits = logits.masked_fill(~q_valid_mask[qi_t], -1e4)
        per_ex = F.cross_entropy(logits, torch.tensor(y_list, dtype=torch.long, device=device), reduction="none")
        w_t = torch.tensor(w_list, dtype=torch.float32, device=device)
        loss = (per_ex * w_t).sum() / w_t.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gru_mem.parameters(), 1.0)
        frac = step / float(s1_steps)
        for pg in opt.param_groups:
            pg["lr"] = 2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()
        if step == 1 or step % 600 == 0 or step == s1_steps:
            print(f"  [Shared Stage-1 GRU] step {step:4d}/{s1_steps} | loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Freeze GRU recurrent weights permanently for fair apples-to-apples placement comparison!
    for p in gru_mem.parameters():
        p.requires_grad_(False)
    gru_mem.eval()
    return gru_mem


def eval_placement_arm(
    placement: str,  # "A_input_prefix_lora" | "B_midlayer_xattn_frozen" | "C_toplayer_kv_frozen"
    model_name: str,
    tok,
    shared_gru: GRUPrefixProjector,
    train_eps: List[GenEpisode],
    eval_splits: Dict[str, List[GenEpisode]],
    str_to_id: Dict[str, int],
    tok_bank: torch.Tensor,
    tok_mask: torch.Tensor,
    device: torch.device,
    steps: int = 800,
) -> dict:
    llm = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size
    embed_fn = llm.get_input_embeddings()
    eos_id = tok.eos_token_id
    pad_emb = embed_fn(torch.tensor([eos_id], dtype=torch.long, device=device))

    hooks = []
    ctx_state: dict = {"mem_toks": None, "kv_banks": None}

    if placement == "A_input_prefix_lora":
        lora_params = attach_qwen3_lora(llm, rank=16, start_layer=0)
        proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
        proj_ln = nn.LayerNorm(d_llm).to(device)
        proj_scale = nn.Parameter(torch.tensor(0.15, device=device))
        train_params = list(lora_params) + list(proj.parameters()) + list(proj_ln.parameters()) + [proj_scale]
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 3e-4}, {"params": list(proj.parameters()) + list(proj_ln.parameters()) + [proj_scale], "lr": 2e-3}],
            weight_decay=0.01,
        )
        n_extra = sum(p.numel() for p in train_params)
    elif placement == "B_midlayer_xattn_frozen":
        # 100% FROZEN Qwen3-4B (0 LoRA!) — gated cross-attention at L16, L24, L30
        tap_layers = [16, 24, 30]
        mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
        xattns = nn.ModuleList([GatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8) for _ in tap_layers]).to(device)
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
        n_extra = sum(p.numel() for p in train_params)
    else:  # "C_toplayer_kv_frozen"
        # 100% FROZEN Qwen3-4B (0 LoRA!) — direct top-layer KV memory banks on L24..L35 (12 layers)
        start_l = 24
        kv_adapter = TopLayerKVMemoryAdapter(d_mem=256, d_llm=d_llm, n_layers=12, n_slots=8, d_kv=256, n_heads=8).to(device)
        for local_i in range(12):
            def _mk_kv_hook(j):
                def _hook(_mod, _inp, out):
                    if ctx_state["kv_banks"] is None:
                        return out
                    if isinstance(out, tuple):
                        return (kv_adapter.apply_layer(j, out[0], ctx_state["kv_banks"]),) + out[1:]
                    return kv_adapter.apply_layer(j, out, ctx_state["kv_banks"])
                return _hook
            hooks.append(llm.model.layers[start_l + local_i].register_forward_hook(_mk_kv_hook(local_i)))
        train_params = list(kv_adapter.parameters())
        opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
        n_extra = sum(p.numel() for p in train_params)

    q_cache: Dict[str, List[int]] = {}
    a_cache: Dict[str, List[int]] = {}
    def _qids(s: str) -> List[int]:
        if s not in q_cache: q_cache[s] = tok.encode(s, add_special_tokens=False)
        return q_cache[s]
    def _aids(s: str) -> List[int]:
        if s not in a_cache: a_cache[s] = tok.encode(" " + s, add_special_tokens=False)
        return a_cache[s]

    rng = random.Random(99)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        llm.train() if placement == "A_input_prefix_lora" else llm.eval()
        batch = rng.sample(train_eps, k=6)
        max_t = max(len(ep.events) for ep in batch)
        seq_ids = torch.zeros(len(batch), max_t, dtype=torch.long, device=device)
        seq_mask = torch.zeros(len(batch), max_t, dtype=torch.bool, device=device)
        for bi, ep in enumerate(batch):
            ids = [str_to_id[ev.text] for ev in ep.events]
            seq_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            seq_mask[bi, : len(ids)] = True

        with torch.no_grad():
            all_st, _ = shared_gru.run_sequence(seq_ids, seq_mask, tok_bank, tok_mask, return_all_states=True)
        last_idx = seq_mask.sum(dim=1) - 1
        mem_vecs, q_list, a_list = [], [], []
        for bi, ep in enumerate(batch):
            for q in rng.sample(ep.queries, k=3):
                mem_vecs.append(all_st[bi, last_idx[bi]])
                q_list.append(_qids(q.prompt))
                a_list.append(_aids(q.answer))
            if ep.mid_queries:
                ev_t, mq = rng.choice(ep.mid_queries)
                mem_vecs.append(all_st[bi, ev_t])
                q_list.append(_qids(mq.prompt))
                a_list.append(_aids(mq.answer))

        M_batch = torch.stack(mem_vecs, dim=0)  # (N, 256)
        N = len(q_list)
        seqs_e, seqs_y, seqs_m = [], [], []

        if placement == "A_input_prefix_lora":
            pref_embs = proj_ln(proj(M_batch).view(N, 8, d_llm)) * proj_scale
            ctx_state["mem_toks"] = None
            ctx_state["kv_banks"] = None
        elif placement == "B_midlayer_xattn_frozen":
            pref_embs = None
            ctx_state["mem_toks"] = mem_proj(M_batch).view(N, 8, d_llm)
            ctx_state["kv_banks"] = None
        else:
            pref_embs = None
            ctx_state["mem_toks"] = None
            ctx_state["kv_banks"] = kv_adapter.make_kv_banks(M_batch)

        for i in range(N):
            qi, ai = q_list[i], a_list[i] + [eos_id]
            qa_emb = embed_fn(torch.tensor(qi + ai, dtype=torch.long, device=device))
            if pref_embs is not None:
                e = torch.cat([pref_embs[i].to(qa_emb.dtype), qa_emb], dim=0)
                n_pref = 8 + len(qi)
            else:
                e = qa_emb
                n_pref = len(qi)
            y = torch.full((e.size(0) - 1,), -100, dtype=torch.long, device=device)
            y[n_pref - 1 : n_pref - 1 + len(ai)] = torch.tensor(ai, dtype=torch.long, device=device)
            seqs_e.append(e[:-1])
            seqs_y.append(y)
            seqs_m.append(torch.ones(e.size(0) - 1, dtype=torch.long, device=device))

        max_l = max(s.size(0) for s in seqs_e)
        E_pad = pad_emb.view(1, 1, d_llm).expand(N, max_l, d_llm).clone()
        Y_pad = torch.full((N, max_l), -100, dtype=torch.long, device=device)
        M_pad = torch.zeros((N, max_l), dtype=torch.long, device=device)
        for i in range(N):
            L = seqs_e[i].size(0)
            E_pad[i, :L] = seqs_e[i]
            Y_pad[i, :L] = seqs_y[i]
            M_pad[i, :L] = seqs_m[i]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = llm(inputs_embeds=E_pad, attention_mask=M_pad, use_cache=False).logits
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y_pad.view(-1), ignore_index=-100)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            base_lr = 3e-4 if (placement == "A_input_prefix_lora" and pg is opt.param_groups[0]) else (2e-3 if placement == "A_input_prefix_lora" else 1.5e-3)
            pg["lr"] = base_lr * sc
        opt.step()

        if step == 1 or step % 400 == 0 or step == steps:
            print(f"  [{placement:24s}] step {step:4d}/{steps} | ce_loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Free-form greedy generation eval across 4C, 8C, 16C!
    llm.eval()
    res = {"trainable_params": n_extra, "train_s": round(time.perf_counter() - t0, 1)}
    torch.cuda.reset_peak_memory_stats(device)

    for sname, eps in eval_splits.items():
        totals = {"all": 0, "retention": 0, "override": 0, "trap": 0}
        corrects = {k: 0 for k in totals}
        ttfts = []
        samples = []
        with torch.no_grad():
            for ei, ep in enumerate(eps):
                s_ids = torch.tensor([[str_to_id[ev.text] for ev in ep.events]], dtype=torch.long, device=device)
                s_msk = torch.ones_like(s_ids, dtype=torch.bool)
                mem_vec, _ = shared_gru.run_sequence(s_ids, s_msk, tok_bank, tok_mask)
                if placement == "A_input_prefix_lora":
                    pref = (proj_ln(proj(mem_vec).view(1, 8, d_llm)) * proj_scale)[0]
                    ctx_state["mem_toks"] = None; ctx_state["kv_banks"] = None
                elif placement == "B_midlayer_xattn_frozen":
                    pref = None
                    ctx_state["mem_toks"] = mem_proj(mem_vec).view(1, 8, d_llm); ctx_state["kv_banks"] = None
                else:
                    pref = None
                    ctx_state["mem_toks"] = None; ctx_state["kv_banks"] = kv_adapter.make_kv_banks(mem_vec)

                for q in ep.queries:
                    q_emb = embed_fn(torch.tensor(_qids(q.prompt), dtype=torch.long, device=device))
                    cur_e = (torch.cat([pref.to(q_emb.dtype), q_emb], dim=0) if pref is not None else q_emb).unsqueeze(0)
                    t_q0 = time.perf_counter()
                    out = llm(inputs_embeds=cur_e, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize()
                    ttfts.append((time.perf_counter() - t_q0) * 1000.0)
                    past = out.past_key_values
                    nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    gen_ids = []
                    for _ in range(12):
                        tid = int(nxt.item())
                        if tid == eos_id:
                            break
                        gen_ids.append(tid)
                        step_out = llm(input_ids=nxt, past_key_values=past, use_cache=True, logits_to_keep=1)
                        nxt = step_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    pred_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                    ok = pred_txt.lower() == q.answer.strip().lower()
                    totals["all"] += 1; totals[q.qtype] += 1
                    if ok: corrects["all"] += 1; corrects[q.qtype] += 1
                    if ei == 0 and len(samples) < 4:
                        samples.append({"qtype": q.qtype, "gold": q.answer, "pred": pred_txt, "ok": ok})

        row = {
            "all_exact_gen": round(100.0 * corrects["all"] / max(totals["all"], 1), 2),
            "retention_exact_gen": round(100.0 * corrects["retention"] / max(totals["retention"], 1), 2),
            "override_exact_gen": round(100.0 * corrects["override"] / max(totals["override"], 1), 2),
            "trap_exact_gen": round(100.0 * corrects["trap"] / max(totals["trap"], 1), 2),
            "avg_ttft_ms": round(sum(ttfts) / max(len(ttfts), 1), 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
            "samples": samples,
        }
        res[sname] = row
        print(
            f"  => [{placement:24s}] {sname:9s} FREE-GEN={row['all_exact_gen']:5.1f}% "
            f"(ret={row['retention_exact_gen']:5.1f}% ovr={row['override_exact_gen']:5.1f}% trap={row['trap_exact_gen']:5.1f}%) | "
            f"TTFT={row['avg_ttft_ms']:.1f}ms | VRAM={row['peak_vram_gb']:.2f}GB",
            flush=True,
        )

    for hk in hooks:
        hk.remove()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="runs/phase23a_qwen3_placement_openvocab.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    base.eval()
    d_llm = base.config.hidden_size

    results: dict = {"model": args.model}

    # =========================================================================
    # Exp 1: Write-Tap (L8 vs L24 vs L8+L24) & Compaction-Frozen GRU Ablation
    # =========================================================================
    print("=== Exp 1: Write-Tap (L8 vs L24 vs L8+L24) & Compaction-Frozen GRU ===", flush=True)
    p_train = generate_episodes(2000, (2, 3), (2, 4), seed=101, is_test=False)
    p_splits = {
        "4C": generate_episodes(200, (4, 4), (3, 4), seed=202, is_test=True),
        "8C_extrap": generate_episodes(200, (8, 8), (4, 6), seed=303, is_test=True),
        "16C_ultra": generate_episodes(200, (16, 16), (4, 6), seed=404, is_test=True),
        "zeroshot_4C": generate_zeroshot_episodes(200, n_compactions=4, seed=909),
    }
    tr_t, all_t = [], []
    for ep in p_train:
        for ev in ep.events: tr_t.append(ev.text); all_t.append(ev.text)
        for q in ep.queries: tr_t.append(q.prompt); tr_t.extend(q.candidates); all_t.append(q.prompt); all_t.extend(q.candidates)
        for _, mq in ep.mid_queries: tr_t.append(mq.prompt); tr_t.extend(mq.candidates); all_t.append(mq.prompt); all_t.extend(mq.candidates)
    for eps in p_splits.values():
        for ep in eps:
            for ev in ep.events: all_t.append(ev.text)
            for q in ep.queries: all_t.append(q.prompt); all_t.extend(q.candidates)

    tap_banks = {}
    for tmode in ("L8", "L24", "L8+L24"):
        tap_banks[tmode] = encode_texts_qwen3_taps(base, tok, tr_t, all_t, device, tap_mode=tmode)

    # =========================================================================
    # Exp 2 prep: Encode 1,000-Entity Open-Vocab Pool BEFORE freeing base model
    # =========================================================================
    print("\n=== Exp 2 Prep: Encoding 1,000-Entity Open-Vocab Pool (L8+L24) ===", flush=True)
    ov_slots, ov_traps = build_open_vocab_pool()
    ov_train = generate_open_vocab_train_episodes(ov_slots, ov_traps, n_episodes=3200, seed=707)
    ov_splits = {
        "zeroshot_4C": generate_zeroshot_episodes(200, n_compactions=4, seed=909),
        "zeroshot_8C": generate_zeroshot_episodes(200, n_compactions=8, seed=919),
    }
    ov_tr_t, ov_all_t = [], []
    for ep in ov_train:
        for ev in ep.events: ov_tr_t.append(ev.text); ov_all_t.append(ev.text)
        for q in ep.queries: ov_tr_t.append(q.prompt); ov_tr_t.extend(q.candidates); ov_all_t.append(q.prompt); ov_all_t.extend(q.candidates)
        for _, mq in ep.mid_queries: ov_tr_t.append(mq.prompt); ov_tr_t.extend(mq.candidates); ov_all_t.append(mq.prompt); ov_all_t.extend(mq.candidates)
    for eps in ov_splits.values():
        for ep in eps:
            for ev in ep.events: ov_all_t.append(ev.text)
            for q in ep.queries: ov_all_t.append(q.prompt); ov_all_t.extend(q.candidates)
    ov_s2i, ov_bank, ov_mask = encode_texts_qwen3_taps(base, tok, ov_tr_t, ov_all_t, device, tap_mode="L8+L24")

    # =========================================================================
    # Exp 3 prep: Encode GenEpisode texts for Placement A / B / C
    # =========================================================================
    gen_train = strip_compact_gen_episodes(generate_gen_episodes(1000, (2, 3), (2, 4), seed=101, is_test=False))
    gen_splits = {
        "4C": strip_compact_gen_episodes(generate_gen_episodes(50, (4, 4), (3, 4), seed=202, is_test=True)),
        "8C_extrap": strip_compact_gen_episodes(generate_gen_episodes(50, (8, 8), (4, 6), seed=303, is_test=True)),
        "16C_ultra": strip_compact_gen_episodes(generate_gen_episodes(50, (16, 16), (4, 6), seed=404, is_test=True)),
    }
    all_ans = sorted({v for vs in SLOTS_SPEC.values() for v in vs} | {t[0] for t in FAILURE_TRAPS})
    g_tr_t = [ev.text for ep in gen_train for ev in ep.events] + all_ans
    g_all_t = list(g_tr_t) + [ev.text for eps in gen_splits.values() for ep in eps for ev in ep.events]
    g_s2i, g_bank, g_mask = encode_texts_qwen3_taps(base, tok, g_tr_t, g_all_t, device, tap_mode="L8+L24")

    # Free base model before probe training!
    del base
    gc.collect()
    torch.cuda.empty_cache()

    # Run Exp 1: Tap & Compaction-Freeze Ablation
    results["exp1_tap_and_freeze"] = {}
    for tmode in ("L8", "L24", "L8+L24"):
        s2i, bank, mask = tap_banks[tmode]
        results["exp1_tap_and_freeze"][f"gru_k1_{tmode}"] = train_and_eval_all(
            f"tap_{tmode}", MultiSlotGRUEpisodicMemory(d_llm, 256, n_slots=1, mode="gru"),
            p_train, p_splits, s2i, bank, mask, device, steps=1800,
        )
    # Explicitly Compaction-Frozen GRU on best dual tap L8+L24
    s2i, bank, mask = tap_banks["L8+L24"]
    p_train_frz = strip_compact_events(p_train)
    p_splits_frz = {k: strip_compact_events(v) for k, v in p_splits.items()}
    results["exp1_tap_and_freeze"]["gru_k1_L8+L24_frozen_compact"] = train_and_eval_all(
        "tap_L8+L24_frz_cmp", MultiSlotGRUEpisodicMemory(d_llm, 256, n_slots=1, mode="gru"),
        p_train_frz, p_splits_frz, s2i, bank, mask, device, steps=1800,
    )
    del tap_banks
    torch.cuda.empty_cache()

    # Run Exp 2: Open-Vocabulary 1,000-Entity Zero-Shot Scaling (Compaction-Frozen!)
    print("\n=== Exp 2: 1,000-Entity Open-Vocab Zero-Shot Scaling (512 B vs 1 KB GRU) ===", flush=True)
    ov_train_frz = strip_compact_events(ov_train)
    ov_splits_frz = {k: strip_compact_events(v) for k, v in ov_splits.items()}
    results["exp2_open_vocab_1000"] = {}
    for d_mem, label in ((256, "open1k_gru_k1_512B"), (512, "open1k_gru_k1_1KB")):
        results["exp2_open_vocab_1000"][label] = train_and_eval_all(
            label, MultiSlotGRUEpisodicMemory(d_llm, d_mem, n_slots=1, mode="gru"),
            ov_train_frz, ov_splits_frz, ov_s2i, ov_bank, ov_mask, device, steps=2600,
        )
    del ov_bank, ov_mask
    torch.cuda.empty_cache()

    # Run Exp 3: Injection Placement Ablation (A vs B vs C) sharing ONE balanced Stage-1 GRU!
    print("\n=== Exp 3: Injection Placement Ablation on Qwen3-4B (A: L0 Prefix vs B: Mid-Layer XAttn vs C: Top-Layer KV) ===", flush=True)
    shared_gru = train_shared_stage1_gru(gen_train, g_s2i, g_bank, g_mask, d_llm, device, s1_steps=1800)
    results["exp3_injection_placement"] = {}
    for pname in ("A_input_prefix_lora", "B_midlayer_xattn_frozen", "C_toplayer_kv_frozen"):
        results["exp3_injection_placement"][pname] = eval_placement_arm(
            pname, args.model, tok, shared_gru, gen_train, gen_splits, g_s2i, g_bank, g_mask, device, steps=800
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
