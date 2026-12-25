"""
Phase 24C-v2: Recovering Compositional Conditional Rules ("Do A, UNLESS X happened -> do B")
Inside 1 KB–2 KB Persistent Latent Memory via Fact-Grounded Training + Bilinear/Attention Reasoning.

Diagnostic Breakthrough from Phase 24C-v1:
  In v1, `z(cond_event)` collapsed to `0.001–0.002` because the single scalar salience head learned
  in the first 100 steps to shut the write gate on every turn lacking a flat-rule lexical match.
  Once `z(cond_event) = 0.001`, the conditional trigger ("mig-409 WAS EXECUTED") was never written!

Here we run a crisp 5-arm ablation on the EXACT same `N=8` concurrent rules + pragmatic traps +
2 cross-turn conditional rules benchmark (4C / 8C / 16C hard compactions, 100% unseen paraphrases):
  1. `FlatGRU_1KB` (no fact-QA)          : Phase 24A baseline (~26% COND)
  2. `FlatGRU_1KB + FactQA`              : Control — stores event fact, but flat 1-hop linear reader
  3. `BilinearGRU_1KB + FactQA`          : 1 KB single-vector + multiplicative `u*(r*m)` + 2-hop latent reader
  4. `LatentAttn_1KB (4x128d) + FactQA`  : 1 KB (4 x 128d) Latent Workspace + shared-space cross-attn + 2-layer self-attn reasoning
  5. `LatentAttn_2KB (8x128d) + FactQA`  : 2 KB (8 x 128d) Latent Workspace + per-slot salience + 2-layer self-attn reasoning
  6. `LatentAttn_1KB (4x128d, pure task)`: Zero fact-QA auxiliary loss, per-slot salience + 2-layer reasoning

Note: FactQA adds ONLY realistic factual training questions ("Did mig-409 execute? Yes/No")
with ZERO gate supervision; at evaluation time, ALL metrics are on the exact same 8 queries
(retention, permanent override, pragmatic trap resistance, and compositional conditional action)!

Usage:
    python -m world_model.phase24c_conditional_latent_attn --model Qwen/Qwen3-4B-Instruct-2507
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

from world_model.phase24a_multirule_and_gate_ablation import (
    COND_SPECS,
    DecoupledResidualGRU,
    MultiStreamBank,
    PragEpisode,
    PragQuery,
    collate_ids,
    generate_pragmatic_episodes,
)
from world_model.gru_episodic_memory import TurnAttentionPool


# ---------------------------------------------------------------------------
# Attach Realistic Factual Event-Status QA to Training Episodes (Zero Gate Labels!)
# ---------------------------------------------------------------------------

FACT_QA_TEMPLATES = [
    ("Did schema migration `mig-409` execute during this session?", ["mig-409 executed", "mig-409 did not execute", "mig-409 pending", "mig-409 unknown"]),
    ("Did external dependency update `dep-bump` happen during this session?", ["dep-bump happened", "dep-bump did not happen", "dep-bump pending", "dep-bump unknown"]),
]


def attach_fact_qa(episodes: List[PragEpisode]) -> List[Tuple[PragEpisode, List[PragQuery]]]:
    """Derive factual event-status training queries directly from each episode's turn text."""
    out = []
    for ep in episodes:
        fact_qs: List[PragQuery] = []
        # Detect whether each conditional event happened from the episode's turns
        for ci, (q_txt, cands) in enumerate(FACT_QA_TEMPLATES):
            key = "mig-409" if ci == 0 else "dep-bump"
            happened = False
            for t in ep.turns:
                if t.kind == "cond_event" and key in t.text:
                    low = t.text.lower()
                    if any(w in low for w in ("was executed", "completed", "ran to completion", "already been applied", "was performed", "updated external", "already been executed", "we ran")):
                        happened = True
            gold = 0 if happened else 1
            fact_qs.append(PragQuery("fact_event", q_txt, cands, gold))
        out.append((ep, fact_qs))
    return out


# ---------------------------------------------------------------------------
# Bilinear Latent Single-Vector GRU (1 KB = 1 x 512d)
# ---------------------------------------------------------------------------

class BilinearLatentGRU(nn.Module):
    def __init__(self, d_in: int, d_mem: int = 512):
        super().__init__()
        self.d_mem = d_mem
        self.payload_pool = TurnAttentionPool(d_in=d_in, d_mem=d_mem, n_queries=6)
        self.m0 = nn.Parameter(torch.zeros(1, d_mem))
        self.state_ln = nn.LayerNorm(d_mem)
        self.w_r = nn.Linear(d_mem * 2, d_mem)
        self.w_z = nn.Linear(d_mem * 2, d_mem)
        self.salience_head = nn.Sequential(nn.Linear(d_mem, d_mem // 2), nn.SiLU(), nn.Linear(d_mem // 2, 1))
        self.cand_mlp = nn.Sequential(
            nn.Linear(d_mem * 3, d_mem * 2),
            nn.SiLU(),
            nn.Linear(d_mem * 2, d_mem),
        )
        self.read_ln = nn.LayerNorm(d_mem)
        self.q_refine1 = nn.Sequential(nn.Linear(d_mem * 3, d_mem * 2), nn.SiLU(), nn.Linear(d_mem * 2, d_mem))
        self.q_refine2 = nn.Sequential(nn.Linear(d_mem * 3, d_mem * 2), nn.SiLU(), nn.Linear(d_mem * 2, d_mem))
        self.ref_ln1 = nn.LayerNorm(d_mem)
        self.ref_ln2 = nn.LayerNorm(d_mem)
        self.dot_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_mem)))
        self.scorer = nn.Sequential(nn.Linear(d_mem * 5, 512), nn.SiLU(), nn.Linear(512, 1))

    def run_sequence(self, seq_ids, seq_mask, is_compact, payload_bank, tok_mask, return_all_states=False):
        B, T = seq_ids.shape
        flat = seq_ids.reshape(-1)
        u_seq = self.payload_pool(payload_bank[flat], tok_mask[flat]).reshape(B, T, self.d_mem)
        mem = self.m0.expand(B, -1)
        gates, states = [], []
        for t in range(T):
            u_t = u_seq[:, t]
            mem_n = self.state_ln(mem)
            cat = torch.cat([u_t, mem_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat))
            z = torch.sigmoid(self.w_z(cat) + self.salience_head(u_t))
            rm = r * mem_n
            h_tilde = u_t + 0.5 * torch.tanh(self.cand_mlp(torch.cat([u_t, rm, u_t * rm], dim=-1)))
            active = (seq_mask[:, t] & (~is_compact[:, t])).unsqueeze(-1)
            mem = torch.where(active, (1.0 - z) * mem + z * h_tilde, mem)
            gates.append(z.mean(dim=-1))
            if return_all_states:
                states.append(self.read_ln(mem))
        g_tr = torch.stack(gates, dim=1)
        if return_all_states:
            return torch.stack(states, dim=1), g_tr
        return self.read_ln(mem), g_tr

    def score_queries(self, mem_state, q_ids, c_ids, payload_bank, tok_mask):
        squeeze_q = (q_ids.dim() == 1)
        if squeeze_q:
            q_ids = q_ids.unsqueeze(1)
            c_ids = c_ids.unsqueeze(1)
        B, Q = q_ids.shape
        qv = self.payload_pool(payload_bank[q_ids.reshape(-1)], tok_mask[q_ids.reshape(-1)]).reshape(B, Q, self.d_mem)
        cv = self.payload_pool(payload_bank[c_ids.reshape(-1)], tok_mask[c_ids.reshape(-1)]).reshape(B, Q, 4, self.d_mem)
        m_exp = mem_state.unsqueeze(1).expand(-1, Q, -1)
        m1 = self.ref_ln1(m_exp + self.q_refine1(torch.cat([m_exp, qv, m_exp * qv], dim=-1)))
        m2 = self.ref_ln2(m1 + self.q_refine2(torch.cat([m1, qv, m1 * qv], dim=-1)))
        m2_c = m2.unsqueeze(2).expand(-1, -1, 4, -1)
        qv_c = qv.unsqueeze(2).expand(-1, -1, 4, -1)
        direct_dot = (cv * m2_c).sum(dim=-1) * self.dot_scale
        feats = torch.cat([qv_c, cv, m2_c, cv * m2_c, cv - m2_c], dim=-1)
        logits = direct_dot + self.scorer(feats).squeeze(-1)
        return logits.squeeze(1) if squeeze_q else logits


# ---------------------------------------------------------------------------
# Shared-Space Latent Workspace Attention Block (4x128d = 1 KB, 8x128d = 2 KB!)
# ---------------------------------------------------------------------------

class SharedSpaceLatentAttentionMemory(nn.Module):
    """
    Fixes BOTH flaws in v1's LatentAttn:
      1. Shared space from step 1: uses ONE `TurnAttentionPool` (`d_in -> d_lat`) for turns,
         queries, AND candidates, PLUS per-latent-token token-cross-attention residual so
         `u_lat_i = u_turn + 0.5 * CrossAttn(slot_i, turn_tokens)` stays aligned with `c_vecs`
         while letting different latent tokens extract `default=A` vs `fallback=B`!
      2. Per-latent-token salience (`Linear(d_lat, n_lat)`): flat rules can shut their slots
         to `z=0.001` on non-flat turns WITHOUT shutting the conditional/event slots!
      3. 2-Layer Tiny Latent Self-Attention + FFN Reasoning Block at readout time (runs ONCE
         on the `4–8` latent tokens + query token -> `O(1)` latency, `<0.1 ms`!) so the query
         attends to BOTH the conditional rule slot `(A unless X -> B)` AND the event slot `(X=True)`
         and resolves `if X: B else: A` cleanly in latent space!
    """
    def __init__(self, d_in: int, n_lat: int = 4, d_lat: int = 128, n_heads: int = 4):
        super().__init__()
        self.d_in = d_in
        self.n_lat = n_lat
        self.d_lat = d_lat

        # Shared turn/query/candidate encoder keeps write & read spaces aligned from step 1!
        self.shared_pool = TurnAttentionPool(d_in=d_in, d_mem=d_lat, n_queries=4)
        self.tok_proj = nn.Sequential(nn.Linear(d_in, d_lat), nn.LayerNorm(d_lat))

        q_orth, _ = torch.linalg.qr(torch.randn(d_lat, max(n_lat, 2)))
        self.slot_anchors = nn.Parameter(q_orth[:, :n_lat].T.unsqueeze(0).contiguous() * 0.3)
        self.z0 = nn.Parameter(torch.zeros(1, n_lat, d_lat))

        # Per-slot token-level cross-attention refinement (extracts distinct entities A vs B from same turn!)
        self.write_xattn = nn.MultiheadAttention(d_lat, n_heads, batch_first=True)
        self.write_ln = nn.LayerNorm(d_lat)

        # Per-slot dimension-wise GRU + PER-SLOT salience (so event slot stays open independently!)
        self.state_ln = nn.LayerNorm(d_lat)
        self.w_r = nn.Linear(d_lat * 2, d_lat)
        self.w_z = nn.Linear(d_lat * 2, d_lat)
        self.w_h = nn.Linear(d_lat * 3, d_lat)  # includes multiplicative u * (r*m)
        self.slot_salience = nn.Sequential(nn.Linear(d_lat, d_lat), nn.SiLU(), nn.Linear(d_lat, n_lat))

        self.read_ln = nn.LayerNorm(d_lat)

        # 2-Layer Tiny Transformer Reasoning Block at Readout over `[Z_1..Z_nlat, q_vec]`!
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat, nhead=n_heads, dim_feedforward=d_lat * 3,
            activation="gelu", batch_first=True, norm_first=True, dropout=0.0,
        )
        self.reason_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.final_ln = nn.LayerNorm(d_lat)
        # Zero-init residual gate preserves exact step-1 shared-space alignment while unlocking 2-hop attention!
        self.reason_alpha = nn.Parameter(torch.tensor(0.0))
        self.q_read_k = nn.Linear(d_lat, d_lat, bias=False)
        self.dot_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_lat)))
        self.scorer = nn.Sequential(nn.Linear(d_lat * 5, d_lat * 3), nn.SiLU(), nn.Linear(d_lat * 3, 1))

    def run_sequence(self, seq_ids, seq_mask, is_compact, payload_bank, tok_mask, return_all_states=False):
        B, T = seq_ids.shape
        flat = seq_ids.reshape(-1)
        u_base = self.shared_pool(payload_bank[flat], tok_mask[flat]).reshape(B, T, self.d_lat)
        tok_x = self.tok_proj(payload_bank[flat].float()).reshape(B, T, -1, self.d_lat)
        t_mask = tok_mask[flat].reshape(B, T, -1)

        Z = self.z0.expand(B, -1, -1)  # (B, N_lat, d_lat)
        anchors = self.slot_anchors.expand(B, -1, -1)
        gates, states = [], []

        for t in range(T):
            kv = tok_x[:, t]
            kpm = ~t_mask[:, t]
            all_pad = kpm.all(dim=-1)
            if all_pad.any():
                kpm = kpm.clone()
                kpm[all_pad, 0] = False

            Z_n = self.state_ln(Z)
            u_b = u_base[:, t]  # (B, d_lat)
            q_lat = self.write_ln(Z_n + anchors)
            u_tok, _ = self.write_xattn(q_lat, kv, kv, key_padding_mask=kpm, need_weights=False)
            # Residual shared-space write: aligned with shared_pool from step 1 + slot-specific token extraction!
            u_lat = u_b.unsqueeze(1) + 0.5 * u_tok  # (B, N_lat, d_lat)

            cat = torch.cat([u_lat, Z_n], dim=-1)
            r = torch.sigmoid(self.w_r(cat))
            # Per-slot salience: (B, N_lat, 1) -> each latent slot can open/close independently!
            sal = self.slot_salience(u_b).unsqueeze(-1)
            z_g = torch.sigmoid(self.w_z(cat) + sal)
            rm = r * Z_n
            h_tilde = u_lat + 0.5 * torch.tanh(self.w_h(torch.cat([u_lat, rm, u_lat * rm], dim=-1)))
            Z_new = (1.0 - z_g) * Z + z_g * h_tilde

            active = (seq_mask[:, t] & (~is_compact[:, t])).view(B, 1, 1)
            Z = torch.where(active, Z_new, Z)
            gates.append(z_g.mean(dim=-1).max(dim=-1).values)
            if return_all_states:
                states.append(self.read_ln(Z) + anchors)

        g_tr = torch.stack(gates, dim=1)
        if return_all_states:
            return torch.stack(states, dim=1), g_tr
        return self.read_ln(Z) + anchors, g_tr

    def score_queries(self, mem_Z, q_ids, c_ids, payload_bank, tok_mask):
        # mem_Z: (B, N_lat, d_lat)
        squeeze_q = (q_ids.dim() == 1)
        if squeeze_q:
            q_ids = q_ids.unsqueeze(1)
            c_ids = c_ids.unsqueeze(1)
        B, Q = q_ids.shape
        qv = self.shared_pool(payload_bank[q_ids.reshape(-1)], tok_mask[q_ids.reshape(-1)]).reshape(B, Q, self.d_lat)
        cv = self.shared_pool(payload_bank[c_ids.reshape(-1)], tok_mask[c_ids.reshape(-1)]).reshape(B, Q, 4, self.d_lat)

        # Direct shared-space residual read (soft attention over latent slots) guarantees step-1 alignment!
        attn_logits = torch.bmm(F.normalize(qv + 0.25 * self.q_read_k(qv), dim=-1), F.normalize(mem_Z, dim=-1).transpose(1, 2)) * 6.0
        h_base = torch.bmm(F.softmax(attn_logits, dim=-1), mem_Z)  # (B, Q, d_lat)

        # Pack [mem_Z (N_lat tokens), q_vec (1 token)] for each (b, q) and run 2-layer Self-Attention!
        Z_exp = mem_Z.unsqueeze(1).expand(-1, Q, -1, -1).reshape(B * Q, self.n_lat, self.d_lat)
        q_tok = qv.reshape(B * Q, 1, self.d_lat)
        seq = torch.cat([Z_exp, q_tok], dim=1)               # (B*Q, N_lat + 1, d_lat)
        out_seq = self.reason_transformer(seq)
        h_attn = self.final_ln(out_seq[:, -1]).reshape(B, Q, self.d_lat)
        h_q = h_base + torch.tanh(self.reason_alpha) * h_attn  # Zero-init residual latent reasoning!

        h_c = h_q.unsqueeze(2).expand(-1, -1, 4, -1)
        qv_c = qv.unsqueeze(2).expand(-1, -1, 4, -1)
        direct_dot = (cv * h_c).sum(dim=-1) * self.dot_scale
        feats = torch.cat([qv_c, cv, h_c, cv * h_c, cv - h_c], dim=-1)
        logits = direct_dot + self.scorer(feats).squeeze(-1)
        return logits.squeeze(1) if squeeze_q else logits


def train_and_eval_v2(
    name: str,
    model: nn.Module,
    bank: MultiStreamBank,
    train_data: List[Tuple[PragEpisode, List[PragQuery]]],
    eval_splits: Dict[str, List[PragEpisode]],
    device: torch.device,
    state_bytes: int,
    use_fact_qa: bool,
    steps: int = 1400,
    batch_size: int = 32,
    lr: float = 9e-4,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    payload_bank = bank.banks["lex"]
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup = max(70, steps // 15)
    is_flat = isinstance(model, DecoupledResidualGRU)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        items = [train_data[rng.randrange(len(train_data))] for _ in range(batch_size)]
        batch = [it[0] for it in items]
        seq_ids, seq_mask, is_cmp, q_ids, c_ids, golds = collate_ids(batch, bank.str_to_id, device)
        if is_flat:
            all_states, _ = model.run_sequence(seq_ids, seq_mask, is_cmp, payload_bank, payload_bank, bank.tok_mask, return_all_states=True)
        else:
            all_states, _ = model.run_sequence(seq_ids, seq_mask, is_cmp, payload_bank, bank.tok_mask, return_all_states=True)

        B = len(batch)
        last_idx = seq_mask.sum(dim=1) - 1
        final_mem = all_states[torch.arange(B, device=device), last_idx]

        if is_flat:
            qv = model.encode_payload(q_ids, payload_bank, bank.tok_mask)
            cv = model.encode_payload(c_ids, payload_bank, bank.tok_mask)
            loss = sum(F.cross_entropy(model.reader(final_mem, qv[:, qi], cv[:, qi]), golds[:, qi]) for qi in range(qv.size(1))) / float(qv.size(1))
        else:
            logits = model.score_queries(final_mem, q_ids, c_ids, payload_bank, bank.tok_mask)
            loss = F.cross_entropy(logits.reshape(-1, 4), golds.reshape(-1))

        # Intermediate compaction-boundary supervision
        mid_mems, mid_q, mid_c, mid_g = [], [], [], []
        for bi, ep in enumerate(batch):
            t_snap, snap_qs = ep.mid_snapshots[rng.randrange(len(ep.mid_snapshots))]
            for sq in rng.sample(snap_qs, min(3, len(snap_qs))):
                mid_mems.append(all_states[bi, t_snap])
                mid_q.append(bank.str_to_id[sq.prompt])
                mid_c.append([bank.str_to_id[c] for c in sq.candidates])
                mid_g.append(sq.gold_idx)
        mm_t = torch.stack(mid_mems, dim=0)
        mq_t = torch.tensor(mid_q, dtype=torch.long, device=device)
        mc_t = torch.tensor(mid_c, dtype=torch.long, device=device)
        mg_t = torch.tensor(mid_g, dtype=torch.long, device=device)
        if is_flat:
            mid_loss = F.cross_entropy(model.reader(mm_t, model.encode_payload(mq_t, payload_bank, bank.tok_mask), model.encode_payload(mc_t, payload_bank, bank.tok_mask)), mg_t)
        else:
            mid_loss = F.cross_entropy(model.score_queries(mm_t, mq_t, mc_t, payload_bank, bank.tok_mask), mg_t)

        tot = 0.5 * loss + 0.5 * mid_loss

        # Optional realistic factual event-status QA (zero gate labels — simply asks "Did X happen?" during training!)
        if use_fact_qa:
            fq_ids = torch.tensor([[bank.str_to_id[q.prompt] for q in it[1]] for it in items], dtype=torch.long, device=device)
            fc_ids = torch.tensor([[[bank.str_to_id[c] for c in q.candidates] for q in it[1]] for it in items], dtype=torch.long, device=device)
            fg_ids = torch.tensor([[q.gold_idx for q in it[1]] for it in items], dtype=torch.long, device=device)
            if is_flat:
                fqv = model.encode_payload(fq_ids, payload_bank, bank.tok_mask)
                fcv = model.encode_payload(fc_ids, payload_bank, bank.tok_mask)
                fact_loss = sum(F.cross_entropy(model.reader(final_mem, fqv[:, qi], fcv[:, qi]), fg_ids[:, qi]) for qi in range(fqv.size(1))) / float(fqv.size(1))
            else:
                f_logits = model.score_queries(final_mem, fq_ids, fc_ids, payload_bank, bank.tok_mask)
                fact_loss = F.cross_entropy(f_logits.reshape(-1, 4), fg_ids.reshape(-1))
            tot = tot + 0.35 * fact_loss

        opt.zero_grad(set_to_none=True)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if step <= warmup:
            cur_lr = lr * (step / float(warmup))
        else:
            frac = (step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.step()
    train_s = time.perf_counter() - t0

    model.eval()
    out = {
        "name": name,
        "state_bytes": state_bytes,
        "use_fact_qa": use_fact_qa,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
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
                if is_flat:
                    mem, z_tr = model.run_sequence(seq_ids, seq_mask, is_cmp, payload_bank, payload_bank, bank.tok_mask)
                    qv = model.encode_payload(q_ids, payload_bank, bank.tok_mask)
                    cv = model.encode_payload(c_ids, payload_bank, bank.tok_mask)
                    preds = torch.stack([model.reader(mem, qv[:, qi], cv[:, qi]).argmax(-1) for qi in range(qv.size(1))], dim=1).cpu()
                else:
                    mem, z_tr = model.run_sequence(seq_ids, seq_mask, is_cmp, payload_bank, bank.tok_mask)
                    preds = model.score_queries(mem, q_ids, c_ids, payload_bank, bank.tok_mask).argmax(dim=-1).cpu()
                z_cpu = z_tr.cpu()
                g_cpu = golds.cpu()
                for bi, ep in enumerate(chunk):
                    for qi, q in enumerate(ep.queries):
                        ok = int(preds[bi, qi].item() == g_cpu[bi, qi].item())
                        tots["all"] += 1; cors["all"] += ok
                        tots[q.qtype] += 1; cors[q.qtype] += ok
                    for ti, trn in enumerate(ep.turns):
                        z_by_kind.setdefault(trn.kind, []).append(float(z_cpu[bi, ti].item()))
            out["splits"][sp_name] = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
            if sp_name == "4C":
                out["gates_4C"] = {k: round(sum(v) / max(len(v), 1), 4) for k, v in sorted(z_by_kind.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="logs/phase24c_conditional_latent_attn.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 24C-v2: Conditional Recovery via Shared-Space Latent Attention + FactQA ({args.model}) ===")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)

    tr_eps = generate_pragmatic_episodes(1200, 8, (2, 3), "train", seed=108)
    tr_data = attach_fact_qa(tr_eps)
    ev4 = generate_pragmatic_episodes(240, 8, (4, 4), "test", seed=208)
    ev8 = generate_pragmatic_episodes(240, 8, (8, 8), "test", seed=308)
    ev16 = generate_pragmatic_episodes(200, 8, (16, 16), "test", seed=408)
    eval_splits = {"4C": ev4, "8C": ev8, "16C": ev16}

    all_texts, train_texts = [], []
    for ep, fqs in tr_data:
        for t in ep.turns:
            all_texts.append(t.text); train_texts.append(t.text)
        for q in ep.queries + fqs:
            all_texts.append(q.prompt); train_texts.append(q.prompt)
            all_texts.extend(q.candidates); train_texts.extend(q.candidates)
    for ev in (ev4, ev8, ev16):
        for ep in ev:
            for t in ep.turns:
                all_texts.append(t.text)
            for q in ep.queries:
                all_texts.append(q.prompt); all_texts.extend(q.candidates)

    t0 = time.perf_counter()
    bank = MultiStreamBank(llm.config.hidden_size, device)
    bank.build(llm, tok, all_texts, train_texts)
    print(f"Built GPU MultiStreamBank ({len(bank.str_to_id)} unique strings) in {time.perf_counter() - t0:.1f}s")
    d_in = llm.config.hidden_size
    del llm; gc.collect(); torch.cuda.empty_cache()

    arms = [
        ("FlatGRU_1KB (no FactQA)",       DecoupledResidualGRU(d_in, d_mem=512, shared_streams=True),             1024, False, 9e-4, 1400),
        ("BilinearGRU_1KB (no FactQA)",   BilinearLatentGRU(d_in, d_mem=512),                                     1024, False, 8e-4, 1500),
        ("BilinearGRU_1KB + FactQA",      BilinearLatentGRU(d_in, d_mem=512),                                     1024, True,  8e-4, 1500),
        ("ResLatentAttn_1KB (4x128d)",    SharedSpaceLatentAttentionMemory(d_in, n_lat=4, d_lat=128, n_heads=4),  1024, False, 9e-4, 1500),
        ("ResLatentAttn_1KB + FactQA",    SharedSpaceLatentAttentionMemory(d_in, n_lat=4, d_lat=128, n_heads=4),  1024, True,  9e-4, 1500),
        ("ResLatentAttn_2KB (8x128d)+FQ", SharedSpaceLatentAttentionMemory(d_in, n_lat=8, d_lat=128, n_heads=4),  2048, True,  8e-4, 1600),
    ]

    results = {"model": args.model, "arms": []}
    for name, mod, sbytes, ufq, lr, steps in arms:
        res = train_and_eval_v2(name, mod, bank, tr_data, eval_splits, device, state_bytes=sbytes, use_fact_qa=ufq, steps=steps, lr=lr, seed=42)
        results["arms"].append(res)
        s4, s8, s16 = res["splits"]["4C"], res["splits"]["8C"], res["splits"]["16C"]
        g = res["gates_4C"]
        print(
            f"  {name:30s} ({sbytes:4d}B, {res['params_M']:4.2f}M) | "
            f"4C={s4['all']:5.1f}% (ret={s4['retention']:5.1f} ovr={s4['perm_override']:5.1f} "
            f"trapR={s4['trap_resist']:5.1f} COND={s4['conditional']:5.1f}) | "
            f"8C={s8['all']:5.1f}% (COND={s8['conditional']:5.1f}) | "
            f"16C={s16['all']:5.1f}% (COND={s16['conditional']:5.1f}) ({res['train_s']}s) | "
            f"z: rule={g.get('rule',0):.3f} condR={g.get('cond_rule',0):.3f} condE={g.get('cond_event',0):.3f} "
            f"eph={g.get('ephemeral',0):.3f} neg={g.get('negated',0):.3f} dist={g.get('distractor',0):.3f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 24C-v2 results to {args.out}")


if __name__ == "__main__":
    main()
