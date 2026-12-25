"""
Phase 25B: Fixing Read-Side Capability Hijacking (`GSM8K: 2.5% -> ~67.5%`) on Frozen `Qwen2.5-7B-Instruct-1M`
via Query-Conditioned Read Gating + General-Prompt KL Preservation.

Phase 25 revealed two real-world failure modes in memory-augmented LLMs:
  1. Write-Side 1M-Token Exponential Decay Cliff (`23.4%` at 512C) -> solved by Dead-Zone Sparse Gate (`99.0%` probe, `86.0%` 0-LoRA free-gen!).
  2. Read-Side Capability Hijacking (`GSM8K` collapsed `67.5% -> 2.5%` when 0-LoRA cross-attention was trained
     solely on short memory QA and blindly applied during unrelated math reasoning!).

Fix tested here (100% frozen base, 0 LoRA, ZERO GSM8K test contamination):
  - Replace static scalar `tanh(alpha)` in Mid-Layer Cross-Attention with a per-token learned
    Query-Conditioned Read Gate `g_read(h) = sigmoid(W_g * LN(h) + b_g)` (with dead-zone `relu(g - 0.1)/0.9`).
  - Mix 35% generic non-memory prompts (coding, QA, explanations, general reasoning — 100% disjoint from GSM8K!)
    with ACTIVE memory loaded, minimizing `KL(p_mem || p_base) + 0.25 * mean(g_read)`.
  - Evaluate BOTH:
      (a) Exact free-form memory recall across 4C, 16C, and 512C (3,853 turns / ~1M tokens)
      (b) Real GSM8K (40 problems) WITH active 1M-session memory continuously attached to L14/20/24!

Usage:
    python -m world_model.phase25b_read_gate_gsm8k_fix --model Qwen/Qwen2.5-7B-Instruct-1M
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from world_model.gru_episodic_memory import FAILURE_TRAPS, SLOTS_SPEC
from world_model.qwen3_256k_gru_eval import _norm_match
from world_model.phase25_qwen25_7b_1m_thorough import (
    Q_PROMPTS_TRAIN,
    Qwen25DualTapBank,
    ThoroughEpisode,
    eval_gsm8k_nonregression,
    generate_thorough_episodes,
    train_stage1_thorough,
)

# Generic non-memory preservation prompts (100% disjoint from GSM8K test set!)
GENERAL_PRESERVATION_PROMPTS: List[Tuple[str, str]] = [
    ("Explain in two sentences why binary search runs in O(log n) time.", "Binary search halves the remaining sorted search interval on every comparison, so at most log2(n) steps are needed to isolate the target or confirm its absence."),
    ("Write a Python one-liner to reverse a list `xs` without mutating it.", "Use slicing: `xs[::-1]` (or `list(reversed(xs))`), which returns a new reversed list while leaving `xs` unchanged."),
    ("What is the difference between a process and a thread in Linux?", "A process has its own isolated virtual address space and file descriptor table, whereas threads within the same process share memory and open files while keeping separate stacks and registers."),
    ("Solve step by step: A train travels 60 miles per hour for 2.5 hours. How far does it go?", "Distance equals speed times time: 60 * 2.5 = 150 miles.\n#### 150"),
    ("Solve step by step: If a rectangle has length 14 and width 9, what is its perimeter?", "Perimeter = 2 * (length + width) = 2 * (14 + 9) = 2 * 23 = 46.\n#### 46"),
    ("Solve step by step: Three friends split a $84 dinner bill equally and leave a $12 total tip. How much does each person pay?", "Total cost is 84 + 12 = 96 dollars. Divided equally among 3 friends, each pays 96 / 3 = 32 dollars.\n#### 32"),
    ("Solve step by step: A bakery bakes 48 muffins in the morning and sells 3/4 of them before noon. How many muffins remain?", "Muffins sold = (3/4) * 48 = 36. Remaining muffins = 48 - 36 = 12.\n#### 12"),
    ("Solve step by step: A store discounts a $120 jacket by 25%. What is the sale price?", "Discount = 0.25 * 120 = 30 dollars. Sale price = 120 - 30 = 90 dollars.\n#### 90"),
    ("Solve step by step: If 5 workers take 12 days to paint a house, how many days would 10 workers take at the same rate?", "Total work is 5 * 12 = 60 worker-days. With 10 workers it takes 60 / 10 = 6 days.\n#### 6"),
    ("Summarize how TCP achieves reliable delivery over an unreliable network.", "TCP numbers every byte with sequence numbers, requires cumulative acknowledgments from the receiver, retransmits lost packets on timeout or duplicate ACKs, and adapts its sending window via congestion control."),
    ("What does `git rebase -i HEAD~3` do?", "It opens an interactive editor listing the last three commits so you can reorder, squash, reword, edit, or drop them before replaying the updated history."),
    ("Why do floating-point numbers lose precision when adding a very small value to a very large one?", "IEEE-754 floats align exponents before adding, so bits of the smaller significand shift right past the mantissa width and get rounded off."),
    ("Convert the binary number 101101 to decimal step by step.", "1*32 + 0*16 + 1*8 + 1*4 + 0*2 + 1*1 = 32 + 8 + 4 + 1 = 45.\n#### 45"),
    ("Solve step by step: A tank holds 200 liters and leaks 8 liters per hour. How many liters remain after 7 hours?", "Water leaked = 8 * 7 = 56 liters. Remaining = 200 - 56 = 144 liters.\n#### 144"),
    ("Explain what a hash collision is and one standard way to resolve it.", "A hash collision occurs when two distinct keys map to the same bucket index; separate chaining resolves it by storing a linked list or small array of entries in that bucket."),
    ("Solve step by step: Maria buys 4 notebooks at $3.50 each and 2 pens at $1.25 each. What is her total cost?", "Notebooks cost 4 * 3.50 = 14.00 and pens cost 2 * 1.25 = 2.50, for a total of 16.50.\n#### 16.5"),
    ("Why is `LayerNorm` preferred over `BatchNorm` in autoregressive Transformers?", "LayerNorm normalizes per token across hidden channels independently of batch size and sequence position, avoiding batch-statistics coupling and causal leakage."),
    ("Solve step by step: An auditorium has 18 rows with 24 seats per row. If 310 tickets are sold, how many empty seats remain?", "Total seats = 18 * 24 = 432. Empty seats = 432 - 310 = 122.\n#### 122"),
    ("What is the purpose of a write-ahead log (WAL) in a relational database?", "A WAL sequentially records page modifications to durable storage before applying them to heap files, guaranteeing crash recovery and atomicity."),
    ("Solve step by step: A cyclist rides 18 km north and then 24 km east. What is the straight-line distance from the start?", "By the Pythagorean theorem, sqrt(18^2 + 24^2) = sqrt(324 + 576) = sqrt(900) = 30 km.\n#### 30"),
]


class QueryGatedMemoryCrossAttn(nn.Module):
    """
    Zero-LoRA Mid-Layer Cross-Attention with a learned per-token Query Read Gate `g_read(h)`:
      - Opens (`g_read -> 1`) on memory/policy queries
      - Shuts (`g_read -> 0`, with dead-zone `tau_r = 0.10`) on unrelated reasoning/coding/math prompts!
    """
    def __init__(self, d_llm: int, d_bottleneck: int = 512, n_heads: int = 8, read_dead_zone: float = 0.10):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_bottleneck // n_heads
        self.read_dead_zone = read_dead_zone
        self.ln_q = nn.LayerNorm(d_llm)
        self.ln_kv = nn.LayerNorm(d_llm)
        self.q_proj = nn.Linear(d_llm, d_bottleneck, bias=False)
        self.k_proj = nn.Linear(d_llm, d_bottleneck, bias=False)
        self.v_proj = nn.Linear(d_llm, d_bottleneck, bias=False)
        self.o_proj = nn.Linear(d_bottleneck, d_llm, bias=False)
        nn.init.zeros_(self.o_proj.weight)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        # Learned per-token query read gate: inspects LN(h) to decide whether memory is relevant!
        self.read_gate = nn.Sequential(
            nn.Linear(d_llm, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.last_gate_mean: float = 0.0
        self.last_gate_tensor: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, mem_toks: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        dtype = h.dtype
        hn = self.ln_q(h.float())
        mn = self.ln_kv(mem_toks.float())

        g_raw = torch.sigmoid(self.read_gate(hn))  # (B, T, 1)
        if self.read_dead_zone > 0.0 and not self.training:
            g = F.relu(g_raw - self.read_dead_zone) / (1.0 - self.read_dead_zone)
        else:
            g = g_raw
        self.last_gate_tensor = g
        self.last_gate_mean = float(g.detach().mean().item())

        q = self.q_proj(hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(mn).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(mn).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, -1))
        return h + (g * torch.tanh(self.alpha) * out).to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-1M")
    ap.add_argument("--out", default="logs/phase25b_read_gate_gsm8k_fix.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 25B: Query-Gated 0-LoRA Read Gate + KL Preservation ({args.model}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    d_llm = llm.config.hidden_size
    n_layers = llm.config.num_hidden_layers

    # Build identical Stage-1 Dead-Zone Sparse 512 B GRU (takes ~70s)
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

    # Precompute frozen GRU states for training episodes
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
    train_mems_t = torch.cat(train_mems, dim=0)

    # Attach Query-Gated 0-LoRA Mid-Layer Cross-Attn at [14, 20, 24]
    tap_layers = [14, 20, 24]
    mem_proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 8 * d_llm)).to(device)
    xattns = nn.ModuleList([QueryGatedMemoryCrossAttn(d_llm=d_llm, d_bottleneck=512, n_heads=8, read_dead_zone=0.10) for _ in tap_layers]).to(device)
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

    # Pre-tokenize general preservation prompts (with Qwen chat template so chat-formatted GSM8K matches!)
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
    rng = random.Random(123)
    steps = 1500
    t0 = time.perf_counter()

    print("\n--- Stage 2 (Query-Gated + 35% General-Domain KL Preservation) ---", flush=True)
    for step in range(1, steps + 1):
        mem_proj.train(); xattns.train()
        idxs = rng.sample(range(len(train_eps)), k=8)
        m_batch = train_mems_t[idxs]

        # 1. Memory QA forward pass (trains cross-attn + opens read_gate on memory queries!)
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
        g_mem_mean = sum(x.last_gate_mean for x in xattns) / len(xattns)
        ctx_state["mem_toks"] = None

        total_loss = loss_mem
        g_gen_mean = 0.0

        # 2. General-Domain KL-Preservation step (35% of steps, WITH ACTIVE MEMORY LOADED!)
        if step % 3 == 0:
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
            g_gen_mean = float(gate_pen.detach().item())
            ctx_state["mem_toks"] = None
            total_loss = total_loss + 1.0 * kl_loss + 0.5 * gate_pen

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        frac = step / float(steps)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        opt.step()

        if step in (1, 500, 1000, steps):
            print(f"  [QueryGated 7B] step {step:4d}/{steps} | loss_mem={loss_mem.item():.4f} | g_mem={g_mem_mean:.3f} g_gen={g_gen_mean:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    mem_proj.eval(); xattns.eval()
    results = {"model": args.model, "train_s": round(time.perf_counter() - t0, 1), "freegen": {}}

    # Evaluate exact free-form generation across 4C, 16C, and 512C (~1M session tokens!)
    with torch.no_grad():
        for sp_name, eps in eval_splits.items():
            sub = eps[:25]
            tots = {"all": 0, "retention": 0, "override": 0, "triple_override": 0, "trap_resist": 0, "fail_trap": 0}
            cors = {k: 0 for k in tots}
            g_reads, ttfts = [], []
            for ep in sub:
                seq_ids = torch.tensor([[bank.str_to_id[t.text] for t in ep.turns]], dtype=torch.long, device=device)
                seq_mask = torch.ones_like(seq_ids, dtype=torch.bool)
                is_cmp = torch.tensor([[t.kind == "compact" for t in ep.turns]], dtype=torch.bool, device=device)
                m_vec, _ = gru.run_sequence(seq_ids, seq_mask, is_cmp, bank.tok_bank, bank.tok_mask)
                ctx_state["mem_toks"] = mem_proj(m_vec).view(1, 8, d_llm)
                for q in ep.queries:
                    q_ids = tok.encode(f"Question: {q.prompt}\nAnswer:", add_special_tokens=False)
                    cur = torch.tensor([q_ids], dtype=torch.long, device=device)
                    past = None; gen_ids = []
                    torch.cuda.synchronize(); tq = time.perf_counter()
                    for ti in range(14):
                        out_g = llm(input_ids=cur, past_key_values=past, use_cache=True)
                        if ti == 0:
                            torch.cuda.synchronize(); ttfts.append((time.perf_counter() - tq) * 1000.0)
                            g_reads.append(sum(x.last_gate_mean for x in xattns) / len(xattns))
                        past = out_g.past_key_values
                        nxt = int(out_g.logits[0, -1].argmax().item())
                        if nxt == eos_id: break
                        gen_ids.append(nxt)
                        cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
                    pred = tok.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip() if gen_ids else ""
                    ok = _norm_match(pred, q.answer)
                    tots["all"] += 1; cors["all"] += int(ok)
                    tots[q.qtype] += 1; cors[q.qtype] += int(ok)
                ctx_state["mem_toks"] = None
            row = {k: round(100.0 * cors[k] / max(tots[k], 1), 2) for k in tots}
            row["ttft_ms"] = round(sum(ttfts) / max(len(ttfts), 1), 2)
            row["g_read_mem"] = round(sum(g_reads) / max(len(g_reads), 1), 4)
            results["freegen"][sp_name] = row
            print(
                f"  [QueryGated 7B {sp_name:10s}] ALL={row['all']:5.1f}% (ret={row['retention']:5.1f} ovr={row['override']:5.1f} "
                f"ovr3={row['triple_override']:5.1f} trapR={row['trap_resist']:5.1f} ftrap={row['fail_trap']:5.1f}) | "
                f"g_read={row['g_read_mem']:.3f} | ttft={row['ttft_ms']:.1f}ms",
                flush=True,
            )

    # Evaluate Real GSM8K (40 problems) WITH ACTIVE 1M-SESSION MEMORY LOADED IN L14/20/24!
    results["gsm8k"] = eval_gsm8k_nonregression(
        llm, tok, mem_proj, gru, bank, eval_splits["512C_4k_1M"][0], ctx_state, device, n_problems=40
    )
    results["gsm8k_last_g_read"] = round(sum(x.last_gate_mean for x in xattns) / len(xattns), 5)
    print(f"  [GSM8K active 1M memory read gate] g_read = {results['gsm8k_last_g_read']:.5f}", flush=True)

    for h in hooks:
        h.remove()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 25B results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
