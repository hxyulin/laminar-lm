"""
Exp 10b: Continuous Latent Reasoning (Coconut / JEPA-Thought) on v33.

Instead of emitting long discrete `<|think|>` token traces, loops the model's continuous
hidden state `h_t` back into `inputs_embeds` for `K` silent latent thought steps inside
`<|think|> [z_1, z_2, ..., z_K] </|think|>` before emitting the final answer!

Key design:
  - Tiny residual adapter `latent_proj(RMSNorm(h_t))` aligns hidden state scale with `wte`.
  - Optional JEPA supervision: aligns the final latent thought vector `z_K` to the mean hidden
    representation of the gold discrete reasoning trace (stop-grad teacher!).
  - Evaluates side-by-side: `K=0` (direct no-think) vs `K=4` (silent continuous latent thoughts)
    on held-out `SVAMP` + `GSM8K` test problems, measuring accuracy AND generated-token reduction!

Usage:
    python -m posttrain.latent_cot \
      --ckpt runs/v33_iter2_grpo \
      --data-dir data_posttrain_v2 \
      --out-dir runs/v33_latent_cot_k4 \
      --k-latent 4 --steps 400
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
from eval.downstream import load_checkpoint
from model import GPT
from posttrain import THINK_CLOSE, THINK_OPEN, encode_prompt_for_generation, extract_numeric_answer, split_think_and_answer


class LatentThoughtWrapper(nn.Module):
    """Wraps a GPT checkpoint with a lightweight residual projector for K silent latent thoughts."""

    def __init__(self, model: GPT):
        super().__init__()
        self.model = model
        d = model.cfg.n_embd
        self.latent_proj = nn.Sequential(
            nn.Linear(d, d, bias=False),
            nn.GELU(),
            nn.Linear(d, d, bias=False),
        )
        # Near-identity zero-init on residual branch so step-0 latent vectors start near raw RMSNorm(h_t)
        nn.init.zeros_(self.latent_proj[2].weight)

    def project_latent(self, h: torch.Tensor) -> torch.Tensor:
        d = self.model.cfg.n_embd
        h_n = F.rms_norm(h, (d,))
        return h_n + self.latent_proj(h_n)

    def forward_with_latent_thoughts(
        self,
        prompt_ids: torch.Tensor,
        answer_ids: torch.Tensor,
        k_latent: int,
        think_open_id: int,
        think_close_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-example / equal-length-batch differentiable Coconut loop:
          prompt -> <|think|> -> [z_1, ..., z_K] (K continuous passes) -> </|think|> + answer_ids
        Returns `(ce_loss_on_answer, final_latent_z_K)`.
        """
        B = prompt_ids.size(0)
        dev = prompt_ids.device
        open_tok = torch.full((B, 1), think_open_id, dtype=torch.long, device=dev)
        close_tok = torch.full((B, 1), think_close_id, dtype=torch.long, device=dev)

        cur_embeds = self.model.wte(torch.cat((prompt_ids, open_tok), dim=1))
        last_z = None
        for _ in range(k_latent):
            _, h = self.model(None, inputs_embeds=cur_embeds, return_hidden=True)
            z = self.project_latent(h[:, -1:, :])  # (B, 1, D)
            last_z = z.squeeze(1)
            cur_embeds = torch.cat((cur_embeds, z), dim=1)

        # Append </|think|> + answer tokens (predicting answer_ids + turn_end)
        tail_ids = torch.cat((close_tok, answer_ids[:, :-1]), dim=1)
        tail_embeds = self.model.wte(tail_ids)
        full_embeds = torch.cat((cur_embeds, tail_embeds), dim=1)
        logits = self.model(None, inputs_embeds=full_embeds)

        ans_len = answer_ids.size(1)
        ans_logits = logits[:, -ans_len:, :].float()
        loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.size(-1)), answer_ids.reshape(-1))
        return loss, (last_z if last_z is not None else cur_embeds[:, -1, :])

    def forward_hybrid_codi(
        self,
        prompt_ids: torch.Tensor,
        think_ids: torch.Tensor,
        answer_ids: torch.Tensor,
        k_latent: int,
        think_open_id: int,
        think_close_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Hybrid CODI Latent+Verbal CoT:
          prompt -> <|think|> -> [z_1, ..., z_K] -> verbal think_ids -> </|think|> -> answer_ids
        Preserves verbal CoT arithmetic while prepending K silent planning steps!
        Returns `(ce_loss, student_close_hidden, student_answer_logits)`.
        """
        B = prompt_ids.size(0)
        dev = prompt_ids.device
        open_tok = torch.full((B, 1), think_open_id, dtype=torch.long, device=dev)
        close_tok = torch.full((B, 1), think_close_id, dtype=torch.long, device=dev)

        cur_embeds = self.model.wte(torch.cat((prompt_ids, open_tok), dim=1))
        for _ in range(k_latent):
            _, h = self.model(None, inputs_embeds=cur_embeds, return_hidden=True)
            z = self.project_latent(h[:, -1:, :])
            cur_embeds = torch.cat((cur_embeds, z), dim=1)

        # Predict think_ids + </|think|> + answer_ids from [last_z (or <|think|>), think_ids, </|think|>, answer_ids[:-1]]
        target_seq = torch.cat((think_ids, close_tok, answer_ids), dim=1)
        tail_in = target_seq[:, :-1]
        full_embeds = torch.cat((cur_embeds, self.model.wte(tail_in)), dim=1)
        logits, h_full = self.model(None, inputs_embeds=full_embeds, return_hidden=True)

        pred_len = target_seq.size(1)
        pred_logits = logits[:, -pred_len:, :].float()
        loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.size(-1)), target_seq.reshape(-1))

        # Hidden state right at </|think|> (predicting first answer token) for CODI distillation
        ans_len = answer_ids.size(1)
        close_pos = full_embeds.size(1) - ans_len  # position of </|think|>
        h_close = h_full[:, close_pos, :]
        ans_logits = pred_logits[:, -ans_len:, :]
        return loss, h_close, ans_logits

    @torch.no_grad()
    def generate_with_latent_thoughts(
        self,
        prompt_ids: List[int],
        tok: MultiDomainTokenizer,
        k_latent: int,
        max_new_tokens: int = 32,
        hybrid_verbal: bool = False,
    ) -> Tuple[str, int]:
        """Greedy decode after K silent continuous latent thought steps (pure or hybrid verbal)."""
        dev = next(self.model.parameters()).device
        p_t = torch.tensor([prompt_ids + [tok.think_id]], dtype=torch.long, device=dev)
        cur_embeds = self.model.wte(p_t)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for _ in range(k_latent):
                _, h = self.model(None, inputs_embeds=cur_embeds, return_hidden=True)
                z = self.project_latent(h[:, -1:, :])
                cur_embeds = torch.cat((cur_embeds, z), dim=1)
            if not hybrid_verbal:
                close_e = self.model.wte(torch.tensor([[tok.think_end_id]], dtype=torch.long, device=dev))
                cur_embeds = torch.cat((cur_embeds, close_e), dim=1)

            stop_ids = {tok.turn_end_id, tok.eos_id, tok.bos_id}
            gen_ids: List[int] = []
            for _ in range(max_new_tokens):
                logits = self.model(None, inputs_embeds=cur_embeds)
                nxt = int(logits[0, -1, :].argmax().item())
                if nxt in stop_ids:
                    break
                gen_ids.append(nxt)
                nxt_e = self.model.wte(torch.tensor([[nxt]], dtype=torch.long, device=dev))
                cur_embeds = torch.cat((cur_embeds, nxt_e), dim=1)
        decoded = tok.decode(gen_ids)
        if hybrid_verbal and THINK_CLOSE in decoded:
            decoded = decoded.split(THINK_CLOSE, 1)[1].strip()
        return decoded, len(gen_ids)


def _load_math_pairs(data_dir: str, max_train: int = 3000) -> Tuple[List[dict], List[dict]]:
    train_rows: List[dict] = []
    with open(os.path.join(data_dir, "sft_train.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("skill") != "cot":
                continue
            msgs = r["messages"]
            think, ans, ok = split_think_and_answer(msgs[-1]["content"])
            if ok and think and ans:
                train_rows.append({"messages": msgs[:-1], "think": think, "answer": ans, "source": r.get("meta", {}).get("source", "cot")})
            if len(train_rows) >= max_train:
                break

    eval_rows: List[dict] = []
    with open(os.path.join(data_dir, "eval_math.jsonl")) as f:
        for line in f:
            eval_rows.append(json.loads(line))
    return train_rows, eval_rows


@torch.no_grad()
def evaluate_latent(
    wrapper: LatentThoughtWrapper,
    tok: MultiDomainTokenizer,
    eval_rows: List[dict],
    k_latent: int,
    hybrid_verbal: bool = False,
) -> dict:
    wrapper.eval()
    by_src: Dict[str, List[int]] = {}
    tot_toks = 0
    max_tok = 96 if hybrid_verbal else 28
    for r in eval_rows:
        p_ids = encode_prompt_for_generation(r["messages"], tok, max_prompt_len=wrapper.model.cfg.seq_len - (max_tok + 32))
        pred, n_tok = wrapper.generate_with_latent_thoughts(
            p_ids, tok, k_latent=k_latent, max_new_tokens=max_tok, hybrid_verbal=hybrid_verbal
        )
        tot_toks += n_tok
        ok = int(extract_numeric_answer(pred) == str(r["gold_num"]).strip())
        by_src.setdefault(r.get("source", "math"), []).append(ok)
    all_ok = [v for vs in by_src.values() for v in vs]
    return {
        "k_latent": k_latent,
        "hybrid_verbal": hybrid_verbal,
        "overall_acc": round(sum(all_ok) / max(len(all_ok), 1), 4),
        "by_source": {k: round(sum(v) / max(len(v), 1), 4) for k, v in by_src.items()},
        "mean_gen_tokens": round(tot_toks / max(len(eval_rows), 1), 1),
    }


def main():
    p = argparse.ArgumentParser(description="Exp 10b/11d: Continuous Latent Reasoning (Coconut / Hybrid CODI)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data_posttrain_v2")
    p.add_argument("--out-dir", type=str, default="runs/v33_latent_cot")
    p.add_argument("--mode", type=str, default="coconut", choices=["coconut", "hybrid_codi"])
    p.add_argument("--k-latent", type=int, default=4)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=2e-5, help="Gentle backbone LR in hybrid_codi mode")
    p.add_argument("--jepa-align-w", type=float, default=0.3, help="Cosine/CODI distillation weight")
    p.add_argument("--eval-n", type=int, default=120, help="Stratified eval subset (60 SVAMP + 60 GSM8K)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
    base_model, _ = load_checkpoint(args.ckpt, device=dev)
    base_model.cfg.use_doc_mask = False
    hybrid = args.mode == "hybrid_codi"
    # Frozen teacher copy for CODI self-distillation in hybrid_codi mode
    teacher_model = None
    if hybrid:
        teacher_model, _ = load_checkpoint(args.ckpt, device=dev)
        teacher_model.cfg.use_doc_mask = False
        teacher_model.eval()
        for prm in teacher_model.parameters():
            prm.requires_grad_(False)
    wrapper = LatentThoughtWrapper(base_model).to(dev)

    train_rows, all_eval = _load_math_pairs(args.data_dir)
    # Stratified eval: half SVAMP + half GSM8K
    sv_eval = [r for r in all_eval if r.get("source") == "svamp-test"][: args.eval_n // 2]
    gs_eval = [r for r in all_eval if r.get("source") == "gsm8k-test"][: args.eval_n // 2]
    eval_sub = sv_eval + gs_eval
    print(f"=== Latent CoT ({args.mode}, K={args.k_latent}) | train={len(train_rows)} eval={len(eval_sub)} ===", flush=True)

    pre_k0 = evaluate_latent(wrapper, tok, eval_sub, k_latent=0, hybrid_verbal=hybrid)
    print(f"  [pre  K=0] {pre_k0}", flush=True)

    if hybrid:
        opt = torch.optim.AdamW(
            [
                {"params": list(wrapper.latent_proj.parameters()), "lr": args.lr, "base_lr": args.lr},
                {"params": list(wrapper.model.parameters()), "lr": args.backbone_lr, "base_lr": args.backbone_lr},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
    else:
        opt = torch.optim.AdamW(
            [{"params": list(wrapper.parameters()), "lr": args.lr, "base_lr": args.lr}],
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
    rng = random.Random(args.seed)
    t0 = time.time()

    wrapper.train()
    for step in range(1, args.steps + 1):
        prog = step / args.steps
        k_cur = args.k_latent if hybrid else min(args.k_latent, max(1, int(math.ceil(prog / 0.4 * args.k_latent))))
        lr_mult = min(1.0, step / 20.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        align_acc = 0.0
        for _ in range(args.grad_accum):
            row = rng.choice(train_rows)
            p_ids = encode_prompt_for_generation(row["messages"], tok, max_prompt_len=base_model.cfg.seq_len - 200)
            th_ids = tok.enc.encode_ordinary(row["think"])[:96]
            a_ids = tok.enc.encode_ordinary(row["answer"]) + [tok.turn_end_id]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            th_t = torch.tensor([th_ids], dtype=torch.long, device=dev)
            a_t = torch.tensor([a_ids], dtype=torch.long, device=dev)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                if hybrid:
                    loss_ce, h_stu_close, stu_ans_logits = wrapper.forward_hybrid_codi(
                        p_t, th_t, a_t, k_cur, tok.think_id, tok.think_end_id
                    )
                    loss = loss_ce
                    if args.jepa_align_w > 0 and teacher_model is not None:
                        # CODI self-distillation: match frozen verbal-CoT teacher's </|think|> hidden state + answer KL
                        with torch.no_grad():
                            tea_seq = p_ids + [tok.think_id] + th_ids + [tok.think_end_id] + a_ids[:-1]
                            tea_t = torch.tensor([tea_seq], dtype=torch.long, device=dev)
                            tea_logits, h_tea = teacher_model(tea_t, return_hidden=True)
                            tea_close = h_tea[:, len(p_ids) + 1 + len(th_ids), :].detach()
                            tea_ans_p = F.softmax(tea_logits[:, -len(a_ids) :, :].float(), dim=-1).detach()
                        l_hid = F.smooth_l1_loss(
                            F.rms_norm(h_stu_close.float(), (base_model.cfg.n_embd,)),
                            F.rms_norm(tea_close.float(), (base_model.cfg.n_embd,)),
                        )
                        l_kl = F.kl_div(
                            F.log_softmax(stu_ans_logits.float(), dim=-1), tea_ans_p, reduction="batchmean"
                        ) / max(len(a_ids), 1)
                        l_align = l_hid + 0.5 * l_kl
                        loss = loss + args.jepa_align_w * l_align
                        align_acc += float(l_align.item()) / args.grad_accum
                else:
                    loss_ce, z_k = wrapper.forward_with_latent_thoughts(p_t, a_t, k_cur, tok.think_id, tok.think_end_id)
                    loss = loss_ce
                    if args.jepa_align_w > 0:
                        with torch.no_grad():
                            tea_in = torch.tensor([p_ids + [tok.think_id] + th_ids], dtype=torch.long, device=dev)
                            _, h_tea = base_model(tea_in, return_hidden=True)
                            z_tea = h_tea[0, len(p_ids) + 1 :, :].mean(dim=0, keepdim=True).detach()
                        l_align = (1.0 - F.cosine_similarity(z_k.float(), z_tea.float(), dim=-1)).mean()
                        loss = loss + args.jepa_align_w * l_align
                        align_acc += float(l_align.item()) / args.grad_accum
            (loss / args.grad_accum).backward()
            ce_acc += float(loss_ce.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0:
            print(
                f"  [step {step:4d}/{args.steps}] K={k_cur} ce={ce_acc:.4f} align={align_acc:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    post_k0 = evaluate_latent(wrapper, tok, eval_sub, k_latent=0, hybrid_verbal=hybrid)
    post_kk = evaluate_latent(wrapper, tok, eval_sub, k_latent=args.k_latent, hybrid_verbal=hybrid)
    print(f"  [post K=0]            {post_k0}", flush=True)
    print(f"  [post K={args.k_latent} latent]     {post_kk}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"pre_k0": pre_k0, "post_k0": post_k0, "post_klatent": post_kk, "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(args.out_dir, "latent_cot_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {args.out_dir}/latent_cot_summary.json", flush=True)


if __name__ == "__main__":
    main()
