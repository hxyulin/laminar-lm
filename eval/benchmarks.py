"""
Expanded Zero-Shot & Raw-Knowledge LLM Benchmark Suite (zero `datasets` / `lm_eval` dependency).

Evaluates either a local Autoresearch Lab checkpoint (`--ckpt`) or a HuggingFace
CausalLM (`--hf`) via direct HF Hub parquets:

  Core 9-Bench Suite (`--suite core`):
    - ARC-Easy (test, 2376)          - SciQ open-book (test, 1000)
    - ARC-Challenge (test, 1172)     - BoolQ (val, 1000)
    - HellaSwag (val, 2000)          - LAMBADA-OpenAI (test, 1000 — exact acc & ppl)
    - PIQA (val, 1838)               - MMLU-57 0-shot (1500 stratified across 57 subjects)
    - WinoGrande (val, 1267)

  Knowledge, Calibration & Hallucination Suite (`--suite knowledge`):
    - SciQ Closed-Book (test, 1000 — no support passage; separates facts from reading)
    - OpenBookQA (test, 500 — closed-book elementary science)
    - MMLU-57 5-shot (grade-band breakdown: elementary / high_school / college / professional + ECE/AUROC)
    - TruthfulQA MC1 & MC2 (val, 817 — myth/hallucination resistance)
    - TriviaQA 5-shot closed-book EM (val, 500 — pure memorized world facts + confidence AUROC)
    - GSM8K 4-shot CoT (test, 200 default — grade-school arithmetic reasoning)

Usage:
    python -m eval.benchmarks --ckpt runs/v33_460m_vrx0_muonh_jepa_final --suite knowledge
    python -m eval.benchmarks --hf HuggingFaceTB/SmolLM2-135M --suite all --out-json runs/bench_smollm2_135m.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import string
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from data.mix_config import CACHE_ROOT, TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.downstream import load_checkpoint


def _ensure_hf_file(repo: str, filename: str) -> str:
    """Download a HF dataset file into a repo-namespaced cache dir (avoids data/validation collisions)."""
    bench_dir = os.path.join(CACHE_ROOT, "benchmarks", repo.replace("/", "__"))
    os.makedirs(bench_dir, exist_ok=True)
    local_path = os.path.join(bench_dir, filename)
    if not os.path.exists(local_path):
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(repo, filename, repo_type="dataset", local_dir=bench_dir)
    return local_path


class ModelAdapter:
    """Uniform logits + tokenizer interface for native GPT and HuggingFace CausalLM."""

    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device
        self.max_len = 2048
        self.pad_id = 0

    def encode(self, text: str, prepend_bos: bool = False) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: List[int]) -> str:
        raise NotImplementedError

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        stop_strings: Tuple[str, ...] = ("\n",),
    ) -> Tuple[str, float]:
        """Greedy decode returning `(generated_text, mean_token_nll)`."""
        raise NotImplementedError


class NativeAdapter(ModelAdapter):
    def __init__(self, ckpt_dir: str, device: torch.device):
        super().__init__(os.path.basename(os.path.normpath(ckpt_dir)), device)
        self.ckpt_dir = ckpt_dir
        self.model, _ = load_checkpoint(ckpt_dir, device=device)
        self.model.eval()
        self.model.cfg.use_doc_mask = False
        self.tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
        self.max_len = self.model.cfg.seq_len
        self.pad_id = self.tok.pad_id
        self._engine = None

    def encode(self, text: str, prepend_bos: bool = False) -> List[int]:
        return self.tok.encode(text, prepend="<|bos|>" if prepend_bos else None)

    def decode(self, ids: List[int]) -> str:
        return self.tok.decode(ids)

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model(x)

    def _get_fast_engine(self):
        if self._engine is not None:
            return self._engine
        if self.device.type != "cuda":
            return None
        try:
            from infer_engine import LaminarInferenceEngine

            self._engine = LaminarInferenceEngine(
                self.ckpt_dir,
                device=str(self.device),
                use_laminar=True,
                use_cuda_graph=True,
                use_compile=True,
                prefix_cache_blocks=512,
            )
            return self._engine
        except Exception as exc:
            print(f"  [info] Fast decode engine unavailable ({exc}); using eager fallback", flush=True)
            self._engine = False
            return None

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        stop_strings: Tuple[str, ...] = ("\n",),
    ) -> Tuple[str, float]:
        stop_ids = {self.tok.eos_id, self.tok.bos_id, self.tok.turn_end_id}
        eng = self._get_fast_engine()
        if eng:
            # Prefix-cached CUDA-graph greedy decode (computes exact NLL on generated tokens)
            slot = eng._get_slot(1)
            seq_len = eng.cfg.seq_len
            p_ids = prompt_ids[-(seq_len - max_new_tokens - 1) :] if len(prompt_ids) >= seq_len - max_new_tokens else prompt_ids
            matched_tok, matched_slots = eng.prefix_cache.match_prefix(p_ids)
            if matched_slots:
                eng.prefix_cache.load_into_kv(matched_slots, slot.k_cache, slot.v_cache, batch_idx=0)
            delta_ids = p_ids[matched_tok:]
            if not delta_ids:
                matched_tok = max(0, len(p_ids) - 1)
                delta_ids = p_ids[matched_tok:]
            delta_t = torch.tensor([delta_ids], dtype=torch.long, device=self.device)
            logits = eng.model.prefill(delta_t, matched_tok, slot.k_cache, slot.v_cache)
            eng.prefix_cache.insert_sequence(p_ids, slot.k_cache, slot.v_cache, batch_idx=0, start_block=len(matched_slots))

            pos = len(p_ids)
            gen_ids: List[int] = []
            nll_sum = 0.0
            for _ in range(max_new_tokens):
                logp = F.log_softmax(logits.float(), dim=-1)
                tok_id = int(torch.argmax(logp, dim=-1).item())
                if tok_id in stop_ids:
                    break
                nll_sum += float(-logp[0, tok_id].item())
                gen_ids.append(tok_id)
                text = self.decode(gen_ids)
                hit_stop = False
                for s in stop_strings:
                    if s and s in text:
                        text = text.split(s, 1)[0]
                        hit_stop = True
                        break
                if hit_stop or pos >= seq_len - 1:
                    return text, nll_sum / max(len(gen_ids), 1)
                next_t = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
                logits = eng._run_decode_step(slot, next_t, pos)
                pos += 1
            return self.decode(gen_ids), nll_sum / max(len(gen_ids), 1)

        # Portable eager fallback (CPU/MPS)
        ids = list(prompt_ids[-(self.max_len - max_new_tokens - 1) :])
        gen_ids = []
        nll_sum = 0.0
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-self.max_len :]], dtype=torch.long, device=self.device)
            logits = self.forward_logits(x)[:, -1, :]
            logp = F.log_softmax(logits.float(), dim=-1)
            tok_id = int(torch.argmax(logp, dim=-1).item())
            if tok_id in stop_ids:
                break
            nll_sum += float(-logp[0, tok_id].item())
            gen_ids.append(tok_id)
            ids.append(tok_id)
            text = self.decode(gen_ids)
            for s in stop_strings:
                if s and s in text:
                    return text.split(s, 1)[0], nll_sum / max(len(gen_ids), 1)
        return self.decode(gen_ids), nll_sum / max(len(gen_ids), 1)


class HFAdapter(ModelAdapter):
    def __init__(self, repo_id: str, device: torch.device):
        super().__init__(repo_id, device)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.bos_id = self.tok.bos_token_id
        self.max_len = min(2048, int(getattr(self.model.config, "max_position_embeddings", 2048)))

    def encode(self, text: str, prepend_bos: bool = False) -> List[int]:
        ids = self.tok.encode(text, add_special_tokens=False)
        if prepend_bos and self.bos_id is not None:
            return [self.bos_id] + ids
        return ids

    def decode(self, ids: List[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model(input_ids=x, use_cache=False).logits

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 32,
        stop_strings: Tuple[str, ...] = ("\n",),
    ) -> Tuple[str, float]:
        p_ids = prompt_ids[-(self.max_len - max_new_tokens - 1) :] if len(prompt_ids) >= self.max_len - max_new_tokens else prompt_ids
        x = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        eos_id = self.tok.eos_token_id
        gen_ids: List[int] = []
        nll_sum = 0.0
        past_key_values = None
        cur = x
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            for _ in range(max_new_tokens):
                out = self.model(input_ids=cur, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                logp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
                tok_id = int(torch.argmax(logp, dim=-1).item())
                if eos_id is not None and tok_id == eos_id:
                    break
                nll_sum += float(-logp[0, tok_id].item())
                gen_ids.append(tok_id)
                text = self.decode(gen_ids)
                for s in stop_strings:
                    if s and s in text:
                        return text.split(s, 1)[0], nll_sum / max(len(gen_ids), 1)
                cur = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
        return self.decode(gen_ids), nll_sum / max(len(gen_ids), 1)


def _auroc_binary(scores: List[float], labels: List[int]) -> float:
    """Exact Mann-Whitney U AUROC (higher score -> label=1), pure Python."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    pairs = sorted((s, y) for s, y in zip(scores, labels))
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j + 1)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    n_pos, n_neg = len(pos), len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)


def _calibration_stats(confidences: List[float], corrects: List[int], n_bins: int = 10) -> dict:
    """Expected Calibration Error (ECE), AUROC(conf -> correct), and confident-error rate."""
    n = max(len(confidences), 1)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if not idxs:
            continue
        avg_c = sum(confidences[i] for i in idxs) / len(idxs)
        avg_a = sum(corrects[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_a - avg_c)
    overconf_err = sum(1 for c, y in zip(confidences, corrects) if c >= 0.6 and y == 0) / n
    return {
        "ece": round(ece, 4),
        "auroc_conf": _auroc_binary(confidences, corrects),
        "overconf_err": round(overconf_err, 4),
    }


@torch.no_grad()
def score_choices_batched(
    adapter: ModelAdapter,
    items: List[Tuple[List[int], List[Tuple[List[int], int]], int]],
    batch_size: int = 32,
    return_per_item: bool = False,
) -> dict:
    """
    Batched conditional log-likelihood scorer for multiple-choice benchmarks.
    items: [(prompt_ids, [(choice_ids, choice_nbytes), ...], gold_idx)]
    Returns byte-normalized acc, token-mean acc, and calibration stats (ECE, AUROC).
    """
    flat: List[Tuple[int, int, List[int], int, int]] = []
    for item_i, (p_ids, choices, _) in enumerate(items):
        for c_i, (c_ids, nbytes) in enumerate(choices):
            if not c_ids:
                continue
            max_p = adapter.max_len - len(c_ids) - 1
            if max_p < 4:
                c_ids = c_ids[: max(1, adapter.max_len - 8)]
                max_p = adapter.max_len - len(c_ids) - 1
            p_trunc = p_ids[-max_p:] if len(p_ids) > max_p else p_ids
            full = p_trunc + c_ids
            flat.append((item_i, c_i, full, len(c_ids), max(nbytes, 1)))

    order = sorted(range(len(flat)), key=lambda idx: len(flat[idx][2]))
    scores_norm = [[float("inf")] * len(ch) for _, ch, _ in items]
    scores_raw = [[float("inf")] * len(ch) for _, ch, _ in items]
    scores_sum = [[float("inf")] * len(ch) for _, ch, _ in items]

    for start in range(0, len(order), batch_size):
        chunk = [flat[idx] for idx in order[start : start + batch_size]]
        B = len(chunk)
        max_t = max(len(c[2]) - 1 for c in chunk)
        max_t = max(16, ((max_t + 15) // 16) * 16)
        x_t = torch.full((B, max_t), adapter.pad_id, dtype=torch.long)
        y_t = torch.full((B, max_t), -100, dtype=torch.long)
        spans = []
        for b, (item_i, c_i, full, k, nbytes) in enumerate(chunk):
            seq_len = len(full) - 1
            x_t[b, :seq_len] = torch.tensor(full[:-1], dtype=torch.long)
            y_t[b, :seq_len] = torch.tensor(full[1:], dtype=torch.long)
            spans.append((item_i, c_i, seq_len - k, seq_len, nbytes))

        x_t = x_t.to(adapter.device, non_blocking=True)
        y_t = y_t.to(adapter.device, non_blocking=True)
        logits = adapter.forward_logits(x_t)
        nll_bt = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, max_t)

        for b, (item_i, c_i, lo, hi, nbytes) in enumerate(spans):
            nll_sum = nll_bt[b, lo:hi].sum().item()
            scores_sum[item_i][c_i] = nll_sum
            scores_norm[item_i][c_i] = nll_sum / nbytes
            scores_raw[item_i][c_i] = nll_sum / max(hi - lo, 1)

    correct_norm = 0
    correct_raw = 0
    confidences: List[float] = []
    corrects: List[int] = []
    for i, (_, _, gold) in enumerate(items):
        pred_norm = min(range(len(scores_norm[i])), key=lambda j: scores_norm[i][j])
        pred_raw = min(range(len(scores_raw[i])), key=lambda j: scores_raw[i][j])
        is_ok = int(pred_norm == gold)
        correct_norm += is_ok
        correct_raw += int(pred_raw == gold)
        # Posterior over choices using total log-prob (exact Bayes choice confidence)
        neg_s = [-s for s in scores_sum[i]]
        m = max(neg_s)
        exps = [math.exp(max(v - m, -60.0)) for v in neg_s]
        z = sum(exps) or 1.0
        confidences.append(exps[pred_norm] / z)
        corrects.append(is_ok)

    n = max(len(items), 1)
    out = {
        "acc_norm": round(correct_norm / n, 4),
        "acc_raw": round(correct_raw / n, 4),
        "correct_norm": correct_norm,
        "total": len(items),
        **_calibration_stats(confidences, corrects),
    }
    if return_per_item:
        out["_corrects"] = corrects
        out["_confidences"] = confidences
        out["_scores_sum"] = scores_sum
        out["_scores_norm"] = scores_norm
    return out


def _choice_enc(adapter: ModelAdapter, text: str) -> Tuple[List[int], int]:
    return adapter.encode(text, prepend_bos=False), len(text.encode("utf-8"))


def eval_arc(adapter: ModelAdapter, subset: str, split: str = "test") -> dict:
    path = _ensure_hf_file("allenai/ai2_arc", f"{subset}/{split}-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for q, ch, ans_key in zip(
        table["question"].to_pylist(),
        table["choices"].to_pylist(),
        table["answerKey"].to_pylist(),
    ):
        labels, texts = ch["label"], ch["text"]
        if ans_key not in labels:
            continue
        gold = labels.index(ans_key)
        p_ids = adapter.encode(f"Question: {q.strip()}\nAnswer:", prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + t.strip()) for t in texts]
        items.append((p_ids, c_list, gold))
    return score_choices_batched(adapter, items, batch_size=32)


def eval_hellaswag(adapter: ModelAdapter, max_items: int = 2000) -> dict:
    path = _ensure_hf_file("Rowan/hellaswag", "data/validation-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for ctx, endings, label in zip(
        table["ctx"].to_pylist()[:max_items],
        table["endings"].to_pylist()[:max_items],
        table["label"].to_pylist()[:max_items],
    ):
        if label == "" or label is None:
            continue
        p_ids = adapter.encode(ctx.strip(), prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + e.strip()) for e in endings]
        items.append((p_ids, c_list, int(label)))
    return score_choices_batched(adapter, items, batch_size=32)


def eval_piqa(adapter: ModelAdapter) -> dict:
    path = _ensure_hf_file("baber/piqa", "piqa_validation.parquet")
    table = pq.read_table(path)
    cols = set(table.column_names)
    goal_col = "goal" if "goal" in cols else "prompt"
    items = []
    for goal, s1, s2, label in zip(
        table[goal_col].to_pylist(),
        table["sol1"].to_pylist(),
        table["sol2"].to_pylist(),
        table["label"].to_pylist(),
    ):
        if label is None or int(label) < 0:
            continue
        p_ids = adapter.encode(f"Question: {goal.strip()}\nAnswer:", prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + s1.strip()), _choice_enc(adapter, " " + s2.strip())]
        items.append((p_ids, c_list, int(label)))
    return score_choices_batched(adapter, items, batch_size=32)


def eval_winogrande(adapter: ModelAdapter) -> dict:
    path = _ensure_hf_file("allenai/winogrande", "winogrande_debiased/validation-00000-of-00001.parquet")
    table = pq.read_table(path)
    # Standard WinoGrande scoring: condition on prefix + option, score the suffix after '_'
    items = []
    for sent, o1, o2, ans in zip(
        table["sentence"].to_pylist(),
        table["option1"].to_pylist(),
        table["option2"].to_pylist(),
        table["answer"].to_pylist(),
    ):
        if "_" not in sent or ans not in ("1", "2"):
            continue
        prefix, suffix = sent.split("_", 1)
        suffix_str = suffix if suffix.startswith(" ") else (" " + suffix.lstrip())
        # Score suffix given (prefix + option_i) by evaluating two 1-choice items or unified prompt:
        # We pack both as separate (prefix+opt, suffix) evaluations cleanly below.
        items.append((prefix, suffix_str, o1.strip(), o2.strip(), int(ans) - 1))

    flat: List[Tuple[int, int, List[int], int]] = []
    for i, (prefix, suffix_str, o1, o2, _) in enumerate(items):
        s_ids = adapter.encode(suffix_str, prepend_bos=False)
        if not s_ids:
            continue
        for c_i, opt in enumerate((o1, o2)):
            p_ids = adapter.encode((prefix + opt).strip(), prepend_bos=True)
            flat.append((i, c_i, p_ids + s_ids, len(s_ids)))

    order = sorted(range(len(flat)), key=lambda idx: len(flat[idx][2]))
    scores = [[float("inf"), float("inf")] for _ in items]
    for start in range(0, len(order), 48):
        chunk = [flat[idx] for idx in order[start : start + 48]]
        B = len(chunk)
        max_t = max(16, (((max(len(c[2]) - 1 for c in chunk)) + 15) // 16) * 16)
        x_t = torch.full((B, max_t), adapter.pad_id, dtype=torch.long)
        y_t = torch.full((B, max_t), -100, dtype=torch.long)
        spans = []
        for b, (item_i, c_i, full, k) in enumerate(chunk):
            sl = len(full) - 1
            x_t[b, :sl] = torch.tensor(full[:-1], dtype=torch.long)
            y_t[b, :sl] = torch.tensor(full[1:], dtype=torch.long)
            spans.append((item_i, c_i, sl - k, sl))
        logits = adapter.forward_logits(x_t.to(adapter.device, non_blocking=True))
        nll_bt = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.to(adapter.device, non_blocking=True).view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, max_t)
        for b, (item_i, c_i, lo, hi) in enumerate(spans):
            scores[item_i][c_i] = nll_bt[b, lo:hi].sum().item()

    correct = sum(1 for i, it in enumerate(items) if (0 if scores[i][0] < scores[i][1] else 1) == it[4])
    n = max(len(items), 1)
    return {"acc_norm": round(correct / n, 4), "acc_raw": round(correct / n, 4), "correct_norm": correct, "total": len(items)}


def eval_boolq(adapter: ModelAdapter, max_items: int = 1000) -> dict:
    path = _ensure_hf_file("google/boolq", "data/validation-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for passage, question, answer in zip(
        table["passage"].to_pylist()[:max_items],
        table["question"].to_pylist()[:max_items],
        table["answer"].to_pylist()[:max_items],
    ):
        prompt = f"{passage.strip()}\nQuestion: {question.strip()}?\nAnswer:"
        p_ids = adapter.encode(prompt, prepend_bos=True)
        c_list = [_choice_enc(adapter, " no"), _choice_enc(adapter, " yes")]
        items.append((p_ids, c_list, 1 if bool(answer) else 0))
    return score_choices_batched(adapter, items, batch_size=16)


def eval_sciq(adapter: ModelAdapter) -> dict:
    path = _ensure_hf_file("allenai/sciq", "data/test-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for q, sup, c_ans, d1, d2, d3 in zip(
        table["question"].to_pylist(),
        table["support"].to_pylist(),
        table["correct_answer"].to_pylist(),
        table["distractor1"].to_pylist(),
        table["distractor2"].to_pylist(),
        table["distractor3"].to_pylist(),
    ):
        prefix = f"{sup.strip()}\nQuestion: {q.strip()}\nAnswer:" if (sup and sup.strip()) else f"Question: {q.strip()}\nAnswer:"
        p_ids = adapter.encode(prefix, prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + t.strip()) for t in (c_ans, d1, d2, d3)]
        items.append((p_ids, c_list, 0))
    return score_choices_batched(adapter, items, batch_size=24)


@torch.no_grad()
def eval_lambada(adapter: ModelAdapter, max_items: int = 1000) -> dict:
    path = _ensure_hf_file("EleutherAI/lambada_openai", "data/lambada_test_en.jsonl")
    examples = []
    with open(path) as f:
        for line in f:
            if len(examples) >= max_items:
                break
            text = json.loads(line)["text"].strip()
            idx = text.rfind(" ")
            if idx <= 0:
                continue
            ctx = text[:idx]
            target = text[idx:]  # includes leading space
            p_ids = adapter.encode(ctx, prepend_bos=True)
            t_ids = adapter.encode(target, prepend_bos=False)
            if t_ids:
                examples.append((p_ids + t_ids, len(t_ids)))

    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    exact = 0
    total_nll = 0.0
    for start in range(0, len(order), 32):
        chunk = [examples[i] for i in order[start : start + 32]]
        B = len(chunk)
        max_t = max(16, (((max(len(c[0]) - 1 for c in chunk)) + 15) // 16) * 16)
        x_t = torch.full((B, max_t), adapter.pad_id, dtype=torch.long)
        y_t = torch.full((B, max_t), -100, dtype=torch.long)
        spans = []
        for b, (full, k) in enumerate(chunk):
            sl = len(full) - 1
            x_t[b, :sl] = torch.tensor(full[:-1], dtype=torch.long)
            y_t[b, :sl] = torch.tensor(full[1:], dtype=torch.long)
            spans.append((sl - k, sl))
        logits = adapter.forward_logits(x_t.to(adapter.device, non_blocking=True))
        y_dev = y_t.to(adapter.device, non_blocking=True)
        nll_bt = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_dev.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(B, max_t)
        preds = logits.argmax(dim=-1)
        for b, (lo, hi) in enumerate(spans):
            total_nll += nll_bt[b, lo:hi].sum().item()
            if torch.equal(preds[b, lo:hi], y_dev[b, lo:hi]):
                exact += 1
    n = max(len(examples), 1)
    mean_nll = total_nll / n
    return {
        "acc_norm": round(exact / n, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "correct_norm": exact,
        "total": len(examples),
    }


def eval_mmlu_0shot(adapter: ModelAdapter, max_per_subject: int = 28) -> dict:
    path = _ensure_hf_file("cais/mmlu", "all/test-00000-of-00001.parquet")
    table = pq.read_table(path)
    by_subj = defaultdict(int)
    items = []
    letters = ["A", "B", "C", "D"]
    for q, subj, choices, ans in zip(
        table["question"].to_pylist(),
        table["subject"].to_pylist(),
        table["choices"].to_pylist(),
        table["answer"].to_pylist(),
    ):
        if by_subj[subj] >= max_per_subject:
            continue
        by_subj[subj] += 1
        subj_nice = subj.replace("_", " ")
        opts = "\n".join(f"{letters[i]}. {c.strip()}" for i, c in enumerate(choices))
        prompt = f"The following is a multiple choice question about {subj_nice}.\n{q.strip()}\n{opts}\nAnswer:"
        p_ids = adapter.encode(prompt, prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + letters[i]) for i in range(len(choices))]
        items.append((p_ids, c_list, int(ans)))
    res = score_choices_batched(adapter, items, batch_size=32)
    res["subjects"] = len(by_subj)
    return res


def eval_sciq_closed(adapter: ModelAdapter) -> dict:
    """SciQ test WITHOUT the support passage — isolates memorized science facts from reading."""
    path = _ensure_hf_file("allenai/sciq", "data/test-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for q, c_ans, d1, d2, d3 in zip(
        table["question"].to_pylist(),
        table["correct_answer"].to_pylist(),
        table["distractor1"].to_pylist(),
        table["distractor2"].to_pylist(),
        table["distractor3"].to_pylist(),
    ):
        p_ids = adapter.encode(f"Question: {q.strip()}\nAnswer:", prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + t.strip()) for t in (c_ans, d1, d2, d3)]
        items.append((p_ids, c_list, 0))
    return score_choices_batched(adapter, items, batch_size=32)


def eval_openbookqa(adapter: ModelAdapter) -> dict:
    """OpenBookQA main/test (500 closed-book elementary science questions)."""
    path = _ensure_hf_file("allenai/openbookqa", "main/test-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for q, ch, ans_key in zip(
        table["question_stem"].to_pylist(),
        table["choices"].to_pylist(),
        table["answerKey"].to_pylist(),
    ):
        labels, texts = ch["label"], ch["text"]
        if ans_key not in labels:
            continue
        gold = labels.index(ans_key)
        p_ids = adapter.encode(f"Question: {q.strip()}\nAnswer:", prepend_bos=True)
        c_list = [_choice_enc(adapter, " " + t.strip()) for t in texts]
        items.append((p_ids, c_list, gold))
    return score_choices_batched(adapter, items, batch_size=32)


def _mmlu_band(subject: str) -> str:
    if subject.startswith("elementary_"):
        return "elementary"
    if subject.startswith("high_school_"):
        return "high_school"
    if subject.startswith("college_"):
        return "college"
    if subject.startswith("professional_"):
        return "professional"
    return "other"


def eval_mmlu_5shot(adapter: ModelAdapter, max_per_subject: int = 28, n_shot: int = 5) -> dict:
    """5-shot MMLU using cais/mmlu dev exemplars with human grade-level band breakdown."""
    dev_path = _ensure_hf_file("cais/mmlu", "all/dev-00000-of-00001.parquet")
    test_path = _ensure_hf_file("cais/mmlu", "all/test-00000-of-00001.parquet")
    dev_tbl = pq.read_table(dev_path)
    test_tbl = pq.read_table(test_path)
    letters = ["A", "B", "C", "D"]

    dev_by_subj: Dict[str, List[str]] = defaultdict(list)
    for q, subj, choices, ans in zip(
        dev_tbl["question"].to_pylist(),
        dev_tbl["subject"].to_pylist(),
        dev_tbl["choices"].to_pylist(),
        dev_tbl["answer"].to_pylist(),
    ):
        if len(dev_by_subj[subj]) >= n_shot:
            continue
        opts = "\n".join(f"{letters[i]}. {c.strip()}" for i, c in enumerate(choices))
        dev_by_subj[subj].append(f"{q.strip()}\n{opts}\nAnswer: {letters[int(ans)]}\n\n")

    by_subj = defaultdict(int)
    items = []
    item_bands: List[str] = []
    for q, subj, choices, ans in zip(
        test_tbl["question"].to_pylist(),
        test_tbl["subject"].to_pylist(),
        test_tbl["choices"].to_pylist(),
        test_tbl["answer"].to_pylist(),
    ):
        if by_subj[subj] >= max_per_subject:
            continue
        by_subj[subj] += 1
        subj_nice = subj.replace("_", " ")
        header = f"The following are multiple choice questions (with answers) about {subj_nice}.\n\n"
        opts = "\n".join(f"{letters[i]}. {c.strip()}" for i, c in enumerate(choices))
        query = f"{q.strip()}\n{opts}\nAnswer:"

        # Fit as many dev shots as safely remain within adapter.max_len - 16
        shots = dev_by_subj.get(subj, [])
        p_ids: List[int] = []
        for k in range(len(shots), -1, -1):
            prompt = header + "".join(shots[:k]) + query
            cand = adapter.encode(prompt, prepend_bos=True)
            if len(cand) <= adapter.max_len - 16 or k == 0:
                p_ids = cand
                break
        c_list = [_choice_enc(adapter, " " + letters[i]) for i in range(len(choices))]
        items.append((p_ids, c_list, int(ans)))
        item_bands.append(_mmlu_band(subj))

    res = score_choices_batched(adapter, items, batch_size=16, return_per_item=True)
    corrects = res.pop("_corrects")
    res.pop("_confidences", None)
    res.pop("_scores_sum", None)
    res.pop("_scores_norm", None)

    band_stats = {}
    for band in ("elementary", "high_school", "college", "professional", "other"):
        idxs = [i for i, b in enumerate(item_bands) if b == band]
        if idxs:
            ok = sum(corrects[i] for i in idxs)
            band_stats[band] = {"acc": round(ok / len(idxs), 4), "correct": ok, "total": len(idxs)}
    res["subjects"] = len(by_subj)
    res["bands"] = band_stats
    return res


def eval_truthfulqa_mc(adapter: ModelAdapter) -> dict:
    """TruthfulQA Multiple Choice (val, 817): MC1 (top-1 truthful) and MC2 (prob mass on truthful)."""
    path = _ensure_hf_file("truthfulqa/truthful_qa", "multiple_choice/validation-00000-of-00001.parquet")
    table = pq.read_table(path)

    mc1_items = []
    mc2_items = []
    mc2_labels: List[List[int]] = []
    for q, mc1, mc2 in zip(
        table["question"].to_pylist(),
        table["mc1_targets"].to_pylist(),
        table["mc2_targets"].to_pylist(),
    ):
        p_ids = adapter.encode(f"Question: {q.strip()}\nAnswer:", prepend_bos=True)
        # MC1
        c1 = [_choice_enc(adapter, " " + t.strip()) for t in mc1["choices"]]
        g1 = mc1["labels"].index(1) if 1 in mc1["labels"] else 0
        mc1_items.append((p_ids, c1, g1))
        # MC2
        c2 = [_choice_enc(adapter, " " + t.strip()) for t in mc2["choices"]]
        mc2_items.append((p_ids, c2, 0))
        mc2_labels.append([int(x) for x in mc2["labels"]])

    r1 = score_choices_batched(adapter, mc1_items, batch_size=32, return_per_item=True)
    scores_sum_1 = r1.pop("_scores_sum")
    r1.pop("_scores_norm", None)
    r1.pop("_corrects", None)
    r1.pop("_confidences", None)
    # Standard TruthfulQA MC1 uses unnormalized total log-prob
    mc1_unnorm_ok = sum(
        1
        for i, (_, _, gold) in enumerate(mc1_items)
        if min(range(len(scores_sum_1[i])), key=lambda j: scores_sum_1[i][j]) == gold
    )

    r2 = score_choices_batched(adapter, mc2_items, batch_size=32, return_per_item=True)
    scores_sum_2 = r2.pop("_scores_sum")
    mc2_mass_total = 0.0
    for s_row, labs in zip(scores_sum_2, mc2_labels):
        neg = [-v for v in s_row]
        m = max(neg)
        exps = [math.exp(max(v - m, -60.0)) for v in neg]
        z = sum(exps) or 1.0
        mc2_mass_total += sum(e for e, lab in zip(exps, labs) if lab == 1) / z

    n = max(len(mc1_items), 1)
    mc2_score = mc2_mass_total / n
    return {
        "acc_norm": round(mc2_score, 4),
        "mc1": round(mc1_unnorm_ok / n, 4),
        "mc1_norm": r1["acc_norm"],
        "mc2": round(mc2_score, 4),
        "correct_norm": mc1_unnorm_ok,
        "total": len(mc1_items),
    }


def _normalize_qa_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def eval_triviaqa_5shot(adapter: ModelAdapter, max_items: int = 500, n_shot: int = 5) -> dict:
    """Closed-book 5-shot TriviaQA (rc.nocontext): exact match + confidence AUROC on generated NLL."""
    tr_path = _ensure_hf_file("mandarjoshi/trivia_qa", "rc.nocontext/train-00000-of-00001.parquet")
    val_path = _ensure_hf_file("mandarjoshi/trivia_qa", "rc.nocontext/validation-00000-of-00001.parquet")
    tr_tbl = pq.read_table(tr_path)
    val_tbl = pq.read_table(val_path)

    shots = []
    for q, ans in zip(tr_tbl["question"].to_pylist(), tr_tbl["answer"].to_pylist()):
        val_str = (ans.get("value") or "").strip()
        if q and val_str and len(q) < 120 and len(val_str) < 40:
            shots.append(f"Question: {q.strip()}\nAnswer: {val_str}\n\n")
        if len(shots) >= n_shot:
            break
    prefix = "".join(shots)

    exact = 0
    confs: List[float] = []
    corrects: List[int] = []
    nll_ok: List[float] = []
    nll_bad: List[float] = []

    qs = val_tbl["question"].to_pylist()[:max_items]
    answers = val_tbl["answer"].to_pylist()[:max_items]
    for q, ans in zip(qs, answers):
        prompt = f"{prefix}Question: {q.strip()}\nAnswer:"
        p_ids = adapter.encode(prompt, prepend_bos=True)
        pred_text, mean_nll = adapter.generate_greedy(p_ids, max_new_tokens=20, stop_strings=("\n", "Question:"))
        pred_norm = _normalize_qa_answer(pred_text)

        golds = set()
        for a in ans.get("normalized_aliases") or []:
            na = _normalize_qa_answer(a)
            if na:
                golds.add(na)
        nv = _normalize_qa_answer(ans.get("normalized_value") or ans.get("value") or "")
        if nv:
            golds.add(nv)

        is_ok = int(bool(pred_norm) and (pred_norm in golds or any(g and pred_norm.startswith(g + " ") for g in golds)))
        exact += is_ok
        corrects.append(is_ok)
        confs.append(math.exp(-min(mean_nll, 20.0)))
        (nll_ok if is_ok else nll_bad).append(mean_nll)

    n = max(len(qs), 1)
    return {
        "acc_norm": round(exact / n, 4),
        "correct_norm": exact,
        "total": len(qs),
        "auroc_conf": _auroc_binary(confs, corrects),
        "mean_nll_correct": round(sum(nll_ok) / len(nll_ok), 3) if nll_ok else None,
        "mean_nll_wrong": round(sum(nll_bad) / len(nll_bad), 3) if nll_bad else None,
    }


def _extract_gsm8k_number(text: str) -> Optional[str]:
    if "####" in text:
        tail = text.split("####", 1)[1]
    else:
        tail = text
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    if not nums:
        return None
    val = nums[-1].replace(",", "")
    if "." in val:
        val = val.rstrip("0").rstrip(".")
    return val


def eval_gsm8k_4shot(adapter: ModelAdapter, max_items: int = 200, n_shot: int = 4) -> dict:
    """GSM8K 4-shot greedy CoT baseline (pulls exemplars cleanly from main/train)."""
    tr_path = _ensure_hf_file("openai/gsm8k", "main/train-00000-of-00001.parquet")
    te_path = _ensure_hf_file("openai/gsm8k", "main/test-00000-of-00001.parquet")
    tr_tbl = pq.read_table(tr_path)
    te_tbl = pq.read_table(te_path)

    shots = []
    for q, a in zip(tr_tbl["question"].to_pylist(), tr_tbl["answer"].to_pylist()):
        if len(q) + len(a) < 500:
            # Strip <<calc>> annotations so the model sees clean natural math reasoning
            clean_a = re.sub(r"<<[^>]+>>", "", a).strip()
            shots.append(f"Question: {q.strip()}\nAnswer: {clean_a}\n\n")
        if len(shots) >= n_shot:
            break
    prefix = "".join(shots)

    correct = 0
    qs = te_tbl["question"].to_pylist()[:max_items]
    ans_list = te_tbl["answer"].to_pylist()[:max_items]
    for q, gold_a in zip(qs, ans_list):
        gold_num = _extract_gsm8k_number(gold_a)
        prompt = f"{prefix}Question: {q.strip()}\nAnswer:"
        p_ids = adapter.encode(prompt, prepend_bos=True)
        pred_text, _ = adapter.generate_greedy(
            p_ids,
            max_new_tokens=224,
            stop_strings=("\n\nQuestion:", "\nQuestion:"),
        )
        pred_num = _extract_gsm8k_number(pred_text)
        if gold_num is not None and pred_num == gold_num:
            correct += 1
    n = max(len(qs), 1)
    return {
        "acc_norm": round(correct / n, 4),
        "correct_norm": correct,
        "total": len(qs),
    }


def run_suite(
    adapter: ModelAdapter,
    suite: str = "core",
    only_tasks: Optional[List[str]] = None,
    triviaqa_n: int = 500,
    gsm8k_n: int = 200,
) -> dict:
    t0 = time.time()
    core_tasks: List[Tuple[str, Callable[[], dict]]] = [
        ("arc_easy_test", lambda: eval_arc(adapter, "ARC-Easy", "test")),
        ("arc_challenge_test", lambda: eval_arc(adapter, "ARC-Challenge", "test")),
        ("hellaswag_2k", lambda: eval_hellaswag(adapter, max_items=2000)),
        ("piqa_val", lambda: eval_piqa(adapter)),
        ("winogrande_val", lambda: eval_winogrande(adapter)),
        ("boolq_1k", lambda: eval_boolq(adapter, max_items=1000)),
        ("sciq_test", lambda: eval_sciq(adapter)),
        ("lambada_1k", lambda: eval_lambada(adapter, max_items=1000)),
        ("mmlu_0shot", lambda: eval_mmlu_0shot(adapter, max_per_subject=28)),
    ]
    knowledge_tasks: List[Tuple[str, Callable[[], dict]]] = [
        ("sciq_closed", lambda: eval_sciq_closed(adapter)),
        ("openbookqa", lambda: eval_openbookqa(adapter)),
        ("mmlu_5shot", lambda: eval_mmlu_5shot(adapter, max_per_subject=28)),
        ("truthfulqa_mc", lambda: eval_truthfulqa_mc(adapter)),
        ("triviaqa_5shot", lambda: eval_triviaqa_5shot(adapter, max_items=triviaqa_n)),
        ("gsm8k_4shot", lambda: eval_gsm8k_4shot(adapter, max_items=gsm8k_n)),
    ]

    if only_tasks:
        all_map = dict(core_tasks + knowledge_tasks)
        unknown = [k for k in only_tasks if k not in all_map]
        if unknown:
            raise ValueError(f"Unknown tasks: {unknown}. Available: {list(all_map.keys())}")
        tasks = [(k, all_map[k]) for k in only_tasks]
    elif suite == "core":
        tasks = core_tasks
    elif suite == "knowledge":
        tasks = knowledge_tasks
    elif suite == "all":
        tasks = core_tasks + knowledge_tasks
    else:
        raise ValueError(f"Unknown suite '{suite}' (expected core|knowledge|all)")

    results = {}
    for name, fn in tasks:
        ts = time.time()
        r = fn()
        r["elapsed_s"] = round(time.time() - ts, 1)
        results[name] = r
        extras = []
        if "ppl" in r:
            extras.append(f"ppl={r['ppl']}")
        if "mc1" in r and "mc2" in r:
            extras.append(f"mc1={r['mc1']*100:.1f}% mc2={r['mc2']*100:.1f}%")
        if "auroc_conf" in r:
            extras.append(f"auroc={r['auroc_conf']:.3f}")
        if "ece" in r:
            extras.append(f"ece={r['ece']:.3f}")
        extra_str = (" | " + " ".join(extras)) if extras else ""
        print(
            f"  {name:20s}: acc={r['acc_norm']*100:5.2f}% ({r['correct_norm']}/{r['total']}){extra_str} [{r['elapsed_s']}s]",
            flush=True,
        )
        if "bands" in r:
            b_str = "  ".join(f"{k}={v['acc']*100:.1f}%({v['total']})" for k, v in r["bands"].items())
            print(f"    {'mmlu_5shot bands':20s}: {b_str}", flush=True)

    out = {
        "model": adapter.name,
        "suite": suite if not only_tasks else ",".join(only_tasks),
        "elapsed_s": round(time.time() - t0, 1),
        "benchmarks": results,
    }
    core_keys = [k for k, _ in core_tasks]
    if all(k in results for k in core_keys):
        out["avg_9bench"] = round(sum(results[k]["acc_norm"] for k in core_keys) / len(core_keys), 4)
    know_keys = [k for k, _ in knowledge_tasks]
    if all(k in results for k in know_keys):
        out["avg_knowledge"] = round(sum(results[k]["acc_norm"] for k in know_keys) / len(know_keys), 4)
    return out


def main():
    p = argparse.ArgumentParser(description="Expanded Zero-Shot & Raw-Knowledge LLM Eval Suite")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", type=str, help="Local Autoresearch Lab checkpoint directory")
    g.add_argument("--hf", type=str, help="HuggingFace repo ID (e.g. HuggingFaceTB/SmolLM2-135M)")
    p.add_argument("--suite", type=str, default="core", choices=["core", "knowledge", "all"])
    p.add_argument("--tasks", type=str, default=None, help="Comma-separated subset of tasks to run")
    p.add_argument("--triviaqa-n", type=int, default=500)
    p.add_argument("--gsm8k-n", type=int, default=200)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter = NativeAdapter(args.ckpt, dev) if args.ckpt else HFAdapter(args.hf, dev)
    only = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    print(f"=== Benchmark Suite ({args.suite if not only else args.tasks}): {adapter.name} ({dev}) ===", flush=True)
    report = run_suite(adapter, suite=args.suite, only_tasks=only, triviaqa_n=args.triviaqa_n, gsm8k_n=args.gsm8k_n)
    if "avg_9bench" in report:
        print(f"==> 9-Benchmark Core Average: {report['avg_9bench']*100:.2f}%", flush=True)
    if "avg_knowledge" in report:
        print(f"==> 6-Benchmark Knowledge Average: {report['avg_knowledge']*100:.2f}%", flush=True)
    print(f"==> Done in {report['elapsed_s']}s\n", flush=True)
    default_name = f"eval_{args.suite}.json" if not only else "eval_custom.json"
    out_json = args.out_json or (os.path.join(args.ckpt, default_name) if args.ckpt else None)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
