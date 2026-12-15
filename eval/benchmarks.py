"""
Expanded Zero-Shot LLM Benchmark Suite (zero `datasets` / `lm_eval` dependency).

Evaluates either a local Autoresearch Lab checkpoint (`--ckpt`) or a HuggingFace
CausalLM (`--hf`) on 9 standard zero-shot benchmarks via direct HF Hub parquets:
  - ARC-Easy (test, 2376)          - SciQ (test, 1000)
  - ARC-Challenge (test, 1172)     - BoolQ (val, 1000)
  - HellaSwag (val, 2000)          - LAMBADA-OpenAI (test, 1000 — exact acc & ppl)
  - PIQA (val, 1838)               - MMLU-57 0-shot (1500 stratified across 57 subjects)
  - WinoGrande (val, 1267)

Usage:
    python -m eval.benchmarks --ckpt runs/v33_460m_vrx0_muonh_jepa_final
    python -m eval.benchmarks --hf HuggingFaceTB/SmolLM2-135M --out-json runs/bench_smollm2_135m.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from typing import Callable, List, Tuple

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

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class NativeAdapter(ModelAdapter):
    def __init__(self, ckpt_dir: str, device: torch.device):
        super().__init__(os.path.basename(os.path.normpath(ckpt_dir)), device)
        self.model, _ = load_checkpoint(ckpt_dir, device=device)
        self.model.eval()
        self.model.cfg.use_doc_mask = False
        self.tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)
        self.max_len = self.model.cfg.seq_len
        self.pad_id = self.tok.pad_id

    def encode(self, text: str, prepend_bos: bool = False) -> List[int]:
        return self.tok.encode(text, prepend="<|bos|>" if prepend_bos else None)

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model(x)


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

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model(input_ids=x, use_cache=False).logits


@torch.no_grad()
def score_choices_batched(
    adapter: ModelAdapter,
    items: List[Tuple[List[int], List[Tuple[List[int], int]], int]],
    batch_size: int = 32,
) -> dict:
    """
    Batched conditional log-likelihood scorer for multiple-choice benchmarks.
    items: [(prompt_ids, [(choice_ids, choice_nbytes), ...], gold_idx)]
    Returns both byte-length-normalized accuracy (acc_norm) and token-mean accuracy (acc_raw).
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
            scores_norm[item_i][c_i] = nll_sum / nbytes
            scores_raw[item_i][c_i] = nll_sum / max(hi - lo, 1)

    correct_norm = 0
    correct_raw = 0
    for i, (_, _, gold) in enumerate(items):
        if min(range(len(scores_norm[i])), key=lambda j: scores_norm[i][j]) == gold:
            correct_norm += 1
        if min(range(len(scores_raw[i])), key=lambda j: scores_raw[i][j]) == gold:
            correct_raw += 1
    n = max(len(items), 1)
    return {
        "acc_norm": round(correct_norm / n, 4),
        "acc_raw": round(correct_raw / n, 4),
        "correct_norm": correct_norm,
        "total": len(items),
    }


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


def run_suite(adapter: ModelAdapter) -> dict:
    t0 = time.time()
    tasks: List[Tuple[str, Callable[[], dict]]] = [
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
    results = {}
    for name, fn in tasks:
        ts = time.time()
        r = fn()
        r["elapsed_s"] = round(time.time() - ts, 1)
        results[name] = r
        extra = f" | ppl={r['ppl']}" if "ppl" in r else ""
        print(
            f"  {name:20s}: acc={r['acc_norm']*100:5.2f}% ({r['correct_norm']}/{r['total']}){extra} [{r['elapsed_s']}s]",
            flush=True,
        )
    core_keys = [
        "arc_easy_test", "arc_challenge_test", "hellaswag_2k",
        "piqa_val", "winogrande_val", "boolq_1k", "sciq_test", "lambada_1k", "mmlu_0shot",
    ]
    avg = sum(results[k]["acc_norm"] for k in core_keys) / len(core_keys)
    return {
        "model": adapter.name,
        "avg_9bench": round(avg, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "benchmarks": results,
    }


def main():
    p = argparse.ArgumentParser(description="Expanded 9-Benchmark Zero-Shot LLM Eval Suite")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", type=str, help="Local Autoresearch Lab checkpoint directory")
    g.add_argument("--hf", type=str, help="HuggingFace repo ID (e.g. HuggingFaceTB/SmolLM2-135M)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    adapter = NativeAdapter(args.ckpt, dev) if args.ckpt else HFAdapter(args.hf, dev)
    print(f"=== Expanded 9-Benchmark Suite: {adapter.name} ({dev}) ===", flush=True)
    report = run_suite(adapter)
    print(f"==> 9-Benchmark Average: {report['avg_9bench']*100:.2f}% ({report['elapsed_s']}s)\n", flush=True)
    out_json = args.out_json or (os.path.join(args.ckpt, "eval_9bench.json") if args.ckpt else None)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
