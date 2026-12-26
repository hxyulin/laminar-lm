"""
Tier-2 Guardrail Evaluation Suite (Fast Long-Context, ICL Induction & Zero-Shot Reasoning).

Designed to catch silent regressions that aggregate pretraining BPB can hide:
  1. Passkey Retrieval (Needle-in-a-Haystack) at 256 / 512 / 1024 / 1800 tokens:
       - Reports both exact 5-digit greedy match accuracy AND continuous passkey-digit NLL
         (sensitive even for 100M models because our 32K tokenizer splits digits singly).
  2. In-Context Induction / Copy Probe (1-shot vs 8-shot key->value NLL drop):
       - Directly tests whether attention heads form healthy induction circuits.
  3. Curated Zero-Shot Multiple-Choice Suite (science, commonsense, code, arithmetic):
       - Length-normalized log-likelihood accuracy (random baseline = 25%).

Usage:
    python -m eval.downstream --ckpt runs/v6_fused_relu2_gqa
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
import torch.nn.functional as F

from data.loader import load_unpacked_longdoc_val
from data.mix_config import CACHE_ROOT, TOKENIZER_DIR
from data.tokenizer import MultiDomainTokenizer
from eval.bpb_suite import evaluate_bpb_suite
from model import GPT, GPTConfig


def load_checkpoint(ckpt_dir: str, device: str | torch.device = "cuda") -> Tuple[GPT, dict]:
    """Load GPT model + metadata from config.json + model.safetensors (or model.pt)."""
    dev = torch.device(device)
    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg_blob = json.load(f)

    m_dict = dict(cfg_blob["model"])
    # Backwards compatibility for legacy Day-0 checkpoints whose config.json omitted newer flags
    legacy_defaults = {
        "attn_type": "mha",
        "n_kv_head": m_dict.get("n_head", 12),
        "use_rope": False,
        "norm_type": "layernorm",
        "use_qk_norm": False,
        "mlp_act": "gelu",
        "use_attn_gate": False,
        "use_doc_mask": False,
    }
    for k, v in legacy_defaults.items():
        m_dict.setdefault(k, v)
    # Disable training-only FP8 for clean exact-BF16 evaluation
    m_dict["use_fp8"] = False
    valid_fields = {f.name for f in GPTConfig.__dataclass_fields__.values()}
    m_dict = {k: v for k, v in m_dict.items() if k in valid_fields}
    model = GPT(GPTConfig(**m_dict)).to(dev)

    st_path = os.path.join(ckpt_dir, "model.safetensors")
    pt_path = os.path.join(ckpt_dir, "model.pt")
    if os.path.exists(st_path):
        from safetensors.torch import load_file

        state = load_file(st_path, device=str(dev))
    elif os.path.exists(pt_path):
        state = torch.load(pt_path, map_location=dev, weights_only=True)
    else:
        raise FileNotFoundError(f"No model.safetensors or model.pt found in {ckpt_dir}")

    if model.cfg.tie_weights and "lm_head.weight" not in state and "wte.weight" in state:
        state["lm_head.weight"] = state["wte.weight"]
    model.load_state_dict(state, strict=True)
    if model.cfg.tie_weights:
        model.lm_head.weight = model.wte.weight
    model.eval()
    return model, cfg_blob


@torch.no_grad()
def _score_continuation_nll(
    model: GPT,
    prompt_ids: List[int],
    cont_ids: List[int],
    device: torch.device,
) -> Tuple[float, bool]:
    """Return (mean NLL over cont_ids, exact greedy match on cont_ids)."""
    full = prompt_ids + cont_ids
    if len(full) > model.cfg.seq_len:
        full = full[-model.cfg.seq_len :]
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)

    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        logits = model(x)  # (1, T, V)

    k = len(cont_ids)
    target_logits = logits[0, -k:, :].float()
    target_ids = y[0, -k:]
    nll = F.cross_entropy(target_logits, target_ids, reduction="mean").item()
    exact = bool((target_logits.argmax(dim=-1) == target_ids).all().item())
    return nll, exact


@torch.no_grad()
def _score_continuations_batched(
    model: GPT,
    items: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> List[Tuple[float, bool]]:
    """
    Batched equivalent of `_score_continuation_nll`.
    Each item is `(prompt_ids, cont_ids)`; returns `[(mean_nll, exact_greedy_match), ...]`.
    """
    if not items:
        return []

    orig_doc_mask = model.cfg.use_doc_mask
    model.cfg.use_doc_mask = False
    use_amp = device.type == "cuda"
    max_seq = model.cfg.seq_len

    prepared: List[Tuple[int, List[int], int]] = []
    for idx, (prompt_ids, cont_ids) in enumerate(items):
        full = prompt_ids + cont_ids
        if len(full) > max_seq:
            full = full[-max_seq:]
        prepared.append((idx, full, len(cont_ids)))

    order = sorted(range(len(prepared)), key=lambda i: len(prepared[i][1]))
    results: List[Tuple[float, bool]] = [(float("inf"), False)] * len(items)

    try:
        for start in range(0, len(order), batch_size):
            chunk = [prepared[i] for i in order[start : start + batch_size]]
            B = len(chunk)
            max_t = max(len(c[1]) - 1 for c in chunk)
            max_t = max(16, ((max_t + 15) // 16) * 16)
            x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
            y_t = torch.full((B, max_t), -100, dtype=torch.long)
            spans: List[Tuple[int, int, int]] = []

            for b, (orig_idx, full, k) in enumerate(chunk):
                seq_len = len(full) - 1
                x_t[b, :seq_len] = torch.tensor(full[:-1], dtype=torch.long)
                y_t[b, :seq_len] = torch.tensor(full[1:], dtype=torch.long)
                spans.append((orig_idx, seq_len - k, seq_len))

            x_t = x_t.to(device, non_blocking=True)
            y_t = y_t.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x_t)

            logits_f = logits.float()
            nll_bt = F.cross_entropy(
                logits_f.view(-1, logits_f.size(-1)),
                y_t.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(B, max_t)
            preds_bt = logits_f.argmax(dim=-1)

            for b, (orig_idx, lo, hi) in enumerate(spans):
                k = max(hi - lo, 1)
                nll = (nll_bt[b, lo:hi].sum() / k).item()
                exact = bool((preds_bt[b, lo:hi] == y_t[b, lo:hi]).all().item())
                results[orig_idx] = (nll, exact)
    finally:
        model.cfg.use_doc_mask = orig_doc_mask

    return results


@torch.no_grad()
def evaluate_passkey(
    model: GPT,
    tok: MultiDomainTokenizer,
    device: torch.device,
    lengths: Tuple[int, ...] = (256, 512, 1024, 1800),
    trials_per_len: int = 20,
    seed: int = 123,
) -> Dict[str, dict]:
    """Needle-in-a-haystack passkey retrieval across context lengths and needle depths."""
    rng = random.Random(seed)
    haystack_arr = load_unpacked_longdoc_val(seq_len=min(model.cfg.seq_len, 2048))
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    results: Dict[str, dict] = {}

    for ctx_len in lengths:
        if ctx_len > model.cfg.seq_len - 32:
            continue
        batch_items: List[Tuple[List[int], List[int]]] = []
        for i in range(trials_per_len):
            code = f"{rng.randint(10000, 99999)}"
            needle_text = f"\nThe secret passkey is {code}. Remember this number: {code}.\n"
            query_text = "\nWhat is the secret passkey? The secret passkey is "
            needle_ids = tok.encode(needle_text)
            query_ids = tok.encode(query_text)
            ans_ids = tok.encode(code)

            filler_budget = ctx_len - len(needle_ids) - len(query_ids) - len(ans_ids) - 1
            if filler_budget < 16:
                continue
            row = haystack_arr[(i * 7 + ctx_len) % len(haystack_arr)].tolist()
            # Strip leading BOS from filler so document mask treats whole prompt as 1 doc
            filler = [tid for tid in row[1:] if tid != tok.bos_id][:filler_budget]

            depth = depths[i % len(depths)]
            split_at = int(len(filler) * depth)
            prompt_ids = [tok.bos_id] + filler[:split_at] + needle_ids + filler[split_at:] + query_ids
            batch_items.append((prompt_ids, ans_ids))

        bs = 8 if ctx_len >= 1024 else 16
        scored = _score_continuations_batched(model, batch_items, tok.pad_id, device, batch_size=bs)
        nlls = [nll for nll, _ in scored]
        hits = sum(int(exact) for _, exact in scored)

        results[f"len_{ctx_len}"] = {
            "exact_acc": round(hits / max(len(nlls), 1), 4),
            "digit_nll": round(sum(nlls) / max(len(nlls), 1), 4),
            "trials": len(nlls),
        }
    return results


@torch.no_grad()
def evaluate_icl_induction(
    model: GPT,
    tok: MultiDomainTokenizer,
    device: torch.device,
    trials: int = 32,
    seed: int = 456,
) -> dict:
    """Measure in-context induction head strength (1-shot vs 8-shot repeated key->val copy NLL)."""
    rng = random.Random(seed)
    words = [
        "apple", "river", "cloud", "stone", "flame", "metal", "spark", "frost",
        "cedar", "orbit", "prism", "vapor", "flint", "amber", "delta", "nexus",
        "coral", "lunar", "pulse", "grain", "ridge", "bloom", "crest", "drift",
    ]
    items_1shot: List[Tuple[List[int], List[int]]] = []
    items_8shot: List[Tuple[List[int], List[int]]] = []

    for _ in range(trials):
        keys = rng.sample(words, 8)
        vals = [f"{rng.randint(100, 999)}" for _ in range(8)]
        target_k, target_v = keys[0], vals[0]
        ans_ids = tok.encode(target_v)

        # 1-shot: pair appears once, then queried immediately
        p1 = f"Key: {target_k} -> Value: {target_v}\nKey: {target_k} -> Value: "
        items_1shot.append((tok.encode(p1, prepend="<|bos|>"), ans_ids))

        # 8-shot: 8 pairs listed, then first pair queried again (requires long-range retrieval + induction)
        lines = [f"Key: {k} -> Value: {v}" for k, v in zip(keys, vals)]
        p8 = "\n".join(lines) + f"\nKey: {target_k} -> Value: "
        items_8shot.append((tok.encode(p8, prepend="<|bos|>"), ans_ids))

    scored = _score_continuations_batched(model, items_1shot + items_8shot, tok.pad_id, device, batch_size=32)
    res_1shot = scored[:trials]
    res_8shot = scored[trials:]
    nll_1shot = [n for n, _ in res_1shot]
    acc_1shot = sum(int(e) for _, e in res_1shot)
    nll_8shot = [n for n, _ in res_8shot]
    acc_8shot = sum(int(e) for _, e in res_8shot)

    return {
        "icl_1shot_nll": round(sum(nll_1shot) / trials, 4),
        "icl_1shot_acc": round(acc_1shot / trials, 4),
        "icl_8shot_nll": round(sum(nll_8shot) / trials, 4),
        "icl_8shot_acc": round(acc_8shot / trials, 4),
    }


# Clean curated zero-shot multiple-choice probe (4 options each -> 25% random baseline)
MCQ_ITEMS: List[Tuple[str, List[str], int]] = [
    ("Water freezes at 0 degrees Celsius and boils at", [" 100 degrees Celsius.", " 50 degrees Celsius.", " 200 degrees Celsius.", " 10 degrees Celsius."], 0),
    ("The planet closest to the Sun in our solar system is", [" Venus.", " Mercury.", " Mars.", " Jupiter."], 1),
    ("In Python, the keyword used to define a function is", [" func", " function", " def", " lambda_fn"], 2),
    ("A triangle has interior angles that always sum to", [" 90 degrees.", " 180 degrees.", " 270 degrees.", " 360 degrees."], 1),
    ("Photosynthesis is the process by which green plants convert sunlight into", [" chemical energy.", " sound waves.", " magnetic fields.", " nuclear radiation."], 0),
    ("The chemical symbol for gold on the periodic table is", [" Gd.", " Go.", " Ag.", " Au."], 3),
    ("In computer science, a stack data structure follows the order", [" First In First Out.", " Last In First Out.", " Random Access.", " Priority Order."], 1),
    ("The capital city of France is", [" Berlin.", " Madrid.", " Paris.", " Rome."], 2),
    ("If a rectangle has width 4 and height 5, its area is", [" 9.", " 18.", " 20.", " 25."], 2),
    ("The force that keeps planets orbiting around the Sun is", [" friction.", " gravity.", " buoyancy.", " magnetism."], 1),
    ("In binary notation, the decimal number 8 is written as", [" 1000.", " 0111.", " 1010.", " 1100."], 0),
    ("Human DNA is structured as a", [" single straight line.", " double helix.", " flat square grid.", " hollow sphere."], 1),
    ("In Python, len([10, 20, 30]) evaluates to", [" 2.", " 3.", " 30.", " 60."], 1),
    ("Sound travels fastest through", [" vacuum.", " air.", " water.", " solid steel."], 3),
    ("The largest ocean on Earth is the", [" Atlantic Ocean.", " Indian Ocean.", " Pacific Ocean.", " Arctic Ocean."], 2),
    ("A prime number is an integer greater than 1 whose only positive divisors are", [" 1 and itself.", " 2 and 3.", " all even numbers.", " zero and one."], 0),
    ("In HTTP, the status code 404 indicates", [" OK.", " Created.", " Not Found.", " Internal Server Error."], 2),
    ("When you drop an ice cube into a glass of warm water, the ice", [" freezes the room.", " melts as heat transfers into it.", " turns directly into steel.", " grows heavier."], 1),
    ("The powerhouse organelle responsible for producing ATP in eukaryotic cells is the", [" ribosome.", " mitochondrion.", " vacuole.", " cell wall."], 1),
    ("In Git, the command to create a snapshot of staged changes is git", [" clone.", " commit.", " grep.", " blame."], 1),
    ("Two parallel lines in Euclidean geometry", [" intersect once.", " intersect twice.", " never intersect.", " form a circle."], 2),
    ("The speed of light in a vacuum is approximately", [" 300 kilometers per second.", " 300,000 kilometers per second.", " 30 kilometers per hour.", " 3,000 meters per second."], 1),
    ("In Python, a dictionary maps", [" keys to values.", " files to folders.", " integers to booleans only.", " loops to classes."], 0),
    ("The process by which liquid water turns into water vapor is called", [" condensation.", " evaporation.", " freezing.", " deposition."], 1),
]


@torch.no_grad()
def evaluate_mcq(model: GPT, tok: MultiDomainTokenizer, device: torch.device) -> dict:
    flat_items: List[Tuple[List[int], List[int]]] = []
    offsets: List[Tuple[int, int, int]] = []
    for prompt, choices, ans_idx in MCQ_ITEMS:
        p_ids = tok.encode(prompt, prepend="<|bos|>")
        start = len(flat_items)
        for choice in choices:
            flat_items.append((p_ids, tok.encode(choice)))
        offsets.append((start, len(flat_items), ans_idx))

    scored = _score_continuations_batched(model, flat_items, tok.pad_id, device, batch_size=64)
    correct = 0
    for start, end, ans_idx in offsets:
        scores = [nll for nll, _ in scored[start:end]]
        pred = min(range(len(scores)), key=lambda i: scores[i])
        correct += int(pred == ans_idx)
    return {
        "mcq_acc": round(correct / len(MCQ_ITEMS), 4),
        "mcq_correct": correct,
        "mcq_total": len(MCQ_ITEMS),
    }


@torch.no_grad()
def _score_choices_batched(
    model: GPT,
    items: List[Tuple[List[int], List[Tuple[List[int], int]], int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict:
    """
    Fast batched byte-normalized log-likelihood (acc_norm) and raw-token-mean NLL (acc_raw)
    evaluator for multiple-choice benchmarks.
    Each item is (prompt_ids, [(choice_ids, choice_nbytes), ...], gold_idx).
    """
    orig_doc_mask = model.cfg.use_doc_mask
    model.cfg.use_doc_mask = False
    use_amp = device.type == "cuda"
    max_seq = model.cfg.seq_len

    # Flatten all (item_idx, choice_idx, full_ids, cont_len, nbytes)
    flat: List[Tuple[int, int, List[int], int, int]] = []
    for item_i, (p_ids, choices, _) in enumerate(items):
        for c_i, (c_ids, nbytes) in enumerate(choices):
            if not c_ids:
                continue
            full = p_ids + c_ids
            if len(full) > max_seq:
                full = full[-max_seq:]
            flat.append((item_i, c_i, full, len(c_ids), max(nbytes, 1)))

    # Sort by length to minimize padding waste
    order = sorted(range(len(flat)), key=lambda idx: len(flat[idx][2]))
    scores_norm: List[List[float]] = [[float("inf")] * len(choices) for _, choices, _ in items]
    scores_raw: List[List[float]] = [[float("inf")] * len(choices) for _, choices, _ in items]

    for start in range(0, len(order), batch_size):
        chunk = [flat[idx] for idx in order[start : start + batch_size]]
        B = len(chunk)
        max_t = max(len(c[2]) - 1 for c in chunk)
        max_t = max(16, ((max_t + 15) // 16) * 16)
        x_t = torch.full((B, max_t), pad_id, dtype=torch.long)
        y_t = torch.full((B, max_t), -100, dtype=torch.long)
        spans: List[Tuple[int, int, int, int, int]] = []
        for b, (item_i, c_i, full, k, nbytes) in enumerate(chunk):
            seq_len = len(full) - 1
            x_t[b, :seq_len] = torch.tensor(full[:-1], dtype=torch.long)
            y_t[b, :seq_len] = torch.tensor(full[1:], dtype=torch.long)
            spans.append((item_i, c_i, seq_len - k, seq_len, nbytes))

        x_t = x_t.to(device, non_blocking=True)
        y_t = y_t.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x_t)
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

    model.cfg.use_doc_mask = orig_doc_mask

    correct_norm = 0
    correct_raw = 0
    for item_i, (_, _, gold) in enumerate(items):
        if min(range(len(scores_norm[item_i])), key=lambda j: scores_norm[item_i][j]) == gold:
            correct_norm += 1
        if min(range(len(scores_raw[item_i])), key=lambda j: scores_raw[item_i][j]) == gold:
            correct_raw += 1
    n = max(len(items), 1)
    return {
        "acc_norm": round(correct_norm / n, 4),
        "acc_raw": round(correct_raw / n, 4),
        "correct_norm": correct_norm,
        "total": len(items),
    }


def _ensure_hf_benchmark_parquet(repo: str, filename: str) -> str:
    bench_dir = os.path.join(CACHE_ROOT, "benchmarks")
    os.makedirs(bench_dir, exist_ok=True)
    local_path = os.path.join(bench_dir, filename)
    if not os.path.exists(local_path):
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(repo, filename, repo_type="dataset", local_dir=bench_dir)
    return local_path


@torch.no_grad()
def evaluate_arc_easy(model: GPT, tok: MultiDomainTokenizer, device: torch.device) -> dict:
    import pyarrow.parquet as pq

    path = _ensure_hf_benchmark_parquet("allenai/ai2_arc", "ARC-Easy/validation-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for q, ch, ans_key in zip(
        table["question"].to_pylist(),
        table["choices"].to_pylist(),
        table["answerKey"].to_pylist(),
    ):
        labels = ch["label"]
        texts = ch["text"]
        if ans_key not in labels:
            continue
        gold = labels.index(ans_key)
        p_ids = tok.encode(f"Question: {q}\nAnswer:", prepend="<|bos|>")
        c_list = [(tok.encode(" " + t.strip()), len((" " + t.strip()).encode("utf-8"))) for t in texts]
        items.append((p_ids, c_list, gold))
    return _score_choices_batched(model, items, tok.pad_id, device)


@torch.no_grad()
def evaluate_hellaswag(
    model: GPT,
    tok: MultiDomainTokenizer,
    device: torch.device,
    max_items: int = 1000,
) -> dict:
    import pyarrow.parquet as pq

    path = _ensure_hf_benchmark_parquet("Rowan/hellaswag", "data/validation-00000-of-00001.parquet")
    table = pq.read_table(path)
    items = []
    for ctx, endings, label in zip(
        table["ctx"].to_pylist()[:max_items],
        table["endings"].to_pylist()[:max_items],
        table["label"].to_pylist()[:max_items],
    ):
        if label == "" or label is None:
            continue
        gold = int(label)
        p_ids = tok.encode(ctx.strip(), prepend="<|bos|>")
        c_list = [(tok.encode(" " + e.strip()), len((" " + e.strip()).encode("utf-8"))) for e in endings]
        items.append((p_ids, c_list, gold))
    return _score_choices_batched(model, items, tok.pad_id, device)


def evaluate_tier2(
    ckpt_dir: str,
    device: str = "cuda",
    save_json: str | None = None,
    include_benchmarks: bool = False,
    include_bpb: bool = False,
) -> dict:
    t0 = time.time()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(ckpt_dir, device=dev)
    tok = MultiDomainTokenizer.from_directory(TOKENIZER_DIR)

    passkey = evaluate_passkey(model, tok, dev)
    icl = evaluate_icl_induction(model, tok, dev)
    mcq = evaluate_mcq(model, tok, dev)
    benchmarks = None
    if include_benchmarks:
        benchmarks = {
            "arc_easy": evaluate_arc_easy(model, tok, dev),
            "hellaswag_1k": evaluate_hellaswag(model, tok, dev, max_items=1000),
        }
    bpb_report = None
    if include_bpb:
        bpb_report = evaluate_bpb_suite(model, batch_size=16, seq_len=model.cfg.seq_len, device=dev)
    dt = time.time() - t0

    report = {
        "ckpt_dir": ckpt_dir,
        "passkey": passkey,
        "icl": icl,
        "mcq": mcq,
        "elapsed_s": round(dt, 2),
    }
    if benchmarks is not None:
        report["benchmarks"] = benchmarks
    if bpb_report is not None:
        report["bpb"] = bpb_report
    if save_json:
        with open(save_json, "w") as f:
            json.dump(report, f, indent=2)
    return report


def format_tier2_report(r: dict) -> str:
    lines = [f"=== Tier-2 Guardrail Suite ({r['elapsed_s']:.1f}s) ==="]
    lines.append("  --- Passkey Retrieval (Needle-in-a-Haystack) ---")
    for k, v in r["passkey"].items():
        lines.append(f"  {k:10s}: exact_acc={v['exact_acc']*100:5.1f}% | digit_nll={v['digit_nll']:.4f}")
    icl = r["icl"]
    lines.append(
        f"  ICL Copy  : 1-shot acc={icl['icl_1shot_acc']*100:5.1f}% (nll={icl['icl_1shot_nll']:.4f}) | "
        f"8-shot acc={icl['icl_8shot_acc']*100:5.1f}% (nll={icl['icl_8shot_nll']:.4f})"
    )
    mcq = r["mcq"]
    lines.append(f"  Zero-Shot : {mcq['mcq_acc']*100:5.1f}% ({mcq['mcq_correct']}/{mcq['mcq_total']}, random=25.0%)")
    if r.get("benchmarks"):
        b = r["benchmarks"]
        ae = b["arc_easy"]
        hs = b["hellaswag_1k"]
        lines.append(
            f"  ARC-Easy  : acc_norm={ae['acc_norm']*100:5.2f}% ({ae['correct_norm']}/{ae['total']}) | "
            f"acc_raw={ae['acc_raw']*100:5.2f}%"
        )
        lines.append(
            f"  HellaSwag : acc_norm={hs['acc_norm']*100:5.2f}% ({hs['correct_norm']}/{hs['total']}) | "
            f"acc_raw={hs['acc_raw']*100:5.2f}%"
        )
    if r.get("bpb"):
        bp = r["bpb"]
        dom = bp["domain_bpb"]
        lines.append(
            f"  Base BPB  : composite={bp['composite_bpb']:.6f} | web={dom['web']:.4f} edu={dom['edu']:.4f} "
            f"longdoc={dom['longdoc']:.4f} code={dom['code']:.4f} math={dom['math']:.4f} chat={dom['chat']:.4f}"
        )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Tier-2 Downstream & Long-Context Guardrail Eval")
    p.add_argument("--ckpt", type=str, required=True, help="Path to run directory containing config.json + model.safetensors")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--benchmarks", action="store_true", help="Also run ARC-Easy (570) + HellaSwag (1000) zero-shot")
    p.add_argument("--eval-bpb", action="store_true", help="Also run full 6-domain BPB suite (measures SFT retention / alignment tax)")
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    out_json = args.out_json or os.path.join(args.ckpt, "eval_tier2.json")
    report = evaluate_tier2(
        args.ckpt,
        device=args.device,
        save_json=out_json,
        include_benchmarks=args.benchmarks,
        include_bpb=args.eval_bpb,
    )
    print(format_tier2_report(report))


if __name__ == "__main__":
    main()
