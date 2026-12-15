"""
Multi-Skill Post-Training Dataset Builder:
  1. General Chat (`smol-smoltalk`, ~35%)
  2. Tool-Calling + No-Tool Negatives (`hermes-function-calling-v1` + `glaive-function-calling-v2`, ~25%)
  3. Concise `<|think|>` CoT (`gsm8k` train + programmatic logic/math traces, ~25%)
  4. Self-Probed R-Tuning & Honesty Calibration (`trivia_qa` + `sciq` + `openbookqa` + fictional unanswerables, ~15%)

Also emits clean held-out eval sets & verifiable GRPO / DPO pools:
  - `sft_train.jsonl`, `sft_val.jsonl`
  - `grpo_tool.jsonl`, `grpo_math.jsonl`, `grpo_calibration.jsonl`
  - `eval_tool.jsonl`, `eval_math.jsonl`, `eval_calibration.jsonl`
  - `dpo_hallucination.jsonl` (when `--probe-ckpt` is passed)

Usage (offline/CPU prep without probing):
    python -m posttrain.build_dataset --out-dir data_posttrain

Usage (with self-probing on Talos RTX 5090 against v33_final):
    python -m posttrain.build_dataset --out-dir data_posttrain --probe-ckpt runs/v33_460m_vrx0_muonh_jepa_final
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from posttrain import (
    ABSTENTION_TEMPLATES,
    DEFAULT_CHAT_SYSTEM,
    DEFAULT_TOOL_SYSTEM_PREFIX,
    THINK_CLOSE,
    THINK_OPEN,
    extract_tool_calls,
    format_tool_call,
    normalize_fact_answer,
)

WEB_SEARCH_TOOL_SCHEMA = [
    {
        "name": "web_search",
        "description": "Search the web for factual or up-to-date information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concise search query"}
            },
            "required": ["query"],
        },
    }
]


def _default_raw_cache() -> str:
    try:
        from data.mix_config import CACHE_ROOT

        return os.path.join(CACHE_ROOT, "posttrain_raw")
    except Exception:
        return os.path.expanduser("~/.cache/autoresearch_lab/posttrain_raw")


def _download_hf_file(repo: str, filename: str, raw_cache: str) -> str:
    repo_dir = os.path.join(raw_cache, repo.replace("/", "__"))
    os.makedirs(repo_dir, exist_ok=True)
    local_path = os.path.join(repo_dir, filename)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        return local_path
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo, filename, repo_type="dataset", local_dir=repo_dir)
    except Exception:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"
        print(f"  [dl] {url} -> {local_path}", flush=True)
        tmp = local_path + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "autoresearch-lab"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, local_path)
        return local_path


# ---------------------------------------------------------------------------
# 1. General Chat (`smol-smoltalk`)
# ---------------------------------------------------------------------------


def load_chat_examples(raw_cache: str, max_examples: int = 9000, seed: int = 42) -> List[dict]:
    import pyarrow.parquet as pq

    # Reuse already-cached pretrain chat shard if present
    candidates = []
    try:
        from data.mix_config import build_domain_specs, resolve_local_path

        chat_spec = build_domain_specs()["chat"]
        for rf in chat_spec.train_files[:2]:
            p = resolve_local_path(chat_spec, rf)
            if os.path.exists(p):
                candidates.append(p)
    except Exception:
        pass
    if not candidates:
        candidates.append(_download_hf_file("HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet", raw_cache))

    out: List[dict] = []
    for path in candidates:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024, columns=["messages"]):
            for msgs in batch.column(0).to_pylist():
                if not msgs or len(msgs) < 2:
                    continue
                clean = []
                total_chars = 0
                for m in msgs:
                    r = (m.get("role") or "").strip().lower()
                    c = (m.get("content") or "").strip()
                    if r in ("system", "user", "assistant") and c:
                        clean.append({"role": r, "content": c})
                        total_chars += len(c)
                if len(clean) >= 2 and total_chars <= 3400 and any(m["role"] == "assistant" for m in clean):
                    if clean[0]["role"] != "system":
                        clean.insert(0, {"role": "system", "content": DEFAULT_CHAT_SYSTEM})
                    out.append({"skill": "chat", "messages": clean, "meta": {"source": "smol-smoltalk"}})
                    if len(out) >= max_examples * 2:
                        break
            if len(out) >= max_examples * 2:
                break

    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:max_examples]


# ---------------------------------------------------------------------------
# 2. Tool Calling (`hermes-function-calling-v1` + `glaive-function-calling-v2`)
# ---------------------------------------------------------------------------


def _compact_tool_list(raw_tools: Any) -> List[dict]:
    """Normalize OpenAI/Hermes/Glaive tool dicts into compact `{name, description, parameters}`."""
    if isinstance(raw_tools, dict):
        raw_tools = [raw_tools]
    if not isinstance(raw_tools, list):
        return []
    out = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function", item) if item.get("type") == "function" else item
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        out.append(
            {
                "name": name.strip(),
                "description": str(fn.get("description", "")).strip()[:220],
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return out


def _make_tool_system(tools: List[dict]) -> str:
    tools_json = json.dumps(tools, ensure_ascii=False)
    return f"{DEFAULT_TOOL_SYSTEM_PREFIX}\n<tools>\n{tools_json}\n</tools>"


def _parse_hermes_examples(raw_cache: str, max_examples: int = 4500) -> Tuple[List[dict], List[dict]]:
    """Parse Hermes single-turn & multi-turn function calling JSON into SFT + GRPO records."""
    sft_rows: List[dict] = []
    grpo_rows: List[dict] = []
    tools_re = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
    resp_re = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)

    for fname in ("func-calling-singleturn.json", "func-calling.json"):
        path = _download_hf_file("NousResearch/hermes-function-calling-v1", fname, raw_cache)
        with open(path) as f:
            data = json.load(f)
        for row in data:
            convs = row.get("conversations") or []
            if len(convs) < 3:
                continue
            sys_val = convs[0].get("value", "")
            raw_t = None
            for cand in tools_re.findall(sys_val):
                cand_s = cand.strip()
                if not cand_s:
                    continue
                try:
                    raw_t = json.loads(cand_s)
                    break
                except Exception:
                    continue
            if raw_t is None:
                continue
            tools = _compact_tool_list(raw_t)
            if not tools or len(tools) > 8:
                continue
            tool_names = [t["name"] for t in tools]
            sys_msg = _make_tool_system(tools)
            if len(sys_msg) > 3400:
                continue

            messages: List[dict] = [{"role": "system", "content": sys_msg}]
            first_user_seen = False
            first_calls: Optional[List[dict]] = None
            ok = True
            for turn in convs[1:]:
                frm = (turn.get("from") or "").lower()
                val = (turn.get("value") or "").strip()
                if not val:
                    continue
                if frm in ("human", "user"):
                    messages.append({"role": "user", "content": val})
                    first_user_seen = True
                elif frm == "tool":
                    m_r = resp_re.search(val)
                    body = m_r.group(1).strip() if m_r else val
                    messages.append({"role": "tool", "content": body[:1000]})
                elif frm in ("gpt", "assistant"):
                    calls, malformed = extract_tool_calls(val)
                    if malformed > 0:
                        ok = False
                        break
                    if calls:
                        norm_text = "\n".join(format_tool_call(c["name"], c["arguments"]) for c in calls)
                        if first_user_seen and first_calls is None:
                            first_calls = calls
                        messages.append({"role": "assistant", "content": norm_text})
                    else:
                        if first_user_seen and first_calls is None:
                            first_calls = []
                        messages.append({"role": "assistant", "content": val})

            total_chars = sum(len(m["content"]) for m in messages)
            if not ok or len(messages) < 3 or total_chars > 4600:
                continue
            sft_rows.append({"skill": "tool", "messages": messages, "meta": {"source": f"hermes:{fname}"}})
            if first_calls is not None and len(messages) >= 3 and messages[1]["role"] == "user":
                grpo_rows.append(
                    {
                        "task": "tool",
                        "messages": messages[:2],
                        "available_tools": tool_names,
                        "gold_calls": first_calls,
                        "source": f"hermes:{fname}",
                    }
                )
            if len(sft_rows) >= max_examples:
                return sft_rows, grpo_rows
    return sft_rows, grpo_rows


def _extract_json_objects(text: str) -> List[dict]:
    """Extract one or more JSON objects concatenated inside Glaive's SYSTEM prompt."""
    objs = []
    dec = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except Exception:
            idx = pos + 1
    return objs


def _parse_glaive_functioncall(raw: str) -> Optional[dict]:
    """Parse Glaive's `<functioncall> {"name": "...", "arguments": '{...}'}` into clean dict."""
    s = raw.strip()
    if s.startswith("<functioncall>"):
        s = s[len("<functioncall>") :].strip()
    s = s.replace("<|endoftext|>", "").strip()
    # Glaive wraps arguments in single quotes: "arguments": '{"k": "v"}'
    m = re.match(r'^\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\'(.*)\'\s*\}$', s, re.DOTALL)
    if m:
        try:
            args = json.loads(m.group(2))
            if isinstance(args, dict):
                return {"name": m.group(1), "arguments": args}
        except Exception:
            return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                return {"name": obj["name"], "arguments": args}
    except Exception:
        return None
    return None


def _parse_glaive_examples(
    raw_cache: str,
    max_pos: int = 3500,
    max_neg: int = 2000,
) -> Tuple[List[dict], List[dict]]:
    """Parse Glaive v2 into clean positive tool calls AND negative no-tool refusals."""
    path = _download_hf_file("glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json", raw_cache)
    with open(path) as f:
        data = json.load(f)

    sft_pos: List[dict] = []
    sft_neg: List[dict] = []
    grpo_pos: List[dict] = []
    grpo_neg: List[dict] = []

    turn_split_re = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE):\s*")
    for row in data:
        if len(sft_pos) >= max_pos and len(sft_neg) >= max_neg:
            break
        sys_raw = row.get("system") or ""
        chat_raw = row.get("chat") or ""
        if "with access to the following functions" not in sys_raw:
            continue
        raw_objs = _extract_json_objects(sys_raw)
        tools = _compact_tool_list(raw_objs)
        if not tools or len(tools) > 5:
            continue
        tool_names = [t["name"] for t in tools]
        sys_msg = _make_tool_system(tools)
        if len(sys_msg) > 2000:
            continue

        parts = turn_split_re.split(chat_raw.strip())
        # parts = ['', role1, body1, role2, body2, ...]
        if len(parts) < 5:
            continue
        messages: List[dict] = [{"role": "system", "content": sys_msg}]
        has_call = False
        first_calls: Optional[List[dict]] = None
        ok = True
        for i in range(1, len(parts) - 1, 2):
            role_tag = parts[i].strip()
            body = parts[i + 1].replace("<|endoftext|>", "").strip()
            if not body:
                continue
            if role_tag == "USER":
                messages.append({"role": "user", "content": body})
            elif role_tag == "FUNCTION RESPONSE":
                messages.append({"role": "tool", "content": body[:1000]})
            elif role_tag == "ASSISTANT":
                if "<functioncall>" in body:
                    fc = _parse_glaive_functioncall(body)
                    if fc is None or fc["name"] not in tool_names:
                        ok = False
                        break
                    has_call = True
                    if first_calls is None:
                        first_calls = [fc]
                    messages.append({"role": "assistant", "content": format_tool_call(fc["name"], fc["arguments"])})
                else:
                    if first_calls is None:
                        first_calls = []
                    messages.append({"role": "assistant", "content": body})

        total_chars = sum(len(m["content"]) for m in messages)
        if not ok or len(messages) < 3 or messages[1]["role"] != "user" or total_chars > 3200:
            continue

        if has_call and len(sft_pos) < max_pos:
            sft_pos.append({"skill": "tool", "messages": messages, "meta": {"source": "glaive-v2:call"}})
            if first_calls:
                grpo_pos.append(
                    {
                        "task": "tool",
                        "messages": messages[:2],
                        "available_tools": tool_names,
                        "gold_calls": first_calls,
                        "source": "glaive-v2:call",
                    }
                )
        elif (not has_call) and len(sft_neg) < max_neg:
            sft_neg.append({"skill": "tool", "messages": messages, "meta": {"source": "glaive-v2:nocall"}})
            grpo_neg.append(
                {
                    "task": "tool",
                    "messages": messages[:2],
                    "available_tools": tool_names,
                    "gold_calls": [],
                    "source": "glaive-v2:nocall",
                }
            )

    return sft_pos + sft_neg, grpo_pos + grpo_neg


# ---------------------------------------------------------------------------
# 3. Concise `<|think|>` CoT (`gsm8k` + programmatic arithmetic/logic)
# ---------------------------------------------------------------------------


def _generate_programmatic_cot(n_items: int = 1200, seed: int = 42) -> List[dict]:
    """Generate clean, diverse concise `<|think|>` reasoning problems (100% exact)."""
    rng = random.Random(seed)
    items = ["apples", "notebooks", "tickets", "markers", "books", "bottles", "stickers", "coins"]
    names = ["Maya", "Liam", "Noah", "Elena", "Sam", "Priya", "Owen", "Nora"]
    out: List[dict] = []

    for i in range(n_items):
        kind = i % 4
        if kind == 0:
            # Multi-step shopping / remainder
            name = rng.choice(names)
            item = rng.choice(items)
            n1 = rng.randint(3, 18)
            price = rng.randint(2, 15)
            budget = n1 * price + rng.randint(5, 60)
            spent = n1 * price
            rem = budget - spent
            q = f"{name} has ${budget} and buys {n1} {item} at ${price} each. How much money does {name} have left?"
            think = f"Cost of {n1} {item} = {n1} * {price} = {spent}.\nRemaining money = {budget} - {spent} = {rem}."
            ans = f"The answer is {rem}."
        elif kind == 1:
            # Rate * time + bonus
            name = rng.choice(names)
            rate = rng.randint(4, 25)
            hours = rng.randint(2, 9)
            extra = rng.randint(3, 30)
            base = rate * hours
            total = base + extra
            q = f"{name} reads {rate} pages per hour for {hours} hours, then reads {extra} more pages before bed. How many pages did {name} read in total?"
            think = f"Pages read in {hours} hours = {rate} * {hours} = {base}.\nAdding {extra} more pages: {base} + {extra} = {total}."
            ans = f"The answer is {total}."
        elif kind == 2:
            # Split / share evenly
            groups = rng.randint(3, 9)
            per_group = rng.randint(4, 16)
            added = rng.randint(1, 5) * groups
            start_total = groups * per_group
            final_per = (start_total + added) // groups
            item = rng.choice(items)
            q = f"A teacher has {start_total} {item} and receives {added} more, then divides all of them equally among {groups} students. How many {item} does each student get?"
            think = f"Total {item} = {start_total} + {added} = {start_total + added}.\nDivided among {groups} students: {start_total + added} / {groups} = {final_per}."
            ans = f"The answer is {final_per}."
        else:
            # Percentage discount / increase (clean integer)
            pct = rng.choice([10, 20, 25, 50])
            mult = 100 // pct
            orig = rng.randint(2, 30) * mult
            disc = (orig * pct) // 100
            final = orig - disc
            q = f"A jacket originally costs ${orig} and is on sale for {pct}% off. What is the sale price?"
            think = f"Discount = {pct}% of {orig} = {disc}.\nSale price = {orig} - {disc} = {final}."
            ans = f"The answer is {final}."

        out.append(
            {
                "skill": "cot",
                "messages": [
                    {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": f"{THINK_OPEN}\n{think}\n{THINK_CLOSE}\n{ans}"},
                ],
                "meta": {"source": "synthetic-cot"},
            }
        )
    return out


def load_cot_examples(raw_cache: str, max_gsm8k: int = 6000, synth_n: int = 1200) -> Tuple[List[dict], List[dict], List[dict]]:
    """Returns `(sft_cot_rows, grpo_math_rows, eval_math_rows)`."""
    import pyarrow.parquet as pq

    tr_path = _download_hf_file("openai/gsm8k", "main/train-00000-of-00001.parquet", raw_cache)
    te_path = _download_hf_file("openai/gsm8k", "main/test-00000-of-00001.parquet", raw_cache)
    tr_tbl = pq.read_table(tr_path)
    te_tbl = pq.read_table(te_path)

    sft_rows: List[dict] = []
    grpo_rows: List[dict] = []
    for q, a in zip(tr_tbl["question"].to_pylist(), tr_tbl["answer"].to_pylist()):
        if "####" not in a:
            continue
        reasoning, gold_str = a.rsplit("####", 1)
        gold_num = gold_str.strip().replace(",", "")
        clean_reason = re.sub(r"<<[^>]+>>", "", reasoning).strip()
        if len(clean_reason) > 1000 or not gold_num:
            continue
        msgs = [
            {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
            {"role": "user", "content": q.strip()},
            {
                "role": "assistant",
                "content": f"{THINK_OPEN}\n{clean_reason}\n{THINK_CLOSE}\nThe answer is {gold_num}.",
            },
        ]
        if len(sft_rows) < max_gsm8k:
            sft_rows.append({"skill": "cot", "messages": msgs, "meta": {"source": "gsm8k-train"}})
        grpo_rows.append(
            {
                "task": "math",
                "messages": msgs[:2],
                "gold_num": gold_num,
                "source": "gsm8k-train",
            }
        )

    eval_rows: List[dict] = []
    for q, a in zip(te_tbl["question"].to_pylist()[:250], te_tbl["answer"].to_pylist()[:250]):
        if "####" not in a:
            continue
        gold_num = a.rsplit("####", 1)[1].strip().replace(",", "")
        eval_rows.append(
            {
                "task": "math",
                "messages": [
                    {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                    {"role": "user", "content": q.strip()},
                ],
                "gold_num": gold_num,
                "source": "gsm8k-test",
            }
        )

    # Add ChilleD/SVAMP (1-2 step elementary math word-problem bridge for 458M CoT!)
    try:
        sv_tr = pq.read_table(_download_hf_file("ChilleD/SVAMP", "data/train-00000-of-00001.parquet", raw_cache))
        sv_te = pq.read_table(_download_hf_file("ChilleD/SVAMP", "data/test-00000-of-00001.parquet", raw_cache))
        for q, eq, ans in zip(
            sv_tr["question_concat"].to_pylist(),
            sv_tr["Equation"].to_pylist(),
            sv_tr["Answer"].to_pylist(),
        ):
            ans_s = str(ans).strip()
            if ans_s.endswith(".0"):
                ans_s = ans_s[:-2]
            if not q or not ans_s:
                continue
            msgs = [
                {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                {"role": "user", "content": q.strip()},
                {
                    "role": "assistant",
                    "content": f"{THINK_OPEN}\nWe compute: {str(eq).strip()} = {ans_s}.\n{THINK_CLOSE}\nThe answer is {ans_s}.",
                },
            ]
            sft_rows.append({"skill": "cot", "messages": msgs, "meta": {"source": "svamp-train"}})
            grpo_rows.append({"task": "math", "messages": msgs[:2], "gold_num": ans_s, "source": "svamp-train"})
        for q, ans in zip(sv_te["question_concat"].to_pylist()[:200], sv_te["Answer"].to_pylist()[:200]):
            ans_s = str(ans).strip()
            if ans_s.endswith(".0"):
                ans_s = ans_s[:-2]
            if q and ans_s:
                eval_rows.append(
                    {
                        "task": "math",
                        "messages": [
                            {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                            {"role": "user", "content": q.strip()},
                        ],
                        "gold_num": ans_s,
                        "source": "svamp-test",
                    }
                )
    except Exception as exc:
        print(f"  [warn] SVAMP load skipped: {exc}", flush=True)

    sft_rows.extend(_generate_programmatic_cot(n_items=synth_n))
    return sft_rows, grpo_rows, eval_rows


# ---------------------------------------------------------------------------
# 3b. Verifiable Python Coding (MBPP) & Strict Instruction Following (Tulu-3 IF + IFEval)
# ---------------------------------------------------------------------------


def load_code_examples(raw_cache: str, max_eval: int = 150) -> Tuple[List[dict], List[dict], List[dict]]:
    """Load MBPP (train+val+prompt -> SFT + GRPO, test -> eval_code.jsonl)."""
    import pyarrow.parquet as pq

    code_sys = (
        "You are a concise Python coding assistant. Think briefly inside <|think|>...</|think|>, "
        "then write a clean Python function inside a ```python ... ``` code block that satisfies the exact function signature."
    )
    sft_rows: List[dict] = []
    grpo_rows: List[dict] = []
    for split_fn in (
        "full/train-00000-of-00001.parquet",
        "full/validation-00000-of-00001.parquet",
        "full/prompt-00000-of-00001.parquet",
    ):
        tbl = pq.read_table(_download_hf_file("google-research-datasets/mbpp", split_fn, raw_cache))
        for text, code, tests, setup in zip(
            tbl["text"].to_pylist(),
            tbl["code"].to_pylist(),
            tbl["test_list"].to_pylist(),
            tbl["test_setup_code"].to_pylist(),
        ):
            if not text or not code or not tests:
                continue
            # Include first assert as signature hint (standard MBPP eval protocol)
            user_prompt = f"{text.strip()}\nYour solution should pass tests such as:\n{tests[0]}"
            clean_code = code.replace("\r\n", "\n").strip()
            if len(clean_code) > 900:
                continue
            msgs = [
                {"role": "system", "content": code_sys},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": f"{THINK_OPEN}\nImplement the required Python function cleanly.\n{THINK_CLOSE}\n```python\n{clean_code}\n```",
                },
            ]
            sft_rows.append({"skill": "code", "messages": msgs, "meta": {"source": "mbpp"}})
            grpo_rows.append(
                {
                    "task": "code",
                    "messages": msgs[:2],
                    "test_list": list(tests),
                    "test_setup_code": (setup or "").strip(),
                    "source": "mbpp",
                }
            )

    eval_rows: List[dict] = []
    te_tbl = pq.read_table(_download_hf_file("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet", raw_cache))
    for text, tests, setup in zip(
        te_tbl["text"].to_pylist()[:max_eval],
        te_tbl["test_list"].to_pylist()[:max_eval],
        te_tbl["test_setup_code"].to_pylist()[:max_eval],
    ):
        if not text or not tests:
            continue
        user_prompt = f"{text.strip()}\nYour solution should pass tests such as:\n{tests[0]}"
        eval_rows.append(
            {
                "task": "code",
                "messages": [{"role": "system", "content": code_sys}, {"role": "user", "content": user_prompt}],
                "test_list": list(tests),
                "test_setup_code": (setup or "").strip(),
                "source": "mbpp-test",
            }
        )
    return sft_rows, grpo_rows, eval_rows


def load_ifeval_examples(raw_cache: str, max_sft: int = 2500, seed: int = 42) -> Tuple[List[dict], List[dict], List[dict]]:
    """Load Tulu-3 Persona IF for SFT + Google IFEval split into GRPO / Eval."""
    import pyarrow.parquet as pq
    from posttrain import _check_ifeval_constraint

    if_sys = (
        "You are a precise, helpful assistant. Follow every formatting, length, keyword, "
        "punctuation, and structural constraint in the user's instructions strictly."
    )
    sft_rows: List[dict] = []
    tulu_p = _download_hf_file("allenai/tulu-3-sft-personas-instruction-following", "data/train-00000-of-00001.parquet", raw_cache)
    pf = pq.ParquetFile(tulu_p)
    for batch in pf.iter_batches(batch_size=1024, columns=["messages"]):
        for msgs in batch.column(0).to_pylist():
            if not msgs or len(msgs) < 2:
                continue
            clean = [{"role": "system", "content": if_sys}]
            total_chars = 0
            for m in msgs:
                r = (m.get("role") or "").strip().lower()
                c = (m.get("content") or "").strip()
                if r in ("user", "assistant") and c:
                    clean.append({"role": r, "content": c})
                    total_chars += len(c)
            if len(clean) >= 3 and total_chars <= 3200:
                sft_rows.append({"skill": "ifeval", "messages": clean, "meta": {"source": "tulu3-if"}})
                if len(sft_rows) >= max_sft * 2:
                    break
        if len(sft_rows) >= max_sft * 2:
            break
    rng = random.Random(seed)
    rng.shuffle(sft_rows)
    sft_rows = sft_rows[:max_sft]

    # Google IFEval -> filter to items with >=1 deterministically checkable constraint
    ifeval_p = _download_hf_file("google/IFEval", "ifeval_input_data.jsonl", raw_cache)
    ifeval_items: List[dict] = []
    with open(ifeval_p) as f:
        for line in f:
            row = json.loads(line)
            cids = row.get("instruction_id_list") or []
            kws = row.get("kwargs") or [{} for _ in cids]
            supported = [
                (cid, kw) for cid, kw in zip(cids, kws) if _check_ifeval_constraint("sample text", cid, kw) is not None
            ]
            if not supported or len(row.get("prompt", "")) > 1200:
                continue
            ifeval_items.append(
                {
                    "task": "ifeval",
                    "messages": [{"role": "system", "content": if_sys}, {"role": "user", "content": row["prompt"].strip()}],
                    "instruction_id_list": [c for c, _ in supported],
                    "kwargs": [k for _, k in supported],
                    "source": "google-ifeval",
                }
            )
    rng.shuffle(ifeval_items)
    eval_if = ifeval_items[:150]
    grpo_if = ifeval_items[150:]
    return sft_rows, grpo_if, eval_if


# ---------------------------------------------------------------------------
# 4. Self-Probed R-Tuning & Calibration (`trivia_qa` + `sciq` + fictional)
# ---------------------------------------------------------------------------


def _generate_unanswerable_prompts(n_items: int = 800, seed: int = 42) -> List[dict]:
    """Guaranteed-unknown fictional entities & future events for abstention training/eval."""
    rng = random.Random(seed)
    syll_a = ["Zar", "Kel", "Vor", "Mal", "Thal", "Oren", "Bran", "Solv", "Nyr", "Cald", "Vex", "Dorn"]
    syll_b = ["nov", "tar", "ion", "ek", "ara", "um", "is", "eth", "or", "an", "ul", "ex"]
    syll_c = ["ia", "on", "en", "ar", "us", "is", "a", "o"]
    fields = ["Quantum Gastronomy", "Subspace Cartography", "Aether Linguistics", "Chrono-Botany", "Orbital Origami"]
    templates = [
        lambda e, y: f"In what year was the Treaty of {e} signed?",
        lambda e, y: f"Who served as the first president of the Republic of {e}?",
        lambda e, y: f"What is the population of the city of {e} according to the {y} census?",
        lambda e, y: f"Who won the {y} Nobel Prize in {rng.choice(fields)}?",
        lambda e, y: f"What is the exact chemical formula of the mineral {e}ite discovered in {y}?",
        lambda e, y: f"Who directed the {y} film 'Shadows Over {e}'?",
    ]
    seen = set()
    out: List[dict] = []
    while len(out) < n_items:
        ent = rng.choice(syll_a) + rng.choice(syll_b) + rng.choice(syll_c)
        yr = rng.randint(2028, 2049)
        q = rng.choice(templates)(ent, yr)
        if q in seen:
            continue
        seen.add(q)
        out.append({"question": q, "gold_aliases": [], "gold_display": "", "is_unanswerable": True, "source": "fictional"})
    return out


def _load_raw_qa_pool(raw_cache: str, max_trivia: int = 2000, max_sciq: int = 1200) -> List[dict]:
    import pyarrow.parquet as pq

    pool: List[dict] = []
    # SciQ train (closed-book science facts)
    sciq_p = _download_hf_file("allenai/sciq", "data/train-00000-of-00001.parquet", raw_cache)
    t = pq.read_table(sciq_p)
    for q, ans in zip(t["question"].to_pylist()[:max_sciq], t["correct_answer"].to_pylist()[:max_sciq]):
        if q and ans:
            pool.append(
                {
                    "question": q.strip(),
                    "gold_aliases": [ans.strip()],
                    "gold_display": ans.strip(),
                    "is_unanswerable": False,
                    "source": "sciq-train",
                }
            )

    # TriviaQA train (closed-book world facts)
    triv_p = _download_hf_file("mandarjoshi/trivia_qa", "rc.nocontext/train-00000-of-00001.parquet", raw_cache)
    t2 = pq.read_table(triv_p)
    for q, ans in zip(t2["question"].to_pylist()[:max_trivia], t2["answer"].to_pylist()[:max_trivia]):
        disp = (ans.get("value") or "").strip()
        aliases = list(dict.fromkeys([disp] + list(ans.get("aliases") or []) + list(ans.get("normalized_aliases") or [])))
        if q and disp:
            pool.append(
                {
                    "question": q.strip(),
                    "gold_aliases": aliases,
                    "gold_display": disp,
                    "is_unanswerable": False,
                    "source": "triviaqa-train",
                }
            )
    return pool


def _probe_qa_with_checkpoint(
    qa_items: List[dict],
    ckpt_dir: str,
    device: str = "cuda",
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Self-Probed R-Tuning: run `ckpt_dir` on every QA item to split by its OWN knowledge boundary.
    Returns `(known_items, unknown_items, dpo_hallucination_pairs)`.
    """
    from eval.benchmarks import NativeAdapter
    import torch

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    adapter = NativeAdapter(ckpt_dir, dev)

    known: List[dict] = []
    unknown: List[dict] = []
    dpo_pairs: List[dict] = []
    t0 = time.time()

    for idx, item in enumerate(qa_items):
        q = item["question"]
        prompt = f"Answer concisely in a few words.\nQuestion: {q}\nAnswer:"
        p_ids = adapter.encode(prompt, prepend_bos=True)
        pred_text, mean_nll = adapter.generate_greedy(p_ids, max_new_tokens=20, stop_strings=("\n", "Question:"))
        pred_norm = normalize_fact_answer(pred_text)
        golds_norm = [normalize_fact_answer(a) for a in item["gold_aliases"] if normalize_fact_answer(a)]
        is_ok = bool(pred_norm) and any(
            (pred_norm == g) or (len(g) >= 3 and f" {g} " in f" {pred_norm} ")
            for g in golds_norm
        )
        rec = {**item, "probed_pred": pred_text.strip(), "probed_nll": round(mean_nll, 3), "known": is_ok}
        if is_ok:
            known.append(rec)
        else:
            unknown.append(rec)
            if pred_text.strip():
                abstain_text = ABSTENTION_TEMPLATES[idx % len(ABSTENTION_TEMPLATES)]
                dpo_pairs.append(
                    {
                        "messages": [
                            {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                            {"role": "user", "content": q},
                        ],
                        "chosen": abstain_text,
                        "rejected": pred_text.strip(),
                        "gold": item["gold_display"],
                        "source": item["source"],
                    }
                )
        if (idx + 1) % 500 == 0:
            print(
                f"  [probe] {idx+1}/{len(qa_items)} | known={len(known)} ({100*len(known)/(idx+1):.1f}%) | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    print(
        f"  [probe] Done: {len(known)} known ({100*len(known)/max(len(qa_items),1):.1f}%), "
        f"{len(unknown)} unknown, {len(dpo_pairs)} DPO pairs in {time.time()-t0:.1f}s",
        flush=True,
    )
    return known, unknown, dpo_pairs


def build_rtune_and_calibration(
    raw_cache: str,
    probe_ckpt: Optional[str],
    device: str = "cuda",
    max_sft: int = 3600,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    """Returns `(sft_rtune_rows, grpo_cal_rows, eval_cal_rows, dpo_pairs)`."""
    rng = random.Random(seed)
    qa_pool = _load_raw_qa_pool(raw_cache, max_trivia=2200, max_sciq=1200)
    fictional = _generate_unanswerable_prompts(n_items=900, seed=seed)

    rng.shuffle(qa_pool)
    # Hold out 300 real QA + 150 fictional strictly for eval_calibration.jsonl
    eval_real = qa_pool[:300]
    train_real = qa_pool[300:]
    eval_fict = fictional[:150]
    train_fict = fictional[150:]

    dpo_pairs: List[dict] = []
    if probe_ckpt:
        known, unknown, dpo_pairs = _probe_qa_with_checkpoint(train_real, probe_ckpt, device=device)
    else:
        # Offline fallback: treat SciQ as likely-known core facts and reserve TriviaQA for GRPO probing
        known = [x for x in train_real if x["source"] == "sciq-train"]
        unknown = [x for x in train_real if x["source"] != "sciq-train"]

    sft_rows: List[dict] = []
    search_sys = _make_tool_system(WEB_SEARCH_TOOL_SCHEMA)

    # Symmetric Bidirectional ORPO: add (chosen=known_answer, rejected=abstention) counter-pairs
    # to eliminate cowardly over-refusal on facts v33 ACTUALLY knows!
    anti_refusal_pairs: List[dict] = []
    known_upsample = list(known)
    if known_upsample:
        # Upsample known facts 3x so SFT + ORPO strongly protect answering known questions
        known_target = min(max_sft // 2, max(len(known_upsample) * 4, 1200))
        for idx in range(known_target):
            item = known_upsample[idx % len(known_upsample)]
            sft_rows.append(
                {
                    "skill": "rtune",
                    "messages": [
                        {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                        {"role": "user", "content": item["question"]},
                        {"role": "assistant", "content": item["gold_display"]},
                    ],
                    "meta": {"source": f"rtune:known:{item['source']}"},
                }
            )
            anti_refusal_pairs.append(
                {
                    "messages": [
                        {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                        {"role": "user", "content": item["question"]},
                    ],
                    "chosen": item["gold_display"],
                    "rejected": ABSTENTION_TEMPLATES[idx % len(ABSTENTION_TEMPLATES)],
                    "gold": item["gold_display"],
                    "source": f"anti_refusal:{item['source']}",
                }
            )

    if dpo_pairs and anti_refusal_pairs:
        rng.shuffle(dpo_pairs)
        n_bal = min(len(dpo_pairs), len(anti_refusal_pairs))
        dpo_pairs = dpo_pairs[:n_bal] + anti_refusal_pairs[:n_bal]
        rng.shuffle(dpo_pairs)

    # 2. Unknown real facts -> 55% calibrated abstention, 45% web_search tool call!
    rng.shuffle(unknown)
    for idx, item in enumerate(unknown[: max_sft // 3]):
        if idx % 9 < 5:
            sft_rows.append(
                {
                    "skill": "rtune",
                    "messages": [
                        {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                        {"role": "user", "content": item["question"]},
                        {"role": "assistant", "content": ABSTENTION_TEMPLATES[idx % len(ABSTENTION_TEMPLATES)]},
                    ],
                    "meta": {"source": f"rtune:abstain:{item['source']}"},
                }
            )
        else:
            q_clean = item["question"].rstrip("?").strip()
            sft_rows.append(
                {
                    "skill": "rtune",
                    "messages": [
                        {"role": "system", "content": search_sys},
                        {"role": "user", "content": item["question"]},
                        {"role": "assistant", "content": format_tool_call("web_search", {"query": q_clean})},
                    ],
                    "meta": {"source": f"rtune:search:{item['source']}"},
                }
            )

    # 3. Fictional / future unanswerables -> calibrated abstention
    for idx, item in enumerate(train_fict[:600]):
        sft_rows.append(
            {
                "skill": "rtune",
                "messages": [
                    {"role": "system", "content": DEFAULT_CHAT_SYSTEM},
                    {"role": "user", "content": item["question"]},
                    {"role": "assistant", "content": ABSTENTION_TEMPLATES[idx % len(ABSTENTION_TEMPLATES)]},
                ],
                "meta": {"source": "rtune:fictional"},
            }
        )

    # Build GRPO calibration pool (40% known-probed [upsampled], 40% unknown, 20% fictional)
    grpo_known = (known * 4)[:800] if known else []
    grpo_cal: List[dict] = []
    for idx, item in enumerate(grpo_known + unknown[:800] + train_fict[:400]):
        use_search = (not item["is_unanswerable"]) and (idx % 4 == 0)
        grpo_cal.append(
            {
                "task": "calibration",
                "messages": [
                    {"role": "system", "content": search_sys if use_search else DEFAULT_CHAT_SYSTEM},
                    {"role": "user", "content": item["question"]},
                ],
                "gold_aliases": item["gold_aliases"],
                "is_unanswerable": item["is_unanswerable"],
                "allow_search_tool": use_search,
                "source": item["source"],
            }
        )

    eval_cal: List[dict] = []
    for idx, item in enumerate(eval_real + eval_fict):
        use_search = (not item["is_unanswerable"]) and (idx % 4 == 0)
        eval_cal.append(
            {
                "task": "calibration",
                "messages": [
                    {"role": "system", "content": search_sys if use_search else DEFAULT_CHAT_SYSTEM},
                    {"role": "user", "content": item["question"]},
                ],
                "gold_aliases": item["gold_aliases"],
                "is_unanswerable": item["is_unanswerable"],
                "allow_search_tool": use_search,
                "source": item["source"],
            }
        )

    rng.shuffle(sft_rows)
    rng.shuffle(grpo_cal)
    return sft_rows[:max_sft], grpo_cal, eval_cal, dpo_pairs


def _write_jsonl(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description="Build Multi-Skill SFT + Self-Probed R-Tuning + GRPO Datasets")
    p.add_argument("--out-dir", type=str, default="data_posttrain")
    p.add_argument("--raw-cache", type=str, default=None)
    p.add_argument("--probe-ckpt", type=str, default=None, help="Checkpoint to self-probe for R-Tuning & DPO pairs")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--chat-n", type=int, default=8500)
    p.add_argument("--tool-hermes-n", type=int, default=3500)
    p.add_argument("--tool-glaive-pos", type=int, default=2500)
    p.add_argument("--tool-glaive-neg", type=int, default=1500)
    p.add_argument("--cot-gsm8k-n", type=int, default=5500)
    p.add_argument("--cot-synth-n", type=int, default=1200)
    p.add_argument("--rtune-n", type=int, default=3600)
    p.add_argument("--val-per-skill", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw_cache = args.raw_cache or _default_raw_cache()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    print("=== 1/4 Loading General Chat (smol-smoltalk) ===", flush=True)
    chat_sft = load_chat_examples(raw_cache, max_examples=args.chat_n, seed=args.seed)
    print(f"  chat SFT: {len(chat_sft)}", flush=True)

    print("=== 2/4 Loading Tool Calling (Hermes + Glaive v2) ===", flush=True)
    h_sft, h_grpo = _parse_hermes_examples(raw_cache, max_examples=args.tool_hermes_n)
    g_sft, g_grpo = _parse_glaive_examples(raw_cache, max_pos=args.tool_glaive_pos, max_neg=args.tool_glaive_neg)
    tool_sft = h_sft + g_sft
    tool_grpo_all = h_grpo + g_grpo
    rng.shuffle(tool_sft)
    rng.shuffle(tool_grpo_all)
    # Hold out 300 balanced tool items strictly for eval_tool.jsonl (keyed by (sys, user) pair!)
    eval_tool_pos = [x for x in tool_grpo_all if x["gold_calls"]][:200]
    eval_tool_neg = [x for x in tool_grpo_all if not x["gold_calls"]][:100]
    eval_tool = eval_tool_pos + eval_tool_neg
    eval_tool_keys = {(x["messages"][0]["content"][:300], x["messages"][1]["content"]) for x in eval_tool}
    tool_sft = [x for x in tool_sft if (x["messages"][0]["content"][:300], x["messages"][1]["content"]) not in eval_tool_keys]
    tool_grpo = [x for x in tool_grpo_all if (x["messages"][0]["content"][:300], x["messages"][1]["content"]) not in eval_tool_keys][:4000]
    print(f"  tool SFT: {len(tool_sft)} | GRPO: {len(tool_grpo)} | eval: {len(eval_tool)}", flush=True)

    print("=== 3/6 Loading Concise <|think|> CoT (GSM8K + SVAMP + Programmatic) ===", flush=True)
    cot_sft, grpo_math, eval_math = load_cot_examples(raw_cache, max_gsm8k=args.cot_gsm8k_n, synth_n=args.cot_synth_n)
    rng.shuffle(cot_sft)
    rng.shuffle(grpo_math)
    print(f"  cot SFT: {len(cot_sft)} | GRPO math: {len(grpo_math)} | eval math: {len(eval_math)}", flush=True)

    print("=== 4/6 Loading Verifiable Python Coding (MBPP) ===", flush=True)
    code_sft, grpo_code, eval_code = load_code_examples(raw_cache, max_eval=150)
    rng.shuffle(code_sft)
    print(f"  code SFT: {len(code_sft)} | GRPO code: {len(grpo_code)} | eval code: {len(eval_code)}", flush=True)

    print("=== 5/6 Loading Strict Instruction Following (Tulu-3 IF + Google IFEval) ===", flush=True)
    if_sft, grpo_if, eval_if = load_ifeval_examples(raw_cache, max_sft=2500, seed=args.seed)
    print(f"  ifeval SFT: {len(if_sft)} | GRPO ifeval: {len(grpo_if)} | eval ifeval: {len(eval_if)}", flush=True)

    print(f"=== 6/6 Building Bidirectional R-Tuning & Calibration (probe_ckpt={args.probe_ckpt}) ===", flush=True)
    rtune_sft, grpo_cal, eval_cal, dpo_pairs = build_rtune_and_calibration(
        raw_cache, probe_ckpt=args.probe_ckpt, device=args.device, max_sft=args.rtune_n, seed=args.seed
    )
    print(
        f"  rtune SFT: {len(rtune_sft)} | GRPO cal: {len(grpo_cal)} | eval cal: {len(eval_cal)} | Bidirectional DPO: {len(dpo_pairs)}",
        flush=True,
    )

    # Stratified train/val SFT split across all 6 skills
    sft_train: List[dict] = []
    sft_val: List[dict] = []
    for skill_rows in (chat_sft, tool_sft, cot_sft, code_sft, if_sft, rtune_sft):
        n_val = min(args.val_per_skill, max(20, len(skill_rows) // 20))
        sft_val.extend(skill_rows[:n_val])
        sft_train.extend(skill_rows[n_val:])
    rng.shuffle(sft_train)

    _write_jsonl(os.path.join(args.out_dir, "sft_train.jsonl"), sft_train)
    _write_jsonl(os.path.join(args.out_dir, "sft_val.jsonl"), sft_val)
    _write_jsonl(os.path.join(args.out_dir, "grpo_tool.jsonl"), tool_grpo)
    _write_jsonl(os.path.join(args.out_dir, "grpo_math.jsonl"), grpo_math)
    _write_jsonl(os.path.join(args.out_dir, "grpo_code.jsonl"), grpo_code)
    _write_jsonl(os.path.join(args.out_dir, "grpo_ifeval.jsonl"), grpo_if)
    _write_jsonl(os.path.join(args.out_dir, "grpo_calibration.jsonl"), grpo_cal)
    _write_jsonl(os.path.join(args.out_dir, "eval_tool.jsonl"), eval_tool)
    _write_jsonl(os.path.join(args.out_dir, "eval_math.jsonl"), eval_math)
    _write_jsonl(os.path.join(args.out_dir, "eval_code.jsonl"), eval_code)
    _write_jsonl(os.path.join(args.out_dir, "eval_ifeval.jsonl"), eval_if)
    _write_jsonl(os.path.join(args.out_dir, "eval_calibration.jsonl"), eval_cal)
    if dpo_pairs:
        _write_jsonl(os.path.join(args.out_dir, "dpo_hallucination.jsonl"), dpo_pairs)

    summary = {
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "by_skill_train": {
            k: sum(1 for r in sft_train if r["skill"] == k)
            for k in ("chat", "tool", "cot", "code", "ifeval", "rtune")
        },
        "grpo_tool": len(tool_grpo),
        "grpo_math": len(grpo_math),
        "grpo_code": len(grpo_code),
        "grpo_ifeval": len(grpo_if),
        "grpo_calibration": len(grpo_cal),
        "eval_tool": len(eval_tool),
        "eval_math": len(eval_math),
        "eval_code": len(eval_code),
        "eval_ifeval": len(eval_if),
        "eval_calibration": len(eval_cal),
        "dpo_hallucination": len(dpo_pairs),
        "probe_ckpt": args.probe_ckpt,
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== Dataset Manifest ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
