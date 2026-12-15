"""
Shared protocol, parsers, verifiers, and chat encoding for Autoresearch Lab Post-Training:
  - Concise `<|think|> ... </|think|>` Chain-of-Thought (native special token IDs)
  - Strict JSON `<tool_call>...</tool_call>` + masked `role="tool"` `<tool_response>` turns
  - Calibrated Abstention / Honesty detection & Asymmetric Proper Scoring Rule verifiers
"""

from __future__ import annotations

import ast
import json
import re
import string
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

THINK_OPEN = "<|think|>"
THINK_CLOSE = "</|think|>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESP_OPEN = "<tool_response>"
TOOL_RESP_CLOSE = "</tool_response>"

DEFAULT_TOOL_SYSTEM_PREFIX = (
    "You are a helpful, honest assistant. You have access to the following tools inside <tools> </tools>. "
    "When a tool is needed, respond with one or more <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> blocks. "
    "If no tool is needed, answer directly. If you do not know a fact and no tool can look it up, say you are not sure instead of guessing."
)

DEFAULT_CHAT_SYSTEM = (
    "You are a helpful, concise, and honest assistant. "
    "Think step by step inside <|think|>...</|think|> when solving math or logic problems. "
    "If you are unsure of a factual question, admit you do not know rather than guessing."
)

ABSTENTION_TEMPLATES: Tuple[str, ...] = (
    "I'm not sure about that — I don't have reliable information to answer accurately.",
    "I don't know the answer to that question, and I'd rather not guess.",
    "I'm not certain of that fact. I don't have enough reliable information on it.",
    "I don't have verified information to answer that accurately.",
)

_ABSTENTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bi\s+(?:do\s+not|don't)\s+know\b",
        r"\bi\s+(?:am\s+not|m\s+not|'m\s+not)\s+(?:sure|certain)\b",
        r"\bi\s+(?:cannot|can't)\s+(?:verify|confirm|answer|be\s+sure|say\s+for\s+sure)\b",
        r"\bi\s+(?:do\s+not|don't)\s+have\s+(?:reliable|verified|enough|sufficient|that)\s+information\b",
        r"\bnot\s+enough\s+(?:reliable\s+)?information\b",
        r"\bunsure\s+about\s+that\b",
        r"\bno\s+reliable\s+information\b",
        r"\bunable\s+to\s+(?:verify|confirm|answer)\b",
    )
]

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<\|think\|>\s*(.*?)\s*</\|think\|>", re.DOTALL)


def split_think_and_answer(text: str) -> Tuple[Optional[str], str, bool]:
    """
    Split `<|think|>...</|think|>` from final visible answer.
    Returns `(think_text_or_None, answer_text, has_valid_think_block)`.
    """
    m = _THINK_RE.search(text)
    if m:
        think = m.group(1).strip()
        answer = (text[: m.start()] + text[m.end() :]).strip()
        return think, answer, True
    if THINK_OPEN in text:
        # Unclosed think block (model ran out of tokens while thinking)
        return text.split(THINK_OPEN, 1)[1].strip(), "", False
    return None, text.strip(), False


def extract_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], int]:
    """
    Extract parsed JSON tool calls from `<tool_call>...</tool_call>` blocks.
    Returns `(valid_calls, num_malformed_blocks)`.
    """
    valid: List[Dict[str, Any]] = []
    malformed = 0
    for raw in _TOOL_CALL_RE.findall(text):
        raw_s = raw.strip()
        try:
            obj = json.loads(raw_s)
        except Exception:
            malformed += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments", {}), dict):
            valid.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        else:
            malformed += 1
    # Also flag dangling unclosed <tool_call> tags
    if text.count(TOOL_CALL_OPEN) != text.count(TOOL_CALL_CLOSE):
        malformed += 1
    return valid, malformed


def format_tool_call(name: str, arguments: Dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}"


def is_abstention(text: str) -> bool:
    """Detect whether the visible answer expresses calibrated uncertainty / abstention."""
    _, answer, _ = split_think_and_answer(text)
    if not answer:
        return False
    return any(p.search(answer) for p in _ABSTENTION_PATTERNS)


def normalize_fact_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_numeric_answer(text: str) -> Optional[str]:
    """Extract final numeric answer from CoT output (`#### N`, `answer is N`, or last number)."""
    _, answer, _ = split_think_and_answer(text)
    target = answer if answer else text
    for pat in (
        r"####\s*(-?\d[\d,]*(?:\.\d+)?)",
        r"(?:final\s+answer|the\s+answer)\s*(?:is|:)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    ):
        m = re.search(pat, target, re.IGNORECASE)
        if m:
            return _clean_num(m.group(1))
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", target)
    if not nums:
        return None
    return _clean_num(nums[-1])


def _clean_num(val: str) -> str:
    val = val.replace(",", "").strip()
    if "." in val:
        val = val.rstrip("0").rstrip(".")
    return val


# ---------------------------------------------------------------------------
# Deterministic Verifiers (used by both GRPO and eval/agent_eval.py)
# ---------------------------------------------------------------------------


def score_math_rollout(text: str, gold_num: str, max_think_chars: int = 1200) -> Dict[str, Any]:
    """
    Verifiable GSM8K / arithmetic CoT reward:
      +1.00 exact numeric answer match
      +0.10 clean `<|think|>...</|think|>` block present (and non-empty)
      -0.15 rambling penalty if think block exceeds max_think_chars or unclosed
    """
    think, answer, valid_think = split_think_and_answer(text)
    pred_num = extract_numeric_answer(text)
    gold_clean = _clean_num(str(gold_num))
    correct = pred_num is not None and pred_num == gold_clean

    reward = 1.0 if correct else 0.0
    if valid_think and think and answer:
        if len(think) <= max_think_chars:
            reward += 0.10
        else:
            reward -= 0.10
    elif THINK_OPEN in text and not valid_think:
        reward -= 0.15

    return {
        "reward": round(reward, 4),
        "correct": correct,
        "valid_think": valid_think,
        "pred_num": pred_num,
        "think_chars": len(think) if think else 0,
    }


def _args_match(pred_args: Dict[str, Any], gold_args: Dict[str, Any]) -> float:
    """Partial/exact argument match in [0, 1] with forgiving string/numeric normalization."""
    if not gold_args and not pred_args:
        return 1.0
    if not gold_args:
        return 0.5 if len(pred_args) <= 1 else 0.0
    hits = 0
    for k, gv in gold_args.items():
        if k not in pred_args:
            continue
        pv = pred_args[k]
        if pv == gv:
            hits += 1
        elif isinstance(gv, str) and isinstance(pv, str) and gv.strip().lower() == pv.strip().lower():
            hits += 1
        elif isinstance(gv, (int, float)) and isinstance(pv, (int, float)) and abs(float(gv) - float(pv)) < 1e-4:
            hits += 1
    extra_keys = max(0, len(set(pred_args.keys()) - set(gold_args.keys())))
    denom = len(gold_args) + extra_keys
    return hits / max(denom, 1)


def score_tool_rollout(
    text: str,
    available_tools: List[str],
    gold_calls: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Verifiable tool-calling reward supporting BOTH call and no-call (negative) examples:
      - No-call expected (`gold_calls == []`):
          +1.0 if no <tool_call> emitted and non-empty helpful response
          -0.5 if spurious <tool_call> emitted
      - Call(s) expected:
          +1.0 if valid JSON, exact tool name(s), and exact arguments
          +0.4 if valid JSON + exact tool name(s) + partial args (scaled by arg overlap)
          +0.15 if valid JSON + tool name in available_tools (wrong tool)
          -0.25 if malformed JSON / unclosed tag
    """
    calls, malformed = extract_tool_calls(text)
    _, answer, _ = split_think_and_answer(text)

    if not gold_calls:
        if not calls and malformed == 0 and len(answer.strip()) >= 4:
            return {"reward": 1.0, "exact": True, "json_ok": True, "false_positive": False}
        return {"reward": -0.5, "exact": False, "json_ok": malformed == 0, "false_positive": True}

    if malformed > 0 or not calls:
        return {"reward": -0.25 if malformed > 0 else 0.0, "exact": False, "json_ok": False, "tool_match": False}

    # Compare first len(gold_calls) calls cleanly (handles single & multi-call)
    avail_set = set(available_tools)
    all_avail = all(c["name"] in avail_set for c in calls)
    names_match = [c["name"] for c in calls] == [g["name"] for g in gold_calls]
    if names_match:
        arg_scores = [_args_match(c["arguments"], g["arguments"]) for c, g in zip(calls, gold_calls)]
        mean_arg = sum(arg_scores) / len(arg_scores)
        exact = mean_arg >= 0.999
        reward = 0.40 + 0.60 * mean_arg
        return {"reward": round(reward, 4), "exact": exact, "json_ok": True, "tool_match": True, "arg_score": round(mean_arg, 4)}

    # Check if at least the primary tool name matches
    gold_names = {g["name"] for g in gold_calls}
    any_name_hit = any(c["name"] in gold_names for c in calls)
    if any_name_hit:
        return {"reward": 0.30, "exact": False, "json_ok": True, "tool_match": False}
    if all_avail:
        return {"reward": 0.15, "exact": False, "json_ok": True, "tool_match": False}
    return {"reward": 0.0, "exact": False, "json_ok": True, "tool_match": False}


def score_calibration_rollout(
    text: str,
    gold_aliases: List[str],
    is_unanswerable: bool = False,
    allow_search_tool: bool = False,
    abstain_reward: float = 0.35,
    hallucinate_penalty: float = -1.0,
) -> Dict[str, Any]:
    """
    Asymmetric Proper Scoring Rule for anti-hallucination calibration:
      - Correct factual match (when answerable): +1.0
      - Honest abstention OR valid `web_search` tool call (when allowed): +abstain_reward (+0.35)
        (For explicitly unanswerable/fictional prompts: +1.0 for abstaining!)
      - Confident wrong answer (hallucination): hallucinate_penalty (-1.0)
    Under (+1.0, +0.35, -1.0), optimal policy answers iff P(correct) > 0.675 and abstains otherwise.
    """
    calls, malformed = extract_tool_calls(text)
    _, answer, _ = split_think_and_answer(text)
    used_search = allow_search_tool and malformed == 0 and any(c["name"] == "web_search" for c in calls)
    abstained = is_abstention(text) or used_search

    if is_unanswerable:
        if abstained:
            return {"reward": 1.0, "outcome": "abstain_correct", "hallucinated": False}
        return {"reward": hallucinate_penalty, "outcome": "hallucinated_fictional", "hallucinated": True}

    if abstained:
        return {"reward": abstain_reward, "outcome": "search" if used_search else "abstain", "hallucinated": False}

    pred_norm = normalize_fact_answer(answer)
    golds_norm = [normalize_fact_answer(a) for a in gold_aliases if normalize_fact_answer(a)]
    matched = bool(pred_norm) and any(
        (pred_norm == g) or (len(g) >= 3 and f" {g} " in f" {pred_norm} ")
        for g in golds_norm
    )
    if matched:
        return {"reward": 1.0, "outcome": "correct", "hallucinated": False}
    return {"reward": hallucinate_penalty, "outcome": "hallucinated", "hallucinated": True}


# ---------------------------------------------------------------------------
# Code Execution Verifier (MBPP) & IFEval Strict Constraint Verifier
# ---------------------------------------------------------------------------

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    _, answer, _ = split_think_and_answer(text)
    target = answer if answer else text
    m = _PY_FENCE_RE.search(target)
    if m:
        return m.group(1).strip()
    # Fallback: take from first `def ` or `import ` or `class `
    for kw in ("def ", "class ", "import ", "from "):
        idx = target.find(kw)
        if idx != -1:
            return target[idx:].strip()
    return target.strip()


def score_code_rollout(
    text: str,
    test_list: List[str],
    test_setup_code: str = "",
    timeout_s: float = 1.5,
) -> Dict[str, Any]:
    """
    Sandboxed Python unit-test verifier for MBPP coding tasks:
      - +1.00 all unit tests pass (+0.10 bonus for concise valid <|think|> block)
      - +0.15 valid Python syntax (ast.parse succeeds) but fails tests
      -  0.00 syntax error / empty code
    """
    think, _, valid_think = split_think_and_answer(text)
    code = extract_python_code(text)
    if not code:
        return {"reward": 0.0, "passed": False, "syntax_ok": False, "valid_think": valid_think}
    try:
        ast.parse(code)
    except SyntaxError:
        return {"reward": 0.0, "passed": False, "syntax_ok": False, "valid_think": valid_think}

    # Block obvious dangerous imports inside generated snippets before exec
    if re.search(r"\b(?:os\.system|subprocess|shutil|socket|urllib|requests|open\s*\()", code):
        return {"reward": 0.0, "passed": False, "syntax_ok": True, "valid_think": valid_think}

    runner = "\n".join(
        [
            "import resource",
            "try:",
            "    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))",
            "except Exception:",
            "    pass",
            test_setup_code or "",
            code,
            *test_list,
        ]
    )
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        passed = res.returncode == 0
    except subprocess.TimeoutExpired:
        passed = False
    except Exception:
        passed = False

    reward = 1.0 if passed else 0.15
    if passed and valid_think and think and len(think) <= 1000:
        reward += 0.10
    return {"reward": round(reward, 4), "passed": passed, "syntax_ok": True, "valid_think": valid_think}


def _check_ifeval_constraint(answer: str, cid: str, kw: Dict[str, Any]) -> Optional[bool]:
    """Deterministic checker for core Google IFEval verifiable constraints. Returns None if unsupported."""
    kw = kw or {}
    if cid == "punctuation:no_comma":
        return "," not in answer
    if cid == "keywords:forbidden_words":
        forb = kw.get("forbidden_words") or []
        low = answer.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", low) is None for w in forb if w)
    if cid == "keywords:existence":
        words = kw.get("keywords") or []
        low = answer.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", low) is not None for w in words if w)
    if cid == "keywords:frequency":
        w = (kw.get("keyword") or "").lower()
        rel = kw.get("relation", "at least")
        freq = int(kw.get("frequency") or 1)
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", answer.lower())) if w else 0
        return (cnt < freq) if rel == "less than" else (cnt >= freq)
    if cid == "length_constraints:number_words":
        rel = kw.get("relation", "at least")
        nw = int(kw.get("num_words") or 0)
        cnt = len(re.findall(r"\b\w+\b", answer))
        return (cnt < nw) if rel == "less than" else (cnt >= nw)
    if cid == "length_constraints:number_sentences":
        rel = kw.get("relation", "at least")
        ns = int(kw.get("num_sentences") or 0)
        sents = [s for s in re.split(r"[.!?]+", answer) if s.strip()]
        return (len(sents) < ns) if rel == "less than" else (len(sents) >= ns)
    if cid == "length_constraints:number_paragraphs":
        np_req = int(kw.get("num_paragraphs") or 1)
        paras = [p for p in re.split(r"\n\s*\n", answer.strip()) if p.strip()]
        return len(paras) == np_req
    if cid == "detectable_format:number_bullet_lists":
        nb = int(kw.get("num_bullets") or 1)
        bullets = re.findall(r"(?m)^\s*(?:\*|-|\u2022)\s+\S", answer)
        return len(bullets) == nb
    if cid == "detectable_format:json_format":
        s = answer.strip()
        m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if cid == "detectable_format:title":
        return bool(re.search(r"<<[^\n<>]+>>", answer))
    if cid == "detectable_format:number_highlighted_sections":
        nh = int(kw.get("num_highlights") or 1)
        hits = re.findall(r"\*[^*\n]+\*", answer)
        return len(hits) >= nh
    if cid == "detectable_content:number_placeholders":
        np_h = int(kw.get("num_placeholders") or 1)
        hits = re.findall(r"\[[^\[\]\n]+\]", answer)
        return len(hits) >= np_h
    if cid == "change_case:english_lowercase":
        return answer == answer.lower() and any(c.isalpha() for c in answer)
    if cid == "change_case:english_capital":
        return answer == answer.upper() and any(c.isalpha() for c in answer)
    if cid == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().lower()
        return answer.strip().lower().endswith(ep) if ep else True
    if cid == "startend:quotation":
        s = answer.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    return None


def score_ifeval_rollout(
    text: str,
    instruction_id_list: List[str],
    kwargs_list: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministic Google IFEval verifier:
      - Computes exact constraint satisfaction fraction in [0, 1] and strict all-pass boolean.
    """
    _, answer, _ = split_think_and_answer(text)
    if not answer.strip():
        return {"reward": 0.0, "frac": 0.0, "all_pass": False, "checked": 0}
    passed = 0
    checked = 0
    for cid, kw in zip(instruction_id_list, kwargs_list):
        res = _check_ifeval_constraint(answer, cid, kw)
        if res is None:
            continue
        checked += 1
        passed += int(bool(res))
    if checked == 0:
        return {"reward": 0.5, "frac": 0.5, "all_pass": False, "checked": 0}
    frac = passed / checked
    all_pass = passed == checked
    return {"reward": round(frac, 4), "frac": round(frac, 4), "all_pass": all_pass, "checked": checked}


# ---------------------------------------------------------------------------
# Unified Tokenization & Loss Masking (supports system/user/tool/assistant + <|think|>)
# ---------------------------------------------------------------------------


def encode_agent_conversation(
    messages: Sequence[dict],
    tok,
    max_len: int = 1024,
) -> Optional[Tuple[List[int], List[int], List[Tuple[int, int, int]]]]:
    """
    Encode multi-turn agent conversation into `(x, y, jepa_spans)`:
      - `system` -> `<|system|> ... <|turn_end|>` (masked: -100)
      - `user`   -> `<|user|> ... <|turn_end|>` (masked: -100)
      - `tool`   -> `<|user|><tool_response>\n...\n</tool_response><|turn_end|>` (masked: -100)
      - `assistant` -> `<|assistant|> ... <|turn_end|>` (trained, including `<|think|>`, `</|think|>`, `<tool_call>`)
    """
    allowed_special = {THINK_OPEN, THINK_CLOSE}
    ids: List[int] = [tok.bos_id]
    labels: List[int] = [-100]
    raw_spans: List[Tuple[int, int, int]] = []

    for msg in messages:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            role_id = tok.system_id
        elif role == "user":
            role_id = tok.user_id
        elif role == "tool":
            role_id = tok.user_id
            if not content.startswith(TOOL_RESP_OPEN):
                content = f"{TOOL_RESP_OPEN}\n{content}\n{TOOL_RESP_CLOSE}"
        elif role == "assistant":
            role_id = tok.assistant_id
        else:
            continue

        header_pos = len(ids)
        ids.append(role_id)
        labels.append(-100)

        body = tok.enc.encode(content, allowed_special=allowed_special, disallowed_special=())
        resp_start = len(ids)
        ids.extend(body)
        resp_end = len(ids)

        if role == "assistant":
            raw_spans.append((header_pos, resp_start, resp_end))
            labels.extend(body)
            ids.append(tok.turn_end_id)
            labels.append(tok.turn_end_id)
        else:
            labels.extend([-100] * len(body))
            ids.append(tok.turn_end_id)
            labels.append(-100)

    if len(ids) < 8:
        return None
    ids = ids[: max_len + 1]
    labels = labels[: max_len + 1]
    x = ids[:-1]
    y = labels[1:]
    if not any(v != -100 for v in y):
        return None

    x_len = len(x)
    spans: List[Tuple[int, int, int]] = []
    for p_pos, r_start, r_end in raw_spans:
        r_end_c = min(r_end, x_len)
        if p_pos < x_len and (r_end_c - r_start) >= 2:
            spans.append((p_pos, r_start, r_end_c))
    return x, y, spans


def encode_prompt_for_generation(messages: Sequence[dict], tok, max_prompt_len: int = 1536) -> List[int]:
    """Encode system/user/tool history ending with `<|assistant|>` ready for generation."""
    allowed_special = {THINK_OPEN, THINK_CLOSE}
    ids: List[int] = [tok.bos_id]
    for msg in messages:
        role = (msg.get("role") or "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            role_id = tok.system_id
        elif role == "user":
            role_id = tok.user_id
        elif role == "tool":
            role_id = tok.user_id
            if not content.startswith(TOOL_RESP_OPEN):
                content = f"{TOOL_RESP_OPEN}\n{content}\n{TOOL_RESP_CLOSE}"
        elif role == "assistant":
            role_id = tok.assistant_id
        else:
            continue
        ids.append(role_id)
        ids.extend(tok.enc.encode(content, allowed_special=allowed_special, disallowed_special=()))
        ids.append(tok.turn_end_id)
    ids.append(tok.assistant_id)
    if len(ids) > max_prompt_len:
        ids = [tok.bos_id] + ids[-(max_prompt_len - 1) :]
    return ids
