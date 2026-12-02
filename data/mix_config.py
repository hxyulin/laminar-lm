"""
Single source of truth for the multi-domain pretraining & validation data mix.

Cache layout (separate from legacy ~/.cache/autoresearch so nothing is overwritten):
    ~/.cache/autoresearch_v2/
        raw/<domain>/...        downloaded raw shards (web & chat reuse ~/.cache/autoresearch)
        tokenizer/              32,768-vocab BPE tokenizer (tokenizer.pkl + token_bytes.pt)
        tokens/<domain>/        pre-tokenized uint16 .bin shards + meta.json
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

CACHE_ROOT = os.environ.get(
    "AUTORESEARCH_V2_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_v2"),
)
LEGACY_CACHE_ROOT = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")

RAW_DIR = os.path.join(CACHE_ROOT, "raw")
TOKENIZER_DIR = os.path.join(CACHE_ROOT, "tokenizer")
TOKENS_DIR = os.path.join(CACHE_ROOT, "tokens")

# Vocab & sequence constants
VOCAB_SIZE = 32768
DEFAULT_SEQ_LEN = 2048
VAL_EVAL_TOKENS_PER_DOMAIN = 4 * 1024 * 1024  # 4.19M tokens per val domain (2,048 seqs @ 2K)

# Two-stage WSD pretraining mixture weights (sum to 1.0)
STAGE1_WEIGHTS: Dict[str, float] = {
    "web": 0.35,      # karpathy/climbmix-400b-shuffle
    "edu": 0.30,      # HuggingFaceFW/fineweb-edu (sample/100BT)
    "longdoc": 0.15,  # HuggingFaceFW/finepdfs-edu (eng_Latn)
    "synth": 0.05,    # HuggingFaceTB/smollm-corpus (cosmopedia-v2)
    "code": 0.10,     # codeparrot-clean + bigcode/the-stack-smol-xl
    "math": 0.05,     # HuggingFaceTB/finemath (finemath-4plus)
}

STAGE2_WEIGHTS: Dict[str, float] = {
    "web": 0.10,
    "edu": 0.25,
    "longdoc": 0.20,
    "synth": 0.15,
    "code": 0.15,
    "math": 0.15,
}

# Tokenizer training balance (higher code/math/longdoc share so syntax & LaTeX compress cleanly)
TOKENIZER_MIX_BYTES: Dict[str, int] = {
    "web": 160_000_000,
    "edu": 140_000_000,
    "longdoc": 100_000_000,
    "synth": 60_000_000,
    "code": 110_000_000,
    "math": 80_000_000,
}

# Weighted composite validation BPB across all 6 pinned domains
VAL_COMPOSITE_WEIGHTS: Dict[str, float] = {
    "web": 0.25,
    "edu": 0.20,
    "longdoc": 0.15,
    "code": 0.15,
    "math": 0.15,
    "chat": 0.10,
}

VAL_DOMAINS: List[str] = ["web", "edu", "longdoc", "code", "math", "chat"]
PRETRAIN_DOMAINS: List[str] = ["web", "edu", "longdoc", "synth", "code", "math"]


@dataclass(frozen=True)
class RemoteFile:
    url: str
    local_name: str
    fmt: str  # "parquet_text" | "parquet_messages" | "jsonl_gz_content" | "jsonl_content"
    text_col: str = "text"


@dataclass(frozen=True)
class DomainSpec:
    name: str
    description: str
    train_files: List[RemoteFile] = field(default_factory=list)
    val_files: List[RemoteFile] = field(default_factory=list)
    reuse_dir: str | None = None  # If set and files exist here, read directly without re-downloading
    min_chars: int = 64
    max_doc_chars: int = 200_000


def _hf_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def build_domain_specs(
    web_train_shards: int = 40,
    edu_train_shards: int = 2,
    longdoc_train_shards: int = 1,
    synth_train_shards: int = 1,
    code_train_shards: int = 6,
    math_train_shards: int = 3,
    include_multilang_code: bool = True,
) -> Dict[str, DomainSpec]:
    """
    Build strictly disjoint train & val file lists for all 7 domains.
    Validation files are ALWAYS pinned to the LAST shard(s) of each dataset so scaling
    train shard counts up later never leaks into validation!
    """
    specs: Dict[str, DomainSpec] = {}

    # 1. Broad Web — karpathy/climbmix-400b-shuffle (reuses ~/.cache/autoresearch/data)
    web_train = [
        RemoteFile(
            url=_hf_url("karpathy/climbmix-400b-shuffle", f"shard_{i:05d}.parquet"),
            local_name=f"shard_{i:05d}.parquet",
            fmt="parquet_text",
        )
        for i in range(web_train_shards)
    ]
    web_val = [
        RemoteFile(
            url=_hf_url("karpathy/climbmix-400b-shuffle", "shard_06542.parquet"),
            local_name="shard_06542.parquet",
            fmt="parquet_text",
        )
    ]
    specs["web"] = DomainSpec(
        name="web",
        description="Broad cluster-balanced web (climbmix-400b-shuffle)",
        train_files=web_train,
        val_files=web_val,
        reuse_dir=os.path.join(LEGACY_CACHE_ROOT, "data"),
    )

    # 2. Educational Web — HuggingFaceFW/fineweb-edu (sample/100BT: 000_00000 .. 013_00009)
    edu_train = []
    for idx in range(edu_train_shards):
        major, minor = divmod(idx, 10)
        fname = f"{major:03d}_{minor:05d}.parquet"
        edu_train.append(
            RemoteFile(
                url=_hf_url("HuggingFaceFW/fineweb-edu", f"sample/100BT/{fname}"),
                local_name=f"fineweb_edu_{fname}",
                fmt="parquet_text",
            )
        )
    edu_val = [
        RemoteFile(
            url=_hf_url("HuggingFaceFW/fineweb-edu", "sample/100BT/013_00009.parquet"),
            local_name="fineweb_edu_val_013_00009.parquet",
            fmt="parquet_text",
        )
    ]
    specs["edu"] = DomainSpec(
        name="edu",
        description="Educational web prose (FineWeb-Edu sample-100BT)",
        train_files=edu_train,
        val_files=edu_val,
    )

    # 3. Long Structured Docs — HuggingFaceFW/finepdfs-edu (eng_Latn: 000_00000 .. 000_00099)
    longdoc_train = [
        RemoteFile(
            url=_hf_url("HuggingFaceFW/finepdfs-edu", f"data/eng_Latn/train/000_{i:05d}.parquet"),
            local_name=f"finepdfs_edu_000_{i:05d}.parquet",
            fmt="parquet_text",
        )
        for i in range(longdoc_train_shards)
    ]
    longdoc_val = [
        RemoteFile(
            url=_hf_url("HuggingFaceFW/finepdfs-edu", "data/eng_Latn/train/000_00099.parquet"),
            local_name="finepdfs_edu_val_000_00099.parquet",
            fmt="parquet_text",
        )
    ]
    specs["longdoc"] = DomainSpec(
        name="longdoc",
        description="Long educational PDFs/papers/textbooks (FinePDFs-Edu eng_Latn)",
        train_files=longdoc_train,
        val_files=longdoc_val,
        max_doc_chars=400_000,
    )

    # 4. Synthetic Textbooks — HuggingFaceTB/smollm-corpus (cosmopedia-v2: 00000 .. 00103)
    synth_train = [
        RemoteFile(
            url=_hf_url("HuggingFaceTB/smollm-corpus", f"cosmopedia-v2/train-{i:05d}-of-00104.parquet"),
            local_name=f"cosmopedia_v2_{i:05d}.parquet",
            fmt="parquet_text",
        )
        for i in range(synth_train_shards)
    ]
    synth_val = [
        RemoteFile(
            url=_hf_url("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00103-of-00104.parquet"),
            local_name="cosmopedia_v2_val_00103.parquet",
            fmt="parquet_text",
        )
    ]
    specs["synth"] = DomainSpec(
        name="synth",
        description="Synthetic textbooks & tutorials (Cosmopedia-v2)",
        train_files=synth_train,
        val_files=synth_val,
    )

    # 5. Code — codeparrot-clean (01..53 train, 54 val) + bigcode/the-stack-smol-xl multi-lang (train)
    code_train = [
        RemoteFile(
            url=_hf_url("codeparrot/codeparrot-clean", f"file-{i:012d}.json.gz"),
            local_name=f"codeparrot_{i:04d}.json.gz",
            fmt="jsonl_gz_content",
            text_col="content",
        )
        for i in range(1, code_train_shards + 1)
    ]
    if include_multilang_code:
        for lang, safe_name in [
            ("rust", "rust"),
            ("c++", "cpp"),
            ("typescript", "typescript"),
            ("javascript", "javascript"),
            ("python", "python"),
        ]:
            code_train.append(
                RemoteFile(
                    url=_hf_url("bigcode/the-stack-smol-xl", f"data/{lang}/data.json"),
                    local_name=f"stack_smol_xl_{safe_name}.jsonl",
                    fmt="jsonl_content",
                    text_col="content",
                )
            )
    code_val = [
        RemoteFile(
            url=_hf_url("codeparrot/codeparrot-clean", "file-000000000054.json.gz"),
            local_name="codeparrot_val_0054.json.gz",
            fmt="jsonl_gz_content",
            text_col="content",
        )
    ]
    specs["code"] = DomainSpec(
        name="code",
        description="Clean Python + Rust/C++/TS/JS code (codeparrot-clean + stack-smol-xl)",
        train_files=code_train,
        val_files=code_val,
    )

    # 6. Math — HuggingFaceTB/finemath (finemath-4plus: 00000 .. 00063)
    math_train = [
        RemoteFile(
            url=_hf_url("HuggingFaceTB/finemath", f"finemath-4plus/train-{i:05d}-of-00064.parquet"),
            local_name=f"finemath4p_{i:05d}.parquet",
            fmt="parquet_text",
        )
        for i in range(math_train_shards)
    ]
    math_val = [
        RemoteFile(
            url=_hf_url("HuggingFaceTB/finemath", "finemath-4plus/train-00063-of-00064.parquet"),
            local_name="finemath4p_val_00063.parquet",
            fmt="parquet_text",
        )
    ]
    specs["math"] = DomainSpec(
        name="math",
        description="High-bar mathematical web corpus (FineMath-4+)",
        train_files=math_train,
        val_files=math_val,
    )

    # 7. Chat / SFT — HuggingFaceTB/smol-smoltalk (reuses ~/.cache/autoresearch/sft/data)
    chat_train = [
        RemoteFile(
            url=_hf_url("HuggingFaceTB/smol-smoltalk", f"data/train-{i:05d}-of-00004.parquet"),
            local_name=f"train-{i:05d}-of-00004.parquet",
            fmt="parquet_messages",
            text_col="messages",
        )
        for i in range(4)
    ]
    chat_val = [
        RemoteFile(
            url=_hf_url("HuggingFaceTB/smol-smoltalk", "data/test-00000-of-00001.parquet"),
            local_name="test-00000-of-00001.parquet",
            fmt="parquet_messages",
            text_col="messages",
        )
    ]
    specs["chat"] = DomainSpec(
        name="chat",
        description="Multi-turn instruction & dialogue (smol-smoltalk)",
        train_files=chat_train,
        val_files=chat_val,
        reuse_dir=os.path.join(LEGACY_CACHE_ROOT, "sft", "data"),
    )

    return specs


def resolve_local_path(spec: DomainSpec, rf: RemoteFile) -> str:
    """Return existing reused path if available, otherwise canonical path under RAW_DIR."""
    if spec.reuse_dir:
        reused = os.path.join(spec.reuse_dir, rf.local_name)
        if os.path.exists(reused):
            return reused
    return os.path.join(RAW_DIR, spec.name, rf.local_name)
