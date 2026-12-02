"""
32,768-vocab multi-domain BPE tokenizer (rustbpe + tiktoken).

Design choices:
  - Vocab size = 32,768 (32,752 BPE tokens + 16 special tokens) -> divisible by 128 for MXFP8 lm_head.
  - Single-digit number splitting (\\p{N}) like Qwen3 / DeepSeek / Gemma for stronger arithmetic & math.
  - Indentation-aware whitespace splitting so Python / Rust / C++ code compresses cleanly.
  - Future-proof special tokens for Chat SFT, CoT/Reasoning, Code files, and Block Diffusion (<|mask|>).
  - Precomputed token_bytes.pt (UTF-8 byte length per token, 0 for special tokens) for exact BPB eval.
"""

from __future__ import annotations

import os
import pickle
import time
from typing import Iterable, List, Sequence

import rustbpe
import tiktoken
import torch

from data.mix_config import TOKENIZER_DIR, VOCAB_SIZE

# GPT-4o / Qwen-style split pattern with single-digit \p{N} for clean arithmetic tokenization
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)"""
    r"""|[^\r\n\p{L}\p{N}]?+\p{L}+"""
    r"""|\p{N}"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
)

SPECIAL_TOKENS: List[str] = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|mask|>",        # For Block Diffusion / masked infilling experiments
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|turn_end|>",
    "<|think|>",
    "</|think|>",
    "<|code|>",
    "<|file|>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
]

assert len(SPECIAL_TOKENS) == 16
assert VOCAB_SIZE % 128 == 0


class MultiDomainTokenizer:
    """Fast tiktoken wrapper with explicit special-token IDs & chat formatting."""

    def __init__(self, enc: tiktoken.Encoding):
        self.enc = enc
        self.special_ids = {tok: enc.encode_single_token(tok) for tok in SPECIAL_TOKENS}
        self.bos_id = self.special_ids["<|bos|>"]
        self.eos_id = self.special_ids["<|eos|>"]
        self.pad_id = self.special_ids["<|pad|>"]
        self.mask_id = self.special_ids["<|mask|>"]
        self.system_id = self.special_ids["<|system|>"]
        self.user_id = self.special_ids["<|user|>"]
        self.assistant_id = self.special_ids["<|assistant|>"]
        self.turn_end_id = self.special_ids["<|turn_end|>"]
        self.think_id = self.special_ids["<|think|>"]
        self.think_end_id = self.special_ids["</|think|>"]

    @classmethod
    def from_directory(cls, tokenizer_dir: str = TOKENIZER_DIR) -> "MultiDomainTokenizer":
        pkl_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        if not os.path.exists(pkl_path):
            raise FileNotFoundError(
                f"Tokenizer not found at {pkl_path}. Run `python -m data.prepare_data --train-tokenizer` first."
            )
        with open(pkl_path, "rb") as f:
            enc = pickle.load(f)
        return cls(enc)

    def get_vocab_size(self) -> int:
        return self.enc.n_vocab

    def encode(
        self,
        text: str | Sequence[str],
        prepend: int | str | None = None,
        append: int | str | None = None,
        num_threads: int = 8,
    ):
        pre_id = self.special_ids[prepend] if isinstance(prepend, str) else prepend
        app_id = self.special_ids[append] if isinstance(append, str) else append

        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if pre_id is not None:
                ids.insert(0, pre_id)
            if app_id is not None:
                ids.append(app_id)
            return ids

        ids_list = self.enc.encode_ordinary_batch(list(text), num_threads=num_threads)
        if pre_id is not None or app_id is not None:
            for ids in ids_list:
                if pre_id is not None:
                    ids.insert(0, pre_id)
                if app_id is not None:
                    ids.append(app_id)
        return ids_list

    def encode_chat(self, messages: Sequence[dict], add_bos: bool = True) -> List[int]:
        """Encode role/content messages into clean special-token chat format."""
        role_map = {
            "system": self.system_id,
            "user": self.user_id,
            "assistant": self.assistant_id,
        }
        ids: List[int] = [self.bos_id] if add_bos else []
        for msg in messages:
            role = (msg.get("role") or "").strip().lower()
            content = (msg.get("content") or "").strip()
            if not content or role not in role_map:
                continue
            ids.append(role_map[role])
            ids.extend(self.enc.encode_ordinary(content))
            ids.append(self.turn_end_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.enc.decode(list(ids))


def train_bpe_tokenizer(
    text_iter: Iterable[str],
    tokenizer_dir: str = TOKENIZER_DIR,
    vocab_size: int = VOCAB_SIZE,
) -> MultiDomainTokenizer:
    """Train rustbpe tokenizer and save tokenizer.pkl + token_bytes.pt."""
    os.makedirs(tokenizer_dir, exist_ok=True)
    pkl_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
    token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")

    t0 = time.time()
    vocab_no_special = vocab_size - len(SPECIAL_TOKENS)
    tok = rustbpe.Tokenizer()
    tok.train_from_iterator(text_iter, vocab_no_special, pattern=SPLIT_PATTERN)

    pattern = tok.get_pattern()
    mergeable_ranks = {bytes(k): v for k, v in tok.get_mergeable_ranks()}
    offset = len(mergeable_ranks)
    special_tokens = {name: offset + i for i, name in enumerate(SPECIAL_TOKENS)}

    enc = tiktoken.Encoding(
        name="autoresearch_v2_bpe32k",
        pat_str=pattern,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )
    assert enc.n_vocab == vocab_size, f"Expected vocab {vocab_size}, got {enc.n_vocab}"

    with open(pkl_path + ".tmp", "wb") as f:
        pickle.dump(enc, f)
    os.replace(pkl_path + ".tmp", pkl_path)

    # Exact UTF-8 byte lengths for vocab-independent BPB (0 for special tokens)
    special_set = set(SPECIAL_TOKENS)
    token_bytes = []
    for tid in range(enc.n_vocab):
        tstr = enc.decode([tid])
        if tstr in special_set:
            token_bytes.append(0)
        else:
            token_bytes.append(len(tstr.encode("utf-8")))
    tb_tensor = torch.tensor(token_bytes, dtype=torch.int32)
    torch.save(tb_tensor, token_bytes_path + ".tmp")
    os.replace(token_bytes_path + ".tmp", token_bytes_path)

    dt = time.time() - t0
    print(f"Tokenizer saved to {tokenizer_dir} (vocab={enc.n_vocab:,}, {dt:.1f}s)")
    return MultiDomainTokenizer(enc)


def get_token_bytes(device: str | torch.device = "cpu", tokenizer_dir: str = TOKENIZER_DIR) -> torch.Tensor:
    path = os.path.join(tokenizer_dir, "token_bytes.pt")
    return torch.load(path, map_location=device, weights_only=True)
