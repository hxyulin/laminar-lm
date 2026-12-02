"""Export the 32K multi-domain tiktoken pickle into portable files for rust-infer."""

from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.mix_config import TOKENIZER_DIR
from data.tokenizer import SPECIAL_TOKENS, SPLIT_PATTERN


def main() -> None:
    p = argparse.ArgumentParser(description="Export tokenizer.tiktoken + tokenizer_meta.json for rust-infer")
    p.add_argument("--out-dir", type=str, required=True, help="Checkpoint directory to write files into")
    p.add_argument("--tokenizer-dir", type=str, default=TOKENIZER_DIR)
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.tokenizer_dir, "tokenizer.pkl"), "rb") as f:
        enc = pickle.load(f)

    out_tik = os.path.join(a.out_dir, "tokenizer.tiktoken")
    with open(out_tik, "w") as f:
        for tok_bytes, rank in sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1]):
            f.write(f"{base64.b64encode(tok_bytes).decode()} {rank}\n")

    out_meta = os.path.join(a.out_dir, "tokenizer_meta.json")
    with open(out_meta, "w") as f:
        json.dump(
            {
                "pattern": SPLIT_PATTERN,
                "special_tokens": {t: enc.encode_single_token(t) for t in SPECIAL_TOKENS},
            },
            f,
            indent=2,
        )
    print(f"Exported {len(enc._mergeable_ranks)} ranks -> {out_tik} & {out_meta}")


if __name__ == "__main__":
    main()
