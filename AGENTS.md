# Agent Guidance

## Python environments
- Reuse the repository's persistent `.venv/bin/python` instead of ephemeral `uv run --no-project --with ...` launches.
- Install missing packages once into `.venv` with `uv pip install --python .venv/bin/python <pkg>`.
- Keep `HF_HUB_DISABLE_XET=1`, `HF_HUB_ENABLE_HF_TRANSFER=1`, `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, and `TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"` enabled for Hugging Face downloads and PyTorch runs.

## Rust (`rust-infer/`)
- Run `cargo build` and `cargo test` inside `rust-infer/` (or your local Cargo scheduler if configured in global instructions).

## Evaluation, caching, and logs
- Persist reusable extracted turn banks, hidden states, and unmodified-base benchmark scores via `world_model/cache_utils.py` (`~/.cache/laminar-lm/dzmem_cache/`, override with `DZMEM_CACHE_DIR`, disable with `DZMEM_DISABLE_CACHE=1`).
- Batch evaluation and decode loops (`eval/downstream.py`, live rollouts) instead of running serial `B=1` loops.
- Inspect local model directories and Hugging Face caches with `.venv/bin/python scripts/model_inventory.py` instead of recursive `du -sh` scans.
- Run `.venv/bin/python scripts/summarize_logs.py` after updating `logs/phase*.json`, and read `logs/summary.json` first during audits, reviews, or manuscript edits.
