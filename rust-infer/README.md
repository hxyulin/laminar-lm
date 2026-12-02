# `autoresearch-infer` — Native Rust + Candle Inference Engine

Zero-Python, memory-mapped `.safetensors` inference engine for Autoresearch Lab v2 checkpoints (`3:1` GQA, half-split RoPE `base=100k`, parameterless RMSNorm, QK-Norm, per-head `AttnGate`, `ReLU²` MLP, incremental KV-cache).

## Build & Run (Apple Silicon Metal)

```bash
cd rust-infer
cargo build --release --features metal

# Single prompt with live streaming + tok/s benchmark
./target/release/autoresearch-infer \
  --ckpt ../runs/v6_fused_relu2_gqa \
  --prompt "The history of scientific computing began when" \
  --max-tokens 128 --temperature 0.7

# Interactive REPL
./target/release/autoresearch-infer --ckpt ../runs/v6_fused_relu2_gqa --interactive
```

## Exporting the Tokenizer for a Checkpoint

```bash
python rust-infer/export_tokenizer.py --out-dir runs/v6_fused_relu2_gqa
```
