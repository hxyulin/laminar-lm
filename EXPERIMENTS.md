# Autoresearch Lab v2 — Experiment Log

All Tier-1 runs use a fixed **15-minute (900s)** wall-clock budget on Talos (`1x RTX 5090 32.6 GB`, `sm_120`), `seq_len=2048`, `vocab_size=32768`, `total_batch_tokens=262,144`, 2-stage WSD (`5%` warmup / `75%` Stage 1 / `20%` Stage 2 cooldown), and are evaluated on the pinned 6-domain validation BPB suite + unpacked single-doc position-bucketed `longdoc` BPB.

## Phase 1 — Systems & Clean-Core Cheap Wins

| # | Run Name | Change | Params | Steps / Tokens | tok/s (BF16-eq MFU) | **`composite_bpb`** | `web` | `edu` | `longdoc` | `code` | `math` | `chat` | `pos_0_256` | `pos_256_512` | `pos_512_1024` | `pos_1024_2048` | **`long_ctx_gain`** |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0a | `gpt2_v0_baseline` | Vanilla GPT-2 (`wpe`, `LN`, `GELU`, `BF16`, `AdamW`) | 111.7M | 714 / 187.2M | 207.6k (44.0%) | **1.659740** | 1.5926 | 1.5894 | 1.6415 | 1.7703 | 1.8931 | 1.4801 | 1.7324 | 1.6060 | 1.6053 | 1.6141 | +0.1183 |
| 0b | `gpt2_v0_mxfp8_fast` | Blackwell `MXFP8Linear` + chunked in-place Triton CE (`mb=32`) | 111.7M | 1001 / 262.4M | 291.1k (61.5%) | **1.407894** | 1.4239 | 1.4308 | 1.4602 | 1.2694 | 1.5409 | 1.2519 | 1.5908 | 1.4380 | 1.4305 | 1.4223 | +0.1685 |
