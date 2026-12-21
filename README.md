# laminar-lm

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Single-GPU Blackwell (`RTX 5090`, `sm_120a`) LLM pretraining, architecture research, custom [`laminar`](https://github.com/hxyulin/laminar) CUDA/WebGPU/WebGL2 kernels, long-context (`32k`), post-training, and native Rust/WASM inference lab.

- **Live In-Browser Demo (100% Local Rust/WASM + WebGPU/WebGL2 + Live Tools):** [https://hxyulin.github.io/laminar-lm/](https://hxyulin.github.io/laminar-lm/)
- **Open-Weights 458M Tool-Calling Checkpoint (`v33_iter2_grpo`, BF16 + 264 MB Q4_0):** [https://huggingface.co/hxyulin/laminar-lm-458m-agent](https://huggingface.co/hxyulin/laminar-lm-458m-agent)

Built from a clean slate to systematically isolate architecture, optimizer, tokenizer, objective, and kernel wins under strict iso-token and wall-clock budgets across **17 experimental phases** (logged in full in [`EXPERIMENTS.md`](EXPERIMENTS.md)).

## Headline Findings

| Breakthrough | Configuration | Measured Gain | Speed / Overhead |
|---|---|---|---|
| **All-Layer SWA-Clamped SSMax** | `--qk-log-alpha 0.25 --qk-log-floor 16 --qk-log-all-layers` | **`-0.02985` BPB** (`code -0.0645`, `math -0.0455`), `1.8k` Passkey `10% → 65%`, `8-shot ICL 4×` | **`+256` floats, `0%` tax** |
| **`32k` Long-Context SSMax** | `+20m` `32k` extension (`450` steps, ABF `rope_base=1M`, `3:1` SWA-512) | **`pos_16k_32k` `-0.0276` BPB** (`0.8897 → 0.8621`), `16k` SK-NIAH **`20% → 80%`**, `8k` SK `90%` | **`+96` floats, `54.1k tok/s`** |
| **Recurrent-Depth × Block AttnRes** | `16L→24L` (`--recur-spec "3-10x2" --resid-type attnres --attnres-blocks 8`) | Beats unlooped `24L` dense (`1.0830` vs `1.0879` BPB) with **`28%` fewer active params** (`235M` vs `320M`) | **`91.8k tok/s`** (`AttnResTape` v2) |
| **Custom Laminar CUDA Kernels** | `laminar_kernels.py` (`BlockAttnRes`, `AttnResTape`, `mHC`, `GatedPLE`, `MoE`) | **`2.01×`** e2e speedup on `v49` (eliminates grad ckpt), **`1.48×`** on `16k` `mHC`, **`+11.4%`** on `v48` | Zero graph breaks (`@torch.library.custom_op`) |
| **Hybrid AR + Multi-Horizon JEPA** | `--jepa --jepa-weight 0.6 --jepa-horizons 1,2,4 --jepa-reg-weight 0.05` | **`-0.00388` BPB** (`code -0.0090`, `math -0.0068`) on looped `v50a` | `0.6%` train cost, **`0%` infer cost** |
| **2-Layer MoE + `L1` Mini-Engram + `40k` SuperBPE** | `v48` `300M` `90m` flagship (`1× RTX 5090`) | **`0.9013` BPB**, `46.05%` 9-bench avg — matches `6h` `460M` baseline in **`1.5h` (`4×` faster)** | `108.1k tok/s` (`20.5 GB` VRAM) |

## Architecture & Systems Stack

- **Backbone (`model.py`):**
  - `3:1` Sliding-Window (`512`) + Global Grouped-Query Attention (`GQA`) with FlashAttention-2 varlen intra-document masking and doc-local RoPE (`base=100k`, `1M` for `32k` ABF).
  - Parameterless RMSNorm, QK-Norm, per-head `AttnGate`, value residual (`--value-residual`), learnable branch scales (`--branch-scale`), and **All-Layer SWA-Clamped SSMax** (`eff_pos = min(pos + 1, swa_window)` on SWA layers, unbounded on global layers).
  - Residual & depth topologies: standard + `x0` skip, **Kimi `8-Block` Attention Residuals** (`all` / `boundary` / `pre_attn` + sliding depth window), **DeepSeek `mHC`** (Sinkhorn-Knopp multi-stream), and **recurrent-depth looping** (`--recur-spec "3-10x2"`).
  - **Trainable `L1` Mini-Engram** (hashed 2/3-gram table + gated causal `Conv1d`), **2-layer Fine-Grained Sparse MoE sandwich** (`2, last` via `torch._grouped_mm` + aux-loss-free bias), **Multi-Token Prediction (`MTP`)**, and **Multi-Horizon LLM-JEPA** (`0%` inference cost).
  - Experimental paradigms: **Gated DeltaNet** (`deltanet.py`), **Block Diffusion BD3-LM** (`diffusion.py`), **H-Net** (`hnet.py`), **RAM-resident FP8 PLE transfer** (`ple/`), and **VLM** (`multimodal/vlm.py`).
- **Kernels & Precision (`laminar_kernels.py`, `laminar_backend.py`, `ops.py`):**
  - Native Blackwell `MXFP8Linear` with `mxfp8_weight_cache`, chunked in-place Triton / Laminar cross-entropy, and in-process CUDA kernels compiled via [`hxyulin/laminar`](https://github.com/hxyulin/laminar).
  - Optimizer (`optim.py`): Shape-batched Polar Express **NorMuon / MuonH** (hyperball-normalized orthogonal updates + cautious weight decay) + AdamW for embeddings/scalars.
- **Post-Training & Inference:**
  - `posttrain/`: Agent/Tool SFT, R1-style CoT distillation & GRPO, Latent CoT (`CODI`), speculative `dMTP`, and Block Diffusion post-training.
  - `rust-infer/`: Zero-Python Rust + Candle `.safetensors` inference engine (`214 tok/s` KV-cached decode on Apple Silicon Metal).

## Repository Layout

| Path | Description |
|---|---|
| `train.py`, `model.py`, `optim.py`, `ops.py` | Core pretraining loop, modular GPT backbone, MuonH/AdamW optimizer, MXFP8/Triton ops |
| `laminar_kernels.py`, `laminar_backend.py`, `bench_laminar.py` | Custom in-process Laminar CUDA kernels (`AttnResTape`, `mHC`, `GatedPLE`, `MoE`) & MFU benchmarks |
| `data/` | 6-domain data mix (`web`, `edu`, `longdoc`, `code`, `math`, `chat`), `32k` BPE & `40k` SuperBPE builders, uint16 mmap loader, `32k` long-context prep |
| `eval/` | Pinned 6-domain BPB suite, Passkey/ICL/MCQ downstream probes, 9-benchmark zero-shot suite, `4k–32k` RULER-Lite long-context suite, mechanistic ablations |
| `posttrain/`, `sft.py` | SFT, GRPO, R1 CoT distillation, Latent CoT, dMTP speculative decoding, Block Diffusion |
| `ple/`, `deltanet.py`, `diffusion.py`, `hnet.py`, `multimodal/` | Alternative paradigms & zero-VRAM RAM-resident PLE experiments |
| `rust-infer/`, `infer_engine.py`, `chat_server.py` | Native Rust/Candle Metal+CPU engine, Python inference engine & local chat server |
| `EXPERIMENTS.md` | Full Phase 1–17 experimental log, iso-token/wall-clock tables, and negative results |

## Quickstart

### 1. Environment

```bash
uv sync
```

For custom CUDA kernels (`--backend laminar-inductor --laminar-ce`), clone and build [`hxyulin/laminar`](https://github.com/hxyulin/laminar) and point `LAMINAR_ROOT` to it (or place it at `../laminar`). Standard `--backend inductor` works out of the box with PyTorch alone.

### 2. Prepare Data & `40k` SuperBPE Tokenizer

```bash
# Download 6-domain mix, train base 32k tokenizer, tokenize & verify
python -m data.prepare_data --all

# Build 40k SuperBPE multi-word tokenizer & retokenize cache
python -m data.build_superbpe \
  --vocab-size 40960 --t-switch 24576 \
  --dst-cache ~/.cache/autoresearch_v2_superbpe40k
```

### 3. Pretrain Flagship `16L→24L` Looped Block AttnRes + All-Layer SSMax

```bash
AUTORESEARCH_V2_CACHE=~/.cache/autoresearch_v2_superbpe40k \
python train.py \
  --run-name v55a_loop_ssmax \
  --n-layer 16 --n-head 16 --n-kv-head 4 --n-embd 1024 \
  --seq-len 2048 --micro-batch-size 8 --total-batch-tokens 262144 \
  --time-budget-s 3600 --max-steps 0 \
  --optimizer muon --muon-lr 0.025 --muon-hyperball \
  --lr-schedule cosine --min-lr-ratio 0.05 \
  --branch-scale --value-residual \
  --resid-type attnres --attnres-blocks 8 --attnres-mode all \
  --recur-spec "3-10x2" \
  --swa-window 512 --swa-global-every 4 \
  --qk-log-alpha 0.25 --qk-log-floor 16 --qk-log-all-layers \
  --mini-engram --engram-rows 262144 --engram-dim 256 --engram-heads 4 \
  --engram-layer 1 --engram-dropout 0.05 --engram-wd 0.01 \
  --moe --moe-layers 2,15 --moe-n-routed 8 --moe-top-k 2 \
  --moe-routed-dim 1280 --moe-shared-dim 1280 \
  --mtp --mtp-weight 0.3 \
  --jepa --jepa-weight 0.6 --jepa-horizons 1,2,4 --jepa-reg-weight 0.05 \
  --backend laminar-inductor --laminar-ce --no-wandb
```

### 4. Evaluate (`2k` Downstream, 9-Benchmarks & `32k` RULER-Lite)

```bash
# 6-domain BPB + Passkey (256..1800) + ICL + MCQ + ARC-E/HellaSwag
AUTORESEARCH_V2_CACHE=~/.cache/autoresearch_v2_superbpe40k \
python -m eval.downstream --ckpt runs/v55a_loop_ssmax --eval-bpb --benchmarks

# 4k..32k position-bucketed BPB + RULER-Lite (SK-NIAH, MK-NIAH, VarTrack)
AUTORESEARCH_V2_CACHE=~/.cache/autoresearch_v2_superbpe40k \
python -m eval.longctx_suite --ckpt runs/v55a_loop_ssmax --lengths 4096,8192,16384,32768
```

### 5. Native Rust Inference (Apple Silicon Metal / CPU)

```bash
python rust-infer/export_tokenizer.py --out-dir runs/v6_fused_relu2_gqa
cd rust-infer && cargo build --release --features metal
./target/release/laminar-infer --ckpt ../runs/v6_fused_relu2_gqa --interactive
```

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for full terms.
