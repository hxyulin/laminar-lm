# 512 Bytes–1 KB Is Enough: Dual Dead-Zone Residual GRU and Latent-Attention Memory Survives 512 Hard Context Compactions (~1M Tokens) With Zero Capability Regression

**Technical Report (TechRxiv / arXiv Preprint) · December 2026**  
**Author:** `laminar-lm` Research Lab (`autoresearch-lab`)  
**Code & Artifacts:** [`world_model/`](../world_model/) (`gru_episodic_memory.py`, `gru_memory_paper_eval.py`, `gru_prefix_llm_eval.py`, `qwen3_256k_gru_eval.py`, `qwen3_placement_and_openvocab.py`, `qwen4_35b_moe_eval.py`, `phase24a_multirule_and_gate_ablation.py`, `phase24b_siphon_1m_compaction.py`, `phase24c_conditional_latent_attn.py`, `phase25_qwen25_7b_1m_thorough.py`, `phase25b_read_gate_gsm8k_fix.py`)

![Headline Results](headline_results.svg)

---

## Abstract

Even with `256k–1M` native context windows, long-horizon coding and computer-use agents hit an acute operational wall on single-GPU hardware (`32 GB` RTX 5090). Benchmarking five production long-context models—dense **`Qwen3-4B-Instruct-2507` (`256k`)**, dense **`Qwen2.5-7B-Instruct-1M` (`1M`)**, hybrid **`Muse-Glimmer-1.5-30B-NVFP4` (`1M`)**, hybrid linear-attention MoE **`Qwen4-35B-A3B` (`1M`)**, and sparse-attention MoE **`NemoChonk-Nano-95B-A7B` (`512K–1M`)**—we measure both sides of this wall live. Uncompacted full context incurs severe latency, memory, and attention degradation: `Qwen3-4B` takes `23.1 s` at `64k` and OOMs at `128k`; `Qwen2.5-7B-1M` takes `56.6 s` at `128k` (`27.4 GB` VRAM) while compliance already drops to `75.0%` (`50%` on overrides); `Muse-30B` hits `168.9 s` at `64k`; and even fast `Qwen4-35B-A3B` takes `74.4 s` at `511k` and `180.3 s` (`3.0 min`) at `~1M` (`943k`). Conversely, enabling live prose context compaction (`/compact`) triggers severe *ConPACT* governance decay across every scale—collapsing to `6.7%` (`Qwen3-4B`), `19.4%` (`Qwen2.5-7B-1M`, `0%` failure-trap recall), `42.9%` (`NemoChonk-95B-A7B`, `0%` conditional / `25%` override), `44.0%` (`Qwen4-35B-A3B` at `128`-token summaries; `50%` conditional even at `222`-token summaries), and `71.4%` (`Muse-30B`, `25%` override).

We introduce a **`512 B–1 KB` compaction-frozen Dual Dead-Zone Residual GRU and Latent-Attention sidecar** attached to **100% frozen** pretrained decoders (`v33_460m`, `Qwen3-4B`, and `Qwen2.5-7B-Instruct-1M`) via **Zero-LoRA Mid-Layer Gated Cross-Attention**. Across seven memory architectures (*ConPACT*, *RMT*, *Titans*, *G-MemLLM* `K=8`), multi-rule bandwidth sweeps (`N = 4, 8, 12`), open-vocabulary scaling (`1,000+` entities), and extreme **`512`-compaction (`3,853`-turn, `~1M`-token)** horizon stress tests with zero history text in the prompt, we establish six findings:

1. **Single-Slot Superposition (`K=1`, `512 B`) Beats Multi-Slot Routing (`K=8`, `4 KB`):** Eliminating brittle `softmax(Q·K)` routing drift yields `98.8% / 99.1% / 96.9%` at `4C / 8C / 16C` on `v33_460m` (`+19.5 pts` over `G-MemLLM K=8` at `16C`) and `99.3% / 98.5% / 95.0%` on `Qwen3-4B` via a dual lexical+semantic tap (`L_early + L_late + wte`) at `8×` smaller state.
2. **Unsupervised Pragmatic-Trap Shutdown & Bandwidth Law:** Trained with zero gate labels on `N = 4, 8, 12` simultaneous policies, `1 KB` (`85–128 B/rule`) is the sharp Pareto optimum (`70.2%–74.8%` overall, `95.5%` unseen pragmatic-trap resistance), shutting writes to `z = 0.000` (negated), `0.001` (hypothetical), `0.002` (distractor), and `0.032` (ephemeral) vs `0.320` on binding rules.
3. **Zero-LoRA Mid-Layer Placement Protects Base Weights & MoE Routers:** Injecting at mid-layers (`L16/24/30` on `Qwen3-4B`; `L14/20/24` on `Qwen2.5-7B-1M`) with `0` LoRA matches or beats `L0` soft prefix + `r=16` LoRA (`87.2%` vs `86.8%` free-gen at `16C`, `100.0%` trap recall) while training `2×` faster (`43s`) and leaving early layers untouched.
4. **Open-Vocabulary Zero-Shot & `1 KB` Conditional Recovery:** Scaling training to `1,000+` entities pushes `1 KB` recall on 100% never-seen entities to `72.2% (4C) / 71.6% (8C)` (`94.5%` unseen trap recall). Replacing `1×512d` with a **`4×128d` (`1 KB`, `1.55M`-param) Residual Latent-Attention Workspace** lifts compositional `"Do A, UNLESS X happened → do B"` conditionals at `16C` from `23.8% → 70.2%` (`+46.4 pts`, zero horizon decay).
5. **Write-Side Dead-Zone Solves the `1M`-Token Exponential-Decay Cliff:** Zero-shot extrapolation on `Qwen2.5-7B-1M` out to `512` compactions (`3,853` real git-diff/stack-trace/JSON log turns, `~925k` session tokens) reveals that continuous sigmoid leakage (`z_dist = 0.0064`) collapses recall from `98.6%` (`16C`) to **`23.4%` (`512C`)**; a **Write Dead-Zone (`τ_w = 0.05`)** restores **`99.0%` (`+75.6 pts`, `96.9%` chained triple overrides `A→B→C`)**.
6. **Read-Side Query Dead-Zone + KL Preservation Solves Capability Hijacking:** Static-gate `0`-LoRA cross-attention collapses unrelated `GSM8K` reasoning (`67.5% → 2.5%`) when active `1M` memory stays loaded; adding a **Query Read Dead-Zone (`τ_r = 0.10`) + generic-prompt KL preservation** drives `g_read = 0.00000` on `GSM8K`—restoring **exact `27/40 = 67.5%` bit-for-bit base parity**—while sustaining **`85.3%` free-gen at `512C (~1M tokens)` in `13.1 ms` TTFT** (`4,319×` faster and `+10.3 pts` higher than native `Qwen2.5-7B-1M` raw `128k`, and `+65.9 pts` over live `/compact`).

---

## 1. Introduction & Motivation

Long-running coding and computer-use agents routinely accumulate hundreds of thousands of tokens across repository inspection, test traces, stack traces, and multi-hour tool execution. When context windows fill—or when latency and KV-cache VRAM exceed local budgets—agent harnesses trigger rolling context compaction (`/compact`), replacing prior dialogue with a short prose summary.

Recent work (*ConPACT*, Wang et al., 2026) documented that prose compaction silently drops standing user preferences, policy overrides, and negative constraints ("never run command X"). A common assumption is that scaling base models to `256k–1M` native context windows and `30B–95B` Mixture-of-Experts (MoE) architectures renders latent compaction memory unnecessary.

We test this assumption directly on a single `32 GB` RTX 5090 across five production models (`4B` to `95B-A7B`, `256k` to `1M` native context) using PyTorch and the native `siphon` CUDA engine. Our measurements reveal a persistent two-sided wall:

- **The Raw Uncompacted Wall:** On `Qwen3-4B (256k)`, `64k` raw prefill takes `23.1 s` (`18.0 GB` VRAM) and `128k` OOMs. On `Qwen2.5-7B-Instruct-1M`, `128k` raw prefill takes `56.6 s` (`27.4 GB` VRAM) and compliance already degrades from `91.7% → 75.0%` (`50%` on single and chained overrides). On `Muse-Glimmer-1.5-30B (1M VRAM NVFP4 KV)`, `64k` prefill already takes `168.9 s` (`~380 tok/s`). Even on fast hybrid `Qwen4-35B-A3B` (`30` Gated DeltaNet + `10` QSA layers, `1M` `nvfp4-host`), while accuracy stays `100%`, cold prefill scales from `5.34 s` (`124k`) → `74.4 s` (`511k`) → **`180.3 s` (`3.0 min`) at `~1M` (`943k`)**.
- **The Live `/compact` Collapse Wall:** Triggering rolling prose `/compact` restores interactive latency (`32–388 ms`) but degrades governance across every architecture: `6.7%` (`Qwen3-4B`), `19.4%` (`Qwen2.5-7B-1M` at `16C`, `0%` failure trap), **`42.9%` (`NemoChonk-Nano-95B-A7B` at `8C`, `0%` conditional, `25%` override)**, `44.0%` (`Qwen4-35B-A3B` at `128`-token summaries; conditionals still drop `100% → 50%` even at `222`-token summaries over `512k/1M`), and `71.4%` (`Muse-30B`, `25%` override).

To solve both sides simultaneously, an ideal agent memory sidecar must satisfy five stringent requirements: (i) **`O(1)` memory footprint (`≤ 1 KB`) and `O(1)` latency (`~10–15 ms`)** across hundreds of compactions; (ii) **zero modification to base LLM weights (`0` LoRA)** so early MoE routers and pretrained capabilities remain intact; (iii) **zero exponential decay across `1M`-token (`4,000`-turn) noisy logs**; (iv) **compositional conditional & pragmatic-trap handling** (`"Do A, UNLESS X → do B"`, ignoring ephemeral/negated decoys); and (v) **exact `0.0%` regression on unrelated reasoning (`GSM8K`)** while memory stays continuously attached.

---

## 2. Related Work

- **Textual Compaction & Constraint Registers:** *ConPACT* (Wang et al., 2026, `arXiv:2608.11242`) quantifies side-constraint decay (`~17%` retention) under `/compact` and proposes pinning an extracted *text* constraint register. *GRU-Mem* (Sheng et al., 2026, `arXiv:2602.10560`) trains RL update/exit gates over *textual* memory loops. Both rely on explicit textual extraction/rewriting; our latent sidecar complements auditable text registers with sub-kilobyte `O(1)` continuous state that handles dynamic overrides, failure traps, and latent events without growing the prompt.
- **Latent Recurrent & Fast-Weight Memory for LLMs:** *G-MemLLM* (Xu, 2026, `arXiv:2602.00015`) attaches a multi-slot (`K=8`) GRU bank to a frozen LLM for static multi-hop QA (*HotpotQA*, *ZsRE*), and *LatentMem* (Fu et al., 2026, `arXiv:2602.03036`) learns multi-agent latent memories. *RMT* (Bulatov et al., 2022) passes recurrent Transformer tokens across segments, while *Titans* (Behrouz et al., 2025) updates fast neural weights via test-time surprise gradients. Unlike *G-MemLLM*, we show that under hard compaction and unseen paraphrases, single-slot dimension-wise gating (`K=1`, `512 B`) beats multi-slot `K=8` (`4 KB`) by `+19.5 pts` due to zero routing drift—and we uncover and solve both the `1M`-token continuous-sigmoid write decay cliff and the read-side capability hijacking problem.
- **Frozen-Backbone Cross-Attention Injection:** Inspired by *Flamingo* (Alayrac et al., 2022), our Zero-LoRA Mid-Layer Gated Cross-Attention hooks only selected mid/upper decoder blocks, adding a learned per-token **Query Read Dead-Zone Gate** trained with KL preservation to eliminate out-of-domain interference.

---

## 3. Method

### 3.1 Dual-Tap Per-Token Centering (`cos = 0.994 → -0.239`)
Frozen decoder hidden states exhibit severe narrow-cone anisotropy: sentence-mean pooling yields `cos = 0.9942` across distinct workspace rules, stalling every memory architecture at `25%` chance. Using strictly training-set statistics (zero test leakage):
1. **Dual Lexical + Semantic Tap:** Early layers retain exact surface tokens (critical for unseen entities and exact paths) while late layers encode pragmatic intent (negation, ephemeral lifetime, permanent overrides). For each token $j \le L$ (`L = 64`), we fuse normalized early (`~25%` depth), late (`~72%` depth), and input embedding states:
   $$\tilde{h}_j = 0.45\,\mathrm{LN}\!\big(h^{(\text{late})}_j\big) + 0.35\,\mathrm{LN}\!\big(h^{(\text{early})}_j\big) + 0.20\,\mathrm{LN}(e_j)$$
   (e.g., `L8 + L24 + wte` on `36L` `Qwen3-4B`; `L7 + L20 + wte` on `28L` `Qwen2.5-7B-1M`).
2. **Train-Only Per-Channel Standardization:** $\hat{h}_j = \mathrm{clip}\!\big((\tilde{h}_j - \mu_{\text{train}}) / \sigma_{\text{train}}, -6, 6\big)$, which flips rule-vs-distractor cosine similarity from `+0.831` to **`-0.239`**.
3. **Shared `TurnAttentionPool`:** A 4-query learned attention pooler maps token sequence $\hat{H}_t \in \mathbb{R}^{L \times d_{\text{llm}}}$ to turn vector $u_t \in \mathbb{R}^{d_{\text{mem}}}$.

### 3.2 Write-Side Dead-Zone Residual GRU (`512 B` / `1 KB`)
Let $M_{t-1} \in \mathbb{R}^{d_{\text{mem}}}$ (`256d = 512 B`, `512d = 1 KB` in bf16) be the persistent single-slot state and $m_{t-1} = \mathrm{LN}(M_{t-1})$. Keeping `LayerNorm` *outside* the recurrent highway preserves exact $\prod (1 - z_\tau)$ gradient flow, while a residual candidate aligns write and read spaces from step 1:
$$r_t = \sigma\!\big(W_r [u_t, m_{t-1}]\big), \qquad z_{\text{raw}} = \sigma\!\big(W_z [u_t, m_{t-1}] + s(u_t)\big)$$
$$z_t = \frac{\mathrm{ReLU}(z_{\text{raw}} - \tau_w)}{1 - \tau_w}, \qquad \tilde{M}_t = u_t + 0.5\,\tanh\!\big(W_h [u_t, r_t \odot m_{t-1}]\big)$$
$$M_t = (1 - z_t) \odot M_{t-1} + z_t \odot \tilde{M}_t$$
where $s(u_t)$ is a scalar salience MLP logit and $\tau_w = 0.05$ is the **Write Dead-Zone** (annealed $0 \to 0.05$ during steps `200–600` for smooth cold-start). On `/compact` turns, we explicitly freeze $z_t \equiv 0$, guaranteeing mathematically exact zero compaction drift.

**Why the Write Dead-Zone Is Necessary at `1M` Scale:** A continuous sigmoid ($\tau_w = 0$) with tiny distractor leakage $z_{\text{dist}} = 0.0064$ retains $(1 - 0.0064)^{100} = 0.53$ over `16` compactions (`~115` turns), masking the flaw on short benchmarks. Over a realistic `1M`-token session (`512` compactions, `3,853` noisy log turns), $(1 - 0.0064)^{3853} \approx 2 \times 10^{-11}$, erasing early rules completely. With $\tau_w = 0.05$, sub-threshold noise writes snap to **exact `0.0000`**, collapsing mean $z_{\text{dist}}$ by `25×` (`0.0064 → 0.00026`) and holding `99.0%` recall across `3,853` turns.

### 3.3 `4×128d` (`1 KB`) Residual Latent-Attention Workspace for Conditionals
For compositional conditional rules (`"Do A, UNLESS event X happened → do B"`), pooling a rule turn into a single vector blends `default=A` and `fallback=B`, and a 1-hop dot product cannot evaluate `if X: B else: A`. Keeping the **exact `1 KB` byte budget** (`4` latent tokens $\times$ `128d` = `1,024 B`, only `1.55M` parameters—`4×` fewer than `FlatGRU`), `ResLatentAttn_1KB` introduces three targeted changes:
1. **Token-Level Residual Cross-Attention Write:** $u_{\text{lat}} = u_t + 0.5\,\mathrm{CrossAttn}(\mathrm{LN}(Z_{t-1} + P_{\text{anch}}), H_t)$ so distinct latent tokens extract `default A`, `fallback B`, and `event X` directly from unpooled tokens while preserving step-1 shared-space alignment.
2. **Per-Slot Salience (`Linear(d_lat, 4)`):** Allows flat-rule slots to shut to `0.001` on non-rule turns without shutting the event slot on `cond_event` turns.
3. **Zero-Init 2-Layer Transformer Reasoning Block at Readout:** Runs once at query time over `[Z_0..Z_3, q]` (`O(1)`, `<0.1 ms`):
   $$h_q = h_{\text{base}} + \tanh(\alpha)\cdot \mathrm{Transformer}\!\big([Z_0, Z_1, Z_2, Z_3, q]\big)_{-1}$$
   Initializing $\alpha = 0$ preserves exact step-1 alignment while unlocking 2-hop conditional branch selection.

### 3.4 Two-Stage Training, `0`-LoRA Mid-Layer Injection & Read-Side Query Dead-Zone
Direct end-to-end LM cross-entropy backprop through `24–36` frozen layers attenuated GRU gate gradients (`z_dist = 0.434`). We therefore decouple into **Stage 1** (`~37–70s` balanced per-slot masked GRU warmup with intermediate compaction-boundary supervision) and **Stage 2** (`~40–104s` frozen-GRU alignment into the frozen LLM).

We ablate three Stage-2 injection placements: **(A)** `L0` soft prefix (`8` tokens) + `r=16` LoRA; **(B)** **Zero-LoRA Mid-Layer Gated Cross-Attention** hooked at 3 mid/upper layers (`L16/24/30` on `36L` `Qwen3-4B`; `L14/20/24` on `28L` `Qwen2.5-7B-1M`), leaving `100%` of base weights and early layers/MoE routers untouched; and **(C)** **Zero-LoRA Top-Layer Direct KV Memory** (`L24..35`).

To prevent **read-side capability hijacking** on unrelated prompts when active memory stays loaded in `L14/20/24`, we equip each cross-attention hook with a **per-token Query Read Dead-Zone Gate**:
$$g_{\text{read}}(h) = \frac{\mathrm{ReLU}\!\big(\sigma(w_g^\top \mathrm{LN}(h) + b_g) - \tau_r\big)}{1 - \tau_r}, \qquad h \leftarrow h + \big(g_{\text{read}}(h)\cdot \tanh(\alpha)\big)\odot \mathrm{CrossAttn}(\mathrm{LN}(h), M_{\text{toks}})$$
with $\tau_r = 0.10$ at inference. On `35%` of Stage-2 steps, we feed generic non-memory chat/coding/explanation prompts (`0%` overlap with `GSM8K` test) with active memory $M_T$ loaded and minimize:
$$\mathcal{L}_{\text{preserve}} = \mathrm{KL}\!\big(p_{\text{mem}} \,\|\, p_{\text{base}}\big) + 0.5\,\mathbb{E}[g_{\text{read}}(h)]$$

---

## 4. Experimental Setup

All experiments run on a single `32 GB` RTX 5090 (CUDA 12.8/13.5, PyTorch 2.9.1, `transformers` 5.20.2, `siphon` 0.3.1).

- **Attached & Trained End-to-End (100% Frozen Backbones):** `v33_460m` (`458M`, `24L/1280d`), `Qwen/Qwen3-4B-Instruct-2507` (`4B`, `36L/2560d`, `256k` native), and `Qwen/Qwen2.5-7B-Instruct-1M` (`7.6B`, `28L/3584d`, `1,010,000` native).
- **Unmodified `1M` Inference Baselines (via `siphon`):** `Muse-Glimmer-1.5-30B-NVFP4` (`30B`, `52L` hybrid sliding `2048` + global, `1M` VRAM `Nvfp4` KV in `3.73 GiB`), `Qwen4-35B-A3B` (`35B-A3B`, `30` GDN + `10` QSA, `1M` `nvfp4-host`), and `NemoChonk-Nano-95B-A7B` (`95B-A7B`, `72L` DSA `topk=2048`, `512K` VRAM / `1M` UVA `Nvfp4` KV).
- **Strict Zero-Leakage Protocol:** Training uses ONLY short `2–3`-compaction episodes (`~21–25` turns, template set A); evaluation uses **100% unseen paraphrases (set B)**, **unseen realistic coding/diff/stack-trace/JSON log distractors**, **unseen pragmatic decoys** (ephemeral 1-turn exceptions, explicitly rejected suggestions, counterfactual remarks), **chained triple overrides (`A → B → C`)**, and **zero prior history tokens** in the prompt. Zero-shot open-vocab splits use `100%` never-seen test entities (`rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`). General-capability non-regression is measured on `40` real `openai/gsm8k` test problems (`greedy`, `max_new_tokens=256`).

---

## 5. Results

![Scaling and Bandwidth Pareto](figure2_scaling_and_pareto.svg)

### 5.1 Seven-Architecture Compaction Benchmark (`v33_460m`, Phase 21B & 21C)

| Architecture (`v33_460m`, `458M`) | State | **4C (`29t`)** | **8C (`59t`, `2.8×`)** | **16C (`107t`, `5.2×`)** | **0-Shot (`4C`)** | Distractor `z` |
|---|---:|---:|---:|---:|---:|---:|
| `1_no_memory` (Hard `/compact`) | `0 B` | `22.6%` | `24.6%` | `24.1%` | `24.0%` | — |
| `2_conpact_lossy_17pct` | `4+2t` | `29.0%` | `26.2%` | `24.4%` | `25.8%` | — |
| `3_rmt_transformer_k4` (*RMT*) | `2 KB` | `22.3%` | `24.8%` | `24.2%` | `23.6%` | — |
| `4_titans_ttt_fastweight` (*Titans*) | `8 KB` | `29.8%` | `27.9%` | `27.3%` | `27.7%` | `0.000` *(trap-only)* |
| `5_gmemllm_gru_k8` (*G-MemLLM*) | `4 KB` | `83.2%` | `79.3%` | `77.4%` | `44.8%` | `0.0770` |
| **`6_ours_gru_k1` (Ours `K=1`) 🏆** | **`512 B`** | **`98.8%`** | **`99.1%`** | **`96.9%`** | **`46.3%`** | **`0.0094`** |
| `7_ours_surprise_gru_k2` | `1 KB` | `61.8%` | `57.6%` | `60.0%` | `35.2%` | `0.0041` |

End-to-end `v33_460m` free-form greedy generation (`8` soft prefix tokens, `0` history tokens) jumps from `22.7% / 25.0% / 26.0%` to **`76.7% / 76.7% / 77.0%`** (`90–95%` trap generation, `distractor z = 0.0009`, `compact z = 0.0004`).

### 5.2 Write-Tap, Open-Vocab `1,000+` Scaling, & Zero-LoRA Placement (`Qwen3-4B`, Phase 23A)

| Experiment (`Qwen3-4B-Instruct-2507`, `256k` Native) | Base Modified? | State | **4C** | **8C** | **16C (`107t`)** | **0-Shot (`4C / 8C`)** | **TTFT / VRAM** |
|---|---|---:|---:|---:|---:|---:|---:|
| Write-Tap `L8` (Early Lexical, `20` train ent.) | Frozen | `512 B` | `91.3%` | `90.6%` | `89.6%` | `40.2%` / — | `<1 ms` |
| Write-Tap `L24` (Late Semantic, `20` train ent.) | Frozen | `512 B` | `95.1%` | `92.2%` | `88.1%` | `44.8%` / — | `<1 ms` |
| **Dual Tap `L8 + L24 + wte` (`20` train ent.)** | Frozen | **`512 B`** | **`99.3%`** | **`98.5%`** | **`95.0%`** | **`51.7%`** / — | `<1 ms` |
| Open-Vocab `1,000+` Train Entities (`512 B`) | Frozen | `512 B` | — | — | — | `64.3%` / `59.8%` | `<1 ms` |
| **Open-Vocab `1,000+` Train Entities (`1 KB`) 🏆** | Frozen | **`1 KB`** | — | — | — | **`72.2%` / `71.6%`** *(Trap **`94.5%`**)* | `<1 ms` |
| Placement A: `L0` Soft Prefix + `r=16` LoRA (`87s`) | Yes (`LoRA`) | `512 B` | `87.6%` | `88.0%` | `86.8%` | — (`100%` trap) | `13.1 ms` / `8.34 GB` |
| **Placement B: Mid XAttn (`L16/24/30`, `43s`) 🏆** | **NO (`0` LoRA)** | **`512 B`** | **`86.0%`** | **`84.8%`** | **`87.2%`** | — (**`100%`** trap) | **`11.1 ms` / `8.37 GB`** |
| **Placement C: Top KV Mem (`L24..35`, `40s`)** | **NO (`0` LoRA)** | **`512 B`** | `85.6%` | `86.0%` | `83.6%` | — (**`100%`** trap) | `11.3 ms` / `8.60 GB` |

On the same `Qwen3-4B` checkpoint, native raw `64k` takes `23.1 s` (`91.7%`, `18.0 GB` VRAM), `128k` OOMs, and native live `/compact` collapses to **`13.3%` (`4C`) / `6.7%` (`8C`)**.

### 5.3 Multi-Rule Bandwidth Law, Pragmatic Traps, & `1 KB` Conditional Recovery (`Qwen3-4B`, Phases 24A & 24C)

- **Dual Write-Tap Pragmatic Trap Test (`N = 8` concurrent rules + unseen ephemeral/negated/counterfactual decoys, `1 KB`):** `early_only (L8)` collapses (`26.2%`, `z_dist = 1.000`) and `late_only (L28)` loses lexical grounding (`25.1%`). `naive_dual (L8+L24+wte)` achieves **`74.8%` overall at `4C`** (`95.5%` retention, `82.8%` permanent override, **`95.5%` unseen pragmatic-trap resistance**, `73.0%` at `16C`) with unsupervised gate shutdown **`z = 0.000` (negated), `0.001` (hypothetical), `0.002` (distractor), `0.032` (ephemeral)** vs `0.320` on binding rules.
- **Bandwidth Pareto Sweep (`256 B → 4 KB`, `N = 4, 8, 12` simultaneous rules):** **`1 KB` (`512d`, `85–128 B/rule`)** is optimal across all three rule counts (`N=4: 70.2% / 73.2% @ 8C`, `N=8: 74.8%`, `N=12: 70.2%` with `88.2%` ret and `86.8%` trapR). Below `~64 B/rule`, overrides collapse first (`12–22%`) while retention remains `~90%`; above `2 KB`, over-parameterization degrades generalization.
- **Conditional `"Do A, UNLESS X happened → do B"` Recovery (`N = 8`, `0` History Tokens):**

| Architecture (`N = 8` concurrent rules + 2 conditionals) | State | Params | **`4C` COND** | **`8C` COND** | **`16C` COND (`107t`)** | Learned Gate `z` (`rule / condR / condE / eph / dist`) |
|---|---:|---:|---:|---:|---:|---|
| `FlatGRU_1KB` (`1×512d`, no FactQA) | `1 KB` | `5.91M` | `28.3%` | `23.3%` | `23.8%` | `0.277 / 0.001 / 0.001 / 0.001 / 0.001` |
| `BilinearGRU_1KB + FactQA` (`1×512d`) | `1 KB` | `12.21M` | `34.2%` | `34.0%` | `35.0%` | `0.224 / 0.334 / 0.090 / 0.001 / 0.002` |
| `ResLatentAttn_1KB` (`4×128d`, **zero FactQA**) | `1 KB` | `1.55M` | `47.7%` | `50.8%` | `47.8%` | `0.488 / 0.384 / 0.030 / 0.028 / 0.011` |
| **`ResLatentAttn_1KB + FactQA` (`4×128d`) 🏆** | **`1 KB`** | **`1.55M`** | **`69.2%`** | **`69.6%`** | **`70.2%`** | **`0.398 / 0.355 / 0.153 / 0.013 / 0.044`** |
| `ResLatentAttn_2KB + FactQA` (`8×128d`) | `2 KB` | `1.55M` | `56.2%` | `58.3%` | `49.0%` | `0.381 / 0.560 / 0.394 / 0.029 / 0.014` |

### 5.4 Extreme `512C (~1M Token)` Attachment & `GSM8K` Non-Regression (`Qwen2.5-7B-Instruct-1M`, Phases 25 & 25B)

| `Qwen/Qwen2.5-7B-Instruct-1M` Mode (Exact Same `7.6B` Model) | Horizon / Context | **Overall** | Ret | Ovr | Triple-Ovr (`A→B→C`) | TrapR | FailTrap | **TTFT** | **`GSM8K` (`40`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Raw Uncompacted `4k / 32k / 64k` | `4k–64k` | `91.7 / 87.5 / 91.7%` | `75–88%` | `100%` | `75–100%` | `100%` | `100%` | `0.27 → 16.4 s` | `67.5%` |
| **Native Raw Uncompacted `128k`** (`27.36 GB`) | **`128k`** | **`75.0%`** | `75.0%` | **`50.0%`** | **`50.0%`** | `100%` | `100%` | **`56.58 s`** | `67.5%` |
| **Native Live `/compact` `4C` / `16C`** | `4C` / `16C` | `37.5%` / **`19.4%`** | `38/8%` | `13/50%` | `75/17%` | `38/33%` | `25/0%` | `52.2 ms` | `67.5%` |
| Continuous Sigmoid `512 B` Probe (`τ_w = 0.00`) | `16C` → **`512C (~1M)`** | `98.6%` → **`23.4%`** | `15.6%` | `34.4%` | `34.4%` | `15.6%` | `25.0%` | `<1 ms` | — |
| **Dead-Zone Sparse `512 B` Probe (`τ_w = 0.05`) 🏆** | `4C` → **`512C (~1M)`** | `98.3%` → **`99.0%`** | **`100%`** | **`96.9%`** | **`96.9%`** | **`100%`** | **`100%`** | `<1 ms` | — |
| `0`-LoRA Mid-Layer XAttn (Static Gate, `L14/20/24`) | `16C` / **`512C (~1M)`** | `88.7%` / **`86.0%`** | `94/80%` | `88/88%` | `84/88%` | `92/96%` | `80/84%` | `12.8 ms` | **`2.5%`** *(hijack!)* |
| **`0`-LoRA Dual Dead-Zone (Query Gate + KL) 🏆** | `4C / 16C` / **`512C (~1M)`** | `86.0 / 86.7` / **`85.3%`** | **`90.0%`** | **`80.0%`** | **`88.0%`** | **`92.0%`** | `72.0%` | **`13.1 ms`** | **`67.5%` (`g=0.00000`!)** |

### 5.5 Unmodified `30B–95B` Native `1M` Siphon Baselines (Phase 24B)

| Unmodified Native Siphon Model (`32 GB` RTX 5090) | Mode / Horizon | **Overall** | Ret | Ovr | TrapR | FTrap | **Cond** | **Cold / Query TTFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`** (`1M` `nvfp4-host`) | Raw `124k` / `511k` / **`943k`** | `100 / 100 / 100%` | `100%` | `100%` | `100%` | `100%` | `100%` | `5.3s / 74.4s` / **`180.3 s`** |
| **`Qwen4-35B-A3B`** (`128t` tight sum) | Live `/compact 4C` / **`8C`** | `66.0%` / **`44.0%`** | `70/50%` | `65/40%` | — | `60/40%` | — | `32.2 ms` |
| **`Qwen4-35B-A3B`** (`222t` generous sum) | Live `/compact 512k / 1M` | `92.9%` / `92.9%` | `100%` | `100%` | `100%` | `100%` | **`50.0%`** | `36.2 ms` (`2.48s`/cmp) |
| **`NemoChonk-Nano-95B-A7B`** (`95B` DSA MoE) | Raw `13k` (`512K` VRAM KV) | `100.0%` | `100%` | `100%` | `100%` | `100%` | `100%` | `16.87 s` (`785 tok/s`) |
| **`NemoChonk-Nano-95B-A7B`** (`226t` sum) | Live `/compact 4C` / **`8C`** | `64.3%` / **`42.9%`** | `100/50%` | **`0/25%`** | `100%` | `100/50%` | **`50/0%`** | `388 ms` (`3.74s`/cmp) |
| **`Muse-Glimmer-1.5-30B`** (`30B` Hybrid) | Raw `13k` (`64k`: **`168.9 s`**) | `100.0%` | `100%` | `100%` | `100%` | `100%` | `100%` | `15.49 s` (`854 tok/s`) |
| **`Muse-Glimmer-1.5-30B`** (`248t` sum) | Live `/compact 4C` / **`8C`** | `64.3%` / **`71.4%`** | `100%` | **`0/25%`** | `100%` | `100%` | **`50/50%`** | `309 ms` (`2.74s`/cmp) |

---

## 6. Discussion & Practical Deployment Recipe

1. **The Dual Dead-Zone Principle:** Continuous sigmoid gating leaks small activations ($\epsilon \sim 10^{-3}$–$10^{-1}$) on every irrelevant step. Over `3,853` turns (`~1M` tokens), write leakage destroys state (`23.4%`); on unrelated reasoning prompts, read leakage hijacks outputs (`GSM8K: 67.5% → 2.5%`). Symmetric dead-zone thresholds on **both** write ($\tau_w = 0.05$) and query read ($\tau_r = 0.10$ + KL preservation) achieve exact silence when memory is irrelevant (`z_dist = 0.00026`, `g_read = 0.00000`) and full bandwidth when it is (`99.0%` probe, `85.3%` free-gen at `512C`, `67.5%` bit-identical `GSM8K`).
2. **Why `K=1` & `4×128d` Beat `K=8`:** Content-addressed multi-slot banks (`K=8`) suffer routing drift across unseen paraphrases and long horizons. For flat rules and overrides, a single dimension-wise gated vector (`512 B–1 KB`) acts as `256–512` un-routed micro-slots; for compositional conditionals, `4×128d` (`1 KB`) provides just enough distinct registers (`default`, `fallback`, `event`, `flat policies`) without `K=8` drift.
3. **Production Architecture:** Combine an auditable *ConPACT* text constraint register for critical hard safety policies with a compaction-frozen `512 B–1 KB` **Dual Dead-Zone GRU / `4×128d` Latent-Attention sidecar** injected via `0`-LoRA Mid-Layer Cross-Attention (or Top-Layer Direct KV Memory for KV-splicing engines such as `siphon` / `TurboRAG`).

---

## 7. Limitations & Future Work

1. **Unconstrained Real-World Agent Traces:** Open-vocab zero-shot (`72.2%`, `94.5%` unseen trap), `1 KB` conditionals (`70.2%` at `16C`), and `512C / ~1M`-token Dual Dead-Zone gating (`85.3%` free-gen, `67.5%` `GSM8K`) were evaluated on structured multi-rule + realistic noisy coding-log benchmarks. Extending training and evaluation to unconstrained multi-hour `SWE-bench` and `OSWorld` agent trajectories is the primary next step.
2. **Direct Attachment on `30B–95B` Sparse MoEs:** Our `0`-LoRA sidecar was directly attached and trained end-to-end across a `16.6×` scale span (`458M → 4B → 7.6B`), whereas `30B–95B` models (`Muse-30B`, `Qwen4-35B-A3B`, `NemoChonk-95B-A7B`) were evaluated as unmodified `siphon` inference baselines because `modelopt` NVFP4 checkpoints lack native PyTorch autograd support on a single `32 GB` GPU. Notably, because our `0`-LoRA Mid-Layer Cross-Attention leaves `100%` of base weights and MoE routers frozen (and outperforms `L0` LoRA), attaching it to `30B–95B` MoEs in future work requires only a lightweight runtime mid-layer hook (or quantized-backbone forward pass on a `≥80 GB` / `128 GB` unified-memory node), not base-weight LoRA fine-tuning.
3. **Combined Hybrid Bank End-to-End:** Wiring a joint `1 KB` hybrid bank (`512 B` Dead-Zone Flat GRU + `512 B` `4×64d` Latent-Attention conditional module) end-to-end into `Qwen2.5-7B-1M` free-form generation remains straightforward follow-up engineering.

---

## References

- Alayrac, J.-B. et al. (2022). *Flamingo: a Visual Language Model for Few-Shot Learning.* NeurIPS.
- Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time.* Google Research.
- Bulatov, A., Kuratov, Y., & Burtsev, M. (2022). *Recurrent Memory Transformer.* NeurIPS.
- Fu, Y. et al. (2026). *LatentMem: Customizing Latent Memory for Multi-Agent Systems.* `arXiv:2602.03036`.
- Sheng, J. et al. (2026). *When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning (GRU-Mem).* `arXiv:2602.10560`.
- Wang, L. et al. (2026). *Lost in Context Compaction: When LLM Systems Drop Side Constraints (ConPACT).* `arXiv:2608.11242`.
- Xu, Z. (2026). *G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models.* `arXiv:2602.00015`.
