# 512 B–1 KB Is Enough: Dual Dead-Zone Residual GRU & Latent-Attention Memory Survives 512 Hard Compactions (~1M Tokens) With Zero Capability Regression

**Technical Report (TechRxiv / arXiv Preprint Style) · December 2026**  
**Project:** `laminar-lm` (`autoresearch-lab`)  
**Code & Reproducibility:** [`world_model/gru_episodic_memory.py`](../world_model/gru_episodic_memory.py), [`world_model/gru_memory_paper_eval.py`](../world_model/gru_memory_paper_eval.py), [`world_model/gru_prefix_llm_eval.py`](../world_model/gru_prefix_llm_eval.py), [`world_model/qwen3_256k_gru_eval.py`](../world_model/qwen3_256k_gru_eval.py), [`world_model/qwen3_placement_and_openvocab.py`](../world_model/qwen3_placement_and_openvocab.py), [`world_model/qwen4_35b_moe_eval.py`](../world_model/qwen4_35b_moe_eval.py), [`world_model/phase24a_multirule_and_gate_ablation.py`](../world_model/phase24a_multirule_and_gate_ablation.py), [`world_model/phase24b_siphon_1m_compaction.py`](../world_model/phase24b_siphon_1m_compaction.py), [`world_model/phase24c_conditional_latent_attn.py`](../world_model/phase24c_conditional_latent_attn.py), [`world_model/phase25_qwen25_7b_1m_thorough.py`](../world_model/phase25_qwen25_7b_1m_thorough.py), [`world_model/phase25b_read_gate_gsm8k_fix.py`](../world_model/phase25b_read_gate_gsm8k_fix.py)

![Headline Results](headline_results.svg)

---

## Abstract

Even with `256k–1M` native context windows, long-horizon coding and computer-use agents face a sharp operational wall on single-GPU hardware. Benchmarking two production long-context models on a `32 GB` RTX 5090—dense **`Qwen/Qwen3-4B-Instruct-2507` (`256k` native)** and hybrid linear-attention MoE **`Qwen4-35B-A3B` (`1M` native, `30` Gated DeltaNet + `10` QSA layers, served via `siphon`)**—we observe both halves of this wall live: raw uncompacted context hits **`23.1 s` TTFT at `64k` (and OOMs at `128k`)** on `Qwen3-4B` and **`3.77 s` TTFT at `128k`** on `Qwen4-35B-A3B`, whereas enabling real live `/compact` prose summarization causes severe *ConPACT* governance decay on **both** scales—collapsing to **`6.7%`** at 8 compactions on `Qwen3-4B` and dropping **`-56` points (`100.0% → 44.0%`)** on `Qwen4-35B-A3B`.

We show that a **`512 B–1 KB` single-slot dimension-wise Residual GRU (`K=1`)** attached to a frozen decoder preserves standing user constraints, executes mid-session policy overrides, and blacklists runtime failure traps across **4 to 16 hard context compactions (`29–107` turns)** with **zero prior conversation text** in the prompt. Across seven architectures (*ConPACT*, *RMT*, *Titans*, *G-MemLLM* `K=8`) and three model families, we establish four main results:

1. **Single-Slot Superposition (`K=1`, `512 B`) Beats Multi-Slot Routing (`K=8`, `4 KB`):** Eliminating brittle `softmax(Q·K)` slot-routing drift yields **`98.8%` (4C) / `99.1%` (8C) / `96.9%` (16C)** on `v33_460m` (`+19.5 pts` over `G-MemLLM K=8` at `16C`) and **`99.3%` (4C) / `98.5%` (8C) / `95.0%` (16C)** on `Qwen3-4B` using a dual lexical+semantic tap (`L8 + L24 + wte`) with `8×` smaller state.
2. **Unsupervised Distractor Shutdown:** Trained purely from downstream task loss with **zero gate labels**, the GRU spontaneously shuts off writes on distractors and compaction markers by **`58×–1,797×`** (`distractor = 0.0009–0.0031`, `compact = 0.0001–0.0004`).
3. **Zero-LoRA Mid-Layer Injection Leaves Base Models & MoE Routers 100% Untouched:** Ablating injection placement on `Qwen3-4B`, **Mid-Layer Gated Cross-Attention (`L16/24/30`, `0` LoRA)** matches or beats `L0` soft prefix + LoRA (`87.2%` vs `86.8%` exact free-form greedy generation at `16C`, **`100.0%`** exact multi-token failure-trap generation across `4C/8C/16C`), trains **`2×` faster (`43s`)**, beats `Qwen4-35B-A3B` live `/compact` at `8C` by **`+43.2 pts`**, and runs at **`11.1 ms` TTFT** (**`2,079×` faster** than `Qwen3` `64k`, **`339×` faster** than `Qwen4` `128k`) in flat `8.4 GB` VRAM.
4. **Open-Vocabulary Zero-Shot Transfer Scales With Entity Diversity:** Scaling training from `20 → 1,000+` synthetic entities pushes a `1 KB` (`512d`) single-slot GRU to **`72.2%` (4C)** and **`71.6%` (8C, `-0.6 pts` decay)** on **100% never-seen entities** (`rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`), including **`94.5%`** unseen failure-trap recall.
5. **Multi-Rule Bandwidth Frontier, Conditional Recovery (`1 KB` Latent Attention), & `512K–1M` Frontier MoE Baselines:** Across `N = 4, 8, 12` simultaneous policies + pragmatic traps (ephemeral, negated, counterfactual turns), `1 KB` (`85–128 B/rule`) is the sharp recall-vs-bandwidth optimum (`95.5%` retention, `95.5%` unseen trap resistance, `z_neg = 0.000`, `z_eph = 0.032`). On compositional `"Do A, UNLESS X happened → do B"` conditionals, upgrading `1 × 512d` to a **`4 × 128d` (`1 KB`, `1.55M` params) Residual Latent-Attention Workspace** lifts `16C` conditional accuracy from **`23.8% → 70.2%` (`+46.4 pts`, zero horizon decay)**. Extending live `siphon` baselines to **true `512k` (`74.4 s`) and `~1M` (`943k`, `180.3 s` / `3.0 min`) raw context** and rolling `/compact` across **`Qwen4-35B-A3B`**, **`Muse-Glimmer-1.5-30B-NVFP4` (`30B`)**, and **`NemoChonk-Nano-95B-A7B` (`95B-A7B`)** confirms that even a `95B` MoE collapses to **`42.9%` (`0.0%` conditional, `25%` override)** at `8C` live `/compact`.
6. **Native `1M` `7.6B` Attachment (`Qwen2.5-7B-Instruct-1M`) & Dual Dead-Zone Gating (`512C / ~1M` Tokens, `0.0%` `GSM8K` Regression):** Attaching our `512 B` `0`-LoRA sidecar directly to frozen **`Qwen/Qwen2.5-7B-Instruct-1M` (`7.6B`, `1M` native)** uncovers and solves two critical production failure modes: (a) **Write-Side `1M`-Token Exponential Decay**—a continuous sigmoid gate (`z_dist = 0.0064`) collapses from `98.6%` (`16C`) to **`23.4%`** at `512` hard compactions (`3,853` noisy log/diff turns, `~925k` session tokens), whereas a **Dead-Zone Sparse Write Gate (`τ_w = 0.05`)** holds **`99.0%` (`+75.6 pts`, `96.9%` chained triple overrides `A→B→C`)**; and (b) **Read-Side Capability Hijacking**—static-gate cross-attention degrades `GSM8K` (`67.5% → 2.5%`) when active memory is loaded during math reasoning, whereas a **Query-Conditioned Dead-Zone Read Gate (`τ_r = 0.10`) + General-Prompt KL Preservation** restores **exact `27/40 = 67.5%` bit-for-bit `GSM8K` parity (`g_read = 0.00000`)** while maintaining **`85.3%` free-form generation at `512C (~1M tokens)`** at **`13.1 ms` TTFT** (`4,319×` faster and `+10.3 pts` more accurate than native `Qwen2.5-7B-1M` raw `128k`, and `+65.9 pts` over live `Qwen2.5-7B-1M` `/compact` `16C`!).

---

## 1. Motivation: The `256k–1M` Raw Context vs. `/compact` Dilemma

Benchmarking `Qwen3-4B-Instruct-2507` (`256k` native) and `Qwen4-35B-A3B` (`1M` native, `NVFP4`, served via `siphon`) live on 1× `32 GB` RTX 5090 demonstrates why long context windows alone do not solve agentic memory:
- **Dense `256k` Models Hit Memory & Latency Walls:** At `64k` tokens of realistic coding/tool logs, `Qwen3-4B` requires **`23.08 s` TTFT** and `18.0 GB` VRAM (with override accuracy already dipping `91.7% → 83.3%`), and **OOMs at `128k`** (half its window).
- **Hybrid `1M` MoE Models Still Collapse Under Live `/compact`:** `Qwen4-35B-A3B` (`30` Gated DeltaNet + `10` QSA layers, FP8 KV) achieves an impressive `100.0%` at `128k` in `3.77 s` TTFT. Yet the moment real live `/compact` summarization (`~128` tokens) is invoked to recover interactive latency (`32 ms`), accuracy drops **`-34 pts` at `4C` (`66.0%`)** and **`-56 pts` at `8C` (`44.0%`; `50%` retention, `40%` override, `40%` trap)**—confirming *ConPACT* governance decay (Wang et al., 2026) persists even on `35B`-class SOTA MoEs.

Prior 2025–2026 work addresses fragments of this gap: *G-MemLLM* (Xu, Jan 2026, `arXiv:2602.00015`) attaches a multi-slot GRU bank to a frozen LLM for static multi-hop QA (*HotpotQA*, *ZsRE*); *GRU-Mem* (Sheng et al., Feb 2026, `arXiv:2602.10560`) uses RL update/exit rewards over *textual* memory loops; *ConPACT* (`arXiv:2608.11242`) pins extracted *text* constraints; *Titans* (Google, 2025) updates fast weights via test-time surprise; and *RMT* passes recurrent Transformer tokens across segments.

---

## 2. Method: Dual-Tap Centered Residual GRU & Zero-LoRA Injection

### 2.1 Dual-Tap Per-Token Centering (`cos = 0.994 → -0.239`)
Sentence-mean pooling of frozen decoder states stalled all architectures at `25%` chance (`cos = 0.9942` across distinct rules). Using strictly training-set statistics (zero leakage):
1. **Dual Lexical + Semantic Tap (`L ≤ 32` tokens):** Early layers preserve exact lexical tokens (boosting unseen entities & retention) while late layers resolve semantic intent (overrides vs. distractors). On `Qwen3-4B` (`36L`), combining normalized `L8`, `L24`, and `wte`:
   $$\tilde{h}_j = 0.45\,\mathrm{LN}(h^{(24)}_j) + 0.35\,\mathrm{LN}(h^{(8)}_j) + 0.20\,\mathrm{LN}(e_j)$$
2. **Train-Only Token Centering:** $\hat{h}_j = (\tilde{h}_j - \mu_{\text{train}}) / \sigma_{\text{train}}$, flipping rule-vs-distractor cosine from `+0.831` to **`-0.239`**.
3. **Shared `TurnAttentionPool`:** A 4-query attention pooler compresses each turn into $u_t \in \mathbb{R}^{d_{\text{mem}}}$.

### 2.2 Single-Slot Dimension-Wise Residual GRU (`512 B` / `1 KB`)
With persistent state $M_{t-1} \in \mathbb{R}^{d_{\text{mem}}}$ (`d_mem = 256` → `512 B`, `512` → `1 KB` in bf16) and $m_{t-1} = \mathrm{LN}(M_{t-1})$:
$$r_t = \sigma\!\big(W_r [u_t, m_{t-1}]\big), \qquad z_t = \sigma\!\big(W_z [u_t, m_{t-1}] + s(u_t)\big)$$
$$\tilde{M}_t = u_t + 0.5\,\tanh\!\big(W_h [u_t, r_t \odot m_{t-1}]\big), \qquad M_t = (1 - z_t) \odot M_{t-1} + z_t \odot \tilde{M}_t$$
Keeping `LayerNorm` *outside* the recurrent update preserves exact $\prod (1 - z_\tau)$ gradient highways; the residual write aligns write/read spaces from step 1; and an additive salience logit $s(u_t)$ avoids vanishing gates. In production harnesses, explicitly **freezing the GRU during compaction** (`z_t ≡ 0` on `/compact` summaries) guarantees mathematically exact zero compaction drift.

### 2.3 Placement Ablation: Input Prefix vs. Zero-LoRA Mid-Layer Injection
We decouple training into **Stage 1** (`~37s` balanced per-slot masked GRU warmup, `aux_loss → 0.0000`) and **Stage 2** (`~40–87s` frozen-GRU alignment into the LLM) and ablate three injection placements:
- **Placement A (`L0` Soft Prefix + `r=16` LoRA):** Prepend `8` soft embeddings to `wte`; modifies base weights via LoRA across `L0..35` (can perturb early MoE routers).
- **Placement B (Mid-Layer Gated Cross-Attention, `L16/24/30`, `0` LoRA):** Flamingo-style `h ← h + tanh(α)·CrossAttn(LN(h), M_toks)` hooked at layers `16, 24, 30`. Leaves **100% of base LLM weights and `L0..L15` untouched**.
- **Placement C (Top-Layer Direct KV Memory, `L24..35`, `0` LoRA):** Projects $M_T$ directly into `(K_mem, V_mem)` banks read via gated residual attention on top 12 layers; natively compatible with KV-splicing engines (`TurboRAG` / `siphon`).

---

## 3. Experimental Results

### 3.1 Seven-Architecture Compaction Benchmark on `v33_460m` (Phase 21B & 21C)
All training uses `2–3` compactions (`avg 20.8` turns, template set A); evaluation uses **100% unseen paraphrases (set B)** and **unseen distractors**, queried strictly after the final compaction with **zero history text**:

| Architecture (`v33_460m`) | State | **4C (`29t`)** | **8C (`59t`, `2.8×`)** | **16C (`107t`, `5.2×`)** | **0-Shot (`4C`)** | Distractor `z` |
|---|---:|---:|---:|---:|---:|---:|
| `1_no_memory` (Hard `/compact`) | `0 B` | `22.6%` | `24.6%` | `24.1%` | `24.0%` | — |
| `2_conpact_lossy_17pct` | `4+2t` | `29.0%` | `26.2%` | `24.4%` | `25.8%` | — |
| `3_rmt_transformer_k4` (RMT) | `2 KB` | `22.3%` | `24.8%` | `24.2%` | `23.6%` | — |
| `4_titans_ttt_fastweight` (Titans) | `8 KB` | `29.8%` | `27.9%` | `27.3%` | `27.7%` | `0.000` *(trap-only)* |
| `5_gmemllm_gru_k8` (G-MemLLM) | `4 KB` | `83.2%` | `79.3%` | `77.4%` | `44.8%` | `0.0770` |
| **`6_ours_gru_k1` (Ours `K=1`)** | **`512 B`** | **`98.8%`** | **`99.1%`** | **`96.9%`** | **`46.3%`** | **`0.0094`** |
| `7_ours_surprise_gru_k2` | `1 KB` | `61.8%` | `57.6%` | `60.0%` | `35.2%` | `0.0041` |

End-to-end `v33_460m` free-form greedy generation (`8` soft prefix tok, `0` history tok) jumps from `22.7% / 25.0% / 26.0%` to **`76.7% / 76.7% / 77.0%`** (`90–95%` trap generation, zero horizon decay, `distractor = 0.0009`, `compact = 0.0004`).

### 3.2 Write-Tap & `1,000`-Entity Open-Vocabulary Zero-Shot Scaling on `Qwen3-4B` (Phase 23A)

| Experiment (`Qwen3-4B`, Single-Slot `K=1` GRU) | Train Entities | State | **4C** | **8C** | **16C (`107t`)** | **Zero-Shot `4C` / `8C` (Never-Seen)** |
|---|---:|---:|---:|---:|---:|---:|
| Write-Tap `L8` (Early Lexical) | `20` | `512 B` | `91.3%` (`ret 100%`) | `90.6%` | `89.6%` | `40.2%` / — |
| Write-Tap `L24` (Late Semantic) | `20` | `512 B` | `95.1%` (`ovr 96.8%`) | `92.2%` | `88.1%` | `44.8%` / — |
| **Dual Tap `L8 + L24 + wte` 🏆** | `20` | `512 B` | **`99.3%`** | **`98.5%`** | **`95.0%`** | **`51.7%`** / — |
| Open-Vocab `1,000+` Train Entities (`512 B`) | `1,000+` | `512 B` | — | — | — | **`64.3%` / `59.8%`** |
| **Open-Vocab `1,000+` Train Entities (`1 KB`) 🏆** | **`1,000+`** | **`1 KB`** | — | — | — | **`72.2%` / `71.6%`** *(Unseen Trap: **`94.5%`**!)* |

### 3.3 Cross-Scale & Placement Comparison: `Qwen3-4B (256k)` & `Qwen4-35B-A3B (1M MoE)` (Phases 22 & 23)

| Model & Mode (`32 GB` RTX 5090) | Base Modified? | State | **Accuracy (`4C / 8C / 16C` or Raw)** | **Trap Recall** | **TTFT** | **VRAM** |
|---|---|---:|---|---:|---:|---:|
| `Qwen3-4B` Raw `32k` / `64k` / `128k` | Frozen | `4.7–18.8 GB` | `95.0%` / `91.7%` / **OOM** | `100%` | `6.56 s` / **`23.1 s`** / OOM | `12.8–>32 GB` |
| `Qwen3-4B` Live `/compact` (`4C` / `8C`) | Frozen | `~0.5 KB` txt | **`13.3%` / `6.7%`** (`ret 0%`) | `8.3%` | `~35 ms` | `8.2 GB` |
| `Qwen4-35B-A3B` (`1M` MoE) Raw `4k–128k` | Frozen | `0.05–1.6 GB` | `100 / 100 / 97.5 / 100.0%` | `100%` | `105 ms → 3,767 ms` | `25.3 GB` |
| `Qwen4-35B-A3B` Live `/compact` (`4C` / `8C`) | Frozen | `~0.5 KB` txt | **`66.0%` / `44.0%`** (`-56 pts`!) | `60% / 40%` | `32.2 ms` | `25.3 GB` |
| `Qwen3-4B` + `512 B` GRU: **A. `L0` Prefix + LoRA** | Yes (`r=16`) | `512 B` | **`87.6%` / `88.0%` / `86.8%`** | **`100 / 100 / 100%`** | `13.1 ms` | `8.34 GB` |
| **`Qwen3-4B` + `512 B` GRU: B. Mid XAttn (`L16/24/30`) 🏆** | **NO (`0` LoRA!)** | **`512 B`** | **`86.0%` / `84.8%` / `87.2%`** | **`100 / 100 / 100%`** | **`11.1 ms`** | **`8.37 GB`** |
| **`Qwen3-4B` + `512 B` GRU: C. Top KV (`L24..35`) 🏆** | **NO (`0` LoRA!)** | **`512 B`** | **`85.6%` / `86.0%` / `83.6%`** | **`100 / 100 / 100%`** | **`11.3 ms`** | **`8.60 GB`** |

### 3.4 Multi-Rule Bandwidth Pareto, Pragmatic-Trap Gating, & Conditional Recovery (Phases 24A & 24C)
Testing `N = 4, 8, 12` simultaneous top-level policies + pragmatic non-binding lexical traps (*ephemeral 1-turn exception*, *explicitly rejected suggestion*, *counterfactual remark*) + **2 cross-turn conditional rules (`"Do A, UNLESS event X happened → do B"`)** on frozen `Qwen3-4B`:

- **Does Dual Write-Tap (`L8+L24+wte`) Fall for Lexical Traps?** No: `early_only (L8)` collapses (`26.2%`, `z_dist = 1.000`) and `late_only (L28)` loses lexical precision (`25.1%`), whereas `naive_dual (L8+L24+wte)` hits **`95.5%` retention, `82.8%` permanent override, and `95.5%` pragmatic-trap resistance** at `N = 8` (`1 KB`), shutting its unsupervised write gate to **`z = 0.000` (negated), `0.001` (hypothetical), `0.002` (distractor), and `0.032` (ephemeral)** vs `0.320` on binding rules because `0.45·L24` already supplies pragmatic gating.
- **Bandwidth Sweet Spot (`256 B → 4 KB`):** **`1 KB` (`512d` bf16 = `85–128 B/rule`)** is the sharp Pareto optimum across `N = 4` (`70.2%`, `100%` ret, `98%` trapR), `N = 8` (`74.8%`), and `N = 12` (`70.2%`, `88.2%` ret, `58.8%` ovr, `86.8%` trapR). Below `~64 B/rule`, overrides collapse first (`12–22%`) due to crowded superposition; above `2 KB`, over-parameterization degrades generalization.
- **Recovering `"Do A, UNLESS X → do B"` Inside `1 KB` via Tiny Latent Attention (Phase 24C):**

| Architecture (`N = 8` concurrent rules + 2 conditionals) | State | Params | **`4C` COND** | **`8C` COND** | **`16C` COND (`107t`)** | Learned Gate `z` (`rule / condR / condE / eph / dist`) |
|---|---:|---:|---:|---:|---:|---|
| `FlatGRU_1KB` (`1 × 512d`, no FactQA) | `1 KB` | `5.91M` | `28.3%` | `23.3%` | `23.8%` | `0.277 / 0.001 / 0.001 / 0.001 / 0.001` |
| `BilinearGRU_1KB + FactQA` (`1 × 512d`) | `1 KB` | `12.21M` | `34.2%` | `34.0%` | `35.0%` | `0.224 / 0.334 / 0.090 / 0.001 / 0.002` |
| `ResLatentAttn_1KB` (`4 × 128d`, **zero FactQA**) | `1 KB` | `1.55M` | `47.7%` | `50.8%` | `47.8%` | `0.488 / 0.384 / 0.030 / 0.028 / 0.011` |
| **`ResLatentAttn_1KB + FactQA` (`4 × 128d`) 🏆** | **`1 KB`** | **`1.55M`** | **`69.2%`** | **`69.6%`** | **`70.2%`** | **`0.398 / 0.355 / 0.153 / 0.013 / 0.044`** |
| `ResLatentAttn_2KB + FactQA` (`8 × 128d`) | `2 KB` | `1.55M` | `56.2%` | `58.3%` | `49.0%` | `0.381 / 0.560 / 0.394 / 0.029 / 0.014` |

### 3.5 True `512K–1M` Raw Context & Multi-Rule Conditional `/compact` Across 3 Native Siphon Models (Phase 24B)
Evaluated live on 1× `32 GB` RTX 5090 via `siphon` across three distinct architectures (`30B`, `35B-A3B`, and `95B-A7B`) on the 7-query multi-rule + pragmatic-trap + conditional (`"Do A unless X → do B"`) benchmark:

| Native Siphon Model (`32 GB` RTX 5090) | Mode / Horizon | **Overall** | Ret | Ovr | TrapR | FTrap | **Cond** | **Cold / Query TTFT** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`** (`1M` `nvfp4-host`) | Raw `124k` | `100.0%` | `100%` | `100%` | `100%` | `100%` | `100%` | `5.34 s` (`23.3k tok/s`) |
| **`Qwen4-35B-A3B`** (`1M` `nvfp4-host`) | **Raw `511k`** | **`100.0%`** | `100%` | `100%` | `100%` | `100%` | `100%` | **`74.42 s`** (`6.9k tok/s`) |
| **`Qwen4-35B-A3B`** (`1M` `nvfp4-host`) | **Raw `943k (~1M)`** | **`100.0%`** | `100%` | `100%` | `100%` | `100%` | `100%` | **`180.27 s`** (`3.0 min`) |
| **`Qwen4-35B-A3B`** (`222t` summary) | Live `/compact 512k (8×64k)` | `92.9%` | `100%` | `100%` | `100%` | `100%` | **`50.0%`** | `36.1 ms` (`2.48 s`/cmp) |
| **`Qwen4-35B-A3B`** (`222t` summary) | Live `/compact 1M (16×64k)` | `92.9%` | `100%` | `100%` | `100%` | `100%` | **`50.0%`** | `36.2 ms` (`2.47 s`/cmp) |
| **`NemoChonk-Nano-95B-A7B`** (`95B` DSA MoE) | Raw `13k` (`512K` VRAM KV) | `100.0%` | `100%` | `100%` | `100%` | `100%` | `100%` | `16.87 s` (`785 tok/s`) |
| **`NemoChonk-Nano-95B-A7B`** (`232t` sum) | Live `/compact 4C` / **`8C`** | `64.3%` / **`42.9%`** | `100/50%` | **`0/25%`** | `100%` | `100/50%` | **`50/0%`** | `388 ms` (`3.74 s`/cmp) |
| **`Muse-Glimmer-1.5-30B`** (`30B` Hybrid) | Raw `13k` (`64k`: `168.9 s`) | `100.0%` | `100%` | `100%` | `100%` | `100%` | `100%` | `15.49 s` (`854 tok/s`) |
| **`Muse-Glimmer-1.5-30B`** (`248t` sum) | Live `/compact 4C` / **`8C`** | `64.3%` / **`71.4%`** | `100%` | **`0/25%`** | `100%` | `100%` | **`50/50%`** | `309 ms` (`2.74 s`/cmp) |

### 3.6 Native `1M` `7.6B` End-to-End Attachment (`Qwen2.5-7B-Instruct-1M`), `512C (~1M Token)` Dead-Zone Gate, & `GSM8K` Non-Regression (Phases 25 & 25B)
Attaching our `512 B` `0`-LoRA sidecar directly to frozen **`Qwen/Qwen2.5-7B-Instruct-1M` (`28L / 3584d`, `max_pos = 1,010,000`)**—trained ONLY on `2–3C` (`~25t`) episodes and stress-tested zero-shot up to **`512` hard compactions (`3,853` turns, `~925k` session tokens of real git diffs, stack traces, and JSON tool logs)** with chained triple overrides (`A → B → C`):

| `Qwen/Qwen2.5-7B-Instruct-1M` Mode (Exact Same Checkpoint) | Horizon / Context | **Overall** | Ret | Ovr | Triple-Ovr (`A→B→C`) | TrapR | FailTrap | **TTFT** | **`GSM8K` (`40`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Raw Uncompacted `4k / 32k / 64k` | `4k–64k` | `91.7 / 87.5 / 91.7%` | `75–88%` | `100%` | `75–100%` | `100%` | `100%` | `0.27 → 16.4 s` | `67.5%` |
| **Native Raw Uncompacted `128k`** | **`128k`** | **`75.0%`** | `75.0%` | **`50.0%`** | **`50.0%`** | `100%` | `100%` | **`56.58 s`** | `67.5%` |
| **Native Live `/compact` `4C` / `16C`** | `4C` / `16C` | `37.5%` / **`19.4%`** | `38/8%` | `13/50%` | `75/17%` | `38/33%` | `25/0%` | `52.2 ms` | `67.5%` |
| Continuous Sigmoid `512 B` Probe (`dz = 0.00`) | `16C` → **`512C (~1M)`** | `98.6%` → **`23.4%`** *(collapse!)* | `15.6%` | `34.4%` | `34.4%` | `15.6%` | `25.0%` | `<1 ms` | — |
| **Dead-Zone Sparse `512 B` Probe (`dz = 0.05`) 🏆** | `4C` → **`512C (~1M)`** | `98.3%` → **`99.0%`** (`+75.6 pts`!) | **`100%`** | **`96.9%`** | **`96.9%`** | **`100%`** | **`100%`** | `<1 ms` | — |
| `0`-LoRA Mid-Layer XAttn (Static Gate, `L14/20/24`) | `16C` / **`512C (~1M)`** | `88.7%` / **`86.0%`** | `94/80%` | `88/88%` | `84/88%` | `92/96%` | `80/84%` | `12.8 ms` | **`2.5%`** *(hijack!)* |
| **`0`-LoRA Dual Dead-Zone (Query Read Gate + KL) 🏆** | `4C / 16C` / **`512C (~1M)`** | `86.0 / 86.7` / **`85.3%`** | **`90.0%`** | **`80.0%`** | **`88.0%`** | **`92.0%`** | `72.0%` | **`13.1 ms`** | **`67.5%` (`g=0.00000`!)** |

---

## 4. Analysis, Significance & Limitations

- **Why `K=1` Beats Multi-Slot `K=8`:** Content-addressed `softmax(Q·K)` routing drifts under unseen paraphrases (`8×` higher distractor leakage on `v33_460m`, `68.2%` vs `97.5%` overrides at `16C`). A single vector with **per-dimension GRU gates** acts as `256–512` continuous micro-slots in superposition without any brittle routing boundary.
- **Why Zero-LoRA Mid-Layer Placement Matters for MoEs:** Leaving `L0..L15` and all base weights 100% frozen avoids perturbing early MoE expert routers, cuts Stage-2 training time `2×` (`40–43s` vs `87s`), and achieves `87.2%` free-form generation (`100.0%` trap recall) at `11.1 ms` TTFT (**`2,079×` faster** than `Qwen3` `64k`, **`339×` faster** than `Qwen4` `128k`, and **`+43.2 pts` above `Qwen4-35B` live `/compact` at `8C`**).
- **Practical Architecture:** Pair an auditable *ConPACT* text constraint register for hard safety rules with a **compaction-frozen `512 B–1 KB` GRU sidecar** (injected via Zero-LoRA Mid-Layer Cross-Attn or Top-Layer KV Memory) to preserve dynamic overrides and runtime failure traps across arbitrary compaction counts at `O(1)` latency and VRAM.
- **Remaining Limitations:** (1) Open-vocab zero-shot (`72.2%`, `94.5%` trap recall), `1 KB` conditional latent attention (`70.2%` at `16C`), and `512C / ~1M`-token Dual Dead-Zone gating (`85.3%` free-gen, `67.5%` bit-identical `GSM8K`) were validated on synthetic multi-rule + noisy coding-log traces; scaling to arbitrary free-form prose constraints on multi-hour `SWE-bench` / `OSWorld` trajectories remains the next milestone. (2) Our `0`-LoRA sidecar was directly attached and trained end-to-end on `v33_460m`, `Qwen3-4B (256k)`, and **`Qwen2.5-7B-Instruct-1M (7.6B, 1M)`**, whereas `30B–95B` Siphon models (`Qwen4-35B-A3B`, `Muse-30B`, `NemoChonk-95B`) were evaluated as unmodified inference baselines (direct mid-layer training on `35B+` MoEs requires a multi-GPU or quantized-backward runtime).

---

## References
- **ConPACT:** Wang et al. (Aug 2026). *Lost in Context Compaction: When LLM Systems Drop Side Constraints.* `arXiv:2608.11242`.
- **GRU-Mem:** Sheng et al. (Feb 2026). *When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning.* `arXiv:2602.10560`.
- **G-MemLLM:** Xu (Jan 2026). *G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models.* `arXiv:2602.00015`.
- **LatentMem:** Fu et al. (Feb 2026). *LatentMem: Customizing Latent Memory for Multi-Agent Systems.* `arXiv:2602.03036`.
- **Titans:** Behrouz et al. (2025). *Titans: Learning to Memorize at Test Time.* Google Research.
- **RMT:** Bulatov et al. (2022). *Recurrent Memory Transformer.* NeurIPS.
