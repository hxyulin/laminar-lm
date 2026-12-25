# 512 Bytes Is Enough: Single-Slot Residual GRU Memory Survives 16 Hard Context Compactions in Frozen LLMs

**Technical Report (Preprint Draft) · December 2026**  
**Project:** `laminar-lm` (`autoresearch-lab`)  
**Code & Reproducibility:** [`world_model/gru_episodic_memory.py`](../world_model/gru_episodic_memory.py), [`world_model/gru_memory_paper_eval.py`](../world_model/gru_memory_paper_eval.py), [`world_model/gru_prefix_llm_eval.py`](../world_model/gru_prefix_llm_eval.py)

![Headline Results](headline_results.svg)

---

## Abstract

Long-horizon LLM agents routinely trigger *context compaction* (`/compact` or sliding-window resets) to stay within token and latency budgets. Recent evaluations (*ConPACT*, 2026) show that standard textual summarization drops roughly **83%** of standing user constraints and operational boundaries across compactions—a failure mode termed *governance decay*. We investigate whether a tiny, differentiable **GRU-gated latent state** attached to a frozen 458M-parameter decoder (`v33_460m`) can preserve pinned user requirements, honor mid-session policy overrides, and remember runtime failure traps across **4 to 16 hard context compactions (29–107 turns)** with **zero prior conversation text** in the active prompt.

Comparing seven memory architectures—including lossy textual compaction (*ConPACT*), Recurrent Memory Transformers (*RMT*), test-time surprise-driven fast weights (*Titans*), and multi-slot gated memory (*G-MemLLM*, `K=8`)—we uncover three counterintuitive findings:

1. **A `512-byte` single-slot dimension-wise Residual GRU (`K=1`, `256d` in bf16) outperforms every multi-slot and fast-weight baseline**, achieving **`98.8%`** at 4 compactions (`29` turns), **`99.1%`** at 8 compactions (`59` turns, `2.8×` train horizon), and **`96.9%`** at 16 compactions (`107` turns, `5.2×` train horizon) on 100% unseen paraphrases and distractors—beating `G-MemLLM (K=8, 4 KB)` by **`+19.5` points** (`77.4%`) using **`8×` less state**.
2. **Unsupervised Distractor Shutdown:** Trained purely from downstream task loss with **zero turn-type or gate supervision**, the GRU spontaneously learns a **`19×–327×`** write-gate drop on noise (`distractor = 0.0009–0.0094`, `compact = 0.0004–0.0009` vs. `override = 0.131–0.176`).
3. **End-to-End Generative Transfer Without Horizon Decay:** Projecting the `512 B` GRU state into `8` soft prefix tokens injected directly into `v33_460m` raises exact **free-form greedy token generation** (zero history text in prompt, unseen query phrasings) from `22.7–26.0%` to **`76.7%` (4C) → `76.7%` (8C) → `77.0%` (16C)**—zero decay across 107 turns, with **`90–95%`** exact multi-token generation of previously failed trap commands.

We also isolate the exact representation engineering required to make frozen-decoder latent memory train reliably (eliminating `cos = 0.994` decoder cone anisotropy via per-token train-centered `(L18 + wte)` states and shared-space residual writes), explain *why* explicit `Q·K` slot routing drifts under unseen paraphrases, and candidly report our open-vocabulary zero-shot gap (`46.3%` vs. `24.0%` chance).

---

## 1. Motivation: Why Context Compaction Breaks Agents

Production coding and computer-use agents routinely run 30–100+ tool turns per task. Once context approaches the prompt or latency budget, harnesses invoke text compaction (`/compact`), replacing raw history with a short prose summary. While summarization preserves high-level narrative progress, it systematically erodes three critical state classes:

1. **Pinned Standing Invariants:** Early negative constraints (*"never delete `/etc/vpn`"*, *"always use `uv`, never `pip`"*) get omitted or softened from *"must"* into *"maybe"*. *ConPACT* (Wang et al., 2026) reports only `~17%` average side-constraint survival under standard compactors.
2. **Mid-Session Policy Overrides:** When a user updates a requirement mid-stream (*"switch reports from YAML to JSON"*), lossy summaries or retrieval stores suffer from *ghost memory*, mixing stale and current rules.
3. **Runtime Episodic Failure Traps:** When a benign-looking tool or command (`quick-sync --force`) unexpectedly corrupts state mid-session, agents repeat the exact same mistake after compaction wipes the error trace.

Existing 2025–2026 solutions attack pieces of this problem separately:
- **G-MemLLM** (Xu, Jan 2026, `arXiv:2602.00015`) attaches a multi-slot GRU latent memory bank to a frozen LLM, evaluated on static multi-hop QA (*HotpotQA*, *ZsRE*) rather than agentic compactions, overrides, or failure traps.
- **GRU-Mem** (Sheng et al., Feb 2026, `arXiv:2602.10560`) applies GRU-inspired update/exit gates to *textual* memory loops via RL with explicit update/exit reward shaping.
- **ConPACT** (Wang et al., Aug 2026, `arXiv:2608.11242`) solves governance decay via a decoupled *textual* side-constraint extractor that re-injects text tokens into every prompt.
- **Titans** (Google, 2025) and **RMT** maintain neural long-term memory via test-time surprise gradient descent or recurrent Transformer tokens.

We ask a simpler question: **Can a single `512-byte` recurrent vector attached to a frozen LLM simultaneously retain standing constraints, execute crisp overrides, blacklist runtime traps, and reject noisy distractors across 16+ hard compactions—with zero gate labels and zero prompt tokens?**

---

## 2. Method: Per-Token Centered Residual GRU Memory

### 2.1 Breaking Frozen-Decoder Anisotropy (`cos = 0.994 → ~0.0`)
A surprising practical pitfall stalled our initial experiments at random chance (`25%` across all architectures): sentence-mean pooling of frozen decoder states (`v33_460m`, Layer 18 of 24, `d = 1280`) lives inside an extreme anisotropic cone where completely different rules (`"Always use uv"` vs. `"Always use pixi"`) exhibit cosine similarity **`0.9942`**. Over 99% of vector energy lies in shared template boilerplate rather than the constraint payload.

We eliminate this collapse in three steps (computed strictly from training statistics to prevent test leakage):
1. **Per-Token Dual Representation:** For every token $j \in [1, L]$ (`L ≤ 32`) of a turn, combine LayerNormed deep contextual state and token embedding:
   $$\tilde{h}_j = 0.65\,\mathrm{LN}(h^{(18)}_j) + 0.35\,\mathrm{LN}(e_j)$$
   preserving both causal syntax (distinguishing `from {old}` vs. `to {new}` in overrides) and sharp lexical identity (`uv`, `/etc/vpn`, `YAML`).
2. **Train-Only Token Centering:** Standardize $\hat{h}_j = (\tilde{h}_j - \mu_{\text{train}}) / \sigma_{\text{train}}$. This drops rule-vs-distractor cosine similarity from `+0.831` to **`-0.239`**.
3. **Shared `TurnAttentionPool`:** A lightweight 4-query attention pooler distills variable-length turns `(L, 1280)` into a compact turn vector $u_t \in \mathbb{R}^{256}$, automatically attending to payload tokens across unseen surface phrasings.

### 2.2 Single-Slot Residual GRU (`K=1`, `512 B` State)
Given persistent state $M_{t-1} \in \mathbb{R}^{256}$ (`512 bytes` in `bf16`) and turn vector $u_t \in \mathbb{R}^{256}$:
$$m_{t-1} = \mathrm{LN}(M_{t-1})$$
$$r_t = \sigma\!\big(W_r [u_t, m_{t-1}]\big), \qquad z_t = \sigma\!\big(W_z [u_t, m_{t-1}] + s(u_t)\big)$$
$$\tilde{M}_t = u_t + 0.5\,\tanh\!\big(W_h [u_t, r_t \odot m_{t-1}]\big)$$
$$M_t = (1 - z_t) \odot M_{t-1} + z_t \odot \tilde{M}_t$$

Three design choices proved decisive in our ablations:
- **No `LayerNorm` inside the recurrent transition:** Applying `LayerNorm` only to gate inputs and final readout preserves the exact linear gradient highway $\frac{\partial M_T}{\partial M_t} = \prod_{\tau=t+1}^T (1 - z_\tau)$ across `100+` turns.
- **Residual shared-space candidate write ($\tilde{M}_t = u_t + 0.5\tanh(\cdot)$):** Keeps the memory write space aligned with candidate/query vectors from step 1, breaking multi-step BPTT saddle points (`loss 1.38 → 0.0000` in `<500` steps).
- **Additive salience logit $s(u_t)$ (not multiplicative sigmoids):** Avoids vanishing init gradients while enabling turn-level distractor rejection.

### 2.3 Two-Stage End-to-End Soft-Prefix Injection into `v33_460m`
Directly backpropagating causal LM loss through 24 Transformer layers into a randomly initialized 20-step GRU attenuated gate gradients (`distractor z = 0.434`, `14.3%` free-gen). Decoupling training into two fast stages (`~90s` total on 1× RTX 5090) resolves this cleanly:
- **Stage 1 (`42s`):** Warm up the `512 B` GRU via per-slot masked shared-space state prediction (`aux_loss → 0.0000`), establishing sharp distractor shutdown.
- **Stage 2 (`49s`):** Freeze the recurrent GRU dynamics and train a lightweight projector $M_T \in \mathbb{R}^{256} \mapsto P_T \in \mathbb{R}^{8 \times 1280}$ plus `r=16` attention LoRA on `v33_460m` (`L0..23`) using standard causal next-token cross-entropy, prepending $P_T$ directly to `wte(prompt)` with **zero history tokens**.

---

## 3. Experimental Setup

All experiments use frozen `v33_460m` (`458M` params, `24L/1280d`, `40k` SuperBPE) on 1× RTX 5090.
- **Session Structure:** Each episode pins 5 initial user constraints (`pkg_tool`, `output_fmt`, `deploy_env`, `git_policy`, `protected_path`), undergoes $N$ hard context compactions interspersed with noisy build/tool/chat distractors, introduces 2 mid-session policy overrides, and records 1 runtime failure trap.
- **Strict Split Isolation:** Training uses `2–3` compactions (`avg 20.8` turns) with template set A and realistic intermediate compaction-boundary checks. Evaluation uses **100% disjoint test paraphrases (template set B)** and **100% unseen distractor logs**, queried **strictly at the final post-compaction state with zero history text**:
  - **`4C`** (`200` eps, `avg 28.8` turns)
  - **`8C Extrap`** (`200` eps, `avg 58.7` turns — `2.8×` train length)
  - **`16C Ultra`** (`200` eps, `avg 107.3` turns — `5.2×` train length)
  - **`Zero-Shot 4C`** (`200` eps, `avg 28.7` turns — **100% never-seen entity values**: `rye/pdm/hatch/pipenv`, `Parquet/CSV/Protobuf/XML`, `/mnt/vault`, `hot-reload --unsafe`, etc.)

---

## 4. Results

### 4.1 Experiment 1: 7-Architecture Compaction & Zero-Shot Benchmark (Phase 21B)

| Architecture | State Size | **4C (`29t`)** | **8C (`59t`, `2.8×`)** | **16C (`107t`, `5.2×`)** | **Zero-Shot Entities (`4C`)** | Distractor Gate `z` |
|---|---:|---:|---:|---:|---:|---:|
| `1_no_memory` (Hard `/compact`) | `0 B` | `22.6%` | `24.6%` | `24.1%` | `24.0%` | — |
| `2_conpact_lossy_17pct` (Lossy `/compact`) | `4+2` turns | `29.0%` | `26.2%` | `24.4%` | `25.8%` | — |
| `3_rmt_transformer_k4` (RMT Self-Attn) | `2 KB` | `22.3%` | `24.8%` | `24.2%` | `23.6%` | — |
| `4_titans_ttt_fastweight` (Titans Fast-Wt) | `8 KB` | `29.8%` | `27.9%` | `27.3%` | `27.7%` | `0.000` *(trap-only)* |
| `5_gmemllm_gru_k8` (G-MemLLM Multi-Slot) | `4 KB` | `83.2%` | `79.3%` | `77.4%` | `44.8%` | `0.0770` |
| **`6_ours_gru_k1` (Ours: Residual GRU `K=1`)** | **`512 B`** | **`98.8%`** | **`99.1%`** | **`96.9%`** | **`46.3%`** *(+22.3 vs chance)* | **`0.0094`** (`compact=0.0009`) |
| `7_ours_surprise_gru_k2` (Surprise Dual-Slot) | `1 KB` | `61.8%` | `57.6%` | `60.0%` | `35.2%` | `0.0041` |

*Breakdown of `6_ours_gru_k1` at `16C Ultra (107 turns)`:* **Retention `96.5%`**, **Mid-Session Override `97.5%`**, **Failure-Trap Avoidance `98.0%`**, **Compound 2-Rule `95.5%`**. By contrast, `G-MemLLM (K=8)` dropped to `68.2%` on overrides and `49.0%` on failure traps at `16C`.

### 4.2 Experiment 2: End-to-End `v33_460m` Free-Form Greedy Token Generation (Phase 21C)

Evaluated via **exact greedy string match** (`pred.strip() == gold`) on `60` episodes per horizon (`300` free generations/split) with **unseen query phrasing** and **zero history text in the prompt**:

| System (`v33_460m`, `0` History Tokens) | **4C (`29t`) Exact Gen** | **8C (`59t`) Exact Gen** | **16C (`107t`) Exact Gen** | Trap Free-Gen (`4C/8C/16C`) |
|---|---:|---:|---:|---:|
| `v33_no_memory` (`r=16` LoRA, Hard `/compact`) | `22.7%` | `25.0%` | `26.0%` | `20.0% / 16.7% / 25.0%` |
| **`v33_gru_soft_prefix` (`512 B` GRU → `8` prefix tok)** | **`76.7%`** | **`76.7%`** | **`77.0%`** | **`90.0% / 95.0% / 90.0%`** |

- **Zero Horizon Decay:** Exact free-form generation stays completely flat from 4 compactions (`76.7%`) to 8 compactions (`76.7%`) to 16 compactions / 107 turns (`77.0%`).
- **Unsupervised Gate Profile (`8C`):** `override = 0.1308`, `trap = 0.1247`, `rule = 0.0527` vs. **`distractor = 0.0009` (`145×` lower)** and **`compact = 0.0004` (`327×` lower)**.
- **Sample Live Greedy Generations (100% unseen query phrasing, 0 history tokens):** `draft-pr-only → draft-pr-only`, `conda → conda`, `YAML → YAML`, `/etc/vpn → /etc/vpn`.

---

## 5. Analysis: Why Single-Slot (`K=1`) Beats Multi-Slot (`K=8`)

Most latent memory architectures assume multiple discrete slots (`K = 4..64`) strictly increase capacity. Our results expose a key generalization trade-off under distribution shift:

1. **Routing Drift vs. Continuous Superposition:** In multi-slot memory (`K=2, K=8`), every write passes through a content-addressed routing softmax $a_t = \mathrm{softmax}(Q(u_t) K(M)^T)$. Under unseen paraphrases, slight perturbations to $Q(u_t)$ shift routing mass across slots, causing `8×` higher distractor leakage (`0.077` vs. `0.0094`) and degraded overrides (`68.2%` vs. `97.5%`). A single `256d` vector with **dimension-wise GRU gates** has *zero* discrete routing bottleneck: its `256` dimensions act as `256` continuous, un-routed micro-slots in superposition.
2. **Why `RMT` and `Titans` Struggled Here:** Pure Transformer recurrence (`RMT`, `24.2%`) lacks an explicit identity retention gate and washes out early signals across 20–100 noisy turns. Fast-weight outer-product updates (`Titans`, `27.3%`, scalar step size $\theta_t$) locked exclusively onto the highest-salience event (`trap: 64%`, `rule: 0.0012`) without per-dimension selectivity.

---

## 6. Significance, Limitations & Future Work

**Practical Significance:** Rather than relying solely on lossy text summaries or paying ever-growing prompt-pinning tax across multi-hour agent runs, a **`512-byte` serializable GRU sidecar state** can travel alongside every conversation checkpoint at `<0.1 ms/turn`, surviving 16+ hard compactions with zero horizon decay. In production agents, this naturally pairs with a *ConPACT*-style auditable text register for hard safety policies while delegating soft preferences, policy overrides, and learned runtime failure traps to the `512 B` GRU state (which can also condition a fast `1 ms` Action Risk World Model).

**Honest Limitations:**
1. **Open-Vocabulary Zero-Shot Gap (`46.3%` vs. `98.8%` seen-vocab):** While `46.3%` on completely unseen entities (`+22.3 pts` over chance) proves genuine representation transfer beyond lookup memorization, training on only `20` unique entity values limits open-vocabulary generalization. Scaling training to `1,000+` diverse synthetic entities and freezing `wte` value projections is the highest-leverage next step.
2. **Capacity Ceiling:** `256d` comfortably holds `6–10` orthogonal invariants in superposition; sessions tracking `50+` concurrent rules will likely benefit from larger hidden width (`1024d = 2 KB`) or hybrid regularized routing.
3. **Structured Benchmark:** Extending evaluation to real multi-hour SWE-bench / OSWorld agent traces with naturally occurring user corrections is left for follow-up work.

---

## References
- **ConPACT:** Wang et al. (Aug 2026). *Lost in Context Compaction: When LLM Systems Drop Side Constraints.* `arXiv:2608.11242`.
- **GRU-Mem:** Sheng et al. (Feb 2026). *When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning.* `arXiv:2602.10560`.
- **G-MemLLM:** Xu (Jan 2026). *G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models.* `arXiv:2602.00015`.
- **LatentMem:** Fu et al. (Feb 2026). *LatentMem: Customizing Latent Memory for Multi-Agent Systems.* `arXiv:2602.03036`.
- **Titans:** Behrouz et al. (2025). *Titans: Learning to Memorize at Test Time.* Google Research.
- **RMT:** Bulatov et al. (2022). *Recurrent Memory Transformer.* NeurIPS.
