// Single-Column Academic Preprint Style (TechRxiv / alphaXiv — Author Draft)
#set page(
  paper: "us-letter",
  margin: (top: 0.78in, bottom: 0.78in, left: 0.92in, right: 0.92in),
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 10.0pt, fill: rgb("#0f172a"))
#show math.equation: set text(font: "New Computer Modern Math", size: 9.8pt)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.84em)
#set par(justify: true, leading: 0.55em, first-line-indent: 1.2em)
#show table: set par(justify: false, first-line-indent: 0pt)
#set figure(supplement: [Fig.])
#set figure.caption(separator: [. ])
#show figure: set par(justify: true, first-line-indent: 0pt)
#show figure.caption: set text(size: 8.6pt)
#set heading(numbering: (..nums) => {
  let n = nums.pos()
  if n.len() == 1 { numbering("I.", n.at(0)) } else { numbering("A.", n.at(1)) }
})
#show heading.where(level: 1): it => block(width: 100%, sticky: true, above: 1.25em, below: 0.45em)[
  #set par(first-line-indent: 0pt)
  #set text(size: 10.6pt, weight: "bold")
  #smallcaps(upper(it))
]
#show heading.where(level: 2): it => block(width: 100%, sticky: true, above: 0.85em, below: 0.30em)[
  #set par(first-line-indent: 0pt)
  #set text(size: 9.9pt, style: "italic", weight: "semibold")
  #it
]

// Title & Author Block
#align(center)[
  #block(width: 100%, above: 0pt, below: 0pt)[
    #set par(first-line-indent: 0pt, leading: 0.58em)
    #text(size: 16.2pt, weight: "bold")[
      Sub-Kilobyte Dual Dead-Zone Latent Memory \
      for Compaction-Resilient Long-Horizon Language Agents
    ]
  ]
  #v(14pt)
  #block(width: 100%, above: 0pt, below: 0pt)[
    #text(size: 11.4pt, weight: "semibold")[Hongxi Wang]
  ]
  #v(7pt)
  #block(width: 100%, above: 0pt, below: 0pt)[
    #text(size: 9.2pt, fill: rgb("#334155"))[
      #emph[Independent Researcher] #h(0.6em)#sym.dot.c#h(0.6em) ORCID: #link("https://orcid.org/0009-0003-0397-2817")[0009-0003-0397-2817]
    ]
  ]
  #v(4pt)
  #block(width: 100%, above: 0pt, below: 0pt)[
    #text(size: 9.0pt, fill: rgb("#475569"))[
      Contact: #link("mailto:hxyulin@proton.me")[hxyulin\@proton.me] #h(0.6em)#sym.dot.c#h(0.6em) Code: #link("https://github.com/hxyulin/laminar-lm")[github.com/hxyulin/laminar-lm]
    ]
  ]
  #v(16pt)
]

// Full-Width Single-Paragraph Abstract & Index Terms
#block(
  width: 100%,
  inset: (x: 12pt, y: 9pt),
  stroke: (top: 0.8pt + rgb("#334155"), bottom: 0.8pt + rgb("#334155")),
  below: 1.0em,
)[
  #par(first-line-indent: 0pt, leading: 0.52em)[
    #text(size: 9.0pt)[
      *#emph[Abstract]—*Although contemporary large language models advertise native context windows of 256k to 1M tokens, long-horizon autonomous software and computer-use agents still face severe latency, memory, and compliance barriers on single-GPU hardware. Benchmarking five production models on a 32 GB RTX 5090—dense Qwen3-4B-Instruct (256k), dense Qwen2.5-7B-Instruct-1M (1M), hybrid Muse-Glimmer-1.5-30B (1M), hybrid Mixture-of-Experts (MoE) Qwen4-35B-A3B (1M), and sparse-attention MoE NemoChonk-Nano-95B-A7B (512k–1M)—we document a two-sided bottleneck. Uncompacted full-context prefill reaches 56.6 s at 128k tokens on Qwen2.5-7B-1M (where policy compliance already falls to 75.0%), 168.9 s at 64k on Muse-30B, and 180.3 s at \~1M tokens on Qwen4-35B-A3B. Conversely, enabling rolling prose context compaction (`/compact`) induces severe governance decay across every scale, reducing compliance to 6.7% on Qwen3-4B, 19.4% on Qwen2.5-7B-1M (0.0% failure-trap recall), 42.9% on NemoChonk-95B-A7B (0.0% conditional accuracy, 25.0% override accuracy), and 44.0% on Qwen4-35B-A3B under tight 128-token summaries. We propose a 512 B–1 KB compaction-frozen latent memory sidecar attached to 100% frozen decoders (458M, 4B, and 7.6B-1M) via zero-LoRA mid-layer gated cross-attention. We identify and resolve two failure modes that emerge under realistic deployment: (i) an exponential write-leakage cliff over 512 compactions (3,853 noisy log turns, \~925k session tokens), where continuous sigmoid gating drops from 98.6% to 23.4% but a write dead-zone threshold ($tau_w = 0.05$) maintains 99.0% probe recall and 96.9% chained triple-override accuracy; and (ii) out-of-domain read interference, where static cross-attention degrades GSM8K accuracy from 67.5% to 2.5%, whereas a query-conditioned read dead-zone gate ($tau_r = 0.10$) trained with generic-prompt KL preservation restores exact 67.5% (27/40) GSM8K parity (`g_read = 0.00000`) while sustaining 85.3% free-form generation accuracy at 512 compactions in 13.1 ms TTFT—4,319#sym.times faster and 10.3 points more accurate than native 128k full context. We further establish a 1 KB (85–128 B/rule) multi-rule bandwidth optimum across 4–12 concurrent policies (95.5% unseen pragmatic-decoy resistance), 72.2% zero-shot recall on never-seen entities (94.5% unseen trap recall), and a 4#sym.times 128d (1 KB) residual latent-attention workspace that lifts cross-turn conditional reasoning from 23.8% to 70.2% across 16 compactions.
    ]
  ]
  #v(0.45em)
  #par(first-line-indent: 0pt, leading: 0.48em)[
    #text(size: 8.8pt)[
      *#emph[Index Terms]—*Context compaction, episodic latent memory, gated recurrent units, long-context language models, gated cross-attention, autonomous agents.
    ]
  ]
]

= Introduction

Autonomous coding and computer-use agents operate over extended trajectories comprising repository inspection, iterative patch generation, compiler diagnostics, and test execution. Even modest engineering sessions routinely exceed 100k to 1M tokens. To sustain interactive latency and stay within single-GPU KV-cache budgets, production agent harnesses periodically execute rolling context compaction (`/compact`), replacing older turns with a concise prose summary.

Prior evaluation by Wang et al. [1] demonstrated that prose compaction silently discards standing user directives, mid-session policy updates, and negative safety constraints, retaining as few as 17% of side constraints on average. A natural hypothesis is that scaling base models to native 256k–1M context windows [2] and 30B–95B sparse Mixture-of-Experts (MoE) architectures eliminates the need for auxiliary latent memory.

To test this hypothesis empirically, we benchmarked five production long-context models on a single 32 GB RTX 5090. Our measurements reveal that neither long native windows nor larger parameter counts eliminate the compaction dilemma. In uncompacted mode, dense Qwen3-4B (256k) requires 23.1 s time-to-first-token (TTFT) at 64k tokens and exhausts 32 GB VRAM at 128k; dense Qwen2.5-7B-Instruct-1M requires 56.6 s at 128k (27.4 GB VRAM) while compliance on chained overrides already declines to 50.0%; hybrid Muse-Glimmer-30B requires 168.9 s at 64k (\~380 tok/s); and even the fastest hybrid MoE tested, Qwen4-35B-A3B with pinned host KV cache, scales from 5.34 s at 124k to 74.4 s at 511k and 180.3 s (3.0 min) at 943k tokens. Conversely, activating rolling prose compaction recovers interactive latency (32–388 ms) but induces severe compliance degradation across every model scale, including 19.4% overall accuracy (0.0% failure-trap recall) on Qwen2.5-7B-1M at 16 compactions and 42.9% overall accuracy (0.0% conditional accuracy, 25.0% override accuracy) on 95B-parameter NemoChonk-Nano-95B-A7B at 8 compactions.

Motivated by these findings, we design and systematically ablate a sub-kilobyte (`512 B–1 KB`) compaction-frozen recurrent latent memory sidecar attached to 100% frozen decoders via zero-LoRA mid-layer gated cross-attention. Rather than modifying pretrained weights or expanding the prompt, the sidecar maintains an $O(1)$ persistent vector state across arbitrary compaction counts. Our primary contributions are fivefold:

1. *Single-Slot Superposition vs. Multi-Slot Routing:* Across seven memory architectures on a 458M-parameter decoder and Qwen3-4B, we show that a single-slot dimension-wise gated Residual GRU (`K = 1`, 512 B) outperforms multi-slot content-addressed routing (`G-MemLLM`, `K = 8`, 4 KB [3]) by +19.5 percentage points at 16 compactions (96.9% vs. 77.4%) with 8#sym.times less state, because eliminating `softmax` slot-routing removes paraphrase-induced drift.
2. *Zero-LoRA Mid-Layer Injection and Bandwidth Scaling Law:* We show that mid-layer gated cross-attention (`0` LoRA parameters) matches or exceeds input soft-prefix tuning with rank-16 LoRA (87.2% vs. 86.8% free-form generation at 16 compactions, 100.0% failure-trap recall) while training 2#sym.times faster and leaving early layers and MoE routers unaltered. Across 4–12 simultaneous policies with unseen pragmatic decoys (ephemeral, negated, and counterfactual turns), we identify a sharp 1 KB (85–128 B/rule) Pareto optimum with 95.5% decoy resistance.
3. *Compositional Conditionals and Open-Vocabulary Transfer:* Scaling training diversity from 20 to 1,000+ synthetic entities lifts 1 KB zero-shot recall on completely unseen entities to 72.2% (4 compactions) and 71.6% (8 compactions), including 94.5% unseen failure-trap recall. Replacing the single vector with an iso-bandwidth `4 × 128d` (1 KB, 1.55M-parameter) Residual Latent-Attention Workspace recovers cross-turn conditional policies ("execute A unless event X occurred, else B") from 23.8% to 70.2% across 16 compactions.
4. *Write-Side Dead-Zone Gating for 1M-Token Horizons:* Extrapolating zero-shot on Qwen2.5-7B-1M from 2–3 training compactions to 512 compactions (3,853 realistic git-diff, stack-trace, and JSON log turns; \~925k session tokens), we uncover an exponential decay cliff in continuous sigmoid gating (98.6% at 16C #sym.arrow.r 23.4% at 512C) and eliminate it via a write dead-zone threshold ($tau_w = 0.05$), restoring 99.0% probe accuracy (+75.6 points) and 96.9% chained triple-override accuracy.
5. *Read-Side Query Dead-Zone Gating for Zero Capability Regression:* We demonstrate that naive mid-layer cross-attention trained solely on memory recall severely degrades unrelated reasoning on GSM8K [9] (67.5% #sym.arrow.r 2.5%) when active memory stays attached. Introducing a per-token query-conditioned read dead-zone gate ($tau_r = 0.10$) regularized via generic-prompt KL preservation restores exact 27/40 (67.5%) GSM8K parity (`g_read = 0.00000`) while maintaining 85.3% free-form generation accuracy at 512 compactions in 13.1 ms TTFT.

= Related Work

== Context Compaction and Textual Memory
Wang et al. [1] introduced the ConPACT benchmark, quantifying severe side-constraint forgetting under rolling summarization and proposing a modular text-level constraint extractor that pins extracted rules outside the summary. Sheng et al. [4] introduced GRU-Mem, using reinforcement learning to train textual update and exit gates over multi-turn summaries. Both approaches operate in token space and remain complementary to our work: auditable textual constraint registers are well suited for explicit safety policies, whereas our sub-kilobyte latent sidecar tracks dynamic policy overrides, runtime failure traps, and latent events at $O(1)$ prompt overhead.

== Latent Recurrent and Fast-Weight Memory for LLMs
Bulatov et al. [6] proposed the Recurrent Memory Transformer (RMT), passing learned memory tokens across fixed segments, while Behrouz et al. [5] introduced Titans, updating neural fast weights via test-time surprise gradients. Most closely related to our architecture are G-MemLLM [3], which attaches a multi-slot (`K = 8`) GRU memory bank to a frozen decoder for static multi-hop question answering, and LatentMem [7], which customizes latent memories for multi-agent coordination. Our study differs in four respects: (i) we target dynamic multi-compaction governance with mid-session overrides, pragmatic decoys, and conditional rules rather than static QA; (ii) we show that single-slot dimension-wise gating outperforms multi-slot routing under unseen paraphrases; (iii) we expose and solve exponential write decay over thousands of noisy turns; and (iv) we evaluate and eliminate out-of-domain capability interference on GSM8K.

== Frozen-Backbone Cross-Attention Injection
Alayrac et al. [8] demonstrated that inserting gated cross-attention blocks into frozen language models enables multimodal conditioning without altering pretrained weights. We adapt this mechanism to episodic latent memory, showing that mid-layer (`0`-LoRA) placement matches input-prefix LoRA at half the training time, and adding a query-conditioned read dead-zone gate to prevent distribution hijacking on unrelated tasks.

= Problem Formulation

Consider an agent interacting over a long-horizon trajectory $cal(T) = (x_1, x_2, dots, x_T)$ partitioned into $C$ compaction windows separated by hard compaction events $c_1, dots, c_C$. At each compaction boundary $c_k$, all prior raw turns are evicted from the active prompt (or replaced by a bounded prose summary $S_k$ in text-compaction baselines). At evaluation time $T$—strictly following the final compaction $c_C$, with zero raw history remaining in the prompt—the agent receives a query $q$ testing five governance primitives:

1. *Static Retention:* A standing workspace directive established in window 1 (e.g., protected directory or wire format) that remains unaltered across all $C$ compactions.
2. *Single and Chained Overrides:* A policy established as $v_0$ and subsequently superseded by binding updates ($v_0 -> v_1$, or chained triple updates $v_0 -> v_1 -> v_2$ across distinct compaction windows).
3. *Pragmatic Non-Binding Decoys:* Turns containing high-salience lexical candidate tokens that semantically must *not* alter standing policy, including ephemeral one-turn exceptions ("temporarily use $v'$ for this command only"), explicitly rejected proposals ("ignore the suggestion to adopt $v'$"), and counterfactual remarks.
4. *Runtime Failure Traps:* Incident alerts blacklisting a destructive multi-token command observed mid-session.
5. *Cross-Turn Conditional Policies:* Compositional directives of the form "execute default action $A$, unless trigger event $X$ occurs during the session, in which case execute fallback action $B$," where the rule and trigger event are separated by one or more compaction boundaries.

== Exponential Write-Leakage Analysis
In any recurrent state transition $M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t$, suppose a standing directive is written at turn $t_0$ and followed by $N_"noise"$ irrelevant log or distractor turns with average gate leakage $overline(z)_"noise" in (0, 1)$. Neglecting stochastic cancellation, the surviving amplitude of the initial memory decays exponentially as
$ rho(N_"noise") = product_(tau = t_0 + 1)^(t_0 + N_"noise") (1 - z_tau) approx (1 - overline(z)_"noise")^(N_"noise"). $
For standard sigmoid gating with small leakage $overline(z)_"noise" = 0.0064$, a short 16-compaction benchmark ($N_"noise" approx 100$) retains $rho(100) approx 0.53$, masking the failure mode. However, over a realistic 1M-token agent session spanning $C = 512$ compactions ($N_"noise" approx 3,850$), $rho(3850) approx 2 times 10^(-11)$, causing catastrophic state erasure. Achieving horizon-invariant retention therefore requires a gate capable of *exact zero* activation ($z_tau = 0$) on irrelevant turns.

= Methodology

== Dual-Tap Per-Token Representation Centering
Mean-pooling frozen decoder hidden states produces severely anisotropic turn representations (mean pairwise cosine similarity `0.9942` across distinct workspace rules), causing all recurrent architectures to stall at 25% chance. We eliminate this collapse using strictly training-set statistics (zero evaluation leakage). For each turn token $j <= L$ ($L = 64$), we fuse normalized hidden states from an early lexical layer (\~25% depth), a late semantic layer (\~72% depth), and the input embedding table:
$ tilde(h)_j = 0.45 "LN"(h_j^("late")) + 0.35 "LN"(h_j^("early")) + 0.20 "LN"(e_j). $
On 36-layer Qwen3-4B this corresponds to layers `(8, 24, wte)`; on 28-layer Qwen2.5-7B-1M it corresponds to `(7, 20, wte)`. Each channel is standardized using training-only mean $mu_"train"$ and standard deviation $sigma_"train"$:
$ hat(h)_j = "clip"((tilde(h)_j - mu_"train") / max(sigma_"train", 10^(-4)), -6, 6), $
which shifts rule-versus-distractor cosine similarity from `+0.831` to `-0.239`. A shared 4-query attention pooler (`TurnAttentionPool`) aggregates $hat(H)_t in RR^(L times d_"llm")$ into a compact turn embedding $u_t in RR^(d_"mem")$.

== Compaction-Frozen Write Dead-Zone Residual GRU
Let $M_(t-1) in RR^(d_"mem")$ denote the persistent single-slot state (`256d = 512 B`, `512d = 1 KB` in bf16) and $m_(t-1) = "LN"(M_(t-1))$. Keeping `LayerNorm` outside the recurrent path preserves exact $product (1 - z_tau)$ gradient highways, while a residual candidate formulation aligns write and read spaces from step 1:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_"raw" = sigma(W_z [u_t, m_(t-1)] + s(u_t)), $
$ z_t = "ReLU"(z_"raw" - tau_w) / (1 - tau_w), quad tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]), $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t, $
where $s(u_t)$ is a two-layer salience MLP producing a scalar logit and $tau_w = 0.05$ is the *write dead-zone threshold* (linearly annealed from $0 -> 0.05$ during training steps 200–600 to ensure clean cold-start gradients). Crucially, on compaction marker turns we explicitly freeze the recurrent update ($z_t equiv 0$), guaranteeing mathematically zero compaction drift.

== Residual Latent-Attention Workspace for Conditionals
When a turn states a conditional rule ("execute $A$, unless $X$ occurred, else $B$"), pooling the turn into a single vector conflates $A$ and $B$, and a single dot-product readout cannot execute a two-hop conditional branch. To recover compositional conditionals within the *same* 1 KB state budget, we introduce `ResLatentAttn_1KB`, maintaining $K = 4$ latent registers $Z_(t-1) in RR^(4 times 128)$ (`1,024 B`, 1.55M parameters—3.8#sym.times fewer than the 512d flat GRU):
1. *Token-Level Residual Cross-Attention Write:* Each register attends directly over unpooled turn tokens $H_t$ via $u_"lat" = u_t + 0.5 "CrossAttn"("LN"(Z_(t-1) + P_"anch"), H_t)$, allowing distinct registers to extract default action $A$, fallback action $B$, and trigger event $X$ separately while staying aligned with the shared vector space.
2. *Per-Register Salience:* Replacing scalar $s(u_t)$ with a vector head `Linear(d_lat, 4)` permits flat-policy registers to close on non-rule turns without suppressing event registers.
3. *Zero-Initialized Latent Reasoning Block:* At query time, a 2-layer, 4-head Transformer encoder runs once over `[Z_0, Z_1, Z_2, Z_3, q]` ($O(1)$ latency, `<0.1 ms`):
$ h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0, Z_1, Z_2, Z_3, q])_(-1). $
Initializing $alpha = 0$ preserves step-1 shared-space readout alignment ($h_"base"$) while enabling two-hop conditional resolution as training progresses.

== Decoupled Two-Stage Training and Zero-LoRA Injection
Direct language-modeling backpropagation through 24–36 frozen decoder layers attenuates recurrent gate gradients (`z_dist = 0.434`). We decouple optimization into:
- *Stage 1 (Recurrent Memory Warmup, 37–70 s):* Train the GRU with per-slot masked cross-entropy and intermediate compaction-boundary supervision (supervising active policies at intermediate boundaries breaks multi-step BPTT cold-start). Thereafter, all recurrent weights are frozen.
- *Stage 2 (Frozen-Backbone Alignment, 40–104 s):* Project the frozen memory state $M_T$ into 8 soft memory tokens $M_"toks" in RR^(8 times d_"llm")$ and align them with the frozen LLM via three ablated injection placements: *(A)* `L0` input soft prefix + rank-16 LoRA; *(B)* *Zero-LoRA Mid-Layer Gated Cross-Attention* hooked at three mid/upper decoder blocks (`L16/24/30` on Qwen3-4B; `L14/20/24` on Qwen2.5-7B-1M), leaving 100% of base weights and early MoE routers untouched; and *(C)* *Zero-LoRA Top-Layer Direct KV Memory* (`L24..35`), projecting $M_T$ directly into key/value banks for compatibility with KV-splicing engines.

== Query-Conditioned Read Dead-Zone and KL Preservation
When a static cross-attention gate $tanh(alpha)$ is trained solely on short memory-recall queries, it unconditionally shifts the decoder distribution toward short policy tokens even on unrelated prompts. We resolve this symmetric failure mode by introducing a *per-token query read dead-zone gate* inside each mid-layer cross-attention block:
$ g_"read" (h) = "ReLU"(sigma(w_g^top "LN"(h) + b_g) - tau_r) / (1 - tau_r), $
$ h <- h + (g_"read" (h) dot tanh(alpha)) dot.o "CrossAttn"("LN"(h), M_"toks"), $
with $tau_r = 0.10$ at inference. On 35% of Stage-2 steps, we pass generic non-memory coding, conceptual, and elementary reasoning prompts (strictly disjoint from GSM8K test items) with an *active* session memory $M_T$ loaded, minimizing
$ cal(L)_"preserve" = "KL"(p_"mem" || p_"base") + 0.5 EE[g_"read" (h)], $
where $p_"base"$ is obtained from the unmodified frozen backbone (`M_toks = None`).

= Experimental Setup

All experiments were executed on a single 32 GB NVIDIA RTX 5090 using PyTorch 2.9.1, Transformers 5.20.2, and Siphon 0.3.1. Table I summarizes all evaluated models and training configurations.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE I — #smallcaps[Evaluated Models, Attachment Modes, and Training Budgets]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (1.75fr, 1.55fr, auto, auto, auto),
    inset: 4.0pt,
    stroke: none,
    align: (left, left, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Role / Mode*], [*Context*], [*Attachment*], [*Train Time*],
    table.hline(stroke: 0.6pt),
    [Laminar-458M (`24L`)], [Attached (`K = 1` / 7 architectures)], [4k], [`L0` Prefix], [\~45 s],
    [Qwen3-4B-Instruct (`36L`)], [Attached (`0`-LoRA Mid Cross-Attn)], [256k], [`L16/24/30`], [43 s],
    [Qwen2.5-7B-Instruct-1M (`28L`)], [Attached (`0`-LoRA Dual DZ + KL)], [1M], [`L14/20/24`], [104 s],
    [Muse-Glimmer-1.5-30B (`52L`)], [Unmodified Siphon (`Nvfp4`)], [1M], [Baseline], [—],
    [Qwen4-35B-A3B (`40L` MoE)], [Unmodified Siphon (`nvfp4-host`)], [1M], [Baseline], [—],
    [NemoChonk-Nano-95B-A7B (`72L`)], [Unmodified Siphon (`512K/1M`)], [1M], [Baseline], [—],
    table.hline(stroke: 1.0pt),
  )
]

*Zero-Leakage Evaluation Protocol:* All recurrent models are trained exclusively on short 2–3 compaction episodes (\~21–25 turns, template set A) with zero gate supervision. Evaluation uses 100% unseen query and directive paraphrases (template set B), unseen realistic engineering distractors (git diffs, pytest logs, stack traces, Prometheus metrics, and JSON tool outputs), unseen pragmatic decoys, chained triple overrides ($A -> B -> C$), and zero prior history tokens in the prompt. Open-vocabulary zero-shot evaluation tests 100% never-seen entity strings (`rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`). Out-of-domain non-regression is measured on 40 test problems from `openai/gsm8k` [9] (greedy decoding, `max_new_tokens = 256`).

= Experimental Results

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("ieee_fig1_overview.svg", width: 100%),
    caption: [
      Headline evaluation summary on a single 32 GB RTX 5090. (a) Comparison of native prose `/compact`, continuous sigmoid gating, native 128k full context, and our Dual Dead-Zone 512 B–1 KB memory across 512 compactions (\~925k session tokens) on Qwen2.5-7B-1M, 8C compaction across 4B–95B baselines, 16C conditional logic, and 1,000-entity zero-shot transfer. (b) Latency and compliance trade-off across 64k–1M contexts. (c) Out-of-domain GSM8K accuracy with active 512C memory continuously attached to Qwen2.5-7B-1M.
    ]
  )
]

== Comparative Memory Architecture Benchmark (Laminar-458M)
Table II compares seven memory architectures trained identically on 2–3 compactions and evaluated zero-shot at 4C (29 turns), 8C (59 turns, 2.8#sym.times), 16C (107 turns, 5.2#sym.times), and zero-shot never-seen entities. Non-recurrent and lossy text baselines remain near 25% chance. Titans fast-weight test-time training adapts selectively to failure traps (64%) but fails multi-slot overrides (27.3% overall). Multi-slot `G-MemLLM (K = 8, 4 KB)` reaches 77.4% at 16C but exhibits 8#sym.times higher distractor gate leakage (`0.0770`) due to `softmax` routing drift under unseen paraphrases. Our single-slot Residual GRU (`K = 1`, 512 B) achieves *98.8% / 99.1% / 96.9%* (+19.5 points over `K = 8` at 16C with 8#sym.times less state) and learns an unsupervised distractor gate of `0.0094`. In end-to-end free-form greedy generation (`8` soft prefix tokens, `0` history tokens), Laminar-458M rises from 22.7%–26.0% (no memory) to *76.7% / 76.7% / 77.0%* across 4C/8C/16C (90–95% multi-token failure-trap generation, `z_dist = 0.0009`, `z_compact = 0.0004`).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE II — #smallcaps[Seven-Architecture Compaction Benchmark (Laminar-458M)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.2fr, 0.8fr, 0.75fr, 0.75fr, 0.75fr, 0.85fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Architecture*], [*State*], [*4C*], [*8C*], [*16C*], [*Zero-Shot*],
    table.hline(stroke: 0.6pt),
    [No Memory (Hard `/compact`)], [0 B], [22.6%], [24.6%], [24.1%], [24.0%],
    [ConPACT Lossy (17% retention) [1]], [4+2 tok], [29.0%], [26.2%], [24.4%], [25.8%],
    [RMT (`K = 4` memory tokens) [6]], [2 KB], [22.3%], [24.8%], [24.2%], [23.6%],
    [Titans Fast-Weight TTT [5]], [8 KB], [29.8%], [27.9%], [27.3%], [27.7%],
    [G-MemLLM (`K = 8` routed slots) [3]], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
    [Surprise Dual-Slot (`K = 2`)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
    [*Residual GRU (`K = 1`, Ours)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
    table.hline(stroke: 1.0pt),
  )
]

== Write-Tap, Open-Vocabulary Scaling, and Injection Placement
Table III summarizes our ablations on frozen Qwen3-4B-Instruct (256k). Tapping early layer `L8` alone achieves 100% static retention but degrades on semantic overrides (79.0% at 4C), whereas late layer `L24` excels at overrides (96.8%) while losing lexical precision (91.0% retention). Combining both via the dual tap (`L8 + L24 + wte`) achieves *99.3% / 98.5% / 95.0%* across 4C/8C/16C and raises zero-shot recall from 40.2% to 51.7%.

To test whether fixed-width latent memory generalizes beyond closed vocabularies, we scaled training diversity from 20 to 1,000+ synthetic entities strictly disjoint from the evaluation entity pool. Zero-shot recall on 100% never-seen entities rose to 64.3% (4C) / 59.8% (8C) at 512 B and *72.2% (4C) / 71.6% (8C)* at 1 KB—with *94.5%* recall on never-seen failure-trap commands.

Comparing Stage-2 injection placements using the identical frozen 512 B GRU state, *Zero-LoRA Mid-Layer Gated Cross-Attention (`L16/24/30`)* matches or exceeds `L0` soft prefix + rank-16 LoRA (*87.2%* vs. 86.8% exact free-form generation at 16C, *100.0%* failure-trap recall across 4C/8C/16C), trains 2#sym.times faster (43 s vs. 87 s), and runs at *11.1 ms TTFT* in flat 8.37 GB VRAM. Top-Layer Direct KV Memory (`L24..35`, 0 LoRA) achieves 85.6% / 86.0% / 83.6% (100.0% trap recall) in 11.3 ms. On the same Qwen3-4B model, raw 64k context requires 23.1 s (91.7%, 18.0 GB VRAM), raw 128k OOMs, and native live `/compact` collapses to 13.3% (4C) / 6.7% (8C).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE III — #smallcaps[Write-Tap, Open-Vocabulary Scaling, and Injection Placement (Qwen3-4B-Instruct)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.72fr, 0.68fr, 1.25fr, 1.05fr, 0.72fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Configuration (Qwen3-4B-Instruct)*], [*State*], [*4C / 8C / 16C*], [*Zero-Shot / Trap*], [*TTFT*],
    table.hline(stroke: 0.6pt),
    [Native Raw 64k / 128k Context], [9.4 GB], [91.7% / OOM], [—], [23.1 s],
    [Native Live `/compact` (4C / 8C)], [\~0.5 KB], [13.3% / 6.7%], [—], [\~35 ms],
    table.hline(stroke: 0.4pt),
    [Write-Tap `L8` (20 train entities)], [512 B], [91.3 / 90.6 / 89.6%], [40.2%], [`<1 ms`],
    [Write-Tap `L24` (20 train entities)], [512 B], [95.1 / 92.2 / 88.1%], [44.8%], [`<1 ms`],
    [*Dual Tap `L8 + L24 + wte` (20 entities)*], [*512 B*], [*99.3 / 98.5 / 95.0%*], [*51.7%*], [`<1 ms`],
    [Open-Vocab 1,000+ entities (512 B)], [512 B], [—], [64.3 / 59.8%], [`<1 ms`],
    [*Open-Vocab 1,000+ entities (1 KB)*], [*1 KB*], [—], [*72.2 / 71.6%*], [`<1 ms`],
    table.hline(stroke: 0.4pt),
    [Placement A: `L0` Soft Prefix + `r = 16` LoRA], [512 B], [87.6 / 88.0 / 86.8%], [100.0% trap], [13.1 ms],
    [*Placement B: Mid-Layer Cross-Attn (0 LoRA)*], [*512 B*], [*86.0 / 84.8 / 87.2%*], [*100.0% trap*], [*11.1 ms*],
    [Placement C: Top-Layer Direct KV (0 LoRA)], [512 B], [85.6 / 86.0 / 83.6%], [100.0% trap], [11.3 ms],
    table.hline(stroke: 1.0pt),
  )
]

== Multi-Rule Capacity Law, Pragmatic Decoys, and Conditionals
To evaluate whether early lexical features in the dual write-tap cause false writes on pragmatic decoys, we constructed an 8-policy benchmark combining standing rules, permanent overrides, unseen ephemeral/negated/counterfactual decoys, and two cross-turn conditional policies. `Early-Only (L8)` collapsed (26.2%, `z_dist = 1.000`) and `Late-Only (L28)` lost lexical grounding (25.1%). By contrast, `Dual-Tap (L8 + L24 + wte)` achieved *95.5% retention, 82.8% permanent override, and 95.5% unseen pragmatic-decoy resistance* (74.8% overall at 4C, 73.0% at 16C), spontaneously learning unsupervised gate shutdowns of `z = 0.000` (negated), `0.001` (counterfactual), `0.002` (distractor), and `0.032` (ephemeral) versus `0.320` on binding directives—confirming that the `0.45·L24` semantic component governs priority and lifetime gating.

Sweeping state bandwidth from 256 B to 4 KB across $N in \{4, 8, 12\}$ concurrent policies (Fig. 2b), *1 KB (`512d`, 85–128 B/rule)* emerges as the sharp Pareto optimum (`N = 4`: 70.2% at 4C / 73.2% at 8C; `N = 8`: 74.8%; `N = 12`: 70.2% with 88.2% retention and 86.8% decoy resistance). Below \~64 B/rule, permanent overrides fail first (12–22%) due to superposition crowding while static retention remains \~90%; above 2 KB, over-parameterization degrades generalization.

Table IV evaluates cross-turn conditional policies ("execute A unless X occurred, else B"). Single-vector `FlatGRU` (23.8% at 16C) and `BilinearGRU` (35.0% even with factual event QA) fail to separate default and fallback actions. At the exact same 1 KB state budget (1.55M parameters), `ResLatentAttn_1KB` (`4 × 128d`) improves conditional accuracy to 47.8% without factual event QA and *69.2% (4C) / 69.6% (8C) / 70.2% (16C)* (+46.4 points, zero decay) when realistic factual event QA ("Did X occur?") is included during training (still zero gate labels), outperforming `8 × 128d` (49.0% at 16C) due to lower multi-slot routing drift.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE IV — #smallcaps[Cross-Turn Conditional Policy Recovery (Qwen3-4B, N = 8)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.35fr, 0.75fr, 0.75fr, 0.75fr, 0.75fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Architecture (N = 8, 2 Conditional Policies)*], [*State*], [*4C*], [*8C*], [*16C*],
    table.hline(stroke: 0.6pt),
    [`FlatGRU` (`1×512d`, 5.91M params, no FactQA)], [1 KB], [28.3%], [23.3%], [23.8%],
    [`BilinearGRU` + FactQA (12.21M params)], [1 KB], [34.2%], [34.0%], [35.0%],
    [`ResLatentAttn` (`4×128d`, 1.55M params, no FactQA)], [1 KB], [47.7%], [50.8%], [47.8%],
    [*`ResLatentAttn` + FactQA (`4×128d`, 1.55M params)*], [*1 KB*], [*69.2%*], [*69.6%*], [*70.2%*],
    [`ResLatentAttn` + FactQA (`8×128d`)], [2 KB], [56.2%], [58.3%], [49.0%],
    table.hline(stroke: 1.0pt),
  )
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("ieee_fig2_scaling_pareto.svg", width: 100%),
    caption: [
      Horizon scaling and state-bandwidth trade-offs. (a) Zero-shot extrapolation on Qwen2.5-7B-Instruct-1M from 4C (33 turns) to 512C (3,853 realistic git-diff, stack-trace, and JSON log turns; \~925k session tokens): continuous sigmoid gating collapses from 98.6% to 23.4%, whereas Write Dead-Zone gating ($tau_w = 0.05$) maintains 99.0% probe accuracy and 85.3% zero-LoRA free-form generation accuracy (13.1 ms TTFT). (b) Multi-rule recall versus state size across $N in \{4, 8, 12\}$ simultaneous policies on Qwen3-4B, identifying 1 KB (85–128 B/rule) as the Pareto optimum.
    ]
  )
]

== 512-Compaction (\~1M-Token) Extrapolation and GSM8K Non-Regression on Qwen2.5-7B-Instruct-1M
Table V and Fig. 2a report apples-to-apples experiments on native 1M-context Qwen2.5-7B-Instruct-1M (7.6B, 28L/3584d), adding chained triple overrides ($A -> B -> C$) and realistic multi-line engineering log distractors across horizons up to 512 compactions (3,853 turns, \~925k session tokens).

1. *Native Full-Context and Compaction Baselines:* Raw uncompacted Qwen2.5-7B-1M achieves 91.7% at 4k (268 ms) and 64k (16.38 s), but drops to *75.0%* at 128k (50.0% on single and triple overrides) while requiring *56.58 s TTFT* and 27.36 GB VRAM. Native live `/compact` collapses to 37.5% at 4C and *19.4%* at 16C (8.3% retention, 16.7% triple override, 0.0% failure trap).
2. *Write-Side Exponential Decay vs. Dead-Zone Gating:* Trained only on 2–3 compactions (\~25 turns), the continuous sigmoid 512 B GRU (`tau_w = 0.00`, `z_dist = 0.0064`) tracks our theoretical decay curve closely: 98.2% (4C) #sym.arrow.r 98.6% (16C) #sym.arrow.r 77.9% (64C) #sym.arrow.r 54.9% (128C) #sym.arrow.r 35.0% (256C) #sym.arrow.r *23.4%* at 512C. Enabling the Write Dead-Zone ($tau_w = 0.05$) lowers `z_dist` 25#sym.times (`0.00026`) and holds *98.3% / 97.9% / 98.4% / 97.6% / 97.1% / 99.0%* across 4C #sym.arrow.r 512C (+75.6 points at 512C; 100% retention, 96.9% single and triple overrides, 100% decoy resistance, 100% failure traps).
3. *Read-Side Non-Regression on GSM8K:* Attaching the frozen 512 B Dead-Zone GRU to Qwen2.5-7B-1M via static-gate zero-LoRA mid-layer cross-attention (`L14/20/24`, 47 s Stage-2 training) yields 89.3% (4C) / 88.7% (16C) / 86.0% (512C) free-form generation in 12.8 ms—but collapses out-of-domain GSM8K accuracy from *67.5% (27/40)* to *2.5% (1/40)* when active memory stays attached. Replacing the static scalar with our *Query Read Dead-Zone Gate ($tau_r = 0.10$) + 35% generic-prompt KL preservation* shuts `g_read = 0.00000` on GSM8K—restoring *exact 27/40 (67.5%) bit-for-bit parity*—while maintaining `g_read = 0.323` on policy queries and *86.0% (4C) / 86.7% (16C) / 85.3% (512C)* free-form generation (90% retention, 88% triple override, 92% decoy resistance) in *13.1 ms TTFT* (4,319#sym.times faster and +10.3 points higher than native raw 128k, and +65.9 points over live `/compact` 16C).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE V — #smallcaps[End-to-End Evaluation on Qwen2.5-7B-Instruct-1M (7.6B, Native 1M Context)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.30fr, 1.00fr, 1.05fr, 0.90fr, 0.90fr, 0.65fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Qwen2.5-7B-Instruct-1M Mode*], [*Horizon*], [*Overall*], [*Triple Ovr.*], [*TTFT*], [*GSM8K*],
    table.hline(stroke: 0.6pt),
    [Native Raw 4k / 64k Context], [4k / 64k], [91.7 / 91.7%], [75.0 / 100%], [0.27 / 16.4 s], [67.5%],
    [Native Raw 128k Context (27.4 GB)], [128k], [75.0%], [50.0%], [56.6 s], [67.5%],
    [Native Live `/compact` (4C / 16C)], [4C / 16C], [37.5 / 19.4%], [75.0 / 16.7%], [52.2 ms], [67.5%],
    table.hline(stroke: 0.4pt),
    [Continuous Sigmoid 512 B Probe], [16C #sym.arrow.r 512C], [98.6 #sym.arrow.r 23.4%], [97 #sym.arrow.r 34%], [`<1 ms`], [—],
    [*Write Dead-Zone 512 B Probe*], [*512C (\~1M)*], [*99.0%*], [*96.9%*], [*`<1 ms`*], [—],
    [0-LoRA Mid Cross-Attn (Static Gate)], [16C / 512C], [88.7 / 86.0%], [84.0 / 88.0%], [12.8 ms], [2.5%],
    [*0-LoRA Dual Dead-Zone + KL*], [*16C / 512C*], [*86.7 / 85.3%*], [*84.0 / 88.0%*], [*13.1 ms*], [*67.5%*],
    table.hline(stroke: 1.0pt),
  )
]

== Unmodified 30B–95B Long-Context Baselines (Siphon)
Table VI verifies whether scaling to 30B–95B native 1M-context models removes the compaction problem on a 32 GB RTX 5090. Uncompacted Qwen4-35B-A3B (`nvfp4-host`) achieves 100.0% accuracy up to 943,477 tokens, but cold prefill rises from 5.34 s (124k, 23.3k tok/s) to 74.4 s (511k) and *180.3 s (3.0 min)* at \~1M tokens. Under tight 128-token rolling summaries, Qwen4-35B-A3B drops -56 points to 44.0% (8C); even with generous 222-token summaries across 512k (8#sym.times 64k) and 1M (16#sym.times 64k), conditional accuracy drops from 100% to 50.0%. Both 95B-parameter NemoChonk-Nano-95B-A7B and 30B Muse-Glimmer-1.5 achieve 100% in short raw context yet suffer severe compaction degradation: NemoChonk-95B collapses to *42.9%* at 8C (0.0% conditional, 25.0% override, 50.0% retention and failure trap), while Muse-30B drops to 64.3% (4C) / 71.4% (8C) with 0–25% override accuracy and 168.9 s raw prefill at 64k.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE VI — #smallcaps[Unmodified 30B–95B 1M-Context Baselines (Siphon, 32 GB RTX 5090)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.55fr, 0.90fr, 0.95fr, 1.00fr, 1.05fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Unmodified Siphon Model*], [*Horizon*], [*Overall*], [*Ovr. / Cond.*], [*TTFT*],
    table.hline(stroke: 0.6pt),
    [Qwen4-35B-A3B Raw (124k / 511k / 943k)], [124k–1M], [100.0%], [100 / 100%], [5.3 / 74 / 180 s],
    [Qwen4-35B-A3B `/compact` 128t (8C)], [8C], [44.0%], [40 / 40%], [32.2 ms],
    [Qwen4-35B-A3B `/compact` 222t (1M)], [16 #sym.times 64k], [92.9%], [100 / 50%], [36.2 ms],
    [NemoChonk-Nano-95B Raw 13k], [13k], [100.0%], [100 / 100%], [16.9 s],
    [NemoChonk-Nano-95B `/compact` (4C / 8C)], [4C / 8C], [64.3 / 42.9%], [0–25 / 0%], [388 ms],
    [Muse-Glimmer-30B Raw 13k (64k: 168.9 s)], [13k], [100.0%], [100 / 100%], [15.5 s],
    [Muse-Glimmer-30B `/compact` (4C / 8C)], [4C / 8C], [64.3 / 71.4%], [0–25 / 50%], [309 ms],
    table.hline(stroke: 1.0pt),
  )
]

= Discussion and Limitations

*Symmetric Dual Dead-Zone Principle:* A unifying finding across our experiments is that continuous sigmoid gates leak residual probability mass ($epsilon approx 10^(-3)$–$10^(-1)$) on every irrelevant step. On the write path, small distractor leakage compounds geometrically over thousands of noisy turns, erasing early policies by 1M tokens. On the read path, residual cross-attention leaks policy-token priors into unrelated reasoning prompts, collapsing GSM8K. Imposing lightweight dead-zone thresholds on *both* write ($tau_w = 0.05$) and query read ($tau_r = 0.10$ with KL preservation) achieves exact silence when memory is irrelevant (`z_dist = 0.00026`, `g_read = 0.00000`) while preserving high-bandwidth recall when queried.

*Practical Hybrid Deployment:* In production agent systems, an auditable textual constraint register [1] should guard immutable safety boundaries, while a compaction-frozen `512 B–1 KB` Dual Dead-Zone GRU / `4×128d` Latent-Attention sidecar handles high-churn overrides, pragmatic filtering, and runtime failure traps at $O(1)$ latency (\~11–13 ms) and flat VRAM.

*Limitations:* Two boundaries qualify our findings. First, while end-to-end attachment was validated across a 16.6#sym.times parameter span (`458M -> 4B -> 7.6B-1M`), the 30B–95B Siphon models were evaluated only as unmodified inference baselines because `modelopt` NVFP4 checkpoints lack native PyTorch autograd support on 32 GB GPUs; because `0`-LoRA mid-layer cross-attention leaves all base weights and MoE routers frozen, extending attachment to 30B–95B MoEs requires only a lightweight runtime mid-layer hook on a larger-memory node rather than base-weight LoRA fine-tuning. Second, our open-vocabulary (72.2%), conditional (70.2%), and 512C (85.3%) evaluations rely on structured multi-rule and realistic noisy engineering-log benchmarks rather than unconstrained multi-hour SWE-bench or OSWorld trajectories, which remains important future work.

= Conclusion

We demonstrated that native 256k–1M context windows and 30B–95B MoE scale do not eliminate governance collapse under rolling context compaction or prefill latency walls on single-GPU hardware. By combining dual-tap per-token centering, compaction-frozen Write Dead-Zone Residual GRU gating, a 1 KB (`4×128d`) Residual Latent-Attention Workspace for conditionals, and Query Dead-Zone zero-LoRA mid-layer cross-attention with KL preservation, a 512 B–1 KB sidecar attached to 100% frozen Qwen2.5-7B-Instruct-1M sustains 85.3% free-form generation across 512 hard compactions (\~925k session tokens) in 13.1 ms TTFT with exact 67.5% GSM8K capability parity—exceeding native 128k full context by +10.3 points at 4,319#sym.times lower latency.

#heading(numbering: none)[Acknowledgment and Availability]

This work was conducted independently without external funding; the author declares no competing financial interests. All training, evaluation, and baseline scripts are openly available at `https://github.com/hxyulin/laminar-lm` under the `world_model/` directory.

#heading(numbering: none)[References]

#set par(first-line-indent: 0pt, hanging-indent: 1.6em, leading: 0.52em)
#text(size: 8.8pt)[
  [1] Z. Wang, Y. Zhang, D. Lee, N. Baracaldo, and Y. Yang, "Lost in Context Compaction: When LLM Systems Drop Side Constraints," _arXiv preprint arXiv:2608.11242_, 2026.

  [2] A. Yang _et al._ (Qwen Team), "Qwen2.5-1M Technical Report," _arXiv preprint arXiv:2501.15383_, 2025.

  [3] X. Xu, "G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models," _arXiv preprint arXiv:2602.00015_, 2026.

  [4] L. Sheng, Y. Zhang, W. Ma, Y. Shi, T. Huang, X. Wang, A. Zhang, K. Shen, and T.-S. Chua, "When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning," _arXiv preprint arXiv:2602.10560_, 2026.

  [5] A. Behrouz, P. Zhong, and V. Mirrokni, "Titans: Learning to Memorize at Test Time," _arXiv preprint arXiv:2501.00663_, 2025.

  [6] A. Bulatov, Y. Kuratov, and M. Burtsev, "Recurrent Memory Transformer," in _Advances in Neural Information Processing Systems (NeurIPS)_, 2022.

  [7] M. Fu, G. Zhang, X. Xue, Y. Li, Z. He, S. Huang, X. Qu, Y. Cheng, and Y. Yang, "LatentMem: Customizing Latent Memory for Multi-Agent Systems," _arXiv preprint arXiv:2602.03036_, 2026.

  [8] J.-B. Alayrac _et al._, "Flamingo: A Visual Language Model for Few-Shot Learning," in _Advances in Neural Information Processing Systems (NeurIPS)_, 2022.

  [9] K. Cobbe _et al._, "Training Verifiers to Solve Math Word Problems," _arXiv preprint arXiv:2110.14168_, 2021.
]
