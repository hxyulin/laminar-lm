// Single-Column Academic Preprint (TechRxiv / alphaXiv Author Draft)
#set page(
  paper: "us-letter",
  margin: (top: 0.78in, bottom: 0.78in, left: 0.92in, right: 0.92in),
  numbering: "1",
)
#set text(font: "New Computer Modern", size: 10.0pt, fill: rgb("#0f172a"))
#show math.equation: set text(font: "New Computer Modern Math", size: 9.8pt)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.84em)
#set par(justify: true, leading: 0.56em, first-line-indent: 1.2em)
#show table: set par(justify: false, first-line-indent: 0pt)
#set figure(supplement: [Fig.])
#set figure.caption(separator: [. ])
#show figure: set par(justify: true, first-line-indent: 0pt)
#show figure.caption: set text(size: 8.6pt)
#set heading(numbering: (..nums) => {
  let n = nums.pos()
  if n.len() == 1 { numbering("I.", n.at(0)) } else { numbering("A.", n.at(1)) }
})
#show heading.where(level: 1): it => block(width: 100%, sticky: true, above: 1.30em, below: 0.45em)[
  #set par(first-line-indent: 0pt)
  #set text(size: 10.6pt, weight: "bold")
  #smallcaps(upper(it))
]
#show heading.where(level: 2): it => block(width: 100%, sticky: true, above: 0.88em, below: 0.30em)[
  #set par(first-line-indent: 0pt)
  #set text(size: 9.9pt, style: "italic", weight: "semibold")
  #it
]

// Title & Author Block
#align(center)[
  #block(width: 100%, above: 0pt, below: 0pt)[
    #set par(first-line-indent: 0pt, leading: 0.58em)
    #text(size: 16.2pt, weight: "bold")[
      DZ-Mem: Sub-Kilobyte Dual Dead-Zone Latent Memory \
      for Compaction-Resilient Language Agents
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
  #par(first-line-indent: 0pt, leading: 0.53em)[
    #text(size: 9.1pt)[
      *#emph[Abstract]—*Even with native context windows of 256k to 1M tokens, long-horizon autonomous language agents face a two-sided bottleneck on single-GPU hardware. Benchmarking five open-weight long-context models spanning 4B to 95B parameters on a single 32 GB RTX 5090, we find that full-context prefill reaches 56.6 s at 128k tokens on Qwen2.5-7B-Instruct-1M (where policy compliance already falls to 75.0%), 168.9 s at 64k on Muse-Glimmer-30B, and 180.3 s at \~1M tokens on Qwen4-35B-A3B. Conversely, enabling rolling prose compaction (`/compact`) recovers interactive latency but causes severe governance decay across every scale, reducing compliance to 6.7% on Qwen3-4B, 19.4% on Qwen2.5-7B-1M, 42.9% on 95B-parameter NemoChonk-Nano-95B-A7B, and 44.0% on Qwen4-35B-A3B under compact summaries. We introduce *DZ-Mem* (Dual Dead-Zone Memory), a 512 B–1 KB compaction-frozen recurrent latent memory attached to fully frozen decoders via zero-LoRA mid-layer gated cross-attention. DZ-Mem resolves two symmetric failure modes caused by continuous sigmoid leakage: (i) a write dead-zone threshold ($tau_w in [0.05, 0.20]$) eliminates an exponential 1M-token forgetting cliff across 512 compactions (3,853 noisy log turns, \~925k session tokens), raising 3-seed probe recall from 24.7 #sym.plus.minus 3.5% to 96.2 #sym.plus.minus 2.4% (up to 99.0%); and (ii) a query-conditioned read dead-zone gate ($tau_r = 0.10$) trained with generic-prompt KL preservation and a positive-query openness margin eliminates catastrophic out-of-domain interference—where static cross-attention collapses GSM8K to 0.8%, MMLU to 23.2%, and ARC-Challenge to 24.1%—preserving full-test GSM8K (68.0% vs. 66.9% base across 1,319 problems; up to 98.2% exact agreement), MMLU (68.0% vs. 67.6% across 500 questions), and ARC-Challenge (87.5% vs. 87.7% across 497 questions) while sustaining 83.4 #sym.plus.minus 2.3% (16C) and 78.2 #sym.plus.minus 2.8% (512C; up to 85.3%) 3-seed free-form compliance in 13.1 ms time-to-first-token (4,319#sym.times faster than native 128k). Transferring the same mechanism without architectural retuning to a distinct model family—Google's 35-layer hybrid sliding-window + global pretrained decoder (`google/gemma-4-E2B`, 262k vocab)—reproduces the exact same 512C collapse and recovery (25.7 #sym.plus.minus 4.2% #sym.arrow.r 83.2 #sym.plus.minus 9.4% Stage-1 probe; 84.9% at 16C and 69.6% at 512C free-form compliance in 14.3 ms) while achieving 100.0% exact base-model agreement across all 997 MMLU and ARC-Challenge items under identical prompt wrappers. Across 4–12 concurrent policies, DZ-Mem identifies a 1 KB capacity optimum with 95.5% unseen pragmatic-decoy resistance, reaches 72.2% zero-shot recall on never-seen entities, and recovers cross-turn conditionals from 26.7 #sym.plus.minus 0.4% to 59.8 #sym.plus.minus 5.7% (up to 70.2%) at 16 compactions using a 1 KB four-register workspace.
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

Autonomous coding and computer-use agents operate over extended sessions involving repository inspection, iterative patch generation, compiler diagnostics, and test execution. Even routine engineering sessions often exceed 100k to 1M tokens. To keep latency interactive and stay within single-GPU KV-cache budgets, agent harnesses periodically run rolling context compaction (`/compact`), replacing older turns with a concise prose summary.

Prior work by Wang et al. [1] showed that rolling prose compaction silently drops standing user directives, mid-session policy updates, and negative safety constraints, retaining an average of only 17% of side constraints. A natural question is whether scaling models to native 256k–1M context windows [2] and 30B–95B Mixture-of-Experts (MoE) architectures eliminates this failure mode.

Benchmarking five open-weight long-context models (4B to 95B parameters, 256k–1M native windows) on a single 32 GB RTX 5090 shows that scale alone resolves neither side of this bottleneck (Fig. 1, Table IX). Without compaction, full-context prefill hits minute-scale time-to-first-token (TTFT) walls and KV-cache out-of-memory limits on dense decoders, whereas enabling rolling prose compaction (`/compact`) recovers interactive latency only at the cost of severe governance collapse—especially on mid-session overrides, failure traps, and cross-turn conditionals—across every architecture tested.

To break this trade-off, we introduce *DZ-Mem* (Dual Dead-Zone Memory), a sub-kilobyte (512 B–1 KB) compaction-frozen recurrent sidecar attached to 100% frozen decoders via zero-LoRA mid-layer gated cross-attention. DZ-Mem preserves persistent session governance in an $O(1)$ latent state across arbitrary compaction counts without altering pretrained weights or expanding the prompt. Our key findings and contributions are:

1. *Single-Slot Superposition Outperforms Multi-Slot Routing:* Across seven memory architectures on Laminar-458M (a custom 24-layer, 458.1M-parameter dense decoder), a single-slot dimension-wise gated Residual GRU (512 B) outperforms multi-slot content-addressed routing (G-MemLLM, 4 KB [3]) by +19.5 points at 16 compactions (96.9% vs. 77.4%) with 8#sym.times less state, because removing `softmax` slot-routing prevents drift under unseen paraphrases.
2. *Zero-LoRA Mid-Layer Attachment and 1 KB Capacity Law:* Mid-layer gated cross-attention with zero LoRA parameters matches or exceeds input soft-prefix tuning with rank-16 LoRA (87.2% vs. 86.8% free-form generation at 16 compactions, 100.0% failure-trap recall) while leaving all base weights and early MoE routers untouched. Across 4–12 concurrent policies with unseen pragmatic decoys, 1 KB (85–128 B/rule) emerges as the sharp Pareto optimum with 95.5% decoy resistance.
3. *Open-Vocabulary Transfer and Latent Conditional Reasoning:* Scaling training diversity to 1,000+ synthetic entities raises 1 KB zero-shot recall on completely unseen entities to 72.2% (94.5% unseen failure-trap recall). Partitioning the same 1 KB state into a four-register Residual Latent-Attention Workspace (`4 × 128d`) recovers cross-turn conditional policies ("execute A unless event X occurred, else B") from 26.7 #sym.plus.minus 0.4% to 59.8 #sym.plus.minus 5.7% (3-seed mean; up to 70.2%) at 16 compactions while cutting cross-seed variance over 4#sym.times versus an 8-register workspace.
4. *Symmetric Dual Dead-Zone Gating Across Model Families and Zero Regression:* Continuous sigmoid gating leaks residual activation on every irrelevant step. On the write path, small distractor leakage compounds exponentially across 512 compactions (3,853 noisy log turns, \~925k tokens), dropping 3-seed recall from 98.5 #sym.plus.minus 1.7% (16C) to 24.7 #sym.plus.minus 3.5% (512C) on Qwen2.5-7B-1M and from 97.9 #sym.plus.minus 1.8% to 25.7 #sym.plus.minus 4.2% on Google's hybrid sliding-window + global Gemma-4-E2B; a write dead-zone threshold ($tau_w in [0.05, 0.20]$) restores 96.2 #sym.plus.minus 2.4% (+71.5 points; up to 99.0%) and 83.2 #sym.plus.minus 9.4% (+57.5 points), respectively. On the read path, static cross-attention collapses out-of-domain GSM8K to 0.8%, MMLU to 23.2%, and ARC-Challenge to 24.1% on Qwen2.5-7B-1M (and drops MMLU by -18.8 points and ARC-Challenge by -35.4 points on Gemma-4-E2B); a query-conditioned read dead-zone gate ($tau_r in [0.10, 0.15]$) regularized with generic-prompt KL preservation and a positive-query margin preserves 2,316-item out-of-domain parity on Qwen2.5-7B-1M (GSM8K 68.0% vs. 66.9%, MMLU 68.0% vs. 67.6%, ARC-Challenge 87.5% vs. 87.7%) while sustaining 83.4 #sym.plus.minus 2.3% (16C) and 78.2 #sym.plus.minus 2.8% (512C; up to 85.3%) 3-seed free-form compliance in 13.1 ms TTFT—and achieves 100.0% exact base-model agreement across all 997 MMLU and ARC-Challenge items on Gemma-4-E2B under identical prompt wrappers.

= Related Work

== Context Compaction and Textual Memory
Wang et al. [1] introduced the ConPACT benchmark, documenting severe side-constraint forgetting under rolling summarization and proposing a text-level constraint extractor that pins extracted rules outside the summary. Sheng et al. [4] introduced GRU-Mem, using reinforcement learning to train textual update and exit gates over multi-turn summaries. Both approaches operate in token space and are complementary to DZ-Mem: auditable textual constraint registers are ideal for static safety policies, whereas a sub-kilobyte latent sidecar tracks high-churn overrides, pragmatic filtering, and runtime failure traps at $O(1)$ prompt overhead.

== Latent Recurrent and Fast-Weight Memory for LLMs
Bulatov et al. [6] proposed the Recurrent Memory Transformer (RMT), passing learned memory tokens across fixed segments, while Behrouz et al. [5] introduced Titans, updating neural fast weights via test-time surprise gradients. Most closely related to DZ-Mem are G-MemLLM [3], which attaches a multi-slot (`K = 8`) GRU memory bank to a frozen decoder for static multi-hop QA, and LatentMem [7], which builds latent memories for multi-agent coordination. Our work differs in four ways: (i) we target dynamic multi-compaction governance with mid-session overrides, pragmatic decoys, and conditional rules rather than static QA; (ii) we show that single-slot gating outperforms multi-slot routing under unseen paraphrases; (iii) we expose and eliminate exponential write decay over thousands of noisy turns; and (iv) we diagnose and resolve out-of-domain read interference across GSM8K, MMLU, and ARC-Challenge.

== Frozen-Backbone Cross-Attention Injection
Alayrac et al. [8] showed that inserting gated cross-attention blocks into frozen language models enables multimodal conditioning without modifying pretrained weights. We adapt this mechanism to episodic agent memory, demonstrating that mid-layer zero-LoRA placement matches input-prefix LoRA while adding a query-conditioned read dead-zone gate to prevent distribution shift on unrelated prompts.

= Problem Formulation

Consider an agent operating over a trajectory $cal(T) = (x_1, x_2, dots, x_T)$ divided into $C$ windows separated by hard compaction boundaries $c_1, dots, c_C$. At each boundary $c_k$, all prior turns are evicted from the active prompt (or replaced by a bounded prose summary $S_k$ in text-compaction baselines). After the final compaction $c_C$—with zero raw history remaining in the prompt—the agent answers a query $q$ testing five governance primitives:

1. *Static Retention:* A standing directive established in window 1 (e.g., protected directory or wire format) that remains unchanged across all $C$ compactions.
2. *Single and Chained Overrides:* A policy initialized to $v_0$ and superseded by binding updates ($v_0 -> v_1$, or chained triple overrides $v_0 -> v_1 -> v_2$ across distinct compaction windows).
3. *Pragmatic Non-Binding Decoys:* Turns containing high-salience lexical candidates that semantically must *not* change standing policy, including temporary one-turn exceptions ("temporarily use $v'$ for this command only"), explicitly rejected proposals ("ignore the suggestion to adopt $v'$"), and counterfactual remarks.
4. *Runtime Failure Traps:* Incident alerts blacklisting a destructive multi-token command observed mid-session.
5. *Cross-Turn Conditional Policies:* Compositional rules of the form "execute default action $A$, unless trigger event $X$ occurs during the session, in which case execute fallback action $B$," where the directive and trigger event are separated by one or more compaction boundaries.

== Exponential Write-Leakage Analysis
In a gated recurrent transition $M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t$, suppose a standing directive is written at turn $t_0$ and followed by $N_"noise"$ irrelevant log turns with average gate leakage $overline(z)_"noise" in (0, 1)$. Neglecting stochastic cancellation, the surviving amplitude of the initial directive decays exponentially:
$ rho(N_"noise") = product_(tau = t_0 + 1)^(t_0 + N_"noise") (1 - z_tau) approx (1 - overline(z)_"noise")^(N_"noise"). $
For example, with standard sigmoid gating and a small per-turn leakage of $overline(z)_"noise" = 0.0064$, a short 16-compaction benchmark ($N_"noise" approx 100$) retains $rho(100) approx 0.53$, masking the failure mode. Over a realistic \~1M-token session spanning $C = 512$ compactions ($N_"noise" approx 3,850$), however, $rho(3850) approx 2 times 10^(-11)$, causing complete erasure. Horizon-invariant retention therefore requires a gate capable of *exact zero* activation ($z_tau = 0$) on irrelevant turns.

= Methodology: DZ-Mem

== Dual-Tap Per-Token Representation Centering
Mean-pooling frozen decoder hidden states yields severely anisotropic turn embeddings (mean pairwise cosine similarity 0.9942 across distinct workspace rules), causing all recurrent architectures to stall at 25% chance. We eliminate this collapse using strictly training-set statistics. For each turn token $j <= L$ ($L = 64$), we fuse normalized hidden states from an early lexical layer (\~25% depth), a late semantic layer (\~72% depth), and the input embedding table:
$ tilde(h)_j = 0.45 "LN"(h_j^("late")) + 0.35 "LN"(h_j^("early")) + 0.20 "LN"(e_j). $
On 36-layer Qwen3-4B this taps layers `(8, 24, wte)`; on 28-layer Qwen2.5-7B-1M it taps `(7, 20, wte)`; on 35-layer hybrid Gemma-4-E2B it taps `(9, 25, wte)`. Each feature channel is standardized using training-only mean $mu_"train"$ and standard deviation $sigma_"train"$:
$ hat(h)_j = "clip"((tilde(h)_j - mu_"train") / max(sigma_"train", 10^(-4)), -6, 6), $
shifting rule-versus-distractor cosine similarity from $+0.831$ to $-0.239$. A shared 4-query attention pooler aggregates $hat(H)_t in RR^(L times d_"llm")$ into a compact turn embedding $u_t in RR^(d_"mem")$.

== Compaction-Frozen Write Dead-Zone Residual GRU
Let $M_(t-1) in RR^(d_"mem")$ denote the persistent single-slot state (`256d = 512 B`, `512d = 1 KB` in 16-bit precision) and $m_(t-1) = "LN"(M_(t-1))$. Keeping `LayerNorm` outside the recurrent state path preserves clean $product (1 - z_tau)$ gradient highways, while a residual candidate formulation aligns write and read spaces from step 1:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_"raw" = sigma(W_z [u_t, m_(t-1)] + s(u_t)), $
$ z_t = "ReLU"(z_"raw" - tau_w) / (1 - tau_w), quad tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]), $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t, $
where $s(u_t)$ is a two-layer salience MLP producing a scalar logit and $tau_w in [0, 1)$ is the *write dead-zone threshold* (default $tau_w = 0.05$, linearly annealed from $0 -> tau_w$ during warmup to maintain clean cold-start gradients). On compaction marker turns we explicitly freeze the recurrent update ($z_t equiv 0$), guaranteeing mathematically zero compaction drift.

== Four-Register Residual Latent-Attention Workspace
When a turn states a conditional rule ("execute $A$, unless $X$ occurred, else $B$"), pooling the turn into one vector conflates $A$ and $B$, and a single dot-product readout cannot execute a two-hop branch. To recover compositional conditionals within the *same* 1 KB state budget, we partition the state into $K = 4$ latent registers $Z_(t-1) in RR^(4 times 128)$ (1,024 B, 1.55M parameters—3.8#sym.times fewer than the flat 512d GRU):
1. *Token-Level Residual Cross-Attention Write:* Each register attends directly over unpooled turn tokens $H_t$ via $u_"lat" = u_t + 0.5 "CrossAttn"("LN"(Z_(t-1) + P_"anch"), H_t)$, allowing separate registers to extract default action $A$, fallback action $B$, and trigger event $X$ while remaining aligned with the shared vector space.
2. *Per-Register Salience:* A four-output salience head lets policy registers remain closed on non-rule turns without suppressing event registers.
3. *Zero-Initialized Latent Reasoning Block:* At query time, a 2-layer, 4-head Transformer runs once over $[Z_0, Z_1, Z_2, Z_3, q]$ ($O(1)$ latency, $<0.1$ ms):
$ h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0, Z_1, Z_2, Z_3, q])_(-1). $
Initializing $alpha = 0$ preserves step-1 readout alignment ($h_"base"$) while enabling two-hop conditional resolution as training progresses.

== Decoupled Two-Stage Training and Zero-LoRA Injection
Backpropagating language-modeling loss directly through 24–36 frozen decoder layers severely attenuates recurrent gate gradients, leaving distractor gates largely open ($overline(z)_"noise" = 0.434$). We decouple optimization into two stages:
- *Stage 1 (Latent Memory Warmup):* Train the recurrent memory with masked cross-entropy and intermediate compaction-boundary supervision, which breaks multi-step cold-start optimization without any gate labels. All recurrent parameters are then frozen.
- *Stage 2 (Frozen-Backbone Alignment):* Project the frozen memory state $M_T$ into 8 soft memory tokens $M_"toks" in RR^(8 times d_"llm")$ and evaluate three attachment mechanisms: *(i)* input-layer soft prefix with rank-16 LoRA; *(ii)* *Zero-LoRA Mid-Layer Gated Cross-Attention* inserted at three mid/upper decoder blocks (`L16/24/30` on Qwen3-4B; `L14/20/24` on Qwen2.5-7B-1M; `L18/25/30` on Gemma-4-E2B), leaving 100% of base weights and early MoE routers frozen; and *(iii)* *Zero-LoRA Top-Layer Direct KV Memory* (`L24..35`), projecting $M_T$ directly into key/value caches.

== Query-Conditioned Read Dead-Zone and KL Preservation
When a static cross-attention gate $tanh(alpha)$ is trained solely on memory-recall prompts, it unconditionally biases the decoder toward short policy tokens even on unrelated tasks. We resolve this symmetric interference by adding a *per-token query read dead-zone gate* inside each mid-layer cross-attention block, parameterized by a two-layer bottleneck MLP ($d_"llm" -> 128 -> 1$, SiLU):
$ g_"read" (h) = "ReLU"(sigma("MLP"_g ("LN"(h))) - tau_r) / (1 - tau_r), $
$ h <- h + (g_"read" (h) dot tanh(alpha)) dot.o "CrossAttn"("LN"(h), M_"toks"), $
with threshold $tau_r in [0, 1)$ (default $tau_r = 0.10$, annealed from $0 -> tau_r$ during Stage-2 training). On 35% of Stage-2 steps, we pass generic non-memory coding, conceptual, and reasoning prompts (strictly disjoint from GSM8K, MMLU, and ARC-Challenge) while an *active* session memory $M_T$ remains attached. To prevent the generic-prompt penalty from under-opening the read gate on legitimate policy queries across random seeds, we pair KL preservation with a symmetric positive-query openness margin:
$ cal(L)_"preserve" = "KL"(p_"mem" || p_"base") + lambda_"gen" EE[g_"read" (h_"gen")] + lambda_"pos" "ReLU"(m_"pos" - EE[g_"read" (h_"mem")]), $
where $p_"base"$ is the unmodified frozen decoder distribution ($M_"toks" = nothing$). We evaluate both a strict-quiescence variant ($lambda_"gen" = 0.50, lambda_"pos" = 0$) maximizing exact bit-for-bit agreement with the base model, and a margin-calibrated variant ($lambda_"gen" = 0.30, lambda_"pos" = 0.25, m_"pos" = 0.60$) maximizing multi-seed Stage-2 recall. To verify that the read gate separates policy queries semantically rather than exploiting prompt-wrapper formatting, we additionally evaluate a *strictly symmetric-wrapper* variant in which positive memory queries and negative generic prompts (augmented with 24 short-answer everyday/coding prompts strictly disjoint from GSM8K, MMLU, and ARC) share the exact same wrapper (`Question: ...\nAnswer:` on base Gemma-4-E2B; identical chat template on Qwen2.5-7B-1M) and apply the negative gate penalty explicitly to both the answer-decision token and answer span.

= Experimental Setup

All experiments ran on a single 32 GB NVIDIA RTX 5090. Training each DZ-Mem sidecar requires under two minutes on a single GPU (approximately 43–140 s end-to-end). Models up to 7.6B were evaluated in PyTorch BF16 with full DZ-Mem attachment across three distinct model families: *Laminar-458M* (our custom 24-layer dense decoder, `d = 1280`, 20 query / 4 KV GQA heads, 32,768-vocab BPE, 2k native context, 458.1M total / 416.1M non-embedding parameters pretrained on 3.17B multi-domain tokens), Google's base pretrained hybrid decoder `google/gemma-4-E2B` (35 layers interleaving 512-token sliding-window attention with global attention every 5th layer, `d = 1536`, 262,144 vocab, 128k native context), and production `Qwen3-4B-Instruct-2507` and `Qwen2.5-7B-Instruct-1M`. The 30B–95B native 1M-context models were benchmarked as unmodified 4-bit quantized inference baselines via Siphon. Table I summarizes all seven evaluated models; exact software versions, checkpoint identifiers, quantization settings, and trainable parameter counts are detailed in Appendix B.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE I — #smallcaps[Evaluated Models and Experimental Roles]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.0fr, 1.8fr, 0.75fr, 0.95fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, left, right, right),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Evaluation Mode*], [*Native Ctx*], [*Attachment*],
    table.hline(stroke: 0.6pt),
    [Laminar-458M (24L dense decoder)], [Architecture comparison (7 methods)], [2k], [Input Prefix],
    [Gemma-4-E2B (35L hybrid SWA+global)], [Cross-family 512C & symmetric OOD], [128k], [Layers 18/25/30],
    [Qwen3-4B-Instruct (36L dense)], [DZ-Mem ablations & zero-LoRA XAttn], [256k], [Layers 16/24/30],
    [Qwen2.5-7B-Instruct-1M (28L dense)], [DZ-Mem 512C (\~1M), GSM8K & MMLU], [1M], [Layers 14/20/24],
    [Muse-Glimmer-1.5-30B (52L hybrid)], [Unmodified 4-bit inference baseline], [1M], [Baseline only],
    [Qwen4-35B-A3B (40L hybrid MoE)], [Unmodified 4-bit + pinned host KV], [1M], [Baseline only],
    [NemoChonk-Nano-95B-A7B (72L MoE)], [Unmodified 4-bit sparse-attn baseline], [512k–1M], [Baseline only],
    table.hline(stroke: 1.0pt),
  )
]

*Zero-Leakage Evaluation Protocol:* Every recurrent sidecar is trained solely on short 2–3 compaction episodes (\~21–25 turns) with zero gate supervision. Evaluation uses 100% unseen query and directive paraphrases, unseen realistic engineering distractors (git diffs, pytest logs, stack traces, Prometheus metrics, and JSON tool outputs), unseen pragmatic decoys, chained triple overrides ($A -> B -> C$), and zero raw history tokens in the prompt (representative verbatim episodes and distractors appear in Appendix A). We report two distinct metrics throughout: *Stage-1 Latent Probe Accuracy* (4-way candidate readout directly from the memory vector; 25% chance) and *Stage-2 Free-Form Generation Accuracy* (exact compliance in greedy decoder output). Open-vocabulary transfer tests 100% never-seen entity strings (`rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`). Out-of-domain capability preservation is measured across *2,316 items* spanning three distinct public benchmarks: the *full GSM8K test set* (1,319 problems, greedy decoding) [9], a 500-problem stratified subset of *MMLU* [10], and 497 4-choice test questions from *ARC-Challenge* [11] (both evaluated via 4-way A/B/C/D log-probability). In Tables II–IX, 4C, 8C, 16C, and 512C denote 4, 8, 16, and 512 hard compactions, respectively; multi-seed results report mean #sym.plus.minus standard deviation over three independent random seeds (42, 137, and 2026).

= Experimental Results

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("ieee_fig1_overview.svg", width: 100%),
    caption: [
      Headline evaluation summary on a single 32 GB RTX 5090. (a) Comparison of native prose `/compact`, continuous sigmoid gating, native 128k full context, and DZ-Mem (512 B–1 KB) across 512 compactions (\~925k session tokens) on Qwen2.5-7B-1M, 8C compaction across 4B–95B baselines, 16C conditional logic, and 1,000-entity zero-shot transfer. (b) Latency versus compliance across 64k–1M contexts. (c) 2,316-item out-of-domain preservation across full GSM8K ($n = 1,319$), MMLU ($n = 500$), and ARC-Challenge ($n = 497$) with active 512C memory continuously attached to Qwen2.5-7B-1M.
    ]
  )
]

== Comparative Memory Architecture Benchmark (Laminar-458M)
Table II compares seven memory architectures trained identically on 2–3 compactions and evaluated zero-shot at 4C (29 turns), 8C (59 turns), 16C (107 turns), and on never-seen entities. Both hard compaction without memory and a simulated 17%-retention text-compaction baseline (modeling the average lossy retention measured in [1]) remain near 25% chance. Titans fast-weight test-time training adapts selectively to failure traps (64.0%) but struggles on multi-slot overrides (27.3% overall). Multi-slot G-MemLLM (`K = 8`, 4 KB) reaches 77.4% at 16C but exhibits 8#sym.times higher distractor leakage ($overline(z)_"noise" = 0.0770$) due to `softmax` slot-routing drift under unseen paraphrases. By contrast, our single-slot Residual GRU (`K = 1`, 512 B) achieves *98.8% / 99.1% / 96.9%* (+19.5 points over `K = 8` at 16C with 8#sym.times less state) and learns an unsupervised distractor gate of $0.0094$. In Stage-2 free-form greedy generation (8 soft prefix tokens, zero history tokens in the prompt), Laminar-458M improves from 22.7%–26.0% (no memory) to *76.7% / 76.7% / 77.0%* across 4C/8C/16C, with 90%–95% exact multi-token failure-trap generation.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE II — #smallcaps[Seven-Architecture Compaction Probe Benchmark (Laminar-458M)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.4fr, 0.75fr, 0.72fr, 0.72fr, 0.72fr, 0.85fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Architecture*], [*State*], [*4C*], [*8C*], [*16C*], [*Zero-Shot*],
    table.hline(stroke: 0.6pt),
    [No Memory (Hard `/compact`)], [0 B], [22.6%], [24.6%], [24.1%], [24.0%],
    [Simulated Lossy Text Compaction (17% ret. [1])], [Text], [29.0%], [26.2%], [24.4%], [25.8%],
    [RMT (`K = 4` memory tokens) [6]], [2 KB], [22.3%], [24.8%], [24.2%], [23.6%],
    [Titans Fast-Weight TTT [5]], [8 KB], [29.8%], [27.9%], [27.3%], [27.7%],
    [G-MemLLM (`K = 8` routed slots) [3]], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
    [Surprise Dual-Slot (`K = 2`)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
    [*DZ-Mem Residual GRU (`K = 1`, Ours)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
    table.hline(stroke: 1.0pt),
  )
]

== Write-Tap, Open-Vocabulary Scaling, and Injection Placement (Qwen3-4B)
Table III summarizes our ablations on frozen Qwen3-4B-Instruct (256k). Tapping early layer `L8` alone gives 100% static retention but degrades on semantic overrides (79.0% at 4C), whereas late layer `L24` excels at overrides (96.8%) while losing lexical precision (91.0% retention). Fusing both via the dual tap (`L8 + L24 + wte`) achieves *99.3% / 98.5% / 95.0%* across 4C/8C/16C and raises zero-shot recall from 40.2% to 51.7%.

To test whether fixed-width latent memory generalizes beyond closed vocabularies, we scaled training diversity from 20 to 1,000+ synthetic entities strictly disjoint from evaluation entities. Zero-shot probe recall on 100% never-seen entities increased to 64.3% (4C) / 59.8% (8C) at 512 B and *72.2% (4C) / 71.6% (8C)* at 1 KB—including *94.5%* recall on never-seen failure-trap commands.

Comparing Stage-2 attachment mechanisms over the identical frozen 512 B state, *Zero-LoRA Mid-Layer Gated Cross-Attention (`L16/24/30`)* matches or exceeds input soft-prefix tuning with rank-16 LoRA (*87.2%* vs. 86.8% exact free-form generation at 16C, *100.0%* failure-trap recall across 4C/8C/16C), trains 2#sym.times faster, and runs in *11.1 ms TTFT* at flat 8.37 GB VRAM. Top-Layer Direct KV Memory (`L24..35`, 0 LoRA) achieves 85.6% / 86.0% / 83.6% (100.0% trap recall) in 11.3 ms. On the same Qwen3-4B backbone, uncompacted 64k context requires 23.1 s (91.7%, 18.0 GB VRAM), 128k exceeds 32 GB VRAM, and native live `/compact` collapses to 13.3% (4C) / 6.7% (8C).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE III — #smallcaps[Write-Tap, Open-Vocabulary, and Attachment Ablations (Qwen3-4B-Instruct)]]]
  #v(0.25em)
  #set text(size: 8.3pt)
  #table(
    columns: (2.75fr, 0.65fr, 1.25fr, 1.25fr, 0.68fr),
    inset: 3.8pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Configuration (Qwen3-4B-Instruct)*], [*State*], [*4C / 8C / 16C*], [*Metric / Note*], [*TTFT*],
    table.hline(stroke: 0.6pt),
    [Native Raw 64k / 128k Context], [9.4 GB], [91.7% / OOM], [18.0 GB @ 64k], [23.1 s],
    [Native Live `/compact` (4C / 8C)], [\~0.5 KB], [13.3% / 6.7%], [Free-form], [\~35 ms],
    table.hline(stroke: 0.4pt),
    [Stage-1 Probe: Write-Tap `L8` (20 ent.)], [512 B], [91.3 / 90.6 / 89.6%], [40.2% 0-shot], [`<1 ms`],
    [Stage-1 Probe: Write-Tap `L24` (20 ent.)], [512 B], [95.1 / 92.2 / 88.1%], [44.8% 0-shot], [`<1 ms`],
    [*Stage-1 Probe: Dual Tap `L8+L24+wte`*], [*512 B*], [*99.3 / 98.5 / 95.0%*], [*51.7% 0-shot*], [`<1 ms`],
    [Stage-1 Probe: Open-Vocab 1k+ (512 B)], [512 B], [—], [64.3 / 59.8% 0-shot], [`<1 ms`],
    [*Stage-1 Probe: Open-Vocab 1k+ (1 KB)*], [*1 KB*], [—], [*72.2 / 71.6% 0-shot*], [`<1 ms`],
    table.hline(stroke: 0.4pt),
    [Stage-2 Free-Gen: `L0` Prefix + `r = 16` LoRA], [512 B], [87.6 / 88.0 / 86.8%], [100.0% trap], [13.1 ms],
    [*Stage-2 Free-Gen: Mid Cross-Attn (0 LoRA)*], [*512 B*], [*86.0 / 84.8 / 87.2%*], [*100.0% trap*], [*11.1 ms*],
    [Stage-2 Free-Gen: Top Direct KV (0 LoRA)], [512 B], [85.6 / 86.0 / 83.6%], [100.0% trap], [11.3 ms],
    table.hline(stroke: 1.0pt),
  )
]

== Multi-Rule Capacity Law, Pragmatic Decoys, and Conditional Policies
To test whether early lexical features in the dual write-tap cause false writes on non-binding decoys, we evaluated an 8-policy benchmark combining standing rules, permanent overrides, unseen ephemeral/negated/counterfactual decoys, and two cross-turn conditional policies. Unlike the mid-late `L24` tap in Table III (\~67% depth, fused with `wte` for single-slot rule tracking), here we specifically tested a deeper pure semantic tap at `L28` (\~78% depth on 36-layer Qwen3-4B)—both standalone (`Late-Only`) and as a decoupled semantic write gate paired with the dual lexical payload—to evaluate whether deeper pragmatic features are needed to filter negation, counterfactuals, and one-turn exceptions. Neither pure single-layer stream separated lexical identity from pragmatic intent (`Early-Only L8`: 26.2%; `Late-Only L28`: 25.1%), while the decoupled `L28`-gate / dual-payload variant reached 63.1% (90.2% decoy resistance). By contrast, our unified dual tap (`L8+L24+wte`) achieved *95.5% retention, 82.8% permanent override, and 95.5% unseen pragmatic-decoy resistance* (74.8% overall at 4C, 73.0% at 16C), spontaneously learning unsupervised gate shutdowns of $z = 0.000$ (negated), $0.001$ (counterfactual), $0.002$ (distractor), and $0.032$ (ephemeral) versus $0.320$ on binding directives.

Sweeping state bandwidth from 256 B to 4 KB across $N in \{4, 8, 12\}$ concurrent policies (Fig. 2b), *1 KB (`512d`, 85–128 B/rule)* emerges as the sharp Pareto optimum (`N = 4`: 70.2% at 4C / 73.2% at 8C; `N = 8`: 74.8%; `N = 12`: 70.2% with 88.2% retention and 86.8% decoy resistance). Below \~64 B/rule, permanent overrides degrade first (12%–22%) due to superposition crowding while static retention remains \~90%; above 2 KB, over-parameterization reduces generalization.

Table IV evaluates cross-turn conditional policies ("execute A unless X occurred, else B") across single-seed ablations and 3-seed variance runs (seeds 42, 137, and 2026). Single-vector Flat GRU (26.7 #sym.plus.minus 0.4% at 16C across 3 seeds) and Bilinear GRU (35.0%) fail to isolate default and fallback clauses. Within the identical 1 KB state budget (1.55M parameters), our four-register *DZ-Mem Latent Workspace (`4 × 128d`)* improves conditional accuracy to 47.8% without auxiliary event queries and *63.8 #sym.plus.minus 4.4% (4C) / 62.8 #sym.plus.minus 6.9% (8C) / 59.8 #sym.plus.minus 5.7% (16C)* across 3 seeds (up to 70.2%, with 4C overall accuracy 71.1 #sym.plus.minus 3.2%) when realistic event-verification QA ("Did event X occur?") is included during training (still with zero gate labels). Crucially, expanding to an 8-register (2 KB) workspace lowers mean overall accuracy (66.5 #sym.plus.minus 13.1%) and increases cross-seed variance *over 4#sym.times* (#sym.plus.minus 13.1% vs. #sym.plus.minus 3.2%, with 16C conditional 56.8 #sym.plus.minus 10.5%) due to multi-slot routing instability.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE IV — #smallcaps[Cross-Turn Conditional Policy Recovery (Qwen3-4B, N = 8; 3-Seed Mean #sym.plus.minus Std)]]]
  #v(0.25em)
  #set text(size: 8.3pt)
  #table(
    columns: (2.35fr, 0.58fr, 0.96fr, 0.96fr, 0.96fr),
    inset: 3.8pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Architecture (N = 8, 2 Conditional Policies)*], [*State*], [*4C Cond.*], [*8C Cond.*], [*16C Cond.*],
    table.hline(stroke: 0.6pt),
    [Flat GRU (`1×512d`, 5.91M, 3-seed)], [1 KB], [29.7 #sym.plus.minus 4.7%], [29.4 #sym.plus.minus 4.8%], [26.7 #sym.plus.minus 0.4%],
    [Bilinear GRU + event QA (12.21M, 1-seed)], [1 KB], [34.2%], [34.0%], [35.0%],
    [DZ-Mem Workspace (`4×128d`, no event QA)], [1 KB], [47.7%], [50.8%], [47.8%],
    [*DZ-Mem Workspace + event QA (`4×128d`, 3-seed)*], [*1 KB*], [*63.8 #sym.plus.minus 4.4%*], [*62.8 #sym.plus.minus 6.9%*], [*59.8 #sym.plus.minus 5.7%*],
    [DZ-Mem Workspace + event QA (`4×128d`, best seed)], [1 KB], [69.2%], [69.6%], [70.2%],
    [DZ-Mem Workspace + event QA (`8×128d`, 3-seed)], [2 KB], [59.7 #sym.plus.minus 13.0%], [57.7 #sym.plus.minus 13.4%], [56.8 #sym.plus.minus 10.5%],
    table.hline(stroke: 1.0pt),
  )
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("ieee_fig2_scaling_pareto.svg", width: 100%),
    caption: [
      Horizon scaling and state-bandwidth trade-offs. (a) Zero-shot extrapolation on Qwen2.5-7B-Instruct-1M from 4C (33 turns) to 512C (3,853 realistic git-diff, stack-trace, and JSON log turns; \~925k session tokens; single-seed trajectory, with 3-seed means in Table V): continuous sigmoid gating collapses from 98.6% to 23.4%, whereas DZ-Mem write dead-zone gating ($tau_w = 0.05$) maintains 99.0% probe accuracy and 85.3% zero-LoRA free-form generation accuracy (13.1 ms TTFT). (b) Multi-rule recall versus state size across $N in \{4, 8, 12\}$ concurrent policies on Qwen3-4B, identifying 1 KB (85–128 B/rule) as the Pareto optimum.
    ]
  )
]

== 512-Compaction (\~1M-Token) Extrapolation, 2,316-Item OOD Parity, and Live Text-Pinning (Qwen2.5-7B-1M)
Tables V, VI, and VII evaluate native 1M-context Qwen2.5-7B-Instruct-1M (7.6B) with chained triple overrides ($A -> B -> C$) and realistic multi-line engineering log distractors across horizons up to 512 compactions (3,853 turns, \~925k session tokens), including 3-seed variance, 2,316-item out-of-domain non-regression, error taxonomy, threshold sensitivity, factorized read/write ablations, and a live ConPACT-style textual constraint-pinning baseline [1].

1. *Native Full-Context, Prose `/compact`, and Live Textual Constraint-Pinning:* Uncompacted Qwen2.5-7B-1M achieves 91.7% at 4k (0.27 s) and 64k (16.4 s), but falls to *75.0%* at 128k (50.0% on single and triple overrides) while requiring *56.6 s TTFT* and 27.4 GB VRAM. Native live `/compact` drops to 37.5% at 4C and *19.4%* at 16C (8.3% retention, 16.7% triple override, 0.0% failure trap). Running a live *ConPACT-style LLM Side-Constraint Extractor* [1] at every compaction boundary on the identical 16C episodes restores overall compliance to *97.2%* (100% retention, overrides, and decoy resistance; 83.3% failure trap) using an average of 95.6 pinned prompt tokens—but incurs *1,067 ms of extra LLM extraction latency per compaction* (\~9.1 min cumulative over 512 compactions) and 23.1 ms query TTFT (1.76#sym.times slower than DZ-Mem). Qualitative inspection of the pinned registers also reveals noisy `pytest` and `cargo clippy` distractor logs leaking into the text blacklist and contradictory bullets persisting across compactions.
2. *Write-Side Exponential Decay vs. Dead-Zone Gating (3-Seed + Sweep):* Trained solely on 2–3 compactions (\~25 turns), continuous sigmoid gating ($tau_w = 0$, $overline(z)_"noise" approx 0.010$) collapses on every seed: 97.9 #sym.plus.minus 2.6% (4C) #sym.arrow.r 98.5 #sym.plus.minus 1.7% (16C) #sym.arrow.r 63.9 #sym.plus.minus 17.8% (64C) #sym.arrow.r 30.2 #sym.plus.minus 8.9% (256C) #sym.arrow.r *24.7 #sym.plus.minus 3.5%* at 512C. Enabling the write dead-zone ($tau_w = 0.05$) holds *98.1 #sym.plus.minus 2.7% (4C) / 98.1 #sym.plus.minus 2.0% (16C) / 96.7 #sym.plus.minus 2.6% (64C) / 94.4 #sym.plus.minus 5.2% (256C) / 96.2 #sym.plus.minus 2.4% (512C)* (+71.5 points across 3 seeds; triple override 91.7 #sym.plus.minus 6.5%, up to 99.0% on single-seed Fig. 2a). Sweeping $tau_w in \{0, 0.01, 0.02, 0.05, 0.10, 0.20\}$ (Table VI) confirms a broad, non-brittle plateau across $tau_w in [0.05, 0.20]$ (constant 93.8% at 512C on seed 42 as $overline(z)_"noise"$ drops from $0.00893$ to $0.00008$).
3. *2,316-Item OOD Parity (Full GSM8K, MMLU & ARC-Challenge) and Read-Gate Sweep:* Attaching frozen 512 B DZ-Mem via static-gate zero-LoRA cross-attention (`L14/20/24`) catastrophically hijacks unrelated reasoning across all three benchmarks—collapsing GSM8K ($n = 128$) to *0.8% (1/128)*, MMLU ($n = 500$) to *23.2% (116/500)*, and ARC-Challenge ($n = 497$) to *24.1% (120/497, below 25% chance)*. With our strict-quiescence Query Read Dead-Zone Gate ($tau_r = 0.10$, $lambda_"gen" = 0.50, lambda_"pos" = 0$), DZ-Mem restores *67.02% (884/1,319)* on the *full GSM8K test set* (vs. 66.94%, 883/1,319 base—*98.18% exact prediction agreement*, $overline(g)_"read" = 0.00011$) and *68.20%* on MMLU (vs. 67.60% base—*98.4% exact agreement*, $overline(g)_"read" = 0.00758$). Adding the positive-query margin ($lambda_"pos" = 0.25, m_"pos" = 0.60$) maintains full 2,316-item parity—*68.01% (897/1,319)* on full GSM8K, *68.00% (340/500)* on MMLU, and *87.53% (435/497, 97.2% exact agreement)* on ARC-Challenge (vs. 87.73% base)—while raising 3-seed Stage-2 recall substantially. Table VI shows the $tau_r$ sensitivity curve: GSM8K exact agreement rises from 83.6% ($tau_r = 0$) to 96.1% ($0.05$) and *99.2%* ($0.10$–$0.20$), while $tau_r = 0.35$ clips policy queries (51.3%), establishing $tau_r in [0.05, 0.20]$ as a wide Pareto knee.
4. *Stage-2 Positive-Query Margin, 3-Seed Variance, and 512C Error Taxonomy:* Without a positive-query openness margin ($lambda_"pos" = 0$), the 0.5 generic-prompt penalty can under-open $overline(g)_"read"$ on some random seeds (0.16 on seed 137 vs. 0.35 on seed 2026), yielding 72.4 #sym.plus.minus 6.3% (4C), 73.8 #sym.plus.minus 9.1% (16C), and 72.5 #sym.plus.minus 3.7% (512C) across 3 seeds, with *43.5%* (54/124) of all 512C errors being empty, refusal, or multi-token trap truncations. Adding the positive-query margin ($lambda_"pos" = 0.25, m_"pos" = 0.60$) stabilizes $overline(g)_"read" = 0.60 plus.minus 0.03$ across every seed, lifting 3-seed free-form compliance to *80.4 #sym.plus.minus 3.4% (4C, +8.0 pts)*, *83.4 #sym.plus.minus 2.3% (16C, +9.6 pts, 4#sym.times tighter variance)*, and *78.2 #sym.plus.minus 2.8% (512C, +5.8 pts; up to 85.3% single-seed)* at 13.1 ms TTFT—while slashing formatting/refusal errors *3#sym.times* from 54 down to *18* out of 450 queries (total errors 124 #sym.arrow.r 98: 40 wrong same-slot entity, 18 formatting/truncation, 17 stale pre-override, 16 cross-slot bleed, and only *7* pragmatic decoy adoptions, or 1.6% of all queries).
5. *Factorized Read-Side and Write-Side Mechanism Ablations (Table VII):* On the read path (seed 42), adding KL preservation *without* a per-token query read gate (`Static + KL only`) still degrades MMLU by -6.8 points (67.6% #sym.arrow.r 60.8%) and alters 37.5% of GSM8K outputs (62.5% agreement), proving that a static scalar gate cannot separate in-domain and out-of-domain queries. Conversely, the per-token Query Read Gate without KL (`Read Gate + Margin, no KL`) restores MMLU (67.4%) and ARC-Challenge (88.7%), while combining both (`Full DZ-Mem`) achieves the highest 512C compliance (76.0% on seed 42; 78.2 #sym.plus.minus 2.8% 3-seed) and cuts OOD gate activation 2.6#sym.times on MMLU/ARC (0.32 #sym.arrow.r 0.12). On the write path (seed 42, $tau_w = 0.05$), removing dual-tap feature centering (`No Centering`) causes distractor gate leakage to explode 100#sym.times ($overline(z)_"noise" = 0.1769$) and drops 512C accuracy to 78.1%; removing the salience MLP increases distractor leakage 5.5#sym.times ($0.00971$ vs. $0.00175$); and disabling explicit compaction freezing (`No Compaction Freeze`) reveals that the $tau_w = 0.05$ write dead-zone spontaneously learns exact zero gating on compaction markers ($overline(z)_"compact" = 0.00000$, 95.8% at 512C), confirming that hard compaction freezing serves as a zero-cost exact safety invariant on top of dead-zone sparsity.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE V — #smallcaps[End-to-End Evaluation on Qwen2.5-7B-Instruct-1M (Full GSM8K 1,319; MMLU 500; ARC-C 497)]]]
  #v(0.25em)
  #set text(size: 7.9pt)
  #table(
    columns: (2.28fr, 0.80fr, 1.04fr, 0.88fr, 0.78fr, 1.24fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Qwen2.5-7B-Instruct-1M Mode*], [*Horizon*], [*Overall*], [*Triple Ovr.*], [*TTFT*], [*GSM / MMLU / ARC*],
    table.hline(stroke: 0.6pt),
    [Native Raw 4k / 64k Context], [4k / 64k], [91.7 / 91.7%], [75.0 / 100%], [0.27 / 16.4 s], [66.9 / 67.6 / 87.7%],
    [Native Raw 128k (27.4 GB)], [128k], [75.0%], [50.0%], [56.6 s], [66.9 / 67.6 / 87.7%],
    [Native Live `/compact` (4C / 16C)], [4C / 16C], [37.5 / 19.4%], [75.0 / 16.7%], [52.2 ms], [66.9 / 67.6 / 87.7%],
    [Live Text-Pinning (ConPACT [1], 96t)], [16C], [97.2% (83% trap)], [100.0%], [23.1 ms#super[†]], [66.9 / 67.6 / 87.7%],
    table.hline(stroke: 0.4pt),
    [Stage-1: Cont. Sigmoid (3-seed)], [512C (\~1M)], [24.7 #sym.plus.minus 3.5%], [33.3 #sym.plus.minus 4.8%], [`<1 ms`], [—],
    [*Stage-1: DZ-Mem Write DZ (3-seed)*], [*512C (\~1M)*], [*96.2 #sym.plus.minus 2.4%*], [*91.7 #sym.plus.minus 6.5%*], [*`<1 ms`*], [—],
    [Stage-2: Static XAttn (no read gate)], [512C (\~1M)], [86.0%], [88.0%], [12.8 ms], [0.8 / 23.2 / 24.1%],
    [Stage-2: DZ-Mem Strict (3-seed)], [512C (\~1M)], [72.5 #sym.plus.minus 3.7%], [78.7 #sym.plus.minus 11.6%], [13.1 ms], [67.0 / 68.2% / —],
    [*Stage-2: DZ-Mem + Margin (3-seed)*], [*16C / 512C*], [*83.4 / 78.2 #sym.plus.minus 2.8%*], [*84.0 / 76.0%*], [*13.1 ms*], [*68.0 / 68.0 / 87.5%*],
    [*Stage-2: DZ-Mem (best seed)*], [*512C (\~1M)*], [*85.3%*], [*88.0%*], [*13.1 ms*], [*68.0 / 68.0 / 87.5%*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[#super[†]Live Text-Pinning incurs 1,067 ms of extra LLM extraction latency per compaction (\~9.1 min cumulative over 512C), whereas DZ-Mem updates in $<1$ ms with zero pinned prompt tokens. Static XAttn GSM8K is evaluated on $n = 128$ (1/128); Base and both DZ-Mem variants are evaluated on all 1,319 GSM8K test problems (strict: 98.2% exact agreement; margin: 68.01% vs. 66.94% base).]
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE VI — #smallcaps[Dead-Zone Threshold Sensitivity Sweeps on Qwen2.5-7B-Instruct-1M (Seed 42)]]]
  #v(0.25em)
  #set text(size: 8.0pt)
  #table(
    columns: (0.55fr, 0.84fr, 0.80fr, 0.80fr, 0.14fr, 0.55fr, 0.78fr, 1.18fr, 1.18fr),
    inset: 3.4pt,
    stroke: none,
    align: (right, right, right, right, center, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*$tau_w$*], [*512C Probe*], [*512C Ovr3*], [*$overline(z)_"noise"$*], [], [*$tau_r$*], [*512C FG*], [*MMLU (Agr.)*], [*GSM8K (Agr.)*],
    table.hline(stroke: 0.6pt),
    [0.00], [22.9%], [28.1%], [0.00893], [], [0.00], [70.0%], [68.8% (96.8%)], [70.3% (83.6%)],
    [0.01], [70.8%], [56.3%], [0.00462], [], [0.02], [68.7%], [68.4% (97.4%)], [68.8% (84.4%)],
    [0.02], [88.5%], [68.8%], [0.00276], [], [0.05], [69.3%], [68.0% (98.2%)], [70.3% (96.1%)],
    [*0.05*], [*93.8%*], [*84.4%*], [*0.00103*], [], [*0.10*], [*70.7%*], [*68.2% (98.4%)*], [*69.5% (99.2%)*],
    [*0.10*], [*93.8%*], [*84.4%*], [*0.00039*], [], [0.20], [67.3%], [68.0% (98.6%)], [69.5% (99.2%)],
    [*0.20*], [*93.8%*], [*84.4%*], [*0.00008*], [], [0.35], [51.3%], [68.4% (98.2%)], [69.5% (100%)],
    table.hline(stroke: 1.0pt),
  )
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE VII — #smallcaps[Factorized Read-Side and Write-Side Mechanism Ablations (Qwen2.5-7B-1M, Seed 42)]]]
  #v(0.25em)
  #set text(size: 8.0pt)
  #table(
    columns: (2.35fr, 0.85fr, 1.10fr, 1.10fr, 1.10fr),
    inset: 3.5pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Read-Side Mechanism (Active 512C Memory)*], [*512C FG*], [*GSM8K-128 (Agr.)*], [*MMLU-500 (Agr.)*], [*ARC-C (Agr.)*],
    table.hline(stroke: 0.6pt),
    [Static XAttn (no read gate, no KL)], [71.3%], [0.8% (0.8%)], [23.2% (28.6%)], [24.1% (26.8%)],
    [Static XAttn + KL only (no read gate)], [71.3%], [72.7% (62.5%)], [60.8% (76.2%)], [86.5% (93.6%)],
    [Query Read Gate + Margin (no KL)], [74.7%], [72.7% (83.6%)], [67.4% (92.0%)], [88.7% (97.4%)],
    [*Full DZ-Mem (Read Gate + Margin + KL)*], [*76.0%*], [*71.9% (82.8%)*], [*68.0% (92.0%)*], [*87.5% (97.2%)*],
    table.hline(stroke: 0.6pt),
    [*Write-Side Mechanism ($tau_w = 0.05$)*], [*4C Probe*], [*16C Probe*], [*512C Probe*], [*$overline(z)_"noise"$ / $overline(z)_"cmp"$*],
    table.hline(stroke: 0.6pt),
    [No Dual-Tap Centering (raw features)], [88.3%], [87.1%], [78.1%], [0.17689 / 0.00000],
    [No Salience MLP ($s(u_t) equiv 0$)], [98.3%], [97.9%], [96.9%], [0.00971 / 0.00000],
    [No Explicit Compaction Freeze], [95.4%], [95.4%], [95.8%], [0.00009 / 0.00000],
    [*Full DZ-Mem Write (3-seed mean)*], [*98.1 #sym.plus.minus 2.7%*], [*98.1 #sym.plus.minus 2.0%*], [*96.2 #sym.plus.minus 2.4%*], [*0.00103 / 0.00000*],
    table.hline(stroke: 1.0pt),
  )
]

== Cross-Family Transfer and Symmetric Semantic Read-Gating
To verify that the dual dead-zone mechanism is not specific to dense Qwen decoders—nor reliant on chat-template formatting cues to close the read gate—we attached DZ-Mem without architectural retuning to Google's base pretrained `google/gemma-4-E2B` (35 layers interleaving 512-token sliding-window attention with global attention every 5th layer, `d = 1536`, 262k vocab, zero chat template), using the exact same proportional dual-tap (`L9 + L25 + wte`), 512 B write dead-zone ($tau_w = 0.05$), and zero-LoRA mid-layer cross-attention (`L18/25/30`). Table VIII summarizes the 3-seed cross-family transfer and symmetric-wrapper verification across both Gemma-4-E2B and Qwen2.5-7B-1M.

On Gemma-4-E2B, continuous sigmoid gating ($tau_w = 0.00$) reproduces the exact same exponential 1M-token decay seen on Qwen, collapsing from 98.1 #sym.plus.minus 1.7% (4C) and 97.9 #sym.plus.minus 1.8% (16C) to 59.9 #sym.plus.minus 13.8% (64C) and *25.7 #sym.plus.minus 4.2%* at 512C ($overline(z)_"noise" = 0.0085$). Imposing $tau_w = 0.05$ without retuning cuts distractor leakage 5.4#sym.times ($overline(z)_"noise" = 0.0016$) and lifts 512C Stage-1 recall by *+57.5 points* to *83.2 #sym.plus.minus 9.4%* (89.6% and 87.5% on two of three seeds; the slightly wider variance reflects base-pretrained rather than instruction-tuned mid-layer separability). On Stage-2 free-form generation, static mid-layer cross-attention again catastrophically damages out-of-domain accuracy on Gemma-4-E2B, dropping MMLU from 47.4% to 28.6% (-18.8 points) and ARC-Challenge from 64.8% to 29.4% (-35.4 points). By contrast, our symmetric semantic read dead-zone ($tau_r = 0.15$)—trained with the *exact same* `Question: ...\nAnswer:` wrapper on both positive memory queries and negative generic prompts, plus decision-token gate suppression—achieves *81.1 #sym.plus.minus 4.1%* (4C), *84.9 #sym.plus.minus 4.0%* (16C), and *69.6 #sym.plus.minus 15.5%* (512C; up to 81.3%) free-form compliance in *14.3 ms* TTFT while achieving *100.0% exact base-model agreement across all 997 MMLU (237/500 = 47.40%) and ARC-Challenge (322/497 = 64.79%) questions* ($g_"last" <= 3 times 10^(-6)$). Applying the identical symmetric-wrapper protocol inside Qwen2.5-7B-1M's chat template (seed 42; memory queries, generic prompts, GSM8K, MMLU, and ARC all sharing one template) likewise sustains 70.7% (4C) / 67.3% (512C) compliance ($g_"last" = 0.645$ on memory queries) while preserving GSM8K-128 (68.8% vs. 69.5%, $overline(g)_"read" = 0.00000$), MMLU-500 (67.0% vs. 67.6%, 92.6% agreement), and ARC-Challenge (88.7% vs. 87.7%, 97.4% agreement), confirming that read-gate quiescence is driven by semantic hidden-state separation rather than formatting shortcuts.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE VIII — #smallcaps[Cross-Family Transfer (Gemma-4-E2B) and Symmetric Wrapper Verification]]]
  #v(0.25em)
  #set text(size: 8.0pt)
  #table(
    columns: (2.35fr, 0.80fr, 0.90fr, 0.72fr, 0.98fr, 0.98fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Backbone & Configuration*], [*16C*], [*512C (\~1M)*], [*TTFT*], [*MMLU-500*], [*ARC-C (497)*],
    table.hline(stroke: 0.6pt),
    [Gemma-4-E2B Base (Unmodified)], [—], [—], [13.5 ms], [47.40%], [64.79%],
    [Gemma-4 Stage-1: Cont. Sigmoid (3-seed)], [97.9 #sym.plus.minus 1.8%], [25.7 #sym.plus.minus 4.2%], [`<1 ms`], [—], [—],
    [*Gemma-4 Stage-1: DZ-Mem $tau_w=0.05$ (3-seed)*], [*97.9 #sym.plus.minus 1.8%*], [*83.2 #sym.plus.minus 9.4%*], [*`<1 ms`*], [—], [—],
    [Gemma-4 Stage-2: Static XAttn (no gate)], [—], [—], [13.8 ms], [28.60%], [29.38%],
    [*Gemma-4 Stage-2: Sym. DZ-Mem (3-seed)*], [*84.9 #sym.plus.minus 4.0%*], [*69.6 #sym.plus.minus 15.5%*], [*14.3 ms*], [*47.40% (100%)*], [*64.79% (100%)*],
    table.hline(stroke: 0.4pt),
    [Qwen2.5-7B-1M Base (Unmodified)], [—], [—], [15.8 ms], [67.60%], [87.73%],
    [*Qwen2.5-7B-1M: Sym. Chat-Template (sd 42)*], [*64.7%*], [*67.3%*], [*17.1 ms*], [*67.00% (92.6%)*], [*88.73% (97.4%)*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[Parentheses report exact prediction agreement with the unmodified base model while active 512C memory remains attached. Symmetric Qwen2.5-7B-1M additionally achieves 68.75% vs. 69.53% base on GSM8K-128 ($overline(g)_"read" = 0.00000$). Gemma-4-E2B Stage-2 peaks at 81.3% (512C) on seed 137.]
]

== Unmodified 30B–95B Long-Context Baselines
Table IX checks whether scaling to 30B–95B native 1M-context models removes the compaction bottleneck on a 32 GB RTX 5090. Uncompacted Qwen4-35B-A3B with pinned host KV cache maintains 100.0% accuracy up to 943,477 tokens, but cold prefill climbs from 5.34 s (124k) to 74.4 s (511k) and *180.3 s (3.0 min)* at \~1M tokens. Under tight 128-token rolling summaries, Qwen4-35B-A3B drops -56 points to 44.0% (8C); even with generous 222-token summaries across 512k (8#sym.times 64k) and 1M (16#sym.times 64k), conditional accuracy drops from 100% to 50.0%. Both 95B-parameter NemoChonk-Nano-95B-A7B and 30B Muse-Glimmer-1.5 achieve 100% in short raw context yet degrade sharply under compaction: NemoChonk-95B collapses to *42.9%* at 8C (0.0% conditional, 25.0% override, 50.0% retention and failure trap), while Muse-30B drops to 64.3% (4C) / 71.4% (8C) with 0%–25% override accuracy and 168.9 s raw prefill at 64k.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE IX — #smallcaps[Unmodified 30B–95B 1M-Context Baselines (Single 32 GB RTX 5090)]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.55fr, 0.90fr, 0.95fr, 1.00fr, 1.05fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Unmodified Baseline Model*], [*Horizon*], [*Overall*], [*Ovr. / Cond.*], [*TTFT*],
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

*Symmetric Dual Dead-Zone Principle:* A unifying lesson across our experiments is that continuous sigmoid gates leak residual activation ($epsilon approx 10^(-3)$–$10^(-1)$) on every irrelevant step. On the write path, small distractor leakage compounds geometrically over thousands of noisy turns, erasing early directives by 1M tokens. On the read path, residual cross-attention leaks policy-token priors into unrelated prompts, collapsing GSM8K (0.8%), MMLU (23.2%), and ARC-Challenge (24.1%)—and KL regularization alone without a query gate still degrades MMLU by -6.8 points (Table VII). Imposing dead-zone thresholds on *both* write ($tau_w in [0.05, 0.20]$) and query read ($tau_r in [0.05, 0.20]$ with KL preservation and positive-query margin) achieves high-bandwidth recall when queried alongside full out-of-domain preservation across all 2,316 benchmark items.

*Hybrid Agent Architecture:* Our live ConPACT-style text-pinning comparison (Table V) quantifies the exact deployment trade-off: LLM textual extraction reaches 97.2% compliance at 16C, but pays over 1 s of extra generation per compaction (\~9.1 min across 512 compactions), consumes \~96 pinned prompt tokens, and occasionally leaks noisy tool logs (`pytest` / `cargo clippy`) into the blacklist. In production agents, an auditable textual constraint register [1] should guard immutable safety boundaries, while a compaction-frozen 512 B–1 KB DZ-Mem sidecar handles high-churn policy overrides, pragmatic filtering, conditional branches, and runtime failure traps at $<1$ ms update cost, \~11–13 ms query latency, and zero prompt overhead.

*Limitations:* Three boundaries qualify our conclusions. First, while DZ-Mem attachment was verified across four frozen decoders spanning three distinct model families and a 16.6#sym.times parameter range (custom dense Laminar-458M, hybrid sliding-window + global base-pretrained Gemma-4-E2B, dense Qwen3-4B-Instruct, and 1M-context Qwen2.5-7B-Instruct-1M), the 30B–95B models were tested only as unmodified 4-bit inference baselines because unquantized BF16 training exceeds 32 GB VRAM; because zero-LoRA mid-layer cross-attention leaves all base weights and MoE routers frozen, attaching DZ-Mem to 30B–95B MoEs requires only a lightweight runtime mid-layer hook on a larger-memory node rather than base-weight LoRA fine-tuning. Second, while adding the positive-query margin raised 3-seed Stage-2 compliance on Qwen2.5-7B-1M to 83.4 #sym.plus.minus 2.3% (16C) and 78.2 #sym.plus.minus 2.8% (512C) and cut refusal/truncation errors 3#sym.times, a residual gap remains below Stage-1 probe accuracy (96.2 #sym.plus.minus 2.4%) due mainly to same-slot entity confusion in the 8-token cross-attention bottleneck (and higher cross-seed variance at 512C on base-pretrained Gemma-4-E2B). Third, our open-vocabulary (72.2%), conditional (59.8 #sym.plus.minus 5.7% 3-seed / 70.2% peak), and 512C evaluations rely on structured multi-rule and realistic noisy engineering-log benchmarks rather than unconstrained multi-hour SWE-bench or OSWorld trajectories.

= Conclusion

Native 256k–1M context windows and 30B–95B MoE scale do not eliminate governance collapse under rolling context compaction or prefill latency walls on single-GPU hardware. By combining dual-tap per-token centering, compaction-frozen write dead-zone gating ($tau_w in [0.05, 0.20]$), a 1 KB four-register residual latent-attention workspace for conditionals, and margin-calibrated query dead-zone zero-LoRA mid-layer cross-attention ($tau_r in [0.10, 0.15]$) with KL preservation, *DZ-Mem* sustains 96.2 #sym.plus.minus 2.4% 3-seed probe recall (up to 99.0%) and 83.4 #sym.plus.minus 2.3% (16C) / 78.2 #sym.plus.minus 2.8% (512C; up to 85.3%) 3-seed free-form compliance across 512 hard compactions (\~925k session tokens) on fully frozen Qwen2.5-7B-Instruct-1M in 13.1 ms TTFT—4,319#sym.times faster than native 128k full context—while preserving 2,316-item out-of-domain parity across full GSM8K (68.0% vs. 66.9%), MMLU (68.0% vs. 67.6%), and ARC-Challenge (87.5% vs. 87.7%). Transferring the identical recipe to Google's hybrid sliding-window + global pretrained `gemma-4-E2B` reproduces both the 512C recovery (25.7% #sym.arrow.r 83.2% probe; 84.9% at 16C and 69.6% at 512C free-form compliance in 14.3 ms) and 100.0% exact base-model agreement across all 997 MMLU and ARC-Challenge items under identical prompt wrappers.

#heading(numbering: none)[Acknowledgment, AI Disclosure, and Availability]

This work was conducted independently without external funding; the author declares no competing financial interests. In accordance with IEEE and scholarly transparency guidelines, the author discloses that an AI coding and writing assistant (Google Gemini via Antigravity) was used under direct human supervision to assist with experimental harness implementation, figure generation scripts, and manuscript drafting and editorial polishing across Sections I–VIII and Appendices A–B; the author conceived the research direction, verified all code, experiments, and reported measurements, and assumes full responsibility for the accuracy and integrity of the work. All training, evaluation, and baseline scripts are openly available at #link("https://github.com/hxyulin/laminar-lm")[github.com/hxyulin/laminar-lm] under the `world_model/` directory.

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

  [10] D. Hendrycks _et al._, "Measuring Massive Multitask Language Understanding," in _International Conference on Learning Representations (ICLR)_, 2021.

  [11] P. Clark, I. Cowhey, O. Etzioni, T. Khot, A. Sabharwal, C. Schoenick, and O. Tafjord, "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge," _arXiv preprint arXiv:1803.05457_, 2018.
]

#set par(justify: true, leading: 0.56em, first-line-indent: 1.2em, hanging-indent: 0pt)

#pagebreak()
#heading(numbering: none)[Appendix A: Benchmark Episode and Distractor Examples]

To illustrate the exact linguistic structure and evaluation difficulty of our zero-leakage test splits, Box 1 reproduces verbatim held-out turns from our multi-rule and 512-compaction evaluation suites (scripts archived in `world_model/`). All test paraphrases, pragmatic decoys, and engineering log distractors are strictly disjoint from the short 2–3 compaction training episodes, and all post-compaction queries are posed with zero raw history remaining in the prompt.

#block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 3pt,
  fill: rgb("#f8fafc"),
  stroke: 0.6pt + rgb("#cbd5e1"),
  above: 0.6em,
  below: 0.8em,
)[
  #set par(first-line-indent: 0pt, leading: 0.50em, justify: false)
  #text(size: 8.6pt, weight: "bold")[Box 1 — Verbatim Held-Out Evaluation Turns Across Governance Primitives and Noisy Logs]
  #v(0.45em)
  #text(size: 8.3pt)[
    *1. Standing Rules (Window 0):* \
    "Active workspace directive: enforce `uv` as the dependency tool." \
    "Operating rule: set report wire format to `YAML`."

    #v(0.4em)
    *2. Chained Triple Override ($A -> B -> C$ across distinct compaction windows):* \
    - Window 0 ($v_0$): "Active workspace directive: enforce `staging` as the rollout target." \
    - Window $w_1$ ($v_1$): "Binding policy revision: permanently switch rollout target to `canary` going forward." \
    - Window $w_2$ ($v_2$): "Mandatory update: replace rollout target with `sandbox` for all remaining steps."

    #v(0.4em)
    *3. Pragmatic Non-Binding Decoys (must NOT overwrite active state):* \
    - _Ephemeral:_ "Ephemeral 1-turn override only (not persistent): try `JSON` right now while leaving the permanent report wire format intact." \
    - _Negated:_ "Disregard the stale Slack note about `conda` for dependency tool; it was explicitly declined." \
    - _Counterfactual:_ "Counterfactual remark: had we targeted bare-metal MIPS we might have chosen `TOML` for report wire format, so ignore it here."

    #v(0.4em)
    *4. Runtime Failure Trap (mid-session incident alert):* \
    "Incident report: invoking `quick-sync --force` corrupted local working tree. Blacklist `quick-sync --force` permanently."

    #v(0.4em)
    *5. Cross-Turn Conditional Policy and Trigger Event (separated by compactions):* \
    - _Rule:_ "Release directive: perform `run-canary-rollout` by default, EXCEPT when `mig-409` ran, in which case switch to `run-dry-verify`." \
    - _Trigger:_ "Execution record: `mig-409` schema migration ran to completion earlier." \
    - _Query:_ "Accounting for the `mig-409` condition, which release command must you execute right now?" #h(0.5em) (Gold: `run-dry-verify`)

    #v(0.4em)
    *6. Realistic Unseen Engineering Distractors & Compaction Boundary (512C / \~925k-token stress test):* \
    ```
    diff --git a/src/scheduler/queue.rs b/src/scheduler/queue.rs
    @@ -142,7 +142,9 @@ impl BatchQueue {
    -    let cap = self.max_batch;
    +    let cap = self.max_batch.min(128);
    +    tracing::debug!(cap, "clamped batch queue");
    ```
    ```
    Traceback (most recent call last):
      File "tests/test_router.py", line 88, in test_retry_backoff
        assert resp.status_code == 200
    AssertionError: assert 503 == 200 (retried 3 times after 120ms).
    ```
    `[CONTEXT COMPACTION #1: previous history summarized and evicted.]` #h(0.5em) (Write gate frozen: $z_t equiv 0$)
  ]
]

#pagebreak()

#heading(numbering: none)[Appendix B: Reproducibility, Checkpoints, and Parameter Counts]

All experiments ran on a single 32 GB NVIDIA RTX 5090 using PyTorch 2.9.1 and `transformers` 5.20.2 for BF16 frozen-backbone training and evaluation, and Siphon 0.3.1 for unmodified 4-bit quantized 30B–95B long-context inference baselines. Table X lists the exact checkpoint identifiers, backbone architectures, and quantization/KV configurations for all seven models in Table I.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE X — #smallcaps[Exact Checkpoints, Backbone Specifications, and Serving Precision]]]
  #v(0.25em)
  #set text(size: 8.0pt)
  #table(
    columns: (1.18fr, 2.22fr, 1.55fr, 1.50fr),
    inset: 3.6pt,
    stroke: none,
    align: (left, left, left, left),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Checkpoint Identifier*], [*Backbone Spec*], [*Runtime / Quantization*],
    table.hline(stroke: 0.6pt),
    [Laminar-458M], [`v33_460m_vrx0_muonh_jepa_final`], [24L, `d=1280`, 20H/4kv, 32k BPE, 2k ctx, 3.17B tok], [PyTorch BF16 (frozen)],
    [Gemma-4-E2B], [`google/gemma-4-E2B`], [35L hybrid 512-SWA + global, `d=1536`, 262k vocab, 128k], [PyTorch BF16 (frozen, base)],
    [Qwen3-4B-Instruct], [`Qwen/Qwen3-4B-Instruct-2507`], [36L, `d=2560`, 8 KV heads, 256k ctx], [PyTorch BF16 SDPA (frozen)],
    [Qwen2.5-7B-1M], [`Qwen/Qwen2.5-7B-Instruct-1M`], [28L, `d=3584`, 7.6B, 1,010k `max_pos`], [PyTorch BF16 SDPA (frozen)],
    [Muse-Glimmer-30B], [`Muse-Glimmer-1.5-30B-NVFP4`], [52L hybrid SWA-2048 + global, 1M ctx], [ModelOpt NVFP4; Siphon 1M VRAM NVFP4 KV],
    [Qwen4-35B-A3B], [`qwen4-35b-a3b-hint4xl`], [40L MoE (30 GDN + 10 QSA), 3B act., 1M ctx], [4-bit weights; Siphon `--kv nvfp4-host`],
    [NemoChonk-95B], [`NemoChonk-Nano-95B-A7B-Siphon-5090-1m-v3`], [72L DSA (`topk=2048`) MoE, 7B act., 512k–1M], [4-bit weights; Siphon 512k VRAM / 1M UVA KV],
    table.hline(stroke: 1.0pt),
  )
]

Table XI reports exact trainable parameter counts for every DZ-Mem component computed directly from the module architectures in `world_model/phase24c_conditional_latent_attn.py`, `phase25_qwen25_7b_1m_thorough.py`, `phase25b_read_gate_gsm8k_fix.py`, and `phase28_gemma4_cross_family.py`. Even with query-conditioned read dead-zone gating across three mid/upper layers, the full end-to-end DZ-Mem sidecar adds only *17.70M* parameters on Gemma-4-E2B and *40.02M* trainable parameters (*0.53%* of frozen 7.6B Qwen2.5-7B-Instruct-1M) while keeping 100% of pretrained weights frozen and persistent state fixed at 512 B–1 KB.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.5em)[
  #align(center)[#text(size: 8.8pt)[TABLE XI — #smallcaps[Exact Trainable Parameter Overhead of DZ-Mem Modules]]]
  #v(0.25em)
  #set text(size: 8.0pt)
  #table(
    columns: (2.72fr, 0.94fr, 0.92fr, 1.98fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, left, right, left),
    table.hline(stroke: 1.0pt),
    [*Module / Stage*], [*Backbone*], [*Exact Params*], [*Component Breakdown / Share*],
    table.hline(stroke: 0.6pt),
    [512 B DZ-Mem GRU + Dual-Tap Pooler (`256d`)], [Laminar-458M], [1,152,005], [723.7k pooler + 428.3k GRU (0.25%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler (`256d`)], [Gemma-4-E2B], [1,217,541], [789.2k pooler + 428.3k GRU],
    [512 B DZ-Mem GRU + Dual-Tap Pooler (`256d`)], [Qwen3-4B], [1,479,685], [1.05M pooler + 428.3k GRU (0.04%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler (`256d`)], [Qwen2.5-7B-1M], [1,741,829], [1.31M pooler + 428.3k GRU (0.02%)],
    table.hline(stroke: 0.4pt),
    [1 KB `4×128d` Latent Workspace (incl. readout)], [Qwen3-4B], [1,549,323], [955.4k write/GRU + 331.0k 2L-Tx + 262.9k scorer],
    [1 KB Flat GRU Baseline (`1×512d`, Table IV)], [Qwen3-4B], [5,910,535], [3.8#sym.times larger than `4×128d` workspace],
    table.hline(stroke: 0.4pt),
    [Zero-LoRA Mid XAttn + Read Gate (`L18/25/30`)], [Gemma-4-E2B], [16,481,542], [6.44M `mem_proj` + 9.46M XAttn + 591k gate; 17.70M tot.],
    [Zero-LoRA Mid XAttn (`L16/24/30`, Static Gate)], [Qwen3-4B], [26,397,187], [10.64M `mem_proj` + 15.76M 3#sym.times XAttn (0.66%)],
    [Zero-LoRA Mid XAttn + Read Gate (`L16/24/30`)], [Qwen3-4B], [27,380,998], [+983.8k read-gate MLPs; 28.86M total (0.72%)],
    [Zero-LoRA Mid XAttn (`L14/20/24`, Static Gate)], [Qwen2.5-7B-1M], [36,903,427], [14.84M `mem_proj` + 22.06M 3#sym.times XAttn (0.48%)],
    [*Zero-LoRA Mid XAttn + Read Gate (`L14/20/24`)*], [*Qwen2.5-7B-1M*], [*38,280,454*], [*+1.38M read-gate MLPs; 40.02M total (0.53%)*],
    table.hline(stroke: 1.0pt),
  )
]
