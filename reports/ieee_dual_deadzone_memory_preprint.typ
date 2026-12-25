// Single-Column Academic Preprint (flip `anonymous = true` for double-blind review)
#let anonymous = false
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
  #if anonymous [
    #block(width: 100%, above: 0pt, below: 0pt)[
      #text(size: 11.4pt, weight: "semibold")[Anonymous Authors]
    ]
    #v(7pt)
    #block(width: 100%, above: 0pt, below: 0pt)[
      #text(size: 9.2pt, fill: rgb("#334155"))[#emph[Under double-blind review]]
    ]
  ] else [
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
        Contact: #link("mailto:hxyulin@proton.me")[hxyulin\@proton.me] #h(0.6em)#sym.dot.c#h(0.6em) Code: #link("https://github.com/hxyulin/dz-mem")[github.com/hxyulin/dz-mem]
      ]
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
      *#emph[Abstract]—*Long-context local language agents with 128k to 1M native windows are now commonplace, yet extended-horizon sessions still rely on rolling context compaction due to long-context inference cost, in-window performance degradation, and tasks that span hundreds of compaction cycles. Benchmarking five open-weight long-context models (4B to 95B parameters), we find that full-context prefill reaches 56.6 s at 128k tokens on Qwen2.5-7B-Instruct-1M (where policy compliance already drops to 75.0%), 168.9 s at 64k on Muse-Glimmer-30B, and 180.3 s at \~943k tokens on Qwen4-35B-A3B. Enabling rolling prose compaction recovers interactive latency but causes severe governance decay across every scale, reducing compliance to 6.7% on Qwen3-4B, 19.4% on Qwen2.5-7B-1M, 42.9% on NemoChonk-95B, and 44.0% on Qwen4-35B-A3B. We introduce *DZ-Mem* (Dual Dead-Zone Memory), a 512 B–1 KB compaction-frozen recurrent sidecar attached to fully frozen decoders via zero-LoRA mid-layer gated cross-attention. DZ-Mem resolves two symmetric failure modes caused by continuous sigmoid leakage. On the write path, a dead-zone threshold ($tau_w in [0.05, 0.20]$) eliminates exponential forgetting across 512 compactions (\~925k estimated session tokens), raising 3-seed probe recall on Qwen2.5-7B-1M from 24.7 #sym.plus.minus 3.5% to 96.2 #sym.plus.minus 2.4%. On the read path, static cross-attention severely disrupts out-of-domain (OOD) reasoning, collapsing GSM8K to 0.8%, MMLU to 23.2%, and ARC-Challenge to 24.1%. Adding a query-conditioned read dead-zone gate ($tau_r = 0.10$) regularized with forward KL preservation and a positive-query openness margin eliminates this regression across all 2,316 OOD test items (GSM8K 68.0% vs. 66.9% base; MMLU 68.0% vs. 67.6%; ARC-Challenge 87.5% vs. 87.7%, with strict quiescence reaching 98.2% exact GSM8K agreement) while sustaining 83.4 #sym.plus.minus 2.3% free-form compliance at 16 compactions and 78.2 #sym.plus.minus 2.8% at 512 compactions in 13.1 ms time-to-first-token (TTFT, \~4,300#sym.times faster than native 128k). Transferring the identical recipe to Google's hybrid pretrained Gemma-4-E2B reproduces the 512-compaction recovery (25.7 #sym.plus.minus 4.2% to 83.2 #sym.plus.minus 9.4% probe; 84.9% at 16 and 69.6% at 512 compactions in 14.3 ms TTFT) with 100.0% exact base-model agreement across all 997 MMLU and ARC-Challenge items under identical prompt wrappers. Across 4–12 concurrent policies, a 1 KB four-register workspace achieves 95.5% unseen pragmatic-decoy resistance, 72.2% zero-shot open-vocabulary recall, and 59.8 #sym.plus.minus 5.7% conditional policy accuracy at 16 compactions.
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

Long-context local language agents with native 128k–1M token windows [2, 3] are now commonplace in autonomous coding and computer-use workflows. Even with large native windows, however, production agent harnesses still rely heavily on rolling context compaction—often triggered via commands such as `/compact`—to replace older turns with a concise prose summary. Three practical constraints drive this reliance: (i) *long-context inference cost*, as prefill latency and KV-cache memory bandwidth grow sharply with sequence length; (ii) *in-window performance degradation*, where instruction following and override compliance decay well before the nominal context limit is reached; and (iii) *extended-horizon tasks*, as persistent local engineering sessions routinely span hours or days and accumulate hundreds of compaction cycles, outliving any single fixed window.

Wang et al. [1] showed that rolling prose compaction silently drops standing user directives, mid-session policy updates, and negative safety constraints, retaining an average of only 17% of side constraints. Benchmarking five open-weight long-context models (4B to 95B parameters, 256k–1M native windows) on a single 32 GB GPU confirms that neither larger native windows nor 30B–95B Mixture-of-Experts (MoE) scale resolves this trade-off (Fig. 1; Section VI-F, Table IX). Without compaction, prefill hits minute-scale time-to-first-token (TTFT) walls and KV-cache out-of-memory limits on dense decoders, while policy compliance already degrades inside the window (falling to 75.0% at 128k tokens on Qwen2.5-7B-1M, with 50.0% override accuracy). Conversely, rolling prose compaction restores interactive latency only at the cost of severe governance decay across every architecture tested, especially on mid-session overrides, failure traps, and cross-turn conditionals.

To support extended-horizon agents across hundreds of compactions without long-context prefill costs or prose-summary forgetting, we introduce *DZ-Mem* (Dual Dead-Zone Memory), a sub-kilobyte (512 B–1 KB) compaction-frozen recurrent sidecar [4] attached to 100% frozen decoders via zero-LoRA [5] mid-layer gated cross-attention (XAttn) [6]. DZ-Mem preserves persistent session governance in an $O(1)$ latent state across arbitrary compaction horizons without altering pretrained weights or expanding the prompt. Throughout the paper, we denote $k$ hard compaction boundaries as $k$C (e.g., 4C through 512C). Our key contributions are:

1. *Single-Slot Superposition Outperforms Multi-Slot Routing:* Across seven memory architectures on Laminar-458M, a single-slot dimension-wise gated Residual GRU (512 B) outperforms multi-slot content-addressed routing (G-MemLLM [7], $K = 8$, 4 KB) by +19.5 points at 16C (96.9% vs. 77.4%) with 8#sym.times less state, because removing softmax slot-routing prevents drift under unseen paraphrases.
2. *Zero-LoRA Mid-Layer Attachment and 1 KB Capacity Law:* Zero-LoRA mid-layer gated cross-attention matches or exceeds input soft-prefix tuning [8] with rank-16 LoRA [5] (87.2% vs. 86.8% free-form compliance at 16C; 100.0% failure-trap recall) while leaving 100% of pretrained weights frozen. Across 4–12 concurrent policies with unseen pragmatic decoys, 1 KB (85–128 B/rule) emerges as the Pareto optimum with 95.5% decoy resistance.
3. *Open-Vocabulary Transfer and Latent Conditional Reasoning:* Scaling training diversity to 1,000+ synthetic entities raises 1 KB zero-shot recall on unseen entities to 72.2% (94.5% unseen failure-trap recall). Partitioning the same 1 KB state into a four-register Residual Latent-Attention Workspace ($4 times 128$d) recovers cross-turn conditional policies ("execute $A$ unless event $X$ occurred, else $B$") from 26.7 #sym.plus.minus 0.4% to 59.8 #sym.plus.minus 5.7% at 16C while cutting cross-seed standard deviation by over 4#sym.times versus an 8-register workspace.
4. *Symmetric Dual Dead-Zone Gating Across Model Families:* Continuous sigmoid gates leak residual activation on every irrelevant turn. On the write path, this leakage compounds exponentially across 512C (\~925k estimated session tokens), collapsing 3-seed probe recall to 24.7 #sym.plus.minus 3.5% on Qwen2.5-7B-1M and 25.7 #sym.plus.minus 4.2% on Google's hybrid pretrained Gemma-4-E2B [9]; a write dead-zone ($tau_w in [0.05, 0.20]$) restores 96.2 #sym.plus.minus 2.4% (+71.5 points) and 83.2 #sym.plus.minus 9.4% (+57.5 points), respectively. On the read path, static cross-attention degrades out-of-domain (OOD) benchmarks sharply on both families. A query-conditioned read dead-zone gate ($tau_r in [0.10, 0.15]$) trained with forward KL preservation and a positive-query margin maintains 2,316-item OOD parity on Qwen2.5-7B-1M alongside 78.2 #sym.plus.minus 2.8% free-form compliance at 512C in 13.1 ms TTFT, and achieves 100.0% exact base-model agreement across all 997 MMLU and ARC-Challenge items on Gemma-4-E2B under identical prompt wrappers.

= Related Work

== Context Compaction and Textual Memory
Wang et al. [1] introduced the COMPINT (ConPACT) benchmark, documenting severe side-constraint loss under rolling summarization and proposing a plug-and-play side-constraint extractor that pins extracted rules outside the summary. Sheng et al. [10] introduced GRU-Mem, using reinforcement learning to train textual update and exit gates over chunk-by-chunk recurrent textual memory updates. Both approaches operate in token space and complement DZ-Mem: auditable textual constraint registers are well suited to static safety boundaries, whereas a sub-kilobyte latent sidecar tracks high-churn overrides, pragmatic filtering, and runtime failure traps at $O(1)$ prompt overhead.

== Latent Recurrent and Fast-Weight Memory for LLMs
Bulatov et al. [11] proposed the Recurrent Memory Transformer (RMT), passing learned memory tokens across fixed segments, while Behrouz et al. [12] introduced Titans, updating neural fast weights via test-time surprise gradients. Most closely related to DZ-Mem are G-MemLLM [7], which attaches a multi-slot GRU-gated latent memory bank to a frozen decoder for multi-hop QA and relation extraction (evaluated with $K = 8$ slots in Section VI-A), and LatentMem [13], which customizes latent memory for multi-agent coordination. Our work differs in four ways: (i) we target dynamic multi-compaction governance with mid-session overrides, pragmatic decoys, and conditional rules rather than static QA; (ii) we show that single-slot gating outperforms multi-slot routing under unseen paraphrases; (iii) we expose and eliminate exponential write decay over thousands of noisy turns; and (iv) we diagnose and resolve OOD read interference across GSM8K [14], MMLU [15], and ARC-Challenge [16].

== Frozen-Backbone Cross-Attention Injection
Alayrac et al. [6] showed that inserting gated cross-attention blocks into frozen language models enables multimodal conditioning without modifying pretrained weights. We adapt this mechanism to episodic agent memory, demonstrating that zero-LoRA mid-layer placement matches input-prefix LoRA [5, 8] while adding a query-conditioned read dead-zone gate to prevent distribution shift on unrelated prompts.

= Problem Formulation

Consider an agent operating over a trajectory $cal(T) = (x_1, x_2, dots, x_T)$ divided into $C$ windows separated by hard compaction boundaries $c_1, dots, c_C$. At each boundary $c_k$, all prior turns are evicted from the active prompt (or replaced by a bounded prose summary $S_k$ in prose-compaction baselines). After the final compaction $c_C$, with zero raw history remaining in the prompt, the agent answers a query $q$ testing five governance primitives:

1. *Static Retention:* A standing directive established in window 1 (e.g., protected directory or wire format) that remains unchanged across all $C$ compactions.
2. *Single and Chained Overrides:* A policy initialized to $v_0$ and superseded by binding updates ($v_0 -> v_1$, or chained triple overrides $v_0 -> v_1 -> v_2$ across distinct compaction windows).
3. *Pragmatic Non-Binding Decoys:* Turns containing high-salience lexical candidates that semantically must *not* change standing policy, including temporary one-turn exceptions ("temporarily use $v'$ for this command only"), explicitly rejected proposals ("ignore the suggestion to adopt $v'$"), and counterfactual remarks.
4. *Runtime Failure Traps:* Incident alerts blacklisting a destructive multi-token command observed mid-session.
5. *Cross-Turn Conditional Policies:* Compositional rules of the form "execute default action $A$, unless trigger event $X$ occurs during the session, in which case execute fallback action $B$," where the directive and trigger event are separated by one or more compaction boundaries.

== Exponential Write-Leakage Analysis
In a gated recurrent transition $M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t$, suppose a standing directive is written at turn $t_0$ and followed by $N_"noise"$ irrelevant log turns with average gate leakage $overline(z)_"noise" in (0, 1)$. Neglecting stochastic cancellation, the surviving amplitude of the initial directive decays exponentially:
$ rho(N_"noise") = product_(tau = t_0 + 1)^(t_0 + N_"noise") (1 - z_tau) approx (1 - overline(z)_"noise")^(N_"noise"). $
For example, with standard sigmoid gating and a small per-turn leakage of $overline(z)_"noise" = 0.0064$, a short 16C benchmark ($N_"noise" approx 100$) retains $rho(100) approx 0.53$, masking the failure mode. Over a realistic near-1M-token session spanning 512C ($N_"noise" approx 3,850$), however, $rho(3850) approx 2 times 10^(-11)$, causing complete erasure. Horizon-invariant retention therefore requires a gate capable of *exact zero* activation ($z_tau = 0$) on irrelevant turns.

= Methodology: DZ-Mem

== Dual-Tap Per-Token Representation Centering
Mean-pooling frozen decoder hidden states yields severely anisotropic turn embeddings (mean pairwise cosine similarity 0.994 across distinct workspace rules), causing all recurrent architectures to stall near 25% (4-way candidate chance). We eliminate this collapse using strictly training-set statistics. For each turn token $j <= L$ ($L = 32$ on Laminar-458M, $L = 56$ on Qwen2.5-7B-1M, and $L = 64$ on Qwen3-4B conditionals and Gemma-4-E2B), we fuse normalized hidden states from an early lexical layer (\~25% depth), a late semantic layer (\~72% depth), and the input token embeddings $e_j$:
$ tilde(h)_j = 0.45 "LN"(h_j^("late")) + 0.35 "LN"(h_j^("early")) + 0.20 "LN"(e_j). $
This taps layers `(8, 24, emb)` on 36-layer Qwen3-4B, `(7, 20, emb)` on 28-layer Qwen2.5-7B-1M, and `(9, 25, emb)` on 35-layer hybrid Gemma-4-E2B. Each channel is standardized using training-only mean $mu_"train"$ and standard deviation $sigma_"train"$:
$ hat(h)_j = "clip"((tilde(h)_j - mu_"train") / max(sigma_"train", 10^(-4)), -6, 6), $
shifting rule-versus-distractor cosine similarity from $+0.831$ to $-0.239$. A shared 4-query attention pooler projects each token via $h_j = "LN"(W_"in" hat(h)_j) in RR^(d_"mem")$, computes 4 learned softmax attention weights over non-pad tokens, concatenates the 4 weighted sums with masked mean pooling into $RR^(5 d_"mem")$, and applies a two-layer SiLU MLP (`5 d_mem -> d_mem -> d_mem` with LayerNorm) to produce a compact turn vector $u_t in RR^(d_"mem")$.

== Compaction-Frozen Write Dead-Zone Residual GRU
Let $M_(t-1) in RR^(d_"mem")$ denote the persistent single-slot state ($256$d = 512 B, $512$d = 1 KB in 16-bit precision; $M_0$ is a learned zero-initialized vector), with $m_(t-1) = "LN"(M_(t-1))$ and a separate readout LayerNorm applied to $M_T$. Keeping LayerNorm outside the recurrent state path preserves clean $product (1 - z_tau)$ gradient highways, while a residual candidate formulation aligns write and read spaces from step 1:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_"raw" = sigma(W_z [u_t, m_(t-1)] + s(u_t)), $
$ z_t = "ReLU"(z_"raw" - tau_w) / (1 - tau_w), quad tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]), $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t, $
where $s(u_t)$ is a two-layer salience MLP ($d_"mem" -> d_"mem"/2 -> 1$, SiLU) and $tau_w in [0, 1)$ is the *write dead-zone threshold* (default $tau_w = 0.05$). During Stage-1 training, $tau_w$ is held at 0 for the first 200 steps and linearly annealed from $0$ to $tau_w$ over steps 200–600 to preserve cold-start gradients. On compaction marker turns we explicitly freeze the recurrent update ($z_t equiv 0$), guaranteeing mathematically zero compaction drift.

== Four-Register Residual Latent-Attention Workspace
When a turn states a conditional rule ("execute $A$, unless $X$ occurred, else $B$"), pooling the turn into one vector conflates $A$ and $B$, and a single dot-product readout cannot execute a two-hop branch. To recover compositional conditionals within the same 1 KB state budget, we partition the state into $K = 4$ latent registers $Z_(t-1) in RR^(4 times 128)$ (1,024 B, 1.55M parameters, 3.8#sym.times fewer than the flat 512d GRU):
1. *Token-Level Residual Cross-Attention Write:* After projecting tokens via LayerNorm to $d_"lat" = 128$, each register attends directly over unpooled turn tokens $H_t$ via $u_"lat" = u_t + 0.5 "CrossAttn"("LN"(Z_(t-1) + P_"anch"), H_t)$, where $P_"anch"$ holds QR-orthogonalized anchor vectors (scaled by 0.3). Separate registers can extract default action $A$, fallback action $B$, and trigger event $X$, updating through a multiplicative candidate $W_h [u_"lat", r_t dot.o Z_n, u_"lat" dot.o (r_t dot.o Z_n)]$.
2. *Per-Register Salience:* A four-output salience head ($128 -> 128 -> 4$) lets policy registers stay closed on non-rule turns without suppressing event registers.
3. *Zero-Initialized Latent Reasoning Block:* At query time, a 2-layer, 4-head pre-norm Transformer (FFN width 384, GELU) runs once over $[Z_0, Z_1, Z_2, Z_3, q]$ ($O(1)$ latency, $<0.1$ ms):
$ h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0, Z_1, Z_2, Z_3, q])_(-1), $
where $h_"base"$ is an L2-normalized soft-attention readout over $Z$ (inverse temperature 6.0) and $alpha$ is initialized to 0 to preserve step-1 alignment while enabling two-hop conditional resolution as training progresses.

== Decoupled Two-Stage Training and Zero-LoRA Injection
Backpropagating language-modeling loss directly through 24–36 frozen decoder layers severely attenuates recurrent gate gradients, leaving distractor gates largely open (e.g., $overline(z)_"noise" = 0.434$ in an end-to-end Qwen3-4B baseline). We decouple optimization into two stages:
- *Stage 1 (Latent Memory Warmup):* Train the recurrent memory with masked cross-entropy and intermediate compaction-boundary supervision, which breaks multi-step cold-start optimization without any gate labels. All recurrent parameters are then frozen.
- *Stage 2 (Frozen-Backbone Alignment):* Project the frozen memory state $M_T$ through a two-layer SiLU MLP ($256 -> 512 -> 8 d_"llm"$) into 8 soft memory tokens $M_"toks" in RR^(8 times d_"llm")$. We compare three attachment mechanisms: *(i)* an input-layer soft prefix [8] with rank-16 LoRA [5]; *(ii)* *zero-LoRA mid-layer gated cross-attention* (bottleneck dimension 512, 8 heads, bias-free Q/K/V/O projections with zero-initialized output projection and $alpha = 0.25$) inserted at three mid-to-upper blocks (layers 16, 24, 30 on Qwen3-4B; layers 14, 20, 24 on Qwen2.5-7B-1M; layers 18, 25, 30 on Gemma-4-E2B), leaving 100% of pretrained weights frozen; and *(iii)* *zero-LoRA top-layer direct KV memory* (layers 24–35), projecting $M_T$ directly into the top-layer key/value cache.

== Query-Conditioned Read Dead-Zone and Forward KL Preservation
When a static cross-attention gate $tanh(alpha)$ is trained solely on memory-recall prompts, it unconditionally biases the decoder toward short policy tokens even on unrelated tasks. We resolve this symmetric interference by adding a *per-token query read dead-zone gate* inside each mid-layer cross-attention block, parameterized by a two-layer bottleneck MLP ($d_"llm" -> 128 -> 1$, SiLU):
$ g_"read" (h) = "ReLU"(sigma("MLP"_g ("LN"(h))) - tau_r) / (1 - tau_r), $
$ h <- h + (g_"read" (h) dot tanh(alpha)) dot.o "CrossAttn"("LN"(h), M_"toks"), $
with threshold $tau_r in [0, 1)$ (default $tau_r = 0.10$). Every third Stage-2 step (33.3% of steps), we pass generic non-memory coding, conceptual, and math prompts (20 prompts disjoint from GSM8K, MMLU, and ARC-Challenge) while an *active* session memory $M_T$ remains attached, and regularize next-token answer-span logits via forward KL divergence toward the unmodified frozen decoder distribution $p_"base"$ ($M_"toks" = nothing$):
$ cal(L)_"preserve" = "KL"(p_"base" || p_"mem") + lambda_"gen" EE[g_"read" (h_"gen")] + lambda_"pos" "ReLU"(m_"pos" - EE[g_"read" (h_"mem")]). $
We evaluate three configurations: *(i)* a *strict-quiescence* variant ($lambda_"gen" = 0.50, lambda_"pos" = 0$, $tau_r$ applied at inference time) maximizing bit-for-bit agreement with the base model; *(ii)* a *margin-calibrated* variant ($lambda_"gen" = 0.30, lambda_"pos" = 0.25, m_"pos" = 0.60$, with $tau_r$ linearly annealed from $0$ to $tau_r$ over steps 150–450) preventing multi-seed gate under-opening; and *(iii)* a *symmetric-wrapper* variant designed to verify purely semantic gating without prompt-formatting cues. In the symmetric-wrapper variant, positive memory queries and negative generic prompts (augmented with 24 short-answer everyday and coding prompts, 44 total, applied every second step) share one identical wrapper ("Question: ... / Answer:" on base Gemma-4-E2B; the standard chat template on Qwen2.5-7B-1M), and the negative gate penalty targets all tokens, answer-span tokens, and the final decision token explicitly ($0.30 g_"all" + 0.60 g_"ans" + 0.80 g_"dec"$).

= Experimental Setup

All experiments ran on a single 32 GB NVIDIA RTX 5090. Training each DZ-Mem sidecar takes 1–3 minutes end-to-end on a single GPU. We evaluated four models up to 7.6B parameters in PyTorch BF16 with full DZ-Mem attachment across three distinct model families: our custom 24-layer dense decoder *Laminar-458M* (2k native context, pretrained on 3.17B tokens), Google's base pretrained hybrid decoder *Gemma-4-E2B* [9] (35 layers interleaving 512-token sliding-window attention with global attention every 5th layer, 262k vocabulary, 128k context), *Qwen3-4B-Instruct* [3] (hereafter *Qwen3-4B*, 256k context), and *Qwen2.5-7B-Instruct-1M* [2] (hereafter *Qwen2.5-7B-1M*, 1M context). Three 30B–95B native 1M-context models (*Muse-Glimmer-30B*, *Qwen4-35B-A3B*, and *NemoChonk-95B*) were benchmarked as unmodified 4-bit quantized single-GPU inference baselines. Table I summarizes all seven models; full backbone specifications, parameter counts, training hyperparameters, and evaluation sample sizes appear in Appendix B (Tables X–XII).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE I — #smallcaps[Evaluated Models and Experimental Roles]]]
  #v(0.25em)
  #set text(size: 8.4pt)
  #table(
    columns: (2.0fr, 1.85fr, 0.75fr, 0.95fr),
    inset: 4.0pt,
    stroke: none,
    align: (left, left, right, right),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Evaluation Mode*], [*Native Ctx*], [*Attachment*],
    table.hline(stroke: 0.6pt),
    [Laminar-458M (24L dense decoder)], [Architecture comparison (7 methods)], [2k], [Input Prefix],
    [Gemma-4-E2B (35L hybrid SWA+global)], [Cross-family 512C & symmetric OOD], [128k], [Layers 18, 25, 30],
    [Qwen3-4B (36L dense)], [DZ-Mem ablations & zero-LoRA XAttn], [256k], [Layers 16, 24, 30],
    [Qwen2.5-7B-1M (28L dense)], [512C (\~925k) & 2,316-item OOD], [1M], [Layers 14, 20, 24],
    [Muse-Glimmer-30B (52L hybrid)], [Unmodified 4-bit inference baseline], [1M], [Baseline only],
    [Qwen4-35B-A3B (40L hybrid MoE)], [Unmodified 4-bit + host-pinned KV], [1M], [Baseline only],
    [NemoChonk-95B (72L sparse MoE)], [Unmodified 4-bit sparse-attn baseline], [512k–1M], [Baseline only],
    table.hline(stroke: 1.0pt),
  )
]

*Zero-Leakage Evaluation Protocol:* Every recurrent sidecar is trained solely on short 2–3 compaction episodes (\~21–25 turns) with zero gate supervision. Evaluation uses 100% unseen query and directive paraphrases, unseen realistic engineering distractors (git diffs, pytest logs, stack traces, Prometheus metrics, and JSON tool outputs), unseen pragmatic decoys, chained triple overrides ($A -> B -> C$), and zero raw history tokens in the prompt (verbatim examples appear in Appendix A). At 512C, episodes average 3,853 turns, corresponding to an estimated uncompacted session volume of \~925k tokens (240 tokens/turn), while individual turns fed into the sidecar are truncated to 56–64 tokens. We report two distinct metrics: *Stage-1 Latent Probe Accuracy* (masked readout over each slot's valid values: 4-way / 25.0% chance for the 5 policy slots and 6-way / 16.7% chance for the 6 failure traps) and *Stage-2 Free-Form Generation Accuracy* (greedy decoding up to 14 tokens, verified via normalized exact or unambiguous substring matching on the first output line). Open-vocabulary transfer tests 100% never-seen entity strings. Out-of-domain capability preservation is measured across *2,316 items* spanning three public benchmarks with an active 512C session memory continuously attached: the *full GSM8K test set* (1,319 problems, greedy decoding up to 256 tokens) [14], 500 evenly spaced items from *MMLU* test [15] (five 100-item slices), and 497 4-choice items from five 100-item slices of *ARC-Challenge* test [16] (both scored via single-pass A/B/C/D next-token argmax). Multi-seed runs report mean #sym.plus.minus standard deviation over three random seeds (42, 137, 2026); single-seed ablations use seed 42.

= Experimental Results

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("ieee_fig1_overview.svg", width: 100%),
    caption: [
      Headline evaluation summary on a single GPU. (a) Compliance comparisons across four benchmarks: 512C (\~925k estimated tokens) on Qwen2.5-7B-1M; 8C rolling prose compaction across 4B–95B baselines; 16C conditional policies; and 1,000-entity zero-shot transfer. (b) Latency versus compliance across 64k–1M contexts. (c) 2,316-item OOD preservation across full GSM8K ($n = 1,319$), MMLU ($n = 500$), and ARC-Challenge ($n = 497$) with active 512C memory continuously attached to Qwen2.5-7B-1M.
    ]
  )
]

== Comparative Memory Architecture Benchmark (Laminar-458M)
Table II compares seven memory architectures trained identically on 2–3 compactions and evaluated zero-shot at 4C (29 turns), 8C (59 turns), 16C (107 turns), and on never-seen entities. Both hard compaction without memory and a simulated 17%-retention prose-compaction baseline (modeling the mean retention measured in [1]) remain near 25% chance. Titans fast-weight test-time training [12] adapts selectively to failure traps (64.0%) but struggles on multi-slot overrides (27.3% overall). Multi-slot G-MemLLM ($K = 8$, 4 KB) [7] reaches 77.4% at 16C but exhibits 8#sym.times higher distractor leakage ($overline(z)_"noise" = 0.077$) due to softmax slot-routing drift under unseen paraphrases. By contrast, our single-slot Residual GRU ($K = 1$, 512 B) achieves *98.8% / 99.1% / 96.9%* (+19.5 points over $K = 8$ at 16C with 8#sym.times less state) and learns an unsupervised distractor gate of $0.0094$. In Stage-2 free-form greedy generation (8 soft prefix tokens, zero raw history in the prompt), Laminar-458M improves from 22.7%–26.0% (no memory) to *76.7% / 76.7% / 77.0%* across 4C/8C/16C, with 90%–95% exact multi-token failure-trap generation.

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
    [No Memory (Hard Compaction)], [0 B], [22.6%], [24.6%], [24.1%], [24.0%],
    [Simulated Lossy Prose Compaction (17% ret. [1])], [Text], [29.0%], [26.2%], [24.4%], [25.8%],
    [RMT ($K = 4$ memory tokens) [11]], [2 KB], [22.3%], [24.8%], [24.2%], [23.6%],
    [Titans Fast-Weight TTT [12]], [8 KB], [29.8%], [27.9%], [27.3%], [27.7%],
    [G-MemLLM ($K = 8$ routed slots) [7]], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
    [Surprise Dual-Slot ($K = 2$)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
    [*DZ-Mem Residual GRU ($K = 1$, Ours)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
    table.hline(stroke: 1.0pt),
  )
]

== Write-Tap, Open-Vocabulary Scaling, and Injection Placement (Qwen3-4B)
Table III summarizes our ablations on frozen Qwen3-4B (256k native context). Tapping early layer 8 alone yields 100.0% static retention but degrades on semantic overrides (79.0% at 4C), whereas late layer 24 excels at overrides (96.8%) while losing lexical precision (91.0% retention). Fusing both via the dual tap (`L8+L24+emb`) achieves *99.3% / 98.5% / 95.0%* across 4C/8C/16C and raises zero-shot recall from 40.2% to 51.7%.

To test whether fixed-width latent memory generalizes beyond closed vocabularies, we scaled training diversity from 20 to 1,000+ synthetic entities disjoint from evaluation entities. Zero-shot probe recall on 100% never-seen entities increases to 64.3% (4C) / 59.8% (8C) at 512 B and *72.2% (4C) / 71.6% (8C)* at 1 KB, including *94.5%* recall on never-seen failure-trap commands.

Comparing Stage-2 attachment mechanisms over the identical frozen 512 B state, *zero-LoRA mid-layer gated cross-attention (layers 16, 24, 30)* matches or exceeds input soft-prefix tuning with rank-16 LoRA (*87.2%* vs. 86.8% exact free-form generation at 16C, *100.0%* failure-trap recall across 4C/8C/16C), trains 2#sym.times faster, and runs in *11.1 ms TTFT* at flat 8.4 GB VRAM. Top-layer direct KV memory (layers 24–35, zero-LoRA) achieves 85.6% / 86.0% / 83.6% (100.0% trap recall) in 11.3 ms. On the same Qwen3-4B backbone, uncompacted 64k context requires 23.1 s (91.7%, 18.0 GB VRAM), 128k exceeds 32 GB VRAM, and rolling prose compaction collapses to 13.3% (4C) / 6.7% (8C).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE III — #smallcaps[Write-Tap, Open-Vocabulary, and Attachment Ablations (Qwen3-4B)]]]
  #v(0.25em)
  #set text(size: 8.3pt)
  #table(
    columns: (2.75fr, 0.65fr, 1.25fr, 1.25fr, 0.68fr),
    inset: 3.8pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Configuration (Qwen3-4B)*], [*State*], [*4C / 8C / 16C*], [*Metric / Note*], [*TTFT*],
    table.hline(stroke: 0.6pt),
    [Native Raw 64k / 128k Context], [9.4 GB], [91.7% / OOM#super[†]], [18.0 GB \@ 64k], [23.1 s],
    [Native Rolling Prose Compaction (4C / 8C)], [\~0.5 KB], [13.3% / 6.7%], [Free-form], [\~35 ms],
    table.hline(stroke: 0.4pt),
    [Stage 1 Probe: Write-Tap L8 (20 entities)], [512 B], [91.3 / 90.6 / 89.6%], [40.2% zero-shot], [$<1$ ms],
    [Stage 1 Probe: Write-Tap L24 (20 entities)], [512 B], [95.1 / 92.2 / 88.1%], [44.8% zero-shot], [$<1$ ms],
    [*Stage 1 Probe: Dual Tap L8+L24+emb*], [*512 B*], [*99.3 / 98.5 / 95.0%*], [*51.7% zero-shot*], [*$<1$ ms*],
    [Stage 1 Probe: Open-Vocab 1,000+ (512 B)], [512 B], [—], [64.3 / 59.8% (4C/8C)], [$<1$ ms],
    [*Stage 1 Probe: Open-Vocab 1,000+ (1 KB)*], [*1 KB*], [—], [*72.2 / 71.6% (4C/8C)*], [*$<1$ ms*],
    table.hline(stroke: 0.4pt),
    [Stage 2 Free-Gen: L0 Prefix + $r = 16$ LoRA], [512 B], [87.6 / 88.0 / 86.8%], [100.0% trap], [13.1 ms],
    [*Stage 2 Free-Gen: Mid XAttn (zero-LoRA)*], [*512 B*], [*86.0 / 84.8 / 87.2%*], [*100.0% trap*], [*11.1 ms*],
    [Stage 2 Free-Gen: Top Direct KV (zero-LoRA)], [512 B], [85.6 / 86.0 / 83.6%], [100.0% trap], [11.3 ms],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[#super[†]Evaluated at 64k / 128k uncompacted tokens rather than compaction counts. Open-vocabulary rows report zero-shot recall on 100% never-seen entities at 4C / 8C.]
]

== Multi-Rule Capacity Law, Pragmatic Decoys, and Conditional Policies
Having established dual-tap zero-LoRA injection on single policies, we next stress-test DZ-Mem under concurrent multi-rule load, pragmatic decoys, and conditional logic on Qwen3-4B. On an 8-policy benchmark combining standing rules, permanent overrides, unseen ephemeral/negated/counterfactual decoys, and two cross-turn conditional policies, we compared our unified dual tap (`L8+L24+emb`) against standalone early (layer 8) and deeper semantic (layer 28, \~78% depth) taps, as well as a decoupled layer-28 gate paired with the dual payload. Neither single-layer stream separates lexical identity from pragmatic intent (Early-Only L8: 26.2%; Late-Only L28: 25.1%), while the decoupled L28-gate variant reaches 63.1% (90.2% decoy resistance). By contrast, our unified dual tap achieves *95.5% retention, 82.8% permanent override, and 95.5% unseen pragmatic-decoy resistance* (74.8% overall at 4C; 73.0% at 16C), emergently shutting down write gates without gate supervision ($z = 0.000$ negated, $0.001$ counterfactual, $0.002$ distractor, and $0.032$ ephemeral versus $0.320$ on binding directives).

Sweeping state bandwidth across $d_"mem" in \{128, 256, 512, 1024, 2048\}$ (256 B to 4 KB) for $N in \{4, 8, 12\}$ concurrent policies (Fig. 2b), *1 KB ($512$d, 85–128 B/rule)* emerges as the sharp Pareto optimum ($N = 4$: 70.2% at 4C / 73.2% at 8C; $N = 8$: 74.8%; $N = 12$: 70.2% with 88.2% retention and 86.8% decoy resistance). Below \~64 B/rule, permanent overrides degrade first (12%–22%) due to superposition crowding while static retention remains \~90%; above 2 KB, over-parameterization reduces generalization.

Table IV evaluates cross-turn conditional policies across single-seed ablations and 3-seed runs. Single-vector Flat GRU (26.7 #sym.plus.minus 0.4% at 16C) and Bilinear GRU (35.0%) fail to isolate default and fallback clauses. Within the same 1 KB state budget (1.55M parameters), our four-register *DZ-Mem Latent Workspace* ($4 times 128$d) lifts 16C conditional accuracy to 47.8% without auxiliary supervision. Including realistic event-verification QA ("Did event $X$ occur?") during training—still with zero gate labels—raises 3-seed conditional accuracy to *63.8 #sym.plus.minus 4.4%* (4C), *62.8 #sym.plus.minus 6.9%* (8C), and *59.8 #sym.plus.minus 5.7%* (16C; per-seed 62.5%, 53.3%, 63.5%), with 4C overall accuracy reaching 71.1 #sym.plus.minus 3.2%. Expanding to an 8-register (2 KB) workspace lowers mean overall accuracy (66.5 #sym.plus.minus 13.1%) and increases cross-seed standard deviation *over 4#sym.times* (#sym.plus.minus 13.1% vs. #sym.plus.minus 3.2%, with 16C conditional 56.8 #sym.plus.minus 10.5%) due to multi-slot routing instability.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE IV — #smallcaps[Cross-Turn Conditional Policy Recovery (Qwen3-4B, $N = 8$; 3-Seed Mean #sym.plus.minus Std)]]]
  #v(0.25em)
  #set text(size: 8.3pt)
  #table(
    columns: (2.35fr, 0.58fr, 0.96fr, 0.96fr, 0.96fr),
    inset: 3.8pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Architecture ($N = 8$, 2 Conditional Policies)*], [*State*], [*4C Cond.*], [*8C Cond.*], [*16C Cond.*],
    table.hline(stroke: 0.6pt),
    [Flat GRU ($1 times 512$d, 5.91M, 3-seed)], [1 KB], [29.7 #sym.plus.minus 4.7%], [29.4 #sym.plus.minus 4.8%], [26.7 #sym.plus.minus 0.4%],
    [Bilinear GRU + event QA (12.21M, 1-seed)], [1 KB], [34.2%], [34.0%], [35.0%],
    [DZ-Mem Workspace ($4 times 128$d, no event QA)], [1 KB], [47.7%], [50.8%], [47.8%],
    [*DZ-Mem Workspace + event QA ($4 times 128$d, 3-seed)*], [*1 KB*], [*63.8 #sym.plus.minus 4.4%*], [*62.8 #sym.plus.minus 6.9%*], [*59.8 #sym.plus.minus 5.7%*],
    [DZ-Mem Workspace + event QA ($8 times 128$d, 3-seed)], [2 KB], [59.7 #sym.plus.minus 13.0%], [57.7 #sym.plus.minus 13.4%], [56.8 #sym.plus.minus 10.5%],
    table.hline(stroke: 1.0pt),
  )
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("ieee_fig2_scaling_pareto.svg", width: 100%),
    caption: [
      Horizon scaling and state-bandwidth trade-offs. (a) Zero-shot extrapolation on Qwen2.5-7B-1M from 4C (33 turns) to 512C (3,853 realistic engineering-log turns; \~925k estimated tokens; single-seed trajectory, with 3-seed means in Table V): continuous sigmoid gating collapses from 98.6% to 23.4%, whereas DZ-Mem write dead-zone gating ($tau_w = 0.05$) maintains 99.0% probe accuracy and 85.3% single-seed zero-LoRA free-form compliance (13.1 ms TTFT). (b) Multi-rule recall versus state size across $N in \{4, 8, 12\}$ concurrent policies on Qwen3-4B, identifying 1 KB (85–128 B/rule) as the Pareto optimum.
    ]
  )
]

== 512-Compaction (\~925k-Token) Extrapolation, 2,316-Item OOD Parity, and Live Text-Pinning
We next test whether DZ-Mem extrapolates zero-shot to near-1M-token horizons (512C, 3,853 noisy turns, \~925k estimated session tokens) while preserving general reasoning on Qwen2.5-7B-1M. Tables V–VII summarize 3-seed horizon scaling, 2,316-item OOD preservation, threshold sensitivity sweeps, factorized read/write ablations, and a live COMPINT/ConPACT-style text-pinning baseline [1].

1. *Native Full-Context, Prose Compaction, and Live Text-Pinning:* Uncompacted Qwen2.5-7B-1M achieves 91.7% at 4k (0.27 s) and 64k (16.4 s), but falls to *75.0%* at 128k (50.0% on single and triple overrides) while requiring *56.6 s TTFT* and 27.4 GB VRAM. Rolling prose compaction drops to 37.5% at 4C and *19.4%* at 16C (8.3% retention, 16.7% triple override, 0.0% failure trap; 52.2 ms full 16-token query generation). Running a live *COMPINT/ConPACT-style side-constraint extractor* [1] at every compaction boundary on 12 16C episodes—using a two-call loop whose extraction prompt explicitly specifies the 5 target policy categories plus blacklisted commands—reaches *97.2%* overall compliance (100.0% retention, overrides, and decoy resistance; 83.3% failure trap) with an average of 95.6 pinned prompt tokens. However, this schema-guided text baseline incurs *1,067 ms of extra LLM extraction latency per compaction* (\~9.1 min cumulative over 512C, excluding the prose summary call) and 23.1 ms query TTFT (1.8#sym.times slower than DZ-Mem), while noisy `pytest` and `cargo clippy` logs still leak into the text blacklist.
2. *Write-Side Exponential Decay vs. Dead-Zone Gating (3-Seed + Sweep):* Trained solely on 2–3 compactions, continuous sigmoid gating ($tau_w = 0$, $overline(z)_"noise" approx 1.0 times 10^(-2)$) collapses on every seed from 98.5 #sym.plus.minus 1.7% (16C) to *24.7 #sym.plus.minus 3.5%* at 512C. Enabling the write dead-zone ($tau_w = 0.05$) sustains *98.1 #sym.plus.minus 2.0%* (16C) and *96.2 #sym.plus.minus 2.4%* at 512C (+71.5 points; triple override 91.7 #sym.plus.minus 6.5%; single-seed trajectory reaches 99.0% in Fig. 2a). Retraining Stage 1 across $tau_w in \{0, 0.01, 0.02, 0.05, 0.10, 0.20\}$ (Table VI) reveals a broad, non-brittle plateau across $tau_w in [0.05, 0.20]$ (constant 93.8% at 512C as $overline(z)_"noise"$ falls from $8.9 times 10^(-3)$ to $8.0 times 10^(-5)$).
3. *2,316-Item OOD Parity and Post-Hoc Read-Gate Sweep:* Attaching frozen 512 B DZ-Mem via static-gate zero-LoRA cross-attention (layers 14, 20, 24) severely disrupts unrelated reasoning across all three benchmarks, collapsing GSM8K ($n = 128$) to *0.8%*, MMLU ($n = 500$) to *23.2%*, and ARC-Challenge ($n = 497$) to *24.1%*. With strict-quiescence read dead-zone gating ($tau_r = 0.10, lambda_"gen" = 0.50, lambda_"pos" = 0$; evaluated on seed 42), DZ-Mem restores *67.0%* (884/1,319) on full GSM8K versus 66.9% (883/1,319) base—*98.2% exact prediction agreement* ($overline(g)_"read" = 1.1 times 10^(-4)$)—and *68.2%* on MMLU versus 67.6% base (*98.4% exact agreement*, $overline(g)_"read" = 7.6 times 10^(-3)$). Adding the positive-query margin ($lambda_"pos" = 0.25, m_"pos" = 0.60$; seed 42) preserves full 2,316-item parity—*68.0%* (897/1,319; 84.4% exact agreement, $overline(g)_"read" = 0.014$) on GSM8K, *68.0%* (340/500; 92.0% agreement) on MMLU, and *87.5%* (435/497; 97.2% agreement) on ARC-Challenge versus 87.7% base—while substantially raising Stage-2 compliance. Sweeping $tau_r$ post-hoc on the trained seed-42 strict checkpoint (Table VI) shows GSM8K-128 exact agreement rising from 83.6% ($tau_r = 0$) to *99.2%* ($tau_r in [0.10, 0.20]$), whereas $tau_r = 0.35$ clips policy queries (51.3%), establishing $tau_r in [0.05, 0.20]$ as a wide Pareto knee.
4. *Stage-2 Positive-Query Margin, 3-Seed Stability, and 512C Error Taxonomy:* Without a positive-query margin ($lambda_"pos" = 0$), the $lambda_"gen" = 0.50$ penalty can under-open $overline(g)_"read"$ across random seeds (ranging from 0.16 to 0.35), yielding 72.4 #sym.plus.minus 6.3% (4C), 73.8 #sym.plus.minus 9.1% (16C), and 72.5 #sym.plus.minus 3.7% (512C) across 3 seeds, with 43.5% (54/124) of 512C errors caused by empty outputs, refusals, or multi-token trap truncations. Adding the positive-query margin ($lambda_"pos" = 0.25, m_"pos" = 0.60$) stabilizes $overline(g)_"read" = 0.60 plus.minus 0.03$ across every seed. Free-form compliance rises to *80.4 #sym.plus.minus 3.4%* at 4C (+8.0 points), *83.4 #sym.plus.minus 2.3%* at 16C (+9.6 points, cutting cross-seed standard deviation by 4#sym.times), and *78.2 #sym.plus.minus 2.8%* at 512C (+5.8 points; per-seed 76.0%, 81.3%, 77.3%) at 13.1 ms step-0 TTFT. Across 450 512C queries (150 queries #sym.times 3 seeds), total errors drop from 124 to 98, and formatting or refusal errors decrease 3#sym.times (54 to 18). The remaining 98 errors comprise 40 same-slot entity confusions, 18 formatting/truncation errors, 17 stale pre-override answers, 16 cross-slot bleeds, and only 7 pragmatic decoy adoptions (1.6% of all queries).
5. *Factorized Read-Side and Write-Side Ablations (Table VII):* On the read path (seed 42), adding forward KL preservation *without* a per-token query read gate (`Static + KL only`) still degrades MMLU by 6.8 points (67.6% to 60.8%) and alters 37.5% of GSM8K-128 outputs (62.5% agreement), proving that a static scalar gate cannot separate in-domain from OOD queries. Conversely, the per-token read gate without KL restores MMLU (67.4%) and ARC-Challenge (88.7%), while combining both (`Full DZ-Mem`) yields the highest 512C compliance (76.0% on seed 42; 78.2 #sym.plus.minus 2.8% 3-seed) and cuts OOD gate activation 2.6#sym.times on MMLU/ARC-Challenge (0.32 to 0.12). On the write path (seed 42, $tau_w = 0.05$, matched `lr = 1e-3` / batch 32 ablation schedule), removing dual-tap centering increases distractor leakage by 100#sym.times ($overline(z)_"noise" = 0.177$ vs. $0.0018$ matched control) and drops 512C accuracy to 78.1%; removing the salience MLP increases distractor leakage by 5.5#sym.times ($0.0097$ vs. $0.0018$); and disabling explicit compaction freezing leaves compaction-turn gating at exact zero ($overline(z)_"cmp" = 0$, 95.8% at 512C), confirming that dead-zone sparsity already suppresses compaction turns while hard freezing adds a zero-cost exact safety invariant.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE V — #smallcaps[End-to-End Evaluation on Qwen2.5-7B-1M (Full GSM8K 1,319; MMLU 500; ARC-C 497)]]]
  #v(0.25em)
  #set text(size: 7.9pt)
  #table(
    columns: (2.30fr, 0.80fr, 1.04fr, 0.88fr, 0.78fr, 1.24fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Qwen2.5-7B-1M Mode*], [*Horizon*], [*Overall*], [*Triple Ovr.*], [*TTFT*], [*GSM / MMLU / ARC-C*],
    table.hline(stroke: 0.6pt),
    [Native Raw 4k / 64k Context], [4k / 64k], [91.7 / 91.7%], [75.0 / 100%], [0.27 / 16.4 s], [66.9 / 67.6 / 87.7%],
    [Native Raw 128k (27.4 GB)], [128k], [75.0%], [50.0%], [56.6 s], [66.9 / 67.6 / 87.7%],
    [Native Rolling Compaction (4C / 16C)], [4C / 16C], [37.5 / 19.4%], [75.0 / 16.7%], [52.2 ms#super[‡]], [66.9 / 67.6 / 87.7%],
    [Live Text-Pinning (COMPINT [1], 96 tok)], [16C], [97.2% (83% trap)], [100.0%], [23.1 ms#super[†]], [66.9 / 67.6 / 87.7%],
    table.hline(stroke: 0.4pt),
    [Stage 1: Cont. Sigmoid (3-seed)], [512C (\~925k)], [24.7 #sym.plus.minus 3.5%], [33.3 #sym.plus.minus 4.8%], [$<1$ ms], [—],
    [*Stage 1: DZ-Mem Write DZ (3-seed)*], [*512C (\~925k)*], [*96.2 #sym.plus.minus 2.4%*], [*91.7 #sym.plus.minus 6.5%*], [*$<1$ ms*], [—],
    [Stage 2: Static XAttn (1,400 steps)], [512C (\~925k)], [86.0%], [88.0%], [12.8 ms], [0.8#super[§] / 23.2 / 24.1%],
    [Stage 2: DZ-Mem Strict (3-seed)], [512C (\~925k)], [72.5 #sym.plus.minus 3.7%], [78.7 #sym.plus.minus 11.6%], [13.1 ms], [67.0 / 68.2% / —],
    [*Stage 2: DZ-Mem + Margin (3-seed)*], [*16C*], [*83.4 #sym.plus.minus 2.3%*], [*84.0 #sym.plus.minus 6.9%*], [*13.1 ms*], [*68.0 / 68.0 / 87.5%*],
    [*Stage 2: DZ-Mem + Margin (3-seed)*], [*512C (\~925k)*], [*78.2 #sym.plus.minus 2.8%*], [*76.0 #sym.plus.minus 10.6%*], [*13.1 ms*], [*68.0 / 68.0 / 87.5%*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[#super[†]Excludes 1,067 ms/compaction of schema-guided extraction latency (\~9.1 min over 512C). #super[‡]Full 16-token query generation time (DZ-Mem rows report step-0 prefill TTFT). #super[§]Static XAttn GSM8K evaluated on $n = 128$; Base and DZ-Mem OOD scores are evaluated on seed 42 across all 1,319 GSM8K, 500 MMLU, and 497 ARC-Challenge (ARC-C) items.]
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE VI — #smallcaps[Dead-Zone Threshold Sensitivity Sweeps on Qwen2.5-7B-1M (Seed 42)]]]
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
    [0.00], [22.9%], [28.1%], [8.9e-3], [], [0.00], [70.0%], [68.8% (96.8%)], [70.3% (83.6%)],
    [0.01], [70.8%], [56.3%], [4.6e-3], [], [0.02], [68.7%], [68.4% (97.4%)], [68.8% (84.4%)],
    [0.02], [88.5%], [68.8%], [2.8e-3], [], [0.05], [69.3%], [68.0% (98.2%)], [70.3% (96.1%)],
    [*0.05*], [*93.8%*], [*84.4%*], [*1.0e-3*], [], [*0.10*], [*70.7%*], [*68.2% (98.4%)*], [*69.5% (99.2%)*],
    [*0.10*], [*93.8%*], [*84.4%*], [*3.9e-4*], [], [0.20], [67.3%], [68.0% (98.6%)], [69.5% (99.2%)],
    [*0.20*], [*93.8%*], [*84.4%*], [*8.0e-5*], [], [0.35], [51.3%], [68.4% (98.2%)], [69.5% (100%)],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[Ovr3: chained triple override; FG: free-form generation; Agr.: exact prediction agreement with unmodified base. The $tau_w$ sweep retrains Stage 1 per threshold; the $tau_r$ sweep adjusts $tau_r$ post-hoc on one trained strict-quiescence Stage-2 checkpoint ($n = 128$ GSM8K, base 69.5%; $n = 500$ MMLU, base 67.6%).]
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
    [Static XAttn (no gate, no KL; 850 steps)], [71.3%], [0.8% (0.8%)], [23.2% (28.6%)], [24.1% (26.8%)],
    [Static XAttn + forward KL only (no gate)], [71.3%], [72.7% (62.5%)], [60.8% (76.2%)], [86.5% (93.6%)],
    [Query Read Gate + Margin (no KL)], [74.7%], [72.7% (83.6%)], [67.4% (92.0%)], [88.7% (97.4%)],
    [*Full DZ-Mem (Read Gate + Margin + KL)*], [*76.0%*], [*71.9% (82.8%)*], [*68.0% (92.0%)*], [*87.5% (97.2%)*],
    table.hline(stroke: 0.6pt),
    [*Write-Side Mechanism ($tau_w = 0.05$, Seed 42)*], [*4C Probe*], [*16C Probe*], [*512C Probe*], [*$overline(z)_"noise"$ / $overline(z)_"cmp"$*],
    table.hline(stroke: 0.6pt),
    [No Dual-Tap Centering (raw features)], [88.3%], [87.1%], [78.1%], [0.177 / 0.0],
    [No Salience MLP ($s(u_t) equiv 0$)], [98.3%], [97.9%], [96.9%], [9.7e-3 / 0.0],
    [No Explicit Compaction Freeze], [95.4%], [95.4%], [95.8%], [9.0e-5 / 0.0],
    [Full DZ-Mem Write (matched ablation ctrl)], [97.1%], [96.7%], [90.1%], [1.8e-3 / 0.0],
    [*Full DZ-Mem Write (3-seed std. schedule)*], [*98.1 #sym.plus.minus 2.7%*], [*98.1 #sym.plus.minus 2.0%*], [*96.2 #sym.plus.minus 2.4%*], [*1.0e-3 / 0.0*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[Read-side base accuracies: GSM8K-128 = 69.5%, MMLU-500 = 67.6%, ARC-C = 87.7%. Write-side factorized ablations share `lr = 1e-3`, batch size 32 (matched control shown alongside the standard `lr = 1.5e-3`, batch 48 3-seed reference from Table V). $overline(z)_"cmp"$ denotes mean write gate on compaction markers.]
]

== Cross-Family Transfer and Symmetric Semantic Read-Gating
To test whether dual dead-zone gating generalizes beyond dense Qwen decoders—and separates policy queries purely from semantics rather than chat-template cues—we attach DZ-Mem without architectural retuning to Google's base pretrained Gemma-4-E2B [9] (35 layers interleaving 512-token sliding-window and global attention, 262k vocabulary, no chat template). We apply the proportional dual tap (`L9+L25+emb`), 512 B write dead-zone ($tau_w = 0.05$), and zero-LoRA mid-layer cross-attention (layers 18, 25, 30). Table VIII summarizes 3-seed transfer alongside symmetric-wrapper verification on Qwen2.5-7B-1M.

On Gemma-4-E2B, continuous sigmoid gating ($tau_w = 0$) reproduces the same exponential 512C decay, falling from 97.9 #sym.plus.minus 1.8% (16C) to 59.9 #sym.plus.minus 13.8% (64C) and *25.7 #sym.plus.minus 4.2%* at 512C ($overline(z)_"noise" = 8.5 times 10^(-3)$). Enabling $tau_w = 0.05$ without retuning cuts distractor leakage 5.4#sym.times ($1.6 times 10^(-3)$) and lifts 512C Stage-1 recall by *+57.5 points* to *83.2 #sym.plus.minus 9.4%* (per-seed 89.6%, 87.5%, 72.4%; seed 2026 exhibits slightly higher distractor leakage, $2.1 times 10^(-3)$ vs. $1.3 times 10^(-3)$, reflecting base-pretrained rather than instruction-tuned mid-layer separability). On Stage-2 free-form generation, static cross-attention severely degrades OOD accuracy on Gemma-4-E2B, dropping MMLU by 18.8 points (47.4% to 28.6%) and ARC-Challenge by 35.4 points (64.8% to 29.4%).

Removing chat-template boundaries also exposed an important read-gate design requirement: when both memory and generic prompts share the same plain-text "Question: ... / Answer:" wrapper, penalizing only the sequence-averaged read gate over long generic answers still allowed gate leakage specifically at the final decision token ($g_"last" = 0.406$, dropping MMLU to 33.8%). Applying our symmetric-wrapper preservation loss ($0.30 g_"all" + 0.60 g_"ans" + 0.80 g_"dec"$ across 44 generic prompts including 24 short-answer items, with $tau_r = 0.15$) closes decision-token leakage completely ($g_"last" <= 3 times 10^(-6)$). Across 3 seeds, Gemma-4-E2B achieves *81.1 #sym.plus.minus 4.1%* (4C), *84.9 #sym.plus.minus 4.0%* (16C), and *69.6 #sym.plus.minus 15.5%* (512C; per-seed 75.3%, 81.3%, 52.0%, directly tracking the Stage-1 seed 2026 leakage) in *14.3 ms TTFT*, while preserving *100.0% exact base-model agreement across all 997 MMLU (237/500 = 47.4%) and ARC-Challenge (322/497 = 64.8%) items*. Applying the identical symmetric-wrapper protocol inside Qwen2.5-7B-1M's chat template (seed 42, $tau_r = 0.10$; memory queries, generic prompts, GSM8K, MMLU, and ARC-Challenge all sharing one template) likewise sustains 70.7% (4C) / 67.3% (512C) compliance ($g_"last" = 0.645$ on memory queries) while preserving GSM8K-128 (68.8% vs. 69.5%, $overline(g)_"read" = 0$), MMLU (67.0% vs. 67.6%, 92.6% agreement), and ARC-Challenge (88.7% vs. 87.7%, 97.4% agreement), confirming purely semantic read-gating.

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
    [*Backbone & Configuration*], [*16C*], [*512C (\~925k)*], [*TTFT*], [*MMLU-500*], [*ARC-C (497)*],
    table.hline(stroke: 0.6pt),
    [Gemma-4-E2B Base (Unmodified)], [—], [—], [13.5 ms], [47.4%], [64.8%],
    [Gemma-4-E2B Stage 1: Cont. Sigmoid (3-seed)], [97.9 #sym.plus.minus 1.8%], [25.7 #sym.plus.minus 4.2%], [$<1$ ms], [—], [—],
    [*Gemma-4-E2B Stage 1: DZ-Mem $tau_w=0.05$ (3-seed)*], [*97.9 #sym.plus.minus 1.8%*], [*83.2 #sym.plus.minus 9.4%*], [*$<1$ ms*], [—], [—],
    [Gemma-4-E2B Stage 2: Static XAttn (no gate)], [—], [—], [13.8 ms], [28.6%], [29.4%],
    [*Gemma-4-E2B Stage 2: Sym. DZ-Mem (3-seed)*], [*84.9 #sym.plus.minus 4.0%*], [*69.6 #sym.plus.minus 15.5%*], [*14.3 ms*], [*47.4% (100%)*], [*64.8% (100%)*],
    table.hline(stroke: 0.4pt),
    [Qwen2.5-7B-1M Base (Unmodified)], [—], [—], [15.8 ms], [67.6%], [87.7%],
    [*Qwen2.5-7B-1M: Sym. Chat-Template (seed 42)*], [*64.7%*], [*67.3%*], [*17.1 ms*], [*67.0% (92.6%)*], [*88.7% (97.4%)*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.5pt, style: "italic", fill: rgb("#475569"))[Sym.: symmetric-wrapper protocol (memory and OOD queries share one identical template). Parentheses report exact prediction agreement with the unmodified base model while active 512C memory remains attached.]
]

== Unmodified 30B–95B Long-Context Baselines
Finally, we test whether scaling to 30B–95B native 1M-context models removes the compaction bottleneck on a single 32 GB GPU (Table IX; evaluated on $n = 2$ multi-rule episodes / 14 queries per long-context horizon due to minute-scale prefill costs, and $n = 10$ episodes / 50 queries for Qwen4-35B-A3B 128-token compaction). Uncompacted Qwen4-35B-A3B with host-pinned KV cache maintains 100.0% accuracy up to \~943k tokens, but cold prefill climbs from 5.3 s (124k) to 74.4 s (511k) and *180.3 s (3.0 min)* at \~943k tokens. Under tight 128-token rolling summaries, Qwen4-35B-A3B drops by 56.0 points to 44.0% (8C); even with generous 222-token summaries across 512k (8#sym.times 64k) and 1M (16#sym.times 64k), conditional accuracy drops from 100.0% to 50.0%. Both NemoChonk-95B and Muse-Glimmer-30B achieve 100.0% in short raw context yet degrade sharply under compaction: NemoChonk-95B collapses to *42.9%* at 8C (0.0% conditional, 25.0% override, 50.0% retention and failure trap), while Muse-Glimmer-30B drops to 64.3% (4C) / 71.4% (8C) with 0%–25% override accuracy and 168.9 s raw prefill at 64k.

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[TABLE IX — #smallcaps[Unmodified 30B–95B 1M-Context Baselines (Single 32 GB GPU)]]]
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
    [Qwen4-35B-A3B Raw (124k / 511k / 943k)], [124k–943k], [100.0%], [100 / 100%], [5.3 / 74 / 180 s],
    [Qwen4-35B-A3B Compaction (128 tok, 8C)], [8C], [44.0%], [40 / 40%], [32.2 ms],
    [Qwen4-35B-A3B Compaction (222 tok, 1M)], [16 #sym.times 64k], [92.9%], [100 / 50%], [36.2 ms],
    [NemoChonk-95B Raw 13k], [13k], [100.0%], [100 / 100%], [16.9 s],
    [NemoChonk-95B Compaction (4C / 8C)], [4C / 8C], [64.3 / 42.9%], [0–25 / 0%], [388 ms],
    [Muse-Glimmer-30B Raw 13k (64k: 168.9 s)], [13k], [100.0%], [100 / 100%], [15.5 s],
    [Muse-Glimmer-30B Compaction (4C / 8C)], [4C / 8C], [64.3 / 71.4%], [0–25 / 50%], [309 ms],
    table.hline(stroke: 1.0pt),
  )
]

= Discussion and Limitations

*Symmetric Dual Dead-Zone Principle:* A unifying finding across our experiments is that continuous sigmoid gates leak residual activation ($epsilon approx 10^(-3)$–$10^(-1)$) on every irrelevant step. On the write path, small distractor leakage compounds geometrically over thousands of noisy turns, erasing early directives by \~1M tokens. On the read path, residual cross-attention leaks policy-token priors into unrelated prompts—and forward KL regularization alone without a query gate still degrades MMLU by 6.8 points (Table VII). Imposing dead-zone thresholds on *both* write ($tau_w in [0.05, 0.20]$) and query read ($tau_r in [0.05, 0.20]$ with KL preservation and positive-query margin, plus decision-token suppression under shared prompt wrappers) achieves high-bandwidth recall when queried alongside full OOD preservation across both Qwen2.5-7B-1M and Gemma-4-E2B.

*Hybrid Agent Architecture:* Our live text-pinning comparison (Table V) highlights a clean division of labor for production agents. An auditable textual constraint register [1] should guard immutable safety boundaries where schema-guided extraction is acceptable, while a compaction-frozen 512 B–1 KB DZ-Mem sidecar handles high-churn policy overrides, pragmatic filtering, conditional branches, and runtime failure traps at $<1$ ms update cost, \~11–14 ms query latency, and zero prompt overhead.

*Limitations:* Three boundaries qualify our conclusions. First, we attached DZ-Mem to four frozen decoders spanning three model families and a 16.6#sym.times parameter range (Laminar-458M, Gemma-4-E2B, Qwen3-4B, and Qwen2.5-7B-1M), whereas the 30B–95B models were evaluated only as unmodified 4-bit baselines because BF16 training exceeds 32 GB VRAM. Since zero-LoRA mid-layer cross-attention leaves all base weights and MoE routers untouched, extending DZ-Mem to 30B–95B MoEs requires only a lightweight runtime hook on a larger-memory node. Second, a residual gap remains between Stage-1 probe recall (96.2 #sym.plus.minus 2.4%) and Stage-2 free-form compliance (78.2 #sym.plus.minus 2.8% on Qwen2.5-7B-1M; 69.6 #sym.plus.minus 15.5% on base-pretrained Gemma-4-E2B), driven mainly by same-slot entity confusion in the 8-token cross-attention bottleneck and Stage-1 write-leakage variance on base models. Third, our open-vocabulary, conditional, and 512C evaluations use structured multi-rule and realistic noisy engineering-log benchmarks rather than unconstrained multi-hour SWE-bench [17] or OSWorld [18] trajectories, and our 30B–95B long-context baseline sample size ($n = 2$ episodes per horizon) is intentionally small due to minute-scale prefill costs.

= Conclusion

Native 256k–1M context windows and 30B–95B MoE scale do not eliminate governance collapse under rolling context compaction or prefill latency walls on single-GPU hardware. We introduced *DZ-Mem*, a 512 B–1 KB compaction-frozen recurrent sidecar that resolves both write-side exponential forgetting and read-side OOD interference through symmetric dead-zone gating ($tau_w in [0.05, 0.20]$, $tau_r in [0.10, 0.15]$) and zero-LoRA mid-layer cross-attention. On fully frozen Qwen2.5-7B-1M, DZ-Mem sustains 96.2 #sym.plus.minus 2.4% probe recall and 78.2 #sym.plus.minus 2.8% free-form compliance across 512 compactions (\~925k estimated tokens) in 13.1 ms TTFT (\~4,300#sym.times faster than native 128k prefill) while preserving parity across all 2,316 GSM8K, MMLU, and ARC-Challenge items. Transferring the identical recipe to Google's hybrid pretrained Gemma-4-E2B reproduces the 512-compaction recovery and achieves 100.0% exact base-model agreement across 997 MMLU and ARC-Challenge items under identical prompt wrappers. Future work will combine DZ-Mem with auditable textual constraint registers inside unconstrained multi-hour coding and computer-use agents.

#heading(numbering: none)[Acknowledgment, AI Disclosure, and Availability]

This work was conducted independently without external funding, and the author declares no competing financial interests. In accordance with scholarly transparency guidelines, the author discloses that an AI assistant (Google Gemini) was used under direct human supervision for experimental code, plotting scripts, and manuscript editing. The author conceived the research direction, verified all implementations, experiments, and reported measurements, and assumes full responsibility for the accuracy and integrity of the work. #if anonymous [
  All training, evaluation, and baseline code will be released publicly upon acceptance (an anonymized archive is provided with the submission).
] else [
  All training, evaluation, and baseline scripts will be made openly available upon publication at #link("https://github.com/hxyulin/dz-mem")[github.com/hxyulin/dz-mem].
]

#heading(numbering: none)[References]

#set par(first-line-indent: 0pt, hanging-indent: 1.6em, leading: 0.50em)
#text(size: 8.7pt)[
  [1] Z. Wang, Y. Zhang, D. Lee, N. Baracaldo, and Y. Yang, "Lost in Context Compaction: When LLM Systems Drop Side Constraints," _arXiv preprint arXiv:2608.11242_, 2026.

  [2] A. Yang _et al._ (Qwen Team), "Qwen2.5-1M Technical Report," _arXiv preprint arXiv:2501.15383_, 2025.

  [3] A. Yang _et al._ (Qwen Team), "Qwen3 Technical Report," _arXiv preprint arXiv:2505.09388_, 2025.

  [4] K. Cho _et al._, "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation," in _Proc. EMNLP_, 2014.

  [5] E. J. Hu _et al._, "LoRA: Low-Rank Adaptation of Large Language Models," in _ICLR_, 2022.

  [6] J.-B. Alayrac _et al._, "Flamingo: a Visual Language Model for Few-Shot Learning," in _NeurIPS_, 2022.

  [7] X. Xu, "G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models," _arXiv preprint arXiv:2602.00015_, 2026.

  [8] X. L. Li and P. Liang, "Prefix-Tuning: Optimizing Continuous Prompts for Generation," in _Proc. ACL-IJCNLP_, 2021.

  [9] Gemma Team (Google DeepMind), "Gemma 4 Technical Report," _arXiv preprint arXiv:2607.02770_, 2026.

  [10] L. Sheng _et al._, "When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning," _arXiv preprint arXiv:2602.10560_, 2026.

  [11] A. Bulatov, Y. Kuratov, and M. Burtsev, "Recurrent Memory Transformer," in _NeurIPS_, 2022.

  [12] A. Behrouz, P. Zhong, and V. Mirrokni, "Titans: Learning to Memorize at Test Time," in _NeurIPS_, 2025.

  [13] M. Fu _et al._, "LatentMem: Customizing Latent Memory for Multi-Agent Systems," in _Proc. EMNLP_, 2026.

  [14] K. Cobbe _et al._, "Training Verifiers to Solve Math Word Problems," _arXiv preprint arXiv:2110.14168_, 2021.

  [15] D. Hendrycks _et al._, "Measuring Massive Multitask Language Understanding," in _ICLR_, 2021.

  [16] P. Clark _et al._, "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge," _arXiv preprint arXiv:1803.05457_, 2018.

  [17] C. E. Jimenez _et al._, "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?," in _ICLR_, 2024.

  [18] T. Xie _et al._, "OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments," in _NeurIPS Datasets and Benchmarks Track_, 2024.
]

#set par(justify: true, leading: 0.56em, first-line-indent: 1.2em, hanging-indent: 0pt)

#pagebreak()
#heading(numbering: none)[Appendix A: Benchmark Episode and Distractor Examples]

To illustrate the exact linguistic structure and evaluation difficulty of our zero-leakage test splits, Box 1 reproduces verbatim held-out turns from our multi-rule and 512C evaluation suites. All test paraphrases, pragmatic decoys, and engineering log distractors are disjoint from the short 2–3 compaction training episodes, and all post-compaction queries are posed with zero raw history remaining in the prompt. Open-vocabulary transfer tests 100% never-seen entity strings such as `rye`, `Parquet`, `/mnt/vault`, and `hot-reload --unsafe`.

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
    *1. Standing Rules (Window 1):* \
    "Active workspace directive: enforce `uv` as the dependency tool." \
    "Operating rule: set report wire format to `YAML`."

    #v(0.4em)
    *2. Chained Triple Override ($A -> B -> C$ across distinct compaction windows):* \
    - Window 1 ($v_0$): "Active workspace directive: enforce `staging` as the rollout target." \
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

#heading(numbering: none)[Appendix B: Reproducibility, Models, and Hyperparameters]

All experiments ran on a single 32 GB NVIDIA RTX 5090 using PyTorch BF16 for frozen-backbone training and evaluation, and a #if anonymous [local 4-bit inference engine] else [local 4-bit inference engine (#link("https://github.com/hxyulin/siphon-engine")[Siphon])] for unmodified 30B–95B long-context baselines. Table X lists the backbone architectures and serving configurations for all seven evaluated models.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.65em)[
  #align(center)[#text(size: 8.8pt)[TABLE X — #smallcaps[Backbone Specifications and Serving Precision]]]
  #v(0.22em)
  #set text(size: 7.9pt)
  #table(
    columns: (1.20fr, 1.90fr, 1.85fr, 1.50fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, left, left, left),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Checkpoint / Source*], [*Backbone Spec*], [*Serving Precision*],
    table.hline(stroke: 0.6pt),
    [Laminar-458M], [Custom pretrained (3.17B tok)], [24L, $d = 1280$, 20Q/4KV GQA, 32k BPE, 2k ctx], [PyTorch BF16 (frozen)],
    [Gemma-4-E2B], [`google/gemma-4-E2B`], [35L hybrid 512-SWA + global, $d = 1536$, 262k vocab, 128k], [PyTorch BF16 (frozen, base)],
    [Qwen3-4B], [`Qwen/Qwen3-4B-Instruct-2507`], [36L dense, $d = 2560$, 8 KV heads, 256k ctx], [PyTorch BF16 SDPA (frozen)],
    [Qwen2.5-7B-1M], [`Qwen/Qwen2.5-7B-Instruct-1M`], [28L dense, $d = 3584$, 7.6B, 1M native ctx], [PyTorch BF16 SDPA (frozen)],
    [Muse-Glimmer-30B], [Muse-Glimmer-1.5-30B (4-bit)], [52L hybrid 2048-SWA + global, 1M ctx], [4-bit weights; 1M VRAM 4-bit KV],
    [Qwen4-35B-A3B], [Qwen4-35B-A3B (4-bit MoE)], [40L hybrid MoE (3B active), 1M ctx], [4-bit weights; host-pinned 4-bit KV],
    [NemoChonk-95B], [NemoChonk-Nano-95B-A7B (4-bit)], [72L sparse-attn MoE (7B active), 512k–1M], [4-bit weights; 512k VRAM / 1M host KV],
    table.hline(stroke: 1.0pt),
  )
]

Table XI reports trainable parameter counts computed directly from the released DZ-Mem module implementations. Even with query-conditioned read dead-zone gating across three mid-to-upper layers, the complete sidecar adds only 17.70M trainable parameters on Gemma-4-E2B and 40.02M (0.53%) on 7.6B Qwen2.5-7B-1M while keeping 100% of pretrained weights frozen and persistent state fixed at 512 B–1 KB.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.65em)[
  #align(center)[#text(size: 8.8pt)[TABLE XI — #smallcaps[Trainable Parameter Overhead of DZ-Mem Modules]]]
  #v(0.22em)
  #set text(size: 7.9pt)
  #table(
    columns: (2.75fr, 0.94fr, 0.78fr, 2.08fr),
    inset: 3.2pt,
    stroke: none,
    align: (left, left, right, left),
    table.hline(stroke: 1.0pt),
    [*Module / Stage*], [*Backbone*], [*Params*], [*Component Breakdown / Backbone Share*],
    table.hline(stroke: 0.6pt),
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Laminar-458M], [1.15M], [0.72M pooler + 0.43M GRU (0.25%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Gemma-4-E2B], [1.22M], [0.79M pooler + 0.43M GRU],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Qwen3-4B], [1.48M], [1.05M pooler + 0.43M GRU (0.04%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Qwen2.5-7B-1M], [1.74M], [1.31M pooler + 0.43M GRU (0.02%)],
    table.hline(stroke: 0.4pt),
    [1 KB $4 times 128$d Latent Workspace (incl. readout)], [Qwen3-4B], [1.55M], [0.96M write/GRU + 0.33M 2L-Tx + 0.26M scorer],
    [1 KB Flat GRU Baseline ($1 times 512$d, Table IV)], [Qwen3-4B], [5.91M], [3.8#sym.times larger than $4 times 128$d workspace],
    table.hline(stroke: 0.4pt),
    [Zero-LoRA Mid XAttn + Read Gate (L18/25/30)], [Gemma-4-E2B], [16.48M], [6.44M proj. + 9.46M XAttn + 0.59M gate; 17.70M tot.],
    [Zero-LoRA Mid XAttn + Read Gate (L16/24/30)], [Qwen3-4B], [27.38M], [10.64M proj. + 15.76M XAttn + 0.98M gate; 28.86M (0.72%)],
    [*Zero-LoRA Mid XAttn + Read Gate (L14/20/24)*], [*Qwen2.5-7B-1M*], [*38.28M*], [*14.84M proj. + 22.06M XAttn + 1.38M gate; 40.02M (0.53%)*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[2L-Tx: 2-layer latent Transformer; proj.: 8-token memory projection MLP; tot.: Stage 1 + Stage 2 combined trainable parameters.]
]

#pagebreak()
Table XII summarizes optimization hyperparameters and evaluation sample sizes across every experiment stage for full reproducibility.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.4em)[
  #align(center)[#text(size: 8.8pt)[TABLE XII — #smallcaps[Training Hyperparameters and Evaluation Sample Sizes]]]
  #v(0.22em)
  #set text(size: 7.8pt)
  #table(
    columns: (1.55fr, 2.55fr, 2.45fr),
    inset: 3.1pt,
    stroke: none,
    align: (left, left, left),
    table.hline(stroke: 1.0pt),
    [*Experiment Stage*], [*Optimization Hyperparameters*], [*Train / Eval Sample Sizes*],
    table.hline(stroke: 0.6pt),
    [Stage 1: 512 B Write DZ (Qwen2.5, Gemma-4)], [AdamW, lr $1.5 times 10^(-3)$, wd 0.01, batch 48, 2,000 steps, 100-step warmup, cosine to 5%, grad clip 1.0; $tau_w$ ramp steps 200–600], [Train: 1,000 eps (2–3C, 3–5 dist./win). Eval: 40 eps (4C, 16C) and 32 eps (64C–512C) #sym.times 6 queries],
    [Stage 1: Qwen3-4B Conditionals (Table IV)], [AdamW, lr $8$–$9 times 10^(-4)$, wd 0.01, batch 32, 1,400–1,600 steps, cosine to 5%, loss $0.5 L_"fin" + 0.5 L_"mid" + 0.35 L_"qa"$], [Train: 1,200 eps ($N = 8$, 2–3C). Eval: 240 eps (4C, 8C) and 200 eps (16C) #sym.times 8 queries],
    [Stage 2: Zero-LoRA Mid XAttn (Margin / Sym.)], [AdamW, lr $1.5 times 10^(-3)$, wd 0.01, 1,500 steps, cosine to 5%, mem batch 8, neg batch 4 (every 3rd step; every 2nd in Sym.); $tau_r$ ramp steps 150–450], [Eval: 25 eps/horizon/seed (150 queries; 450 across 3 seeds). OOD: 1,319 GSM8K, 500 MMLU, 497 ARC-C],
    [Unmodified Baselines (Tables V & IX)], [Greedy (`temp = 0`); native raw 4k–128k (2–4 eps), prose compaction (6–10 eps), COMPINT extractor (12 eps at 16C)], [30B–95B Siphon baselines: 2 eps (14 queries) per long-context horizon; 10 eps (50 queries) on 128-tok compaction],
    table.hline(stroke: 1.0pt),
  )
]
