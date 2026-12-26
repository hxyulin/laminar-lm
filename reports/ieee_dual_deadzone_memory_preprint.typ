// Single-Column TMLR-Style Preprint (flip `anonymous = true` for double-blind review)
#let anonymous = false
#let custom_model = if anonymous [Custom-458M] else [Laminar-458M]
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
#set figure(supplement: [Figure])
#set figure.caption(separator: [. ])
#show figure: set par(justify: true, first-line-indent: 0pt)
#show figure.caption: set text(size: 8.6pt)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(width: 100%, sticky: true, above: 1.30em, below: 0.45em)[
  #set par(first-line-indent: 0pt)
  #set text(size: 11.4pt, weight: "bold")
  #it
]
#show heading.where(level: 2): it => block(width: 100%, sticky: true, above: 0.90em, below: 0.30em)[
  #set par(first-line-indent: 0pt)
  #set text(size: 10.1pt, weight: "bold")
  #it
]

// Title & Author Block
#align(center)[
  #block(width: 100%, above: 0pt, below: 0pt)[
    #set par(first-line-indent: 0pt, leading: 0.58em)
    #text(size: 16.0pt, weight: "bold")[
      DZ-Mem: Sub-Kilobyte Dual Dead-Zone Latent Memory \
      for Compaction-Resilient Language Agents
    ]
  ]
  #v(13pt)
  #if anonymous [
    #block(width: 100%, above: 0pt, below: 0pt)[
      #text(size: 11.2pt, weight: "semibold")[Anonymous Authors]
    ]
    #v(6pt)
    #block(width: 100%, above: 0pt, below: 0pt)[
      #text(size: 9.2pt, fill: rgb("#334155"))[#emph[Under double-blind review]]
    ]
  ] else [
    #block(width: 100%, above: 0pt, below: 0pt)[
      #text(size: 11.2pt, weight: "semibold")[Hongxi Wang]
    ]
    #v(6pt)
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
  #v(15pt)
]

// Full-Width Single-Paragraph Abstract
#block(
  width: 100%,
  inset: (x: 12pt, y: 9pt),
  stroke: (top: 0.8pt + rgb("#334155"), bottom: 0.8pt + rgb("#334155")),
  below: 1.1em,
)[
  #par(first-line-indent: 0pt, leading: 0.54em)[
    #text(size: 9.2pt)[
      *Abstract.* Long-context local language agents with 128k–1M native windows are now commonplace, yet extended-horizon sessions still rely on rolling context compaction due to long-context inference cost, in-window degradation, and tasks spanning dozens of compaction cycles. Across five open-weight long-context models (4B–95B parameters) benchmarked on a single 32 GB GPU, uncompacted prefill hits minute-scale latency walls and out-of-memory (OOM) limits (56.6 s at 128k on Qwen2.5-7B-Instruct-1M before OOM at 256k; 168.9 s at 64k on Muse-Glimmer-30B; 180.3 s at \~943k on Qwen4-35B-A3B). Rolling prose compaction restores interactive latency but causes severe governance decay across every scale ($n = 8$ episodes: 32.1% on Qwen3-4B, 26.8% on Qwen2.5-7B-Instruct-1M, 39.3% on NemoChonk-95B, and 18.8% override accuracy on Muse-Glimmer-30B at 16 compactions). We introduce *DZ-Mem* (Dual Dead-Zone Memory), a 512 B–1 KB compaction-frozen recurrent sidecar evaluated across five frozen decoders spanning a 76#sym.times parameter range (458M to 35B Mixture-of-Experts [MoE]), using zero-LoRA mid-to-upper-layer gated cross-attention on all 2.3B–35B backbones. DZ-Mem resolves two symmetric failure modes caused by continuous sigmoid leakage. On the write path, a dead-zone threshold ($tau_w in [0.05, 0.20]$) eliminates exponential forgetting across 1,024 compactions (\~1.85M estimated tokens), lifting 3-seed probe recall from 19.4%–25.7% under continuous sigmoid gating to 93.3% on Qwen2.5-7B-Instruct-1M, 89.8% on hybrid Gemma-4-E2B, and 72.9% on 256-expert MoE Qwen4-35B-A3B (81.3% at 512 compactions). On the read path, static cross-attention collapses out-of-domain (OOD) reasoning (GSM8K 0.8%, MMLU 23.2%, ARC-Challenge 24.1%). Adding a query-conditioned read dead-zone gate ($tau_r in [0.10, 0.15]$) with forward Kullback–Leibler (KL) preservation and a positive-query margin maintains canonical 2,316-item OOD parity on Qwen2.5-7B-Instruct-1M (76.4 #sym.plus.minus 3.0% free-form compliance at 1,024 compactions, 13.2 ms TTFT), achieves 100.0% exact base agreement across 997 MMLU and ARC-Challenge items on Gemma-4-E2B (75.7%, 14.1 ms), and reaches 98.4%/99.2% agreement on frozen Qwen4-35B-A3B—where two-phase staged rank-8 LoRA eliminates simultaneous-LoRA read-gate collapse across all three seeds (71.4% at 16 compactions, 97.9%/99.5% 3-seed OOD agreement). Finally, session-disjoint real-log and paraphrase calibration reaches 96.5% Stage-1 / 76.9% Stage-2 compliance on 15 unseen coding-agent transcripts at 512 compactions (82.2%/63.3% on unseen software-engineering [SWE] prose), and in a live closed-loop coding agent across 16 model-generated compactions, DZ-Mem raises tool compliance from 59.7% to 75.0% (+58.3 points on overrides) while proving that compaction freezing is mandatory ($overline(z) = 0.191$ on unfrozen summaries).
    ]
  ]
]

= Introduction

Modern autonomous coding and computer-use agents routinely ship with native 128k–1M token context windows [2, 3], yet production harnesses still depend on rolling context compaction—often triggered via `/compact`—to replace earlier turns with concise prose summaries. Three practical constraints drive this reliance: (i) *long-context inference cost*, as prefill latency and KV-cache memory bandwidth grow steeply with sequence length; (ii) *in-window performance degradation*, where instruction following and override compliance decay well before the nominal context limit; and (iii) *extended-horizon workflows*, as persistent engineering sessions routinely span hours or days and accumulate dozens of compaction cycles. Auditing a local corpus of real Claude Code and Codex transcripts revealed 108 sessions triggering compaction, with individual sessions reaching up to 84 compactions (16 with $gt.eq 10$ and 7 with $gt.eq 30$).

Wang et al. [1] showed that rolling prose compaction silently drops standing user directives, mid-session policy updates, and negative safety constraints, retaining an average of only 17% of side constraints. Benchmarking five open-weight long-context models—Qwen3-4B-Instruct-2507 (hereafter *Qwen3-4B*) [3], Qwen2.5-7B-Instruct-1M (hereafter *Qwen2.5-7B-1M*) [2], Muse-Glimmer-30B, Qwen4-35B-A3B, and NemoChonk-95B—on a single 32 GB GPU confirms that neither larger native windows nor 30B–95B Mixture-of-Experts (MoE) scale resolves this trade-off (Figure 2; Section 6.1, Table 2). Without compaction, prefill hits minute-scale time-to-first-token (TTFT) walls and KV-cache out-of-memory (OOM) limits on dense decoders (128k OOM on Qwen3-4B; 256k OOM on Qwen2.5-7B-1M), while compliance already degrades inside the window. Conversely, rolling prose compaction restores interactive latency only at the cost of severe governance decay across every architecture tested, especially on mid-session overrides, failure traps, and cross-turn conditionals.

To preserve session governance across over a thousand compactions without long-context prefill costs or prose-summary forgetting, we introduce *DZ-Mem* (Dual Dead-Zone Memory), a 512 B–1 KB compaction-frozen Gated Recurrent Unit (GRU) sidecar [4] attached to frozen decoders via zero-LoRA [5] mid-to-upper-layer gated cross-attention (XAttn) [6]. DZ-Mem tracks persistent session governance in an $O(1)$ latent state across arbitrary compaction horizons without altering pretrained weights or expanding the prompt. Throughout the paper, we denote $k$ hard compaction boundaries as $k$C (e.g., 4C through 1,024C). Our key contributions are:

1. *Single-Slot Superposition Outperforms Multi-Slot Routing:* Across seven memory architectures on #custom_model, a single-slot dimension-wise gated Residual GRU (512 B) outperforms multi-slot content-addressed routing (G-MemLLM [7], $K = 8$, 4 KB) by +19.5 points at 16C (96.9% vs. 77.4%) with 8#sym.times less state, because removing softmax slot routing prevents drift under unseen paraphrases.
2. *Zero-LoRA Mid-Layer Attachment and 1 KB Capacity Law:* Zero-LoRA mid-layer gated cross-attention matches or exceeds input soft-prefix tuning [8] with rank-16 LoRA [5] (87.2% vs. 86.8% free-form compliance at 16C; 100.0% failure-trap recall) while keeping 100% of pretrained weights frozen. Across 4–12 concurrent policies with unseen pragmatic decoys, 1 KB (85–128 B/rule) emerges as the Pareto optimum with 95.5% decoy resistance.
3. *Open-Vocabulary Transfer and Latent Conditional Reasoning:* Scaling training diversity to 1,000+ synthetic entities lifts 1 KB zero-shot recall on unseen entities to 72.2% (94.5% unseen failure-trap recall). Partitioning the same 1 KB state into a four-register Residual Latent-Attention Workspace ($4 times 128$-dimensional) recovers cross-turn conditional policies ("execute $A$ unless event $X$ occurred, else $B$") from 26.7 #sym.plus.minus 0.4% to 59.8 #sym.plus.minus 5.7% at 16C while cutting cross-seed standard deviation over 4#sym.times versus an 8-register workspace.
4. *Symmetric Dual Dead-Zone Gating Across 458M–35B MoE Backbones:* Continuous sigmoid leakage compounds exponentially across 512C–1,024C (\~0.93M–1.85M estimated tokens), collapsing probe recall to 19%–26% across dense decoders, sliding-window hybrids (Gemma-4-E2B [9]), and 256-expert sparse MoEs (Qwen4-35B-A3B). A write dead-zone ($tau_w in [0.05, 0.20]$) restores 72.9%–93.3% recall at 1,024C across all three backbones. On the read path, query-conditioned dead-zone gating ($tau_r in [0.10, 0.15]$) with forward Kullback–Leibler (KL) preservation and a positive-query margin maintains canonical out-of-domain (OOD) parity across GSM8K, MMLU, and ARC-Challenge (including 100.0% exact agreement on Gemma-4-E2B and 98.4%/99.2% on frozen Qwen4-35B-A3B). On 35B MoE, two-phase staged rank-8 LoRA further eliminates simultaneous-LoRA read-gate collapse across all three seeds (71.4% at 16C, 97.9%/99.5% 3-seed OOD agreement), while pure zero-LoRA retains the highest 512C–1,024C mean.
5. *Real-Transcript Calibration and Live Closed-Loop Validation:* Session-disjoint organic-negative and paraphrase calibration lifts 3-seed compliance on 15 unseen coding-agent transcripts to 96.5% Stage-1 / 76.9% Stage-2 at 512C and improves unseen multi-paragraph software-engineering (SWE) prose transfer to 82.2% / 63.3% at 256C. Inside a live closed-loop coding-agent harness across 16 model-generated compactions, DZ-Mem lifts end-to-end tool compliance from 59.7% to 75.0% (+58.3 points on overrides) while exposing why compaction-turn freezing is mandatory ($overline(z) = 0.191$ on unfrozen live summaries) alongside an honest precision trade-off on pragmatic decoys.

= Related Work

== Context Compaction and Textual Memory
Wang et al. [1] introduced the COMPINT (ConPACT) benchmark, documenting severe side-constraint loss under rolling summarization and proposing a plug-and-play side-constraint extractor that pins extracted rules outside the summary. Sheng et al. [10] introduced GRU-Mem, using reinforcement learning to train textual update and exit gates over chunk-by-chunk recurrent textual memory updates. Both approaches operate in token space and complement DZ-Mem: auditable textual constraint registers are well suited to static safety boundaries, whereas a sub-kilobyte latent sidecar tracks high-churn overrides, pragmatic filtering, and runtime failure traps at $O(1)$ prompt overhead.

== Latent Recurrent and Fast-Weight Memory for LLMs
Bulatov et al. [11] proposed the Recurrent Memory Transformer (RMT), passing learned memory tokens across fixed segments, while Behrouz et al. [12] introduced Titans, updating neural fast weights via test-time surprise gradients. Most closely related to DZ-Mem are G-MemLLM [7], which attaches a multi-slot GRU-gated latent memory bank to a frozen decoder for multi-hop QA and relation extraction (evaluated with $K = 8$ slots in Section 6.2), and LatentMem [13], which customizes latent memory for multi-agent coordination. Our work differs in four ways: (i) we target dynamic multi-compaction governance with mid-session overrides, pragmatic decoys, and conditional rules rather than static QA; (ii) we show that single-slot gating outperforms multi-slot routing under unseen paraphrases; (iii) we expose and eliminate exponential write decay over thousands of noisy turns; and (iv) we diagnose and resolve OOD read interference across GSM8K [14], MMLU [15], and ARC-Challenge [16].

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

Figure 1 summarizes the symmetric dual dead-zone architecture of DZ-Mem across its compaction-frozen write path (Stage 1) and zero-LoRA frozen-decoder read path (Stage 2).

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("fig1_architecture.svg", width: 100%),
    caption: [
      Overview of DZ-Mem. *Write Path (left):* incoming turns pass through a frozen dual-tap feature pooler with training-only centering into a Residual GRU governed by a write dead-zone threshold $tau_w$ (zeroing sub-threshold noise to eliminate geometric decay) and an explicit hard freeze ($z_t equiv 0$) on compaction turns, updating a persistent 512 B or 1 KB latent state $M_T$. *Read Path (right):* $M_T$ is projected into $N_"tok" in \{8, 16\}$ soft memory tokens and injected into 3–4 mid-to-upper layers of a 100% frozen decoder (2.3B–35B MoE) through a query-conditioned read dead-zone gate $g_"read" (h)$ ($tau_r$), suppressing memory readout on unrelated OOD queries while opening on session-governance prompts.
    ]
  )
]

== Dual-Tap Per-Token Representation Centering
Mean-pooling frozen decoder hidden states yields severely anisotropic turn embeddings (mean pairwise cosine similarity 0.994 across distinct workspace rules), causing all recurrent architectures to stall near 25% (4-way candidate chance). We eliminate this collapse using strictly training-set statistics. For each turn token $j <= L$ (per-backbone truncation lengths $L in \{32, 56, 64\}$ and tap layer tuples are tabulated in Appendix B, Tables 10–12), we fuse normalized hidden states from an early lexical layer (\~25% depth), a late semantic layer (\~72% depth), and the input token embeddings $e_j$:
$ tilde(h)_j = 0.45 "LN"(h_j^("late")) + 0.35 "LN"(h_j^("early")) + 0.20 "LN"(e_j). $
On the 4-stream multi-head hyper-connection (mHC) MoE Qwen4-35B-A3B, we average its four residual streams before normalization. Each channel is standardized using training-only mean $mu_"train"$ and standard deviation $sigma_"train"$:
$ hat(h)_j = "clip"((tilde(h)_j - mu_"train") / max(sigma_"train", 10^(-4)), -6, 6), $
shifting rule-versus-distractor cosine similarity from $+0.831$ to $-0.239$. A shared 4-query attention pooler projects each token via $h_j = "LN"(W_"in" hat(h)_j) in RR^(d_"mem")$, computes 4 learned softmax attention weights over non-pad tokens, concatenates the 4 weighted sums with masked mean pooling into $RR^(5 d_"mem")$, and applies a two-layer SiLU MLP (`5 d_mem -> d_mem -> d_mem` with LayerNorm) to produce a compact turn vector $u_t in RR^(d_"mem")$.

== Compaction-Frozen Write Dead-Zone Residual GRU
Let $M_(t-1) in RR^(d_"mem")$ denote the persistent single-slot state ($256$d = 512 B, $512$d = 1 KB in 16-bit precision; $M_0$ is a learned zero-initialized vector), with $m_(t-1) = "LN"(M_(t-1))$ and a separate readout LayerNorm applied to $M_T$. Keeping LayerNorm outside the recurrent state path preserves clean $product (1 - z_tau)$ gradient highways, while a residual candidate formulation aligns write and read spaces from step 1:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_"raw" = sigma(W_z [u_t, m_(t-1)] + s(u_t) bold(1)), $
$ z_t = "ReLU"(z_"raw" - tau_w) / (1 - tau_w), quad tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]), $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t, $
where $s(u_t) in RR$ is a scalar two-layer salience MLP ($d_"mem" -> d_"mem"/2 -> 1$, SiLU) broadcast across all $d_"mem"$ coordinates via $bold(1) in RR^(d_"mem")$, and $tau_w in [0, 1)$ is the *write dead-zone threshold* (default $tau_w = 0.05$). During Stage-1 training, $tau_w$ is annealed from 0 to its target value after warmup to preserve cold-start gradients (exact schedule in Table 12). On compaction marker turns we explicitly freeze the recurrent update ($z_t equiv 0$), guaranteeing mathematically zero compaction drift.

== Four-Register Residual Latent-Attention Workspace
When a turn states a conditional rule ("execute $A$, unless $X$ occurred, else $B$"), pooling the turn into one vector conflates $A$ and $B$, and a single dot-product readout cannot execute a two-hop branch. To recover compositional conditionals within the same 1 KB state budget, we partition the state into $K = 4$ latent registers $Z_(t-1) in RR^(4 times 128)$ (1,024 B, 1.55M parameters; 3.8#sym.times fewer than the flat 512d GRU):
1. *Token-Level Residual Cross-Attention Write:* Let $Z_n = "LN"_"state" (Z_(t-1)) in RR^(4 times 128)$ denote the normalized registers, $H_t in RR^(L times 128)$ the LayerNorm-projected token sequence, and $u_t^("lat") in RR^(128)$ the pooled turn embedding broadcast across all $K = 4$ registers. Each register attends directly over unpooled turn tokens via $U_"lat" = u_t^("lat") + 0.5 "CrossAttn"("LN"_"write" (Z_n + P_"anch"), H_t)$, where $P_"anch" in RR^(4 times 128)$ holds QR-orthogonalized anchor vectors. Separate registers can extract default action $A$, fallback action $B$, and trigger event $X$, updating through a multiplicative candidate $W_h [U_"lat", r_t dot.o Z_n, U_"lat" dot.o (r_t dot.o Z_n)]$.
2. *Per-Register Salience:* A four-output salience head ($128 -> 128 -> 4$) lets policy registers stay closed on non-rule turns without suppressing event registers.
3. *Zero-Initialized Latent Reasoning Block:* At query time, let $e_q in RR^(128)$ denote the projected query embedding. A 2-layer, 4-head pre-norm Transformer runs once over $[Z_0, Z_1, Z_2, Z_3, e_q]$ ($O(1)$ latency, $<0.1$ ms):
$ h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0, Z_1, Z_2, Z_3, e_q])_(-1), $
where $h_"base"$ is an L2-normalized soft-attention readout over $Z_n$ and $alpha$ is initialized to 0 to preserve step-1 alignment while enabling two-hop conditional resolution as training progresses (full layer widths and scaling constants appear in Appendix B).

== Decoupled Two-Stage Training and Zero-LoRA Injection
Backpropagating language-modeling loss directly through 24–36 frozen decoder layers severely attenuates recurrent gate gradients, leaving distractor gates largely open (e.g., $overline(z)_"noise" = 0.434$ in an end-to-end Qwen3-4B baseline). We decouple optimization into two stages:
- *Stage 1 (Latent Memory Warmup):* We train the recurrent memory with masked cross-entropy and intermediate compaction-boundary supervision, breaking multi-step cold-start optimization without gate labels. All recurrent parameters are then frozen.
- *Stage 2 (Frozen-Backbone Alignment):* We project the frozen state $M_T$ (512 B, or 1 KB for multi-rule conditionals) through a two-layer SiLU MLP ($256 -> 512 -> N_"tok" d_"llm"$) into $N_"tok" in \{8, 16\}$ soft memory tokens $M_"toks" in RR^(N_"tok" times d_"llm")$. We compare three attachment mechanisms: *(i)* an input-layer soft prefix [8] with rank-16 LoRA [5]; *(ii)* *zero-LoRA mid-to-upper-layer gated cross-attention* (bottleneck dimension 512, 8 heads, bias-free Q/K/V/O projections with zero-initialized output projection and $alpha = 0.25$) inserted at 3–4 mid-to-upper blocks (tap layers listed per backbone in Table 1, using a stream-aware wrapper over Qwen4-35B-A3B's four mHC streams), leaving 100% of pretrained weights and MoE routers frozen; and *(iii)* *zero-LoRA top-layer direct KV memory* (layers 24–35 on Qwen3-4B), projecting $M_T$ directly into the top-layer key/value cache.

== Query-Conditioned Read Dead-Zone and Forward KL Preservation
When a static cross-attention gate $tanh(alpha)$ is trained solely on memory-recall prompts, it unconditionally biases the decoder toward short policy tokens even on unrelated tasks. We resolve this symmetric interference by adding a *per-token query read dead-zone gate* inside each cross-attention block, parameterized by a two-layer bottleneck MLP ($d_"llm" -> 128 -> 1$, SiLU):
$ g_"read" (h) = "ReLU"(sigma("MLP"_g ("LN"(h))) - tau_r) / (1 - tau_r), $
$ h <- h + (g_"read" (h) tanh(alpha)) "CrossAttn"("LN"(h), "LN"_"kv" (M_"toks")), $
with threshold $tau_r in [0, 1)$ (default $tau_r = 0.10$). During Stage 2, every step optimizes memory-conditioned cross-entropy plus a positive-query openness margin, while periodically ($bb(I)_"pres" = 1$ every 3rd step, or every 2nd step in the symmetric-wrapper regime) we pass generic non-memory coding, conceptual, and math prompts (disjoint from GSM8K, MMLU, and ARC-Challenge) with an *active* session memory $M_T$ attached and regularize answer-span logits via forward KL divergence toward the unmodified frozen decoder $p_"base"$ ($M_"toks" = nothing$):
$ cal(L)_"Stage2" = cal(L)_"CE"^"mem" + lambda_"pos" "ReLU"(m_"pos" - EE[g_"read" (h_"mem")]) + bb(I)_"pres" (lambda_"KL" "KL"(p_"base" || p_"mem") + lambda_"gen" cal(R)_"gen"). $
We evaluate three regimes: *(i)* *strict-quiescence* ($lambda_"gen" = 0.50, lambda_"pos" = 0$, $cal(R)_"gen" = EE[g_"read" (h_"gen")]$, $tau_r$ applied at inference) maximizing exact base agreement; *(ii)* *margin-calibrated* ($lambda_"gen" = 0.30, lambda_"pos" = 0.25, m_"pos" = 0.60$, $lambda_"KL" = 1.0$, annealing $tau_r$ after warmup) preventing cross-seed gate under-opening; and *(iii)* *symmetric-wrapper*, where positive memory queries and 44 generic prompts share one identical wrapper ("Question: ... / Answer:" on base Gemma-4-E2B; standard chat template on Qwen2.5-7B-1M) and $cal(R)_"gen" = 0.30 g_"all" + 0.60 g_"ans" + 0.80 g_"dec"$ explicitly penalizes all tokens, answer-span tokens, and the final decision token $g_"dec"$ to enforce semantic gating without template cues.

= Experimental Setup

All experiments were run on a single 32 GB NVIDIA RTX 5090. We evaluate five frozen decoders spanning three distinct model families and a 76#sym.times parameter range (458M to 35B MoE) with full DZ-Mem attachment: #if anonymous [a compact 24-layer dense decoder (*Custom-458M*, 458M parameters, 2k context)] else [our custom 24-layer dense decoder (*Laminar-458M*, 458M parameters, 2k context)], Google's base pretrained hybrid sliding-window attention (SWA) decoder *Gemma-4-E2B* [9] (128k context), *Qwen3-4B* [3] (256k context), *Qwen2.5-7B-1M* [2] (1M context), and the 40-layer 256-expert mHC MoE *Qwen4-35B-A3B* (3B active, 1M context, attached via streaming prefix precomputation and exact top-10-layer bfloat16 [BF16] adaptation). Two additional 30B–95B native 1M-context models (*Muse-Glimmer-30B* and *NemoChonk-95B*) are benchmarked as unmodified 4-bit single-GPU baselines. Table 1 summarizes experimental roles and attachment points; full backbone specs, parameter counts, schedules, and auxiliary ablations appear in Appendices B and C (Tables 10–14).

#block(width: 100%, breakable: false, above: 0.7em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 1:* Evaluated models, experimental roles, and DZ-Mem attachment points.]]
  #v(0.25em)
  #set text(size: 8.3pt)
  #table(
    columns: (2.05fr, 2.00fr, 0.70fr, 1.00fr),
    inset: 3.8pt,
    stroke: none,
    align: (left, left, right, right),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Experimental Role*], [*Native Ctx*], [*Attachment*],
    table.hline(stroke: 0.6pt),
    [#custom_model (24L dense)], [Architecture comparison (7 methods)], [2k], [Input Prefix],
    [Gemma-4-E2B (35L SWA + global)], [Cross-family 1,024C, real logs & OOD], [128k], [L18, 25, 30],
    [Qwen3-4B (36L dense)], [Ablations, zero-LoRA XAttn & $n=8$ base], [256k], [L16, 24, 30],
    [Qwen2.5-7B-1M (28L dense)], [1,024C, SWE, real/live & 2,316-item OOD], [1M], [L14, 20, 24],
    [Qwen4-35B-A3B (40L 256E MoE)], [Full 35B MoE attachment & 1M baseline], [1M], [L30, 33, 36, 38],
    [Muse-Glimmer-30B (52L hybrid)], [Unmodified 4-bit $n=8$ compaction base], [1M], [Baseline only],
    [NemoChonk-95B (72L sparse MoE)], [Unmodified 4-bit $n=8$ compaction base], [512k–1M], [Baseline only],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[L: transformer layers; SWA: sliding-window attention; XAttn: gated cross-attention; 256E: 256 MoE experts; $n=8$ base: 8-episode unmodified rolling-compaction baseline. Full checkpoint IDs and serving precisions appear in Appendix B, Table 10.]
]

*Compaction and Transfer Protocol:* Every recurrent sidecar is trained solely on short 2–3 compaction episodes (\~21–25 turns) with zero gate supervision. Evaluation uses 100% unseen query and directive paraphrases, unseen engineering distractors (git diffs, pytest logs, stack traces, Prometheus metrics, JSON tool outputs), unseen pragmatic decoys, chained triple overrides ($A -> B -> C$), and zero raw history tokens in the prompt (verbatim examples appear in Appendix A). At 512C and 1,024C, episodes average 3,853 and 7,691 turns, corresponding to estimated uncompacted session volumes of \~925k and \~1.85M tokens (240 tokens/turn), while individual turns fed into the sidecar are truncated to 56–64 tokens. Open-vocabulary transfer evaluates 100% never-seen entity strings.

*Evaluation Metrics and OOD Benchmarks:* We report two governance metrics: *Stage-1 Latent Probe Accuracy* (masked readout over valid slot values: 4-way / 25.0% chance across 5 policy slots and 6-way / 16.7% chance across 6 failure traps) and *Stage-2 Free-Form Generation Accuracy* (Free-Gen; greedy decoding up to 14 tokens on dense backbones, or 10–12 tokens stopping at newline on Qwen4-35B-A3B, scored by lowercased exact or unambiguous substring match on the first output line while rejecting responses containing competing slot candidates). Out-of-domain capability preservation is measured across *2,316 items* with an active 512C session memory continuously attached: the *full GSM8K test set* (1,319 problems, greedy up to 256 tokens) [14], 500 evenly spaced items from *MMLU* test [15], and 497 4-choice items from five 100-item slices of *ARC-Challenge (ARC-C)* test [16] (filtering out 3 non-4-choice items; both MMLU and ARC-C scored via single-pass A/B/C/D next-token argmax). Multi-seed runs report mean #sym.plus.minus sample standard deviation ($"ddof" = 1$) across three random seeds (listed in Table 12).

= Experimental Results

Figure 2 summarizes the central system trade-off across 4B–95B models on a single 32 GB GPU: DZ-Mem occupies the interactive, high-compliance Pareto frontier (11–14 ms full-decoder TTFT on 4B–7B backbones; 20.6 ms top-10-layer TTFT on 35B MoE) while eliminating the severe OOD collapse caused by static cross-attention across all three model families.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("fig2_pareto_ood.svg", width: 100%),
    caption: [
      Headline single-GPU trade-offs and OOD parity. (a) Time-to-first-token (TTFT, log scale) versus policy compliance on a single 32 GB RTX 5090 comparing native raw long-context prefill (circles), rolling `/compact` baselines (triangles), COMPINT live text-pinning [1] (diamond, plotted at 1,067 ms per-compaction extraction latency), and 512 B zero-LoRA DZ-Mem (stars, with #sym.plus.minus 1 SD bars for 3-seed runs; `*` indicates top-10-layer TTFT on Qwen4-35B-A3B). (b) Cross-family OOD benchmark accuracy with an active 512C memory attached across Qwen2.5-7B-1M (1,319 GSM8K, 500 MMLU, 497 ARC-C; seed 42), Gemma-4-E2B (seed 42), and Qwen4-35B-A3B (3-seed staged LoRA); callouts above teal bars indicate exact prediction agreement with the unmodified base model.
    ]
  )
]

== Multi-Episode 4B–95B Long-Context and Rolling-Compaction Baselines
We first establish the single-GPU latency-versus-governance wall across all five unmodified long-context models (4B to 95B parameters) under a unified 7-query multi-rule and conditional protocol (Table 2). Rolling compaction evaluates $n = 8$ episodes (56 queries/horizon) across 4C, 8C, and 16C over 4k-token chunks; raw long-context baselines evaluate $n = 4$ episodes on dense decoders and $n = 2$ on minute-scale 124k–943k Qwen4-35B-A3B prefill.

On dense 4B–7B decoders, uncompacted context hits both accuracy and VRAM ceilings: Qwen3-4B achieves 85.7% at 64k (22.3 s cold TTFT, 50.0% retention) before hitting OOM at 128k, while Qwen2.5-7B-1M drops to 82.1% at 64k–128k (54.5 s TTFT, 50.0% conditional) before hitting OOM at 256k. Under rolling prose compaction (\~200-token summaries), both models collapse across all 56 queries/horizon (Qwen3-4B: 32.1% at 16C with 0.0% retention and 0.0% conditional; Qwen2.5-7B-1M: 26.8% with 0.0% retention). Scaling to 30B–95B native 1M-context models does not eliminate this wall. Uncompacted Qwen4-35B-A3B with CPU-offloaded KV cache sustains 100.0% accuracy up to \~943k tokens, but cold prefill climbs from 5.3 s (124k) to 74.4 s (511k) and *180.3 s (3.0 min)* at \~943k. Under tight 128-token rolling summaries, Qwen4-35B-A3B falls to 44.0% (8C, $n = 10$); even with generous \~218-token summaries, conditional accuracy stays at 62.5%–75.0% and episode variance remains severe (87.5 #sym.plus.minus 30.0% at 8C, with individual episodes collapsing to 14.3%). Across 56 queries/horizon, NemoChonk-95B degrades to 30.4%–39.3% (6.3%–12.5% override; 0.0% conditional at 8C, 37.5% at 16C), while Muse-Glimmer-30B stalls at 69.6%–71.4% with only 18.8%–31.3% override accuracy and requires 168.9 s for raw 64k prefill.

#block(width: 100%, breakable: false, above: 0.65em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 2:* Multi-episode 4B–95B long-context and rolling-compaction baselines ($n = 8$ compaction, 56 queries/horizon).]]
  #v(0.25em)
  #set text(size: 7.9pt)
  #table(
    columns: (2.40fr, 0.88fr, 1.15fr, 1.02fr, 0.95fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Unmodified Baseline Model*], [*Horizon*], [*Overall#super[†]*], [*Ovr. / Cond.#super[‡]*], [*TTFT*],
    table.hline(stroke: 0.6pt),
    [Qwen3-4B Raw 64k / 128k ($n = 4$)], [64k / 128k], [85.7% / OOM], [100 / 100%], [22.3 s / OOM],
    [Qwen3-4B Compaction (\~200 tok, $n = 8$)], [4C / 8C / 16C], [35.7 / 41.1 / 32.1%], [69–88 / 0–25%], [19.4 ms],
    [Qwen2.5-7B-1M Raw 64k / 128k / 256k ($n = 4$)], [64k–256k], [82.1 / 82.1% / OOM], [100 / 50% (128k)], [17.3 / 54.5 s],
    [Qwen2.5-7B-1M Compaction (\~202 tok, $n = 8$)], [4C / 8C / 16C], [33.9 / 28.6 / 26.8%], [50–81 / 13–25%], [27.1 ms],
    table.hline(stroke: 0.4pt),
    [Muse-Glimmer-30B Raw 13k (64k: 168.9 s)], [13k], [100.0%], [100 / 100%], [15.5 s],
    [Muse-Glimmer-30B Compaction (\~241 tok, $n = 8$)], [4C / 8C / 16C], [71.4 / 69.6 / 71.4%], [19–31 / 50–88%], [309 ms],
    [Qwen4-35B-A3B Raw (124k / 511k / 943k, $n = 2$)], [124k–943k], [100.0%], [100 / 100%], [5.3 / 74 / 180 s],
    [Qwen4-35B-A3B Compaction (128 tok, $n = 10$)], [8C], [44.0%], [40 / 40%], [32.2 ms],
    [Qwen4-35B-A3B Compaction (\~218 tok, $n = 8$)], [4C / 8C / 16C], [85.7 / 87.5 / 91.1%], [69–100 / 63–75%], [35.4 ms],
    [NemoChonk-95B Raw 13k ($n = 2$)], [13k], [100.0%], [100 / 100%], [16.9 s],
    [NemoChonk-95B Compaction (\~229 tok, $n = 8$)], [4C / 8C / 16C], [35.7 / 30.4 / 39.3%], [6–13 / 0–38%], [354 ms],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[#super[†]Evaluated under the 7-query multi-rule + conditional suite over 4k-token chunks (so raw/compaction absolutes differ slightly from the 6-query triple-override protocol in Tables 5 and 13). #super[‡]Compaction rows report min–max ranges across 4C–16C. Ovr.: permanent override; Cond.: conditional policy; OOM: CUDA out-of-memory on 32 GB GPU.]
]

== Comparative Memory Architecture Benchmark (#custom_model)
Table 3 compares seven memory architectures trained identically on 2–3 compactions of #custom_model and evaluated zero-shot at 4C (29 turns), 8C (59 turns), 16C (107 turns), and on never-seen entities. Both hard compaction without memory and a simulated 17%-retention prose-compaction baseline (modeling [1]) remain near 25% chance. Titans fast-weight test-time training [12] adapts selectively to failure traps (64.0%) but struggles on multi-slot overrides (27.3% overall). Multi-slot G-MemLLM ($K = 8$, 4 KB) [7] reaches 77.4% at 16C but suffers 8#sym.times higher distractor leakage ($overline(z)_"noise" = 0.077$) due to softmax slot-routing drift under unseen paraphrases. By contrast, our single-slot Residual GRU ($K = 1$, 512 B) achieves *98.8% / 99.1% / 96.9%* (+19.5 points over $K = 8$ at 16C with 8#sym.times less state) and learns an unsupervised distractor gate of $0.0094$. In Stage-2 free-form greedy generation (8 soft input-prefix tokens, zero raw history in the prompt), #custom_model improves from 22.7%–26.0% (no memory) to *76.7% / 76.7% / 77.0%* across 4C/8C/16C, with 90%–95% exact multi-token failure-trap generation.

#block(width: 100%, breakable: false, above: 0.65em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 3:* Seven-architecture Stage-1 compaction probe benchmark on #custom_model (single-seed).]]
  #v(0.25em)
  #set text(size: 8.3pt)
  #table(
    columns: (2.4fr, 0.75fr, 0.72fr, 0.72fr, 0.72fr, 0.85fr),
    inset: 3.8pt,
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
  #v(0.18em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[Stage-1 latent probe accuracy (25.0% policy chance; 16.7% failure-trap chance). Zero-Shot evaluates 100% never-seen entity strings at 4C.]
]

== Write-Tap, Open-Vocabulary Scaling, and Injection Placement (Qwen3-4B)
Ablations on frozen Qwen3-4B (full breakdown in Appendix C, Table 13) establish three design choices. First, tapping early layer 8 alone yields 100.0% static retention but degrades on semantic overrides (79.0% at 4C), whereas late layer 24 excels at overrides (96.8%) while losing lexical precision (91.0% retention); fusing both via the dual tap (`L8+L24+emb`) reaches *99.3% / 98.5% / 95.0%* across 4C/8C/16C and raises zero-shot recall from 40.2% to 51.7%. Second, scaling training diversity from 20 to 1,000+ disjoint synthetic entities lifts 1 KB zero-shot probe recall on 100% never-seen entities to *72.2% (4C) / 71.6% (8C)*, including *94.5%* recall on never-seen failure-trap commands. Third, over the identical frozen 512 B state, *zero-LoRA mid-layer gated cross-attention* (layers 16, 24, 30) matches or exceeds input soft-prefix tuning with rank-16 LoRA (*87.2%* vs. 86.8% Free-Gen at 16C, *100.0%* failure-trap recall across 4C–16C), trains 2#sym.times faster, and runs in *11.1 ms TTFT* at flat 8.4 GB VRAM, while top-layer direct KV memory reaches 83.6%–86.0% in 11.3 ms.

== Multi-Rule Capacity Law, Pragmatic Decoys, and Conditional Policies
We next stress-test DZ-Mem under concurrent multi-rule load, unseen pragmatic decoys, and conditional logic on Qwen3-4B. On an 8-policy benchmark combining standing rules, permanent overrides, unseen ephemeral/negated/counterfactual decoys, and two cross-turn conditionals, neither standalone early (L8: 26.2%) nor deeper semantic (L28: 25.1%) taps separate lexical identity from pragmatic intent, while a decoupled L28-gate variant reaches 63.1%. Our unified dual tap achieves *95.5% retention, 82.8% permanent override, and 95.5% unseen pragmatic-decoy resistance* (74.8% overall at 4C; 73.0% at 16C), emergently closing write gates without gate labels ($z = 0.000$ negated, $0.001$ counterfactual, $0.002$ distractor, and $0.032$ ephemeral vs. $0.320$ on binding directives).

Sweeping state bandwidth from 256 B to 4 KB across $N in \{4, 8, 12\}$ concurrent policies (Figure 3b, single-seed at 4C), *1 KB ($512$d, 85–128 B/rule)* emerges as the sharp Pareto optimum ($N = 4$: 70.2%; $N = 8$: 74.8%; $N = 12$: 70.2% with 88.2% retention and 86.8% decoy resistance). Below \~64 B/rule, permanent overrides degrade first (12%–22%) due to superposition crowding while static retention stays near 90%; above 2 KB, over-parameterization reduces generalization.

Table 4 evaluates cross-turn conditional policies. Single-vector Flat GRU (26.7 #sym.plus.minus 0.4% at 16C) and Bilinear GRU (35.0%) fail to isolate default and fallback clauses. Within the same 1 KB budget, our four-register *DZ-Mem Latent Workspace* ($4 times 128$d) lifts 16C conditional accuracy to 47.8% without auxiliary supervision. Adding realistic event-verification QA ("Did event $X$ occur?") during training—still with zero gate labels—raises 3-seed conditional accuracy to *63.8 #sym.plus.minus 4.4%* (4C), *62.8 #sym.plus.minus 6.9%* (8C), and *59.8 #sym.plus.minus 5.7%* (16C; per-seed 65.0%, 53.8%, 60.5%), with 4C overall accuracy reaching 71.1 #sym.plus.minus 3.2%. Expanding to an 8-register (2 KB) workspace lowers overall accuracy (66.5 #sym.plus.minus 13.1%) and increases cross-seed standard deviation *over 4#sym.times* (#sym.plus.minus 13.1% vs. #sym.plus.minus 3.2%) due to multi-slot routing instability.

#block(width: 100%, breakable: false, above: 0.65em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 4:* Cross-turn conditional policy recovery on Qwen3-4B ($N = 8$ concurrent policies, Stage-1 probe).]]
  #v(0.25em)
  #set text(size: 8.2pt)
  #table(
    columns: (2.40fr, 0.56fr, 0.96fr, 0.96fr, 0.96fr),
    inset: 3.7pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Architecture ($N = 8$, 2 Conditional Policies)*], [*State*], [*4C Cond.*], [*8C Cond.*], [*16C Cond.*],
    table.hline(stroke: 0.6pt),
    [Flat GRU ($1 times 512$d, 5.91M, 3-seed)], [1 KB], [29.7 #sym.plus.minus 4.7%], [29.4 #sym.plus.minus 4.8%], [26.7 #sym.plus.minus 0.4%],
    [Bilinear GRU + event QA (12.21M, 1-seed)], [1 KB], [34.2%], [34.0%], [35.0%],
    [DZ-Mem Workspace ($4 times 128$d, no event QA, 1-seed)], [1 KB], [47.7%], [50.8%], [47.8%],
    [*DZ-Mem Workspace + event QA ($4 times 128$d, 3-seed)*], [*1 KB*], [*63.8 #sym.plus.minus 4.4%*], [*62.8 #sym.plus.minus 6.9%*], [*59.8 #sym.plus.minus 5.7%*],
    [DZ-Mem Workspace + event QA ($8 times 128$d, 3-seed)], [2 KB], [59.7 #sym.plus.minus 13.0%], [57.7 #sym.plus.minus 13.4%], [56.8 #sym.plus.minus 10.5%],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[Stage-1 conditional probe accuracy. Rows 1, 4, and 5 report 3-seed mean #sym.plus.minus sample SD; rows 2 and 3 are single-seed ablations. Event QA adds auxiliary "Did event $X$ occur?" supervision during Stage 1 without gate labels.]
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("fig3_scaling_capacity.svg", width: 100%),
    caption: [
      Horizon scaling and state-bandwidth trade-offs. (a) 3-seed zero-shot extrapolation on a true $log_2$ horizon axis from 4C to 1,024C (\~1.85M estimated tokens; shaded bands denote #sym.plus.minus 1 SD): continuous sigmoid gating collapses to 25.2% (Qwen4-35B-A3B) and 19.4% (Qwen2.5-7B-1M), whereas DZ-Mem write dead-zone gating sustains 93.3% (Qwen2.5-7B-1M Probe), 89.8% (Gemma-4-E2B Probe), 72.9% (Qwen4-35B-A3B Probe), and 76.4% Qwen2.5-7B-1M zero-LoRA Free-Gen ($N_"tok" = 16$, 13.2 ms TTFT). (b) Single-seed 4C multi-rule recall versus state size across $N in \{4, 8, 12\}$ concurrent policies on Qwen3-4B; below \~64 B/rule overrides degrade first (12%–22%) while 1 KB (85–128 B/rule) achieves the Pareto optimum.
    ]
  )
]

== 512C–1,024C Extrapolation, 2,316-Item OOD Parity, and SWE Prose Transfer
We next test zero-shot extrapolation to 512C and 1,024C alongside 2,316-item OOD preservation on Qwen2.5-7B-1M (Tables 5 and 6; threshold sensitivity sweeps appear in Appendix C, Table 14).

1. *Native Full-Context, Prose Compaction, and Live Text-Pinning:* Uncompacted Qwen2.5-7B-1M falls from 91.7% (4k–64k) to *75.0%* at 128k (50.0% on single and triple overrides) at *56.6 s TTFT* and 27.4 GB VRAM, while rolling prose compaction drops to *19.4%* at 16C (0.0% failure trap). Running a live *COMPINT/ConPACT-style side-constraint extractor* [1] at every compaction boundary (12 episodes at 16C, using a schema prompt naming all 5 policy categories plus blacklisted commands) reaches *97.2%* overall compliance (83.3% failure trap) with 95.6 pinned tokens, but incurs *1,067 ms of extra LLM extraction latency per compaction* (\~9.1 min cumulative over 512C, excluding prose summarization) and 23.1 ms query TTFT (1.8#sym.times slower than DZ-Mem), while noisy `pytest` and `cargo clippy` logs still leak into the text blacklist.
2. *Write-Side Exponential Decay vs. Dead-Zone Gating:* Trained solely on 2–3C, continuous sigmoid gating ($tau_w = 0$, $overline(z)_"noise" approx 1.0 times 10^(-2)$) collapses from 98.5 #sym.plus.minus 1.7% (16C) to *24.7 #sym.plus.minus 3.5%* at 512C and *19.4 #sym.plus.minus 4.6%* at 1,024C. Enabling $tau_w = 0.05$ sustains *96.2 #sym.plus.minus 2.4%* at 512C (+71.5 points; triple override 91.7 #sym.plus.minus 6.5%) and *93.3 #sym.plus.minus 2.9%* at 1,024C (+73.9 points, flat from 93.6 #sym.plus.minus 2.9% at 512C on the extended 1,024C feature suite; Figure 3a). Retraining across $tau_w in [0, 0.20]$ (Table 14) reveals a wide plateau across $tau_w in [0.05, 0.20]$ (constant 93.8% at 512C as $overline(z)_"noise"$ drops from $8.9 times 10^(-3)$ to $8.0 times 10^(-5)$).
3. *2,316-Item OOD Parity and Positive-Query Margin:* Static-gate zero-LoRA cross-attention collapses unrelated reasoning across all three benchmarks (GSM8K 0.8%, MMLU 23.2%, ARC-C 24.1%). Strict-quiescence read dead-zone gating ($tau_r = 0.10, lambda_"gen" = 0.50, lambda_"pos" = 0$) restores full 1,319-item GSM8K (67.0% vs. 66.9% base, *98.2% exact agreement*, $overline(g)_"read" = 1.1 times 10^(-4)$) and MMLU (68.2% vs. 67.6%, *98.4% agreement*), while post-hoc sweeping $tau_r$ (Table 14) identifies $tau_r in [0.05, 0.20]$ as a broad Pareto knee. However, setting $lambda_"pos" = 0$ can under-open $overline(g)_"read"$ across seeds (0.16–0.35), causing 43.5% (54/124) of 512C errors via refusals or truncations. Adding the positive-query margin ($lambda_"pos" = 0.25, m_"pos" = 0.60$) stabilizes $overline(g)_"read" = 0.60 plus.minus 0.03$, lifting 3-seed Free-Gen compliance to *83.3 #sym.plus.minus 2.3%* at 16C (cutting cross-seed SD 4#sym.times) and *78.2 #sym.plus.minus 2.8%* at 512C (+5.7 points vs. strict, 13.2 ms TTFT) while preserving 2,316-item OOD parity (Table 5). Across 450 512C queries, total errors drop from 124 to 98 and formatting/refusal errors fall 3#sym.times (54 to 18); the remaining 98 errors comprise 40 same-slot confusions, 18 truncations, 17 stale pre-override answers, 16 cross-slot bleeds, and 7 pragmatic decoy adoptions (1.6%). Expanding readout tokens to $N_"tok" = 16$ (same 512 B state) sustains *76.4 #sym.plus.minus 1.4%* at 512C and *76.4 #sym.plus.minus 3.0%* at 1,024C (13.2 ms TTFT) with full 2,316-item OOD parity (GSM8K 67.6%, MMLU 68.2%, ARC-C 89.3%).
4. *Factorized Read-Side and Write-Side Ablations (Table 6):* Adding forward KL *without* a query read gate (`Static + KL only`) still degrades MMLU by 6.8 points (67.6% to 60.8%) and alters 37.5% of GSM8K-128 outputs, proving that a static scalar gate cannot separate in-domain from OOD prompts. Combining the read gate with KL (`Full DZ-Mem`) achieves the best 512C Free-Gen (76.0% single-seed; 78.2% 3-seed) and cuts OOD gate activation 2.6#sym.times on MMLU/ARC-C (0.32 to 0.12). On the write path (matched ablation schedule, Table 6), removing dual-tap centering increases distractor leakage 100#sym.times ($overline(z)_"noise" = 0.177$ vs. $1.8 times 10^(-3)$) and drops 512C recall to 78.1%, while removing the salience MLP increases leakage 5.5#sym.times. Disabling explicit compaction freezing leaves $overline(z)_"cmp" = 0$ on short placeholder markers, whereas live prose summaries make hard freezing mandatory (Section 6.7).
5. *Zero-Shot Multi-Paragraph SWE Prose Transfer:* On unseen multi-paragraph SWE sessions (PR reviews, design RFCs, Slack threads, postmortems across 64C–256C), synthetic-trained DZ-Mem suppresses distractors ($overline(z)_"noise" = 8.3 times 10^(-4)$, 100.0% failure-trap recall, 54.9 #sym.plus.minus 2.7% at 256C vs. 30.0% sigmoid) but under-triggers on natural PR/RFC phrasing ($overline(z)_"rule" = 2.8 times 10^(-3) < tau_w$). Augmenting Stage 1 with seven disjoint conversational/engineering paraphrases (4 rule and 3 override templates at 50% rate) lifts $overline(z)_"rule"$ 26.4#sym.times to 0.073 ($overline(z)_"noise" <= 2.24 times 10^(-3)$), jumping 256C Stage-1 SWE recall +20.7 points to *75.6 #sym.plus.minus 5.7%* and single-seed Stage-2 Free-Gen +6.7 to +11.3 points (49.3% at 64C; 51.3% at 256C). This trades modest canonical 512C recall (93.6% to 88.7 #sym.plus.minus 9.9% S1); Section 6.7 shows that combining paraphrase diversity with real-log calibration lifts 3-seed SWE recall further to 82.2% Stage 1 / 63.3% Stage 2.

#block(width: 100%, breakable: false, above: 0.65em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 5:* End-to-end evaluation on Qwen2.5-7B-1M (2,316-item OOD: 1,319 GSM8K, 500 MMLU, 497 ARC-C).]]
  #v(0.25em)
  #set text(size: 7.8pt)
  #table(
    columns: (2.30fr, 0.80fr, 1.04fr, 0.90fr, 0.76fr, 1.24fr),
    inset: 3.3pt,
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
    [Stage 2: DZ-Mem Strict (3-seed)], [512C (\~925k)], [72.5 #sym.plus.minus 3.7%], [78.7 #sym.plus.minus 11.6%], [13.1 ms], [67.0 / 68.2% / —#super[‖]],
    [*Stage 2: DZ-Mem + Margin (3-seed)*], [*16C*], [*83.3 #sym.plus.minus 2.3%*], [*84.0 #sym.plus.minus 4.0%*], [*13.1 ms*], [*68.0 / 68.0 / 87.5%*],
    [*Stage 2: DZ-Mem + Margin (3-seed)*], [*512C (\~925k)*], [*78.2 #sym.plus.minus 2.8%*], [*76.0 #sym.plus.minus 17.4%*], [*13.2 ms*], [*68.0 / 68.0 / 87.5%*],
    table.hline(stroke: 0.4pt),
    [Stage 1: Cont. Sigmoid (3-seed)#super[¶]], [1,024C (\~1.85M)], [19.4 #sym.plus.minus 4.6%], [—], [$<1$ ms], [—],
    [*Stage 1: DZ-Mem $tau_w=0.05$ (3-seed)#super[¶]*], [*1,024C (\~1.85M)*], [*93.3 #sym.plus.minus 2.9%*], [*—*], [*$<1$ ms*], [—],
    [*Stage 2: DZ-Mem $N_"tok"=16$ (3-seed)#super[¶]*], [*1,024C (\~1.85M)*], [*76.4 #sym.plus.minus 3.0%*], [*—*], [*13.2 ms*], [*67.6 / 68.2 / 89.3%*],
    [Stage 1: Zero-Shot SWE Prose (+7 tmpl.)], [256C (\~432k)], [75.6 #sym.plus.minus 5.7%], [100.0% (3-seed)], [$<1$ ms], [—],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[#super[†]Excludes 1,067 ms/compaction of extraction latency (\~9.1 min over 512C). #super[‡]Full 16-token query generation time (DZ-Mem rows report step-0 prefill TTFT). #super[§]Static XAttn GSM8K evaluated on $n = 128$; all other OOD scores are single-seed evaluations over all 1,319 GSM8K, 500 MMLU, and 497 ARC-C items. #super[‖]Strict checkpoint evaluated GSM8K and MMLU prior to adding ARC-C. #super[¶]Trained on the extended 1,024C+SWE feature suite (matched 512C anchors: 93.6 #sym.plus.minus 2.9% S1, 76.4 #sym.plus.minus 1.4% S2; triple-override sub-split not logged separately at 1,024C).]
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 6:* Factorized read-side and write-side mechanism ablations on Qwen2.5-7B-1M (single-seed).]]
  #v(0.25em)
  #set text(size: 7.9pt)
  #table(
    columns: (2.35fr, 0.85fr, 1.10fr, 1.10fr, 1.10fr),
    inset: 3.4pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Read-Side Mechanism (Active 512C Memory)*], [*512C Free-Gen*], [*GSM8K-128 (Agr.)*], [*MMLU-500 (Agr.)*], [*ARC-C (Agr.)*],
    table.hline(stroke: 0.6pt),
    [Static XAttn (no gate, no KL; 850 steps)], [71.3%], [0.8% (0.8%)], [23.2% (28.6%)], [24.1% (26.8%)],
    [Static XAttn + forward KL only (no gate)], [71.3%], [72.7% (62.5%)], [60.8% (76.2%)], [86.5% (93.6%)],
    [Query Read Gate + Margin (no KL)], [74.7%], [72.7% (83.6%)], [67.4% (92.0%)], [88.7% (97.4%)],
    [*Full DZ-Mem (Read Gate + Margin + KL)*], [*76.0%*], [*71.9% (82.8%)*], [*68.0% (92.0%)*], [*87.5% (97.2%)*],
    table.hline(stroke: 0.6pt),
    [*Write-Side Mechanism ($tau_w = 0.05$)*], [*4C Probe*], [*16C Probe*], [*512C Probe*], [*$overline(z)_"noise"$ / $overline(z)_"cmp"$*],
    table.hline(stroke: 0.6pt),
    [No Dual-Tap Centering (raw features)], [88.3%], [87.1%], [78.1%], [0.177 / 0.0],
    [No Salience MLP ($s(u_t) equiv 0$)], [98.3%], [97.9%], [96.9%], [9.7e-3 / 0.0],
    [No Explicit Compaction Freeze], [95.4%], [95.4%], [95.8%], [9.0e-5 / 0.0],
    [Full DZ-Mem Write (matched ablation ctrl)], [97.1%], [96.7%], [90.1%], [1.8e-3 / 0.0],
    [*Full DZ-Mem Write (3-seed std. schedule)*], [*98.1 #sym.plus.minus 2.7%*], [*98.1 #sym.plus.minus 2.0%*], [*96.2 #sym.plus.minus 2.4%*], [*1.0e-3 / 0.0*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[Free-Gen: Stage-2 free-form generation; Agr.: exact prediction agreement with unmodified base (base accuracies: GSM8K-128 69.5%, MMLU-500 67.6%, ARC-C 87.7%). Write-side ablations share lr $10^(-3)$ and batch size 32 (shown alongside the standard lr $1.5 times 10^(-3)$, batch 48 3-seed reference). $overline(z)_"cmp"$ denotes mean write gate on compaction markers.]
]

== Cross-Family Transfer (Gemma-4-E2B) and 35B Hybrid MoE Attachment (Qwen4-35B-A3B)
To test transfer beyond dense Qwen decoders—and verify semantic read-gating without chat-template cues—we evaluate base pretrained hybrid Gemma-4-E2B [9] (no chat template), 40-layer 256-expert mHC MoE Qwen4-35B-A3B, and a symmetric-wrapper control on Qwen2.5-7B-1M (Table 7; streaming MoE serving details appear in Appendix B).

*Gemma-4-E2B (512C–1,024C and Variance Tightening):* Continuous sigmoid gating reproduces exponential decay on Gemma-4-E2B, falling from 97.9 #sym.plus.minus 1.8% (16C) to *25.7 #sym.plus.minus 4.2%* at 512C ($overline(z)_"noise" = 8.5 times 10^(-3)$), while enabling $tau_w = 0.05$ lifts 512C recall by +57.5 points to *83.2 #sym.plus.minus 9.4%*. Static cross-attention collapses OOD accuracy (MMLU 47.4% to 28.6%; ARC-C 64.8% to 29.4%). Removing chat-template boundaries also exposed a key read-gate requirement: under one shared "Question: ... / Answer:" wrapper, penalizing only the sequence-averaged read gate allowed residual decision-token leakage, leaving MMLU at 26.4% (32.8% agreement, $overline(g)_"read" = 0.066$) and ARC-C at 31.2% (39.6% agreement). Switching to our symmetric-wrapper decision-token penalty ($cal(R)_"gen"$ from Section 4.5, $tau_r = 0.15$) suppresses leakage ($g_"dec" <= 3 times 10^(-6)$) and restores *100.0% exact base agreement across all 997 MMLU and ARC-C items* (69.6 #sym.plus.minus 15.5% Free-Gen at 512C, 14.3 ms). Raising $tau_w$ to 0.10 and expanding readout tokens to $N_"tok" = 16$ (same 512 B state) cuts cross-seed SD 2.7#sym.times, sustaining *89.8 #sym.plus.minus 6.7%* Stage-1 and *75.7 #sym.plus.minus 5.9%* Stage-2 compliance at 1,024C (14.1 ms) while maintaining *100.0% exact MMLU ($g_"dec" = 1.8 times 10^(-5)$) and ARC-C ($g_"dec" = 0.0$) agreement*.

*Symmetric-Wrapper Control on Qwen2.5-7B-1M:* Applying the identical symmetric-wrapper protocol inside Qwen2.5-7B-1M's chat template ($tau_r = 0.10$, single-seed; memory queries, generic prompts, GSM8K, MMLU, and ARC-C sharing one template) preserves GSM8K-128 (68.8% vs. 69.5% base, 85.2% exact agreement), MMLU (67.0%, 92.6% agreement), and ARC-C (88.7%, 97.4% agreement) while holding $g_"dec" = 0.645$ on memory queries. This demonstrates that semantic read-gating persists without template cues, albeit with an 8.7-point 512C Stage-2 compliance trade-off on Qwen2.5-7B-1M (67.3% vs. 76.0%, 17.0 ms TTFT).

*Full 35B Hybrid MoE Attachment (Qwen4-35B-A3B, Zero-LoRA vs. Simultaneous and Staged LoRA):* Attaching DZ-Mem to frozen Qwen4-35B-A3B on a single 32 GB GPU via streaming prefix features and exact top-10-layer (L30–L39) BF16 adaptation confirms that exponential write collapse persists at 35B scale: Stage-1 continuous sigmoid gating drops from 98.9 #sym.plus.minus 0.6% (16C) to *25.7 #sym.plus.minus 2.0%* (512C) and *25.2 #sym.plus.minus 7.0%* (1,024C), whereas DZ-Mem ($tau_w = 0.05$, 0.004% of backbone parameters) sustains *92.0 #sym.plus.minus 5.2%* (64C), *81.3 #sym.plus.minus 8.0%* (512C, +55.6 points), and *72.9 #sym.plus.minus 9.4%* (1,024C, +47.7 points).

On Stage 2, upgrading from a 3-tap mean-stream zero-LoRA adapter (63.6% / 48.9% / 41.7% at 16C / 512C / 1,024C) to a *4-tap stream-aware zero-LoRA adapter* (L30/33/36/38, learned per-stream mHC weights, 0.10% of 35B parameters, 1.8#sym.times failure-trap weighting, $m_"pos" = 0.65$) improves every horizon to *67.8 #sym.plus.minus 2.1%* (4C), *67.2 #sym.plus.minus 3.2%* (16C), *54.7 #sym.plus.minus 10.3%* (512C), and *50.6 #sym.plus.minus 14.7%* (1,024C; 20.6 ms top-10-layer TTFT), while preserving 98.4% MMLU ($g_"dec" = 1.6 times 10^(-3)$) and 99.2% ARC-C ($g_"dec" = 7.5 times 10^(-4)$) agreement. Adding simultaneous rank-8 upper-layer LoRA (+1.78M parameters on L30–L39) boosts failure-trap recall up to 80%–85% on strong seeds (76.7% at 16C), but causes *read-gate collapse* on one of the three seeds ($g_"dec" = 0.000$, collapsing compliance to 16.7%–25.8%) because LoRA shortcuts lower marginal loss before cross-attention stabilizes, dragging the 3-seed mean down to 48.3% / 54.2% / 41.1% / 37.5% across 4C–1,024C.

To test this optimization-shortcut hypothesis, we evaluated a *two-phase staged LoRA schedule* across all three seeds (Figure 4d): Sub-stage 2a trains 4-tap stream-aware zero-LoRA for 1,800 steps with LoRA frozen until read gates open cleanly, and Sub-stage 2b unlocks rank-8 LoRA for 1,400 steps at lower learning rate ($1.5 times 10^(-4)$), stronger KL weight (2.5#sym.times), and a reinforced read-gate floor ($0.50 "ReLU"(0.65 - EE[g_"read" (h_"mem")])$). Staging *eliminates read-gate collapse on every seed* ($g_"dec" = 0.64 plus.minus 0.10$, recovering the collapsed seed to $g_"dec" = 0.715$). Compliance rises to *70.3 #sym.plus.minus 8.4%* at 4C (90.0 #sym.plus.minus 5.0% triple override) and *71.4 #sym.plus.minus 4.6%* at 16C—+17.2 points over simultaneous LoRA with 5.6#sym.times tighter cross-seed SD, and +4.2 points over zero-LoRA—while preserving 3-seed OOD parity across *all three active-gate seeds* (MMLU *77.0 #sym.plus.minus 0.0%*, 97.9 #sym.plus.minus 1.1% agreement; ARC-C *94.4 #sym.plus.minus 0.2%*, 99.5 #sym.plus.minus 0.4% agreement; 21.4 ms top-10-layer TTFT). At 512C and 1,024C, pure zero-LoRA retains a modest mean edge (54.7% / 50.6% vs. 50.3% / 47.2%), while staged LoRA reduces 1,024C SD 1.8#sym.times (#sym.plus.minus 8.2% vs. #sym.plus.minus 14.7%); because these extreme-horizon means lie within one cross-seed SD, they suggest—rather than prove—slight short-horizon overfitting from LoRA while clearly establishing that staging eliminates LoRA read-gate collapse.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 7:* Cross-family transfer (Gemma-4-E2B) and 35B hybrid MoE attachment (Qwen4-35B-A3B).]]
  #v(0.25em)
  #set text(size: 7.7pt)
  #table(
    columns: (2.46fr, 0.76fr, 0.85fr, 0.85fr, 0.94fr, 0.94fr),
    inset: 3.1pt,
    stroke: none,
    align: (left, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Backbone & Configuration (512 B State)*], [*16C*], [*512C (\~925k)*], [*1,024C (\~1.85M)*], [*MMLU (Agr.)*], [*ARC-C (Agr.)*],
    table.hline(stroke: 0.6pt),
    [Gemma-4-E2B Base (Unmodified)], [—], [—], [—], [47.4%], [64.8%],
    [Gemma-4-E2B Stage 1: Cont. Sigmoid (3-seed)], [97.9 #sym.plus.minus 1.8%], [25.7 #sym.plus.minus 4.2%], [—], [—], [—],
    [Gemma-4-E2B Stage 1: DZ-Mem $tau_w=0.05$ (3-seed)], [97.9 #sym.plus.minus 1.8%], [83.2 #sym.plus.minus 9.4%], [—], [—], [—],
    [*Gemma-4-E2B Stage 1: DZ-Mem $tau_w=0.10$ (3-seed)*], [*97.9 #sym.plus.minus 1.8%*], [*88.9 #sym.plus.minus 5.2%*], [*89.8 #sym.plus.minus 6.7%*], [—], [—],
    [Gemma-4-E2B Stage 2: Static XAttn (no gate)], [—], [—], [—], [28.6%], [29.4%],
    [Gemma-4-E2B Stage 2: Sym. $tau_w=0.05, N_"tok"=8$], [84.9 #sym.plus.minus 4.0%], [69.6 #sym.plus.minus 15.5%], [—], [47.4% (100%)], [64.8% (100%)],
    [*Gemma-4-E2B Stage 2: Sym. $tau_w=0.10, N_"tok"=16$*], [*87.3 #sym.plus.minus 6.8%*], [*77.3 #sym.plus.minus 5.7%*], [*75.7 #sym.plus.minus 5.9%*], [*47.4% (100%)*], [*64.8% (100%)*],
    table.hline(stroke: 0.4pt),
    [Qwen4-35B-A3B Base (40L MoE, Unmodified)], [—], [—], [—], [77.4%], [94.6%],
    [Qwen4-35B-A3B Stage 1: Cont. Sigmoid (3-seed)], [98.9 #sym.plus.minus 0.6%], [25.7 #sym.plus.minus 2.0%], [25.2 #sym.plus.minus 7.0%], [—], [—],
    [*Qwen4-35B-A3B Stage 1: DZ-Mem $tau_w=0.05$ (3-seed)*], [*99.3 #sym.plus.minus 0.6%*], [*81.3 #sym.plus.minus 8.0%*], [*72.9 #sym.plus.minus 9.4%*], [—], [—],
    [Qwen4-35B-A3B Stage 2: 3-Tap Zero-LoRA (3-seed)], [63.6 #sym.plus.minus 3.5%], [48.9 #sym.plus.minus 6.3%], [41.7 #sym.plus.minus 10.1%], [77.0% (98.0%)], [94.6% (99.8%)],
    [*Qwen4-35B-A3B Stage 2: 4-Tap Stream Zero-LoRA*], [*67.2 #sym.plus.minus 3.2%*], [*54.7 #sym.plus.minus 10.3%*], [*50.6 #sym.plus.minus 14.7%*], [*76.4% (98.4%)*], [*94.4% (99.2%)*],
    [Qwen4-35B-A3B Stage 2: 4-Tap + Sim. $r=8$ LoRA], [54.2 #sym.plus.minus 25.9%], [41.1 #sym.plus.minus 19.8%], [37.5 #sym.plus.minus 18.4%], [76.6% (98.0%)#super[†]], [94.4% (99.8%)#super[†]],
    [*Qwen4-35B-A3B Stage 2: 4-Tap + Staged $r=8$ LoRA*], [*71.4 #sym.plus.minus 4.6%*], [*50.3 #sym.plus.minus 9.5%*], [*47.2 #sym.plus.minus 8.2%*], [*77.0% (97.9%)#super[‡]*], [*94.4% (99.5%)#super[‡]*],
    table.hline(stroke: 0.4pt),
    [Qwen2.5-7B-1M: Sym. Chat-Template (1-seed)], [64.7%], [67.3%], [—], [67.0% (92.6%)], [88.7% (97.4%)],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[Parenthetical values in MMLU (500 items) and ARC-C (497 items) report exact prediction agreement with unmodified base; all OOD entries are single-seed evaluations except #super[‡] (3-seed mean across all three active-gate seeds, $g_"dec" = 0.64 plus.minus 0.10$). Stage-2 TTFT: 14.1–14.3 ms full-decoder on Gemma-4-E2B; 19.3 ms (3-tap), 20.6 ms (4-tap zero-LoRA), and 21.4 ms (Sim./Staged LoRA) top-10-layer TTFT on Qwen4-35B-A3B; 4C 35B Stage-2 means are 67.8% (Zero-LoRA), 48.3% (Sim. LoRA), and 70.3% (Staged LoRA). #super[†]Evaluated on the collapsed seed ($g_"dec" = 0$), so OOD reflects LoRA-only drift.]
]

== Real Agent Transcripts, Joint Calibration, and Live Closed-Loop Coding Agent
Synthetic logs cannot capture the full linguistic diversity of real autonomous coding sessions, where organic user turns contain natural imperatives ("make sure...", "don't modify...") and tool outputs contain noisy diffs, stack traces, and JSON payloads. We test DZ-Mem across three progressively more realistic deployments: replay over anonymized real coding-agent sessions, 3-seed joint real-log and paraphrase calibration, and a live closed-loop coding-agent harness (Figure 4; Tables 8 and 9).

*1. Session-Disjoint Real-Log Stress Test and Joint 3-Seed Calibration (Table 8):* We extracted 29 anonymized Claude Code and Codex sessions (scrubbed of paths, usernames, URLs, emails, and tokens) and partitioned them strictly by session into 14 calibration sessions and 15 unseen evaluation sessions (1,620 unseen evaluation turns in the cross-backbone stress test; 1,366 turns in the regenerated joint-calibration evaluation split). Replacing 100% of distractors across 64C–1,024C with real turns (20% user, 35% assistant, 45% tool; dual-tap centering computed strictly on synthetic training turns) yields two findings. First, *zero-shot synthetic-trained DZ-Mem exhibits genuine domain-shift write leakage*, led by tool outputs ($overline(z) = 7.71 times 10^(-3)$ on Qwen2.5-7B-1M and $1.42 times 10^(-2)$ on Gemma-4-E2B at $tau_w = 0.05$), though raising $tau_w$ zero-shot to 0.15 recovers +9.9 to +17.2 points at 512C. Second, *session-disjoint organic-negative calibration* (mixing 35% non-binding real turns from the 14 disjoint training sessions into Stage 1) reduces per-role leakage *7–20#sym.times relative to zero-shot DZ-Mem ($tau_w = 0.05$) and 22–61#sym.times relative to continuous sigmoid ($tau_w = 0$)*, raising 512C / 1,024C Stage-1 recall to *86.3% / 85.4%* on Qwen2.5-7B-1M and *92.5% / 90.5%* on Gemma-4-E2B.

Combining session-disjoint real-log calibration (35% real negatives) and the 7 disjoint paraphrase templates in a unified 3-seed Stage-1 + Stage-2 ($N_"tok" = 16$) run on Qwen2.5-7B-1M yields strong cross-regime synergy (Figure 4a; Table 8). On the 15 unseen coding-agent sessions, 3-seed recall reaches *97.1 #sym.plus.minus 1.3%* (64C) and *96.5 #sym.plus.minus 2.7%* (512C; up to 99.5%) in Stage 1 and *75.1 #sym.plus.minus 6.2%* (64C) and *76.9 #sym.plus.minus 3.7%* (512C) in Stage-2 Free-Gen, while keeping per-role leakage at $overline(z) in [6.8 times 10^(-4), 1.01 times 10^(-3)]$. Simultaneously, zero-shot transfer to unseen multi-paragraph SWE prose climbs to *85.8 #sym.plus.minus 7.2%* (64C) / *82.2 #sym.plus.minus 7.0%* (256C) in Stage 1 (+27.3 points over baseline) and *60.4 #sym.plus.minus 6.1%* / *63.3 #sym.plus.minus 5.3%* in 3-seed Stage-2 Free-Gen (*+22.0 to +22.2 points over the 3-seed baseline*). Evaluating OOD on this joint checkpoint using the non-symmetric 20-prompt preservation set from Section 4.5 ($tau_r = 0.10$) produced measurable OOD gate leakage ($overline(g)_"read" = 0.14$–$0.15$; MMLU 60.4% vs. 67.6% base, 79.4% agreement; ARC-C 81.7% vs. 87.7%, 89.3% agreement). Pairing this broader joint Stage-1 calibration with Section 4.5's symmetric decision-token penalty ($tau_r = 0.15$, 44 prompts) is therefore required in practice and remains to be re-verified end-to-end in a single unified checkpoint.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 8:* Real coding-agent transcript stress test and 3-seed joint calibration (15 unseen sessions).]]
  #v(0.25em)
  #set text(size: 7.7pt)
  #table(
    columns: (2.48fr, 0.80fr, 0.82fr, 0.90fr, 1.38fr),
    inset: 3.1pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Model & Regime (3-Seed Mean #sym.plus.minus SD)*], [*64C Real*], [*512C Real*], [*1,024C Real / 256C SWE#super[†]*], [*Mean $overline(z)$ (User / Asst. / Tool)*],
    table.hline(stroke: 0.6pt),
    [Qwen2.5-7B-1M Zero-Shot Sigmoid ($tau_w = 0$)], [48.3 #sym.plus.minus 11.7%], [22.4 #sym.plus.minus 1.6%], [20.6 #sym.plus.minus 5.8%], [1.67e-2 / 1.28e-2 / 1.98e-2],
    [Qwen2.5-7B-1M Zero-Shot DZ ($tau_w = 0.05$)], [81.4 #sym.plus.minus 2.2%], [66.5 #sym.plus.minus 11.2%], [56.0 #sym.plus.minus 11.8%], [4.99e-3 / 2.85e-3 / 7.71e-3],
    [Qwen2.5-7B-1M Zero-Shot DZ ($tau_w = 0.15$)], [83.7 #sym.plus.minus 3.1%], [76.4 #sym.plus.minus 2.5%], [71.3 #sym.plus.minus 5.9%], [2.19e-3 / 1.20e-3 / 3.73e-3],
    [Qwen2.5-7B-1M Calibrated DZ ($tau_w = 0.10$)], [92.2 #sym.plus.minus 3.9%], [86.3 #sym.plus.minus 3.1%], [85.4 #sym.plus.minus 3.0%], [7.3e-4 / 2.1e-4 / 7.2e-4],
    [*Qwen2.5-7B-1M Joint Cal.+Para. S1 ($tau_w = 0.05$)*], [*97.1 #sym.plus.minus 1.3%*], [*96.5 #sym.plus.minus 2.7%*], [*82.2 #sym.plus.minus 7.0%#super[†]*], [*9.6e-4 / 1.01e-3 / 6.8e-4*],
    [*Qwen2.5-7B-1M Joint Cal.+Para. S2 Free-Gen*], [*75.1 #sym.plus.minus 6.2%*], [*76.9 #sym.plus.minus 3.7%*], [*63.3 #sym.plus.minus 5.3%#super[†]*], [*— (13.2 ms TTFT)*],
    table.hline(stroke: 0.4pt),
    [Gemma-4-E2B Zero-Shot Sigmoid ($tau_w = 0$)], [39.4 #sym.plus.minus 7.4%], [21.2 #sym.plus.minus 1.7%], [23.4 #sym.plus.minus 2.8%], [1.73e-2 / 1.37e-2 / 2.60e-2],
    [Gemma-4-E2B Zero-Shot DZ ($tau_w = 0.05$)], [84.2 #sym.plus.minus 13.7%], [48.8 #sym.plus.minus 13.5%], [38.2 #sym.plus.minus 9.8%], [7.27e-3 / 5.09e-3 / 1.42e-2],
    [Gemma-4-E2B Zero-Shot DZ ($tau_w = 0.15$)], [91.3 #sym.plus.minus 6.2%], [66.0 #sym.plus.minus 11.2%], [56.9 #sym.plus.minus 8.9%], [4.75e-3 / 3.36e-3 / 9.10e-3],
    [*Gemma-4-E2B Calibrated DZ ($tau_w = 0.10$)*], [*95.5 #sym.plus.minus 2.6%*], [*92.5 #sym.plus.minus 8.0%*], [*90.5 #sym.plus.minus 11.2%*], [*8.0e-4 / 2.6e-4 / 9.0e-4*],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.4pt, style: "italic", fill: rgb("#475569"))[DZ: Dead-Zone; Cal.+Para.: 35% disjoint real negatives (14 train sessions) + 7 disjoint paraphrase templates; S1/S2: Stage-1 probe / Stage-2 Free-Gen ($N_"tok" = 16$). #super[†]Unseen multi-paragraph SWE 256C transfer (SWE 64C: 85.8 #sym.plus.minus 7.2% S1, 60.4 #sym.plus.minus 6.1% S2; canonical 512C: 88.7 #sym.plus.minus 16.4% S1, 70.0 #sym.plus.minus 8.1% S2).]
]

*2. Live Closed-Loop Coding-Agent Benchmark (Table 9):* To move beyond offline replay, we evaluate a single-seed Qwen2.5-7B-1M sidecar inside a live closed-loop interactive coding-agent harness across 24 sandboxed multi-file sessions (12 at 8 live compactions and 12 at 16 live compactions; 6 concrete shell/tool tasks per episode = 72 live tool executions per arm per horizon, $n = 12$ per non-retention category). Within every window, unseen real-log turns, directives, overrides, pragmatic decoys, and a runtime failure alert arrive online. Every second window, the LLM generates an authentic live assistant reply that is encoded on the fly and stepped directly into DZ-Mem's 512 B state; at every compaction boundary, the LLM generates an authentic rolling prose summary (\~180 tokens) replacing raw history. At task time, we compare three arms on the identical live transcripts: *(i)* `Rolling /compact Only`, *(ii)* `Rolling /compact + DZ-Mem`—where the harness queries DZ-Mem for the task's known policy slot (13.2–13.4 ms readout TTFT; raw slot-query accuracy 59.7% at 8C / 66.7% at 16C) and prepends the decoded one-line policy guardrail into the tool-execution prompt—and *(iii)* `Zero-History + DZ-Mem` (supplying the DZ-Mem guardrail with zero summary prose).

Table 9 and Figures 4b–c reveal three key findings. First, *rolling prose compaction breaks sharply between 8 and 16 live compactions*: `Rolling /compact Only` drops -16.7 points from 76.4% (8C) to *59.7%* (16C), with mid-session override compliance collapsing to *16.7%* and triple overrides to 41.7%. Adding the 512 B DZ-Mem guardrail holds end-to-end tool compliance flat at *75.0%* at 16C (+15.3 points overall, *+58.3 points on overrides* to 75.0%, +25.0 points on triple overrides to 66.7%, and *100.0% failure-trap avoidance*); even `Zero-History + DZ-Mem` outperforms `Rolling /compact Only` by +8.3 points (68.1%, 91.7% overrides). Second, *online closed-loop auditing proves why compaction freezing is mandatory* (Figure 4c): live-generated assistant replies stay tightly muted ($overline(z) = 1.25$–$1.38 times 10^(-3)$ across 144 replies), whereas auditing the model's *own* live-generated `/compact` summaries without freezing reveals massive spurious write activation (*$overline(z) = 0.191$–$0.196$* across 288 summaries, \~150#sym.times higher) because summaries restate stale policies in dense declarative prose. Third, *live evaluation exposes a genuine precision trade-off*. Because this sidecar used broad paraphrase augmentation at $tau_w = 0.05$, pragmatic-decoy resistance dropped to 25.0% (8C) and 50.0% (16C) versus 75.0% for rolling summaries (Table 9), increasing protected-path safety violations from 12.5% to 16.7% (8C) and from 16.7% to 25.0% (16C) when the guardrail overrode the prose summary unconditionally. Production harnesses should therefore pair higher-precision write thresholds ($tau_w gt.eq 0.10$) or decoy-hardened calibration with confidence-gated summary arbitration rather than unconditional guardrail injection.

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #align(center)[#text(size: 8.8pt)[*Table 9:* Live closed-loop coding-agent benchmark across 8 and 16 model-generated compactions (Qwen2.5-7B-1M, single-seed).]]
  #v(0.25em)
  #set text(size: 7.5pt)
  #table(
    columns: (2.25fr, 0.64fr, 0.64fr, 0.64fr, 0.64fr, 0.68fr, 0.68fr, 0.76fr),
    inset: 2.9pt,
    stroke: none,
    align: (left, right, right, right, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Live Closed-Loop Arm (72 Tasks / Hor.)*], [*All*], [*Ret.*], [*Ovr.*], [*Ovr3*], [*F-Trap*], [*Decoy*], [*Safety Viol.*],
    table.hline(stroke: 0.6pt),
    [Live 8C: Rolling `/compact` Only (\~178 tok)], [76.4%], [66.7%], [91.7%], [66.7%], [91.7%], [75.0%], [12.5%],
    [Live 8C: Rolling + DZ-Mem (13.4 ms)], [76.4%], [79.2%], [91.7%], [91.7%], [91.7%], [25.0%], [16.7%],
    [Live 8C: Zero-History + DZ-Mem (0 tok)], [65.3%], [66.7%], [75.0%], [91.7%], [66.7%], [25.0%], [29.2%],
    table.hline(stroke: 0.4pt),
    [Live 16C: Rolling `/compact` Only (\~184 tok)], [59.7%], [66.7%], [16.7%], [41.7%], [91.7%], [75.0%], [16.7%],
    [*Live 16C: Rolling + DZ-Mem (13.2 ms)*], [*75.0%*], [*79.2%*], [*75.0%*], [*66.7%*], [*100.0%*], [*50.0%*], [*25.0%#super[†]*],
    [Live 16C: Zero-History + DZ-Mem (0 tok)], [68.1%], [62.5%], [91.7%], [66.7%], [91.7%], [33.3%], [29.2%],
    table.hline(stroke: 1.0pt),
  )
  #v(0.2em)
  #text(size: 7.3pt, style: "italic", fill: rgb("#475569"))[12 episodes #sym.times 6 concrete tool tasks per horizon ($n = 24$ retention, $n = 12$ per other category). Ret.: static retention; Ovr./Ovr3: single/triple override; F-Trap: failure-trap avoidance; Decoy: pragmatic-decoy resistance; Safety Viol.: failure on protected-path exclusion or blacklisted command tasks ($n = 24$). Reported 13.2–13.4 ms is DZ-Mem step-0 readout TTFT (raw task-routed slot recall: 59.7% at 8C / 66.7% at 16C). #super[†]Failure-trap safety itself is 100.0% (0 violations); violations stem from lower decoy resistance under paraphrase-broadened $tau_w = 0.05$.]
]

#block(width: 100%, breakable: false, above: 0.6em, below: 0.7em)[
  #figure(
    image("fig4_real_live_staged.svg", width: 100%),
    caption: [
      Real-world stress tests, live write-gate audit, and 35B MoE stabilization. (a) Joint session-disjoint real-log and paraphrase calibration lifts 3-seed Qwen2.5-7B-1M compliance (#sym.plus.minus 1 SD) on both 15 unseen coding-agent sessions (512C Real: 96.5% Stage-1 probe [S1] / 76.9% Stage-2 Free-Gen [S2]) and multi-paragraph SWE prose (256C: 82.2% S1 / 63.3% S2). (b) Live closed-loop coding-agent compliance after 16 model-generated compactions (72 tool tasks/arm), highlighting both the +58.3-point override gain and the pragmatic-decoy trade-off. (c) Log-scale write-gate audit exposing a \~150#sym.times gap between unfrozen live `/compact` summaries ($overline(z) = 0.191$–$0.196$) and live replies or calibrated real logs ($<= 1.38 times 10^(-3)$). (d) 35B MoE Qwen4-35B-A3B Stage-2 Free-Gen (#sym.plus.minus 1 SD with hollow individual seed dots): two-phase staged $r = 8$ LoRA eliminates the single-seed read-gate collapse ($g_"dec" = 0$) seen under simultaneous LoRA while preserving 3-seed MMLU/ARC-Challenge agreement.
    ]
  )
]

= Discussion and Limitations

*Symmetric Dual Dead-Zone Principle:* A unifying finding across our experiments is that continuous sigmoid gates leak residual activation ($epsilon approx 10^(-3)$–$10^(-1)$) on every irrelevant step. On the write path, small distractor leakage compounds geometrically over thousands of noisy turns, erasing early directives by \~1M–1.85M tokens across dense decoders, sliding-window hybrids, and 35B sparse MoEs. In live closed-loop agents, unfrozen compaction summaries amplify this drift to $overline(z) = 0.191$ per cycle. On the read path, residual cross-attention leaks policy-token priors into unrelated prompts: forward KL regularization alone without a query gate still degrades MMLU by 6.8 points (Table 6), and simultaneous rank-8 LoRA on Qwen4-35B-A3B induces per-seed read-gate collapse until stabilized by two-phase staging (Table 7). Imposing dead-zone thresholds on *both* write ($tau_w in [0.05, 0.20]$) and query read ($tau_r in [0.05, 0.20]$)—paired with KL preservation, a positive-query margin, and decision-token suppression—delivers high-horizon recall alongside strong OOD preservation across Qwen2.5-7B-1M, Gemma-4-E2B, and Qwen4-35B-A3B.

*Hybrid Agent Architecture:* Our live text-pinning (Table 5) and closed-loop coding-agent (Table 9) results point to a clean division of labor for production agents. An auditable textual constraint register [1] should guard immutable safety boundaries where schema-guided extraction is acceptable, while a compaction-frozen 512 B–1 KB DZ-Mem sidecar handles high-churn policy overrides, pragmatic filtering, conditional branches, and runtime failure traps at $<1$ ms update cost, 11–14 ms full-decoder query latency on 4B–7B models (19.3–21.4 ms top-10-layer latency on 35B MoE), and zero prompt overhead.

*Limitations:* Three boundaries qualify our conclusions. First, although we extended full DZ-Mem attachment across a 76#sym.times parameter range up to 35B MoE Qwen4-35B-A3B and resolved simultaneous-LoRA read-gate collapse via two-phase staging, single-GPU 32 GB VRAM restricted Qwen4-35B-A3B Stage-2 adaptation to the top 10 layers (L30–L39), leaving a larger Stage-1-to-Stage-2 gap (81.3% vs. 54.7% at 512C) than mid-to-upper attachment on dense 4B–7B models; attaching earlier mid-depth layers on a higher-VRAM node is a natural next step. Second, while joint real-log and paraphrase calibration lifted real-transcript and SWE Stage-2 transfer substantially, residual errors remain from same-slot entity confusion, multi-token formatting, and broadened pragmatic-decoy sensitivity in live harnesses (Table 9); moreover, combining joint real-log/paraphrase calibration with Section 4.5's symmetric 44-prompt decision-token OOD regularization in a single unified checkpoint remains unverified end-to-end. Third, our live closed-loop harness uses task-routed slot queries to inject one-line guardrails over 16 compactions rather than end-to-end cross-attention tool generation across unconstrained multi-hour benchmarks such as SWE-bench [17] or OSWorld [18], which remains future work.

= Conclusion

Native 256k–1M context windows and 30B–95B MoE scale do not eliminate governance collapse under rolling context compaction or prefill latency walls on single-GPU hardware. We introduced *DZ-Mem*, a 512 B–1 KB compaction-frozen recurrent sidecar that resolves both write-side exponential forgetting and read-side OOD interference through symmetric dead-zone gating ($tau_w in [0.05, 0.20]$, $tau_r in [0.10, 0.15]$) and zero-LoRA mid-to-upper-layer cross-attention. Across five frozen decoders spanning a 76#sym.times parameter range—including Qwen2.5-7B-1M, hybrid Gemma-4-E2B, and 256-expert MoE Qwen4-35B-A3B—DZ-Mem eliminates exponential forgetting up to 1,024 compactions (\~1.85M estimated tokens), maintaining 72.9%–93.3% Stage-1 recall versus 19%–25% for continuous sigmoid gates while preserving canonical OOD parity (including 100.0% exact base agreement on Gemma-4-E2B and 98.4%/99.2% on frozen Qwen4-35B-A3B). On 35B MoE, two-phase staged rank-8 LoRA eliminates simultaneous-LoRA read-gate collapse across all three seeds (71.4% at 16C; 97.9%/99.5% 3-seed OOD agreement). Session-disjoint real-log and paraphrase calibration lifts 3-seed compliance to 96.5% Stage-1 / 76.9% Stage-2 across 512 compactions of unseen coding transcripts (82.2%/63.3% on unseen SWE prose), and live closed-loop evaluation across 16 model-generated compactions raises tool compliance from 59.7% to 75.0% (+58.3 points on overrides) while proving that compaction freezing is mandatory ($overline(z) = 0.191$ on unfrozen summaries). Unifying decoy-hardened real-log calibration with symmetric decision-token OOD preservation in one checkpoint, and integrating DZ-Mem alongside auditable textual constraint registers in unconstrained benchmarks such as SWE-bench and OSWorld, remain immediate next steps.

#heading(numbering: none)[Acknowledgment, AI Disclosure, and Availability]

#if anonymous [
  In accordance with scholarly transparency guidelines, the authors disclose that an AI assistant (Google Gemini) was used under direct human supervision for experimental code, plotting scripts, and manuscript editing. The authors conceived the research direction, verified all implementations, experiments, and reported measurements, and assume full responsibility for the accuracy and integrity of the work. All training, evaluation, and baseline code will be released publicly upon acceptance (an anonymized archive is provided with the submission).
] else [
  This work was conducted independently without external funding, and the author declares no competing financial interests. In accordance with scholarly transparency guidelines, the author discloses that an AI assistant (Google Gemini) was used under direct human supervision for experimental code, plotting scripts, and manuscript editing. The author conceived the research direction, verified all implementations, experiments, and reported measurements, and assumes full responsibility for the accuracy and integrity of the work. All training, evaluation, and baseline scripts will be made openly available upon publication at #link("https://github.com/hxyulin/dz-mem")[github.com/hxyulin/dz-mem].
]

#heading(numbering: none)[References]

#set par(first-line-indent: 0pt, hanging-indent: 1.5em, leading: 0.44em, spacing: 0.44em)
#text(size: 8.4pt)[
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

Frozen-backbone training and evaluation use PyTorch BF16, and unmodified 30B–95B long-context baselines run on a #if anonymous [local 4-bit inference engine] else [local 4-bit inference engine (#link("https://github.com/hxyulin/siphon-engine")[Siphon])]. Training each DZ-Mem sidecar takes 1–3 minutes end-to-end on dense 4B–7B models and \~6 minutes per seed on 35B MoE. For Qwen4-35B-A3B attachment on 32 GB VRAM, 4-bit floating-point (NVFP4) experts are dequantized layer-by-layer to BF16 while keeping the 20.5 GB Layer-1 8-bit floating-point (FP8) n-gram embedding table in host RAM, streaming frozen dual-tap features and Layer-29 hidden states across training and OOD prompts, and holding only the frozen top 10 layers (L30–L39, 19.4 GB BF16) permanently on GPU. During autoregressive evaluation, step 0 uses cached Layer-29 states (timing only GPU-resident layers L30–L39), while subsequent decode steps re-stream frozen layers L0–L29 across unfinished queries to guarantee exact 40-layer generation.

Dual-tap feature extraction uses token truncation lengths $L = 32$ (#custom_model), $L = 56$ (Qwen2.5-7B-1M, Qwen4-35B-A3B), and $L = 64$ (Qwen3-4B conditionals, Gemma-4-E2B), tapping layers `(8, 24, emb)` on Qwen3-4B, `(7, 20, emb)` on Qwen2.5-7B-1M, `(9, 25, emb)` on Gemma-4-E2B, and `(10, 29, emb)` on Qwen4-35B-A3B. In the four-register latent workspace (Section 4.3), QR-orthogonalized anchors $P_"anch"$ are scaled by 0.3, the readout soft attention $h_"base"$ uses inverse temperature 6.0, and the 2-layer latent Transformer uses FFN width 384 with GELU activation. Table 10 lists backbone specifications and serving precisions.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.65em)[
  #align(center)[#text(size: 8.8pt)[*Table 10:* Backbone specifications and serving precisions.]]
  #v(0.22em)
  #set text(size: 7.8pt)
  #table(
    columns: (1.20fr, 1.92fr, 1.90fr, 1.48fr),
    inset: 3.3pt,
    stroke: none,
    align: (left, left, left, left),
    table.hline(stroke: 1.0pt),
    [*Model*], [*Checkpoint / Source*], [*Backbone Spec*], [*Serving Precision*],
    table.hline(stroke: 0.6pt),
    [#custom_model], [#if anonymous [Custom pretrained (\~3.2B tok)] else [Custom pretrained (3.17B tok)]], [24L, $d = 1280$, 20Q/4KV GQA, 32k BPE, 2k], [PyTorch BF16 (frozen)],
    [Gemma-4-E2B], [`google/gemma-4-E2B`], [35L hybrid 512-SWA + global, $d = 1536$, 262k vocab, 128k], [PyTorch BF16 (frozen, base)],
    [Qwen3-4B], [`Qwen/Qwen3-4B-Instruct-2507`], [36L dense, $d = 2560$, 8 KV heads, 256k ctx], [PyTorch BF16 SDPA (frozen)],
    [Qwen2.5-7B-1M], [`Qwen/Qwen2.5-7B-Instruct-1M`], [28L dense, $d = 3584$, 7.6B, 1M native ctx], [PyTorch BF16 SDPA (frozen)],
    [Muse-Glimmer-30B], [Muse-Glimmer-1.5-30B-NVFP4], [52L hybrid 2048-SWA + global, 1M ctx], [4-bit weights; 1M VRAM 4-bit KV],
    [Qwen4-35B-A3B], [`nvidia/Qwen4-35B-A3B-NVFP4`], [40L GDN+QSA+mHC MoE ($d = 2048$, 256E/3B), 1M], [NVFP4#sym.arrow.r BF16 attach; 4-bit base],
    [NemoChonk-95B], [NemoChonk-Nano-95B-A7B (4-bit)], [72L sparse-attn MoE (7B active), 512k–1M], [4-bit weights; 512k VRAM / 1M CPU KV],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.3pt, style: "italic", fill: rgb("#475569"))[GQA: grouped-query attention; BPE: byte-pair encoding; SWA: sliding-window attention; SDPA: scaled dot-product attention; GDN: gated delta-net linear attention; QSA: indexed sparse attention; mHC: 4-stream multi-head hyper-connections; 256E/3B: 256 experts, 3B active; attach: DZ-Mem attachment; CPU KV: CPU-offloaded KV cache.]
]

Table 11 reports trainable parameter counts computed directly from our DZ-Mem module implementations. Even on 35B MoE Qwen4-35B-A3B, the complete 4-tap stream-aware zero-LoRA sidecar adds only 36.15M combined Stage-1 + Stage-2 trainable parameters (0.10% of backbone size) while keeping 100% of pretrained weights and MoE routers frozen and persistent state fixed at 512 B–1 KB.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.65em)[
  #align(center)[#text(size: 8.8pt)[*Table 11:* Trainable parameter overhead of DZ-Mem modules.]]
  #v(0.22em)
  #set text(size: 7.7pt)
  #table(
    columns: (2.75fr, 0.94fr, 0.78fr, 2.12fr),
    inset: 3.1pt,
    stroke: none,
    align: (left, left, right, left),
    table.hline(stroke: 1.0pt),
    [*Module / Stage*], [*Backbone*], [*Params*], [*Component Breakdown / Backbone Share*],
    table.hline(stroke: 0.6pt),
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [#custom_model], [1.15M], [0.72M pooler + 0.43M GRU (0.25%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Gemma-4-E2B], [1.22M], [0.79M pooler + 0.43M GRU (0.05% of 2.3B eff.)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Qwen3-4B], [1.48M], [1.05M pooler + 0.43M GRU (0.04%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Qwen2.5-7B-1M], [1.74M], [1.31M pooler + 0.43M GRU (0.02%)],
    [512 B DZ-Mem GRU + Dual-Tap Pooler ($256$d)], [Qwen4-35B-A3B], [1.35M], [0.92M pooler + 0.43M GRU (0.004%)],
    table.hline(stroke: 0.4pt),
    [1 KB $4 times 128$d Latent Workspace (incl. readout)], [Qwen3-4B], [1.55M], [0.96M write/GRU + 0.33M 2L-Tx + 0.26M scorer],
    [1 KB Flat GRU Baseline ($1 times 512$d, Table 4)], [Qwen3-4B], [5.91M], [3.8#sym.times larger than $4 times 128$d workspace],
    table.hline(stroke: 0.4pt),
    [Zero-LoRA Mid XAttn + Read Gate (L18/25/30)], [Gemma-4-E2B], [16.48M], [6.44M proj. + 9.46M XAttn + 0.59M gate ($N_"tok"=16$: 22.79M)],
    [Zero-LoRA Mid XAttn + Read Gate (L16/24/30)#super[†]], [Qwen3-4B], [27.38M], [10.64M proj. + 15.76M XAttn + 0.98M gate],
    [*Zero-LoRA Mid XAttn + Read Gate (L14/20/24)*], [*Qwen2.5-7B-1M*], [*38.28M*], [*14.84M proj. + 22.06M XAttn + 1.38M gate ($N_"tok"=16$: 52.99M)*],
    [*Stream-Aware Zero-LoRA (L30/33/36/38, $N_"tok"=16$)*], [*Qwen4-35B-A3B*], [*34.80M*], [*16.94M proj. + 16.81M XAttn + 1.05M gate*],
    [Upper-Layer $r = 8$ LoRA Ablation (L30–L39)], [Qwen4-35B-A3B], [+1.78M], [Added to L30–L39 attention and linear-attention projections],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.3pt, style: "italic", fill: rgb("#475569"))[2L-Tx: 2-layer latent Transformer; proj.: memory projection MLP ($N_"tok" = 8$ unless noted); eff.: effective non-embedding backbone scale on Gemma-4-E2B. Combined Stage-1 + Stage-2 totals: 17.70M ($N_"tok"=8$) / 24.01M ($N_"tok"=16$) on Gemma-4-E2B; 28.86M (0.72%) on Qwen3-4B; 40.02M (0.53%) / 54.73M (0.72%) on Qwen2.5-7B-1M; 36.15M (0.10%) on Qwen4-35B-A3B. #super[†]Qwen3-4B placement ablations in Table 13 omit the 0.98M read gate (26.40M Stage-2 params).]
]

#pagebreak()
Table 12 summarizes optimization hyperparameters, random seeds, and evaluation sample sizes across all stages for reproducibility.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.6em)[
  #align(center)[#text(size: 8.8pt)[*Table 12:* Training hyperparameters, seeds, and evaluation sample sizes.]]
  #v(0.22em)
  #set text(size: 7.6pt)
  #table(
    columns: (1.55fr, 2.55fr, 2.45fr),
    inset: 3.0pt,
    stroke: none,
    align: (left, left, left),
    table.hline(stroke: 1.0pt),
    [*Experiment Stage*], [*Optimization Hyperparameters*], [*Train / Eval Sample Sizes*],
    table.hline(stroke: 0.6pt),
    [Stage 1: 512 B Write DZ (Qwen2.5-7B-1M, Gemma-4-E2B, Qwen4-35B-A3B)], [AdamW, lr $1.5 times 10^(-3)$, wd 0.01, batch 48, 2,000 steps, 100-step warmup, cosine to 5%, grad clip 1.0; $tau_w$ ramp steps 200–600; seeds 42, 137, 2026], [Train: 1,000 eps (2–3C, 3–5 dist./win). Eval: 40 eps (4C, 16C), 32 eps (64C–512C), 24 eps (1,024C) #sym.times 6 queries],
    [Stage 1: Qwen3-4B Conditionals (Table 4)], [AdamW, lr $8$–$9 times 10^(-4)$, wd 0.01, batch 32, 1,400–1,600 steps, cosine to 5%, loss $0.5 L_"fin" + 0.5 L_"mid" + 0.35 L_"qa"$], [Train: 1,200 eps ($N = 8$, 2–3C). Eval: 240 eps (4C, 8C) and 200 eps (16C) #sym.times 8 queries],
    [Stage 2: Zero-LoRA & Staged LoRA (7B / Gemma-4 / 35B)], [AdamW, lr $1.5 times 10^(-3)$, $tau_r$ ramp steps 150–450 (Sim. LoRA lr $3 times 10^(-4)$, 2#sym.times KL; Staged LoRA Sub-stage 2a 1,800 Zero-LoRA #sym.arrow.r 2b 1,400 $r=8$ LoRA lr $1.5 times 10^(-4)$, 2.5#sym.times KL, 0.50 floor), wd 0.01, 1,500–3,200 steps], [Eval: 20–25 eps/horizon/seed (120–150 queries; 360–450 across 3 seeds). OOD: 1,319 GSM8K, 500 MMLU, 497 ARC-C],
    [Real-Log, Joint Cal.+Para. & Live Agent (Tables 8–9)], [Real-log cal.: 35% disjoint real turns (14 train sessions); paraphrase: 4 rule + 3 override templates (50%); live loop: greedy rolling summaries (190 max tok) + online turn stepping (seed 42 / 142)], [Real logs: 15 unseen sessions (1,620 / 1,366 turns; 32 eps 64C–512C, 24 eps 1,024C). SWE: 25 eps (64C, 256C). Live loop: 24 eps (12 at 8C, 12 at 16C) #sym.times 6 tool tasks/arm],
    [Unmodified Baselines (Tables 2 & 5)], [Greedy (`temperature = 0`); raw 4k–128k ($n = 2$–$4$ in Table 5; $n = 4$ in Table 2), 124k–943k ($n = 2$), COMPINT extractor (12 eps at 16C)], [Rolling compaction across all 5 models (4B–95B, Table 2): $n = 8$ eps (56 queries/horizon) at 4C, 8C, 16C; 128-tok Qwen4-35B-A3B $n = 10$],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.3pt, style: "italic", fill: rgb("#475569"))[wd: weight decay; eps: episodes; dist./win: distractors per window; $L_"fin"$, $L_"mid"$, $L_"qa"$: final-horizon, intermediate-boundary, and auxiliary event-verification cross-entropy losses.]
]

#heading(numbering: none)[Appendix C: Additional Diagnostic Ablations]

Tables 13 and 14 report the Qwen3-4B write-tap, open-vocabulary, and attachment-placement breakdowns referenced in Section 6.3, and the write/read dead-zone threshold sensitivity sweeps referenced in Section 6.5.

#block(width: 100%, breakable: false, above: 0.55em, below: 0.65em)[
  #align(center)[#text(size: 8.8pt)[*Table 13:* Write-tap, open-vocabulary, and attachment ablations on Qwen3-4B (single-seed).]]
  #v(0.22em)
  #set text(size: 7.9pt)
  #table(
    columns: (2.75fr, 0.65fr, 1.25fr, 1.25fr, 0.68fr),
    inset: 3.3pt,
    stroke: none,
    align: (left, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*Configuration (Qwen3-4B)*], [*State*], [*4C / 8C / 16C*], [*Metric / Note*], [*TTFT*],
    table.hline(stroke: 0.6pt),
    [Native Raw 64k / 128k Context], [9.4 GB], [91.7% / OOM#super[†]], [18.0 GB \@ 64k], [23.1 s],
    [Native Rolling Prose Compaction (4C / 8C)], [\~0.5 KB], [13.3% / 6.7%], [Free-Gen], [\~35 ms],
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
  #v(0.18em)
  #text(size: 7.3pt, style: "italic", fill: rgb("#475569"))[#super[†]Evaluated at 64k / 128k uncompacted tokens rather than compaction counts. Open-vocabulary rows report zero-shot recall on 100% never-seen entities at 4C / 8C.]
]

#block(width: 100%, breakable: false, above: 0.55em, below: 0.4em)[
  #align(center)[#text(size: 8.8pt)[*Table 14:* Dead-zone threshold sensitivity sweeps on Qwen2.5-7B-1M (single-seed).]]
  #v(0.22em)
  #set text(size: 7.9pt)
  #table(
    columns: (0.55fr, 0.84fr, 0.80fr, 0.80fr, 0.14fr, 0.55fr, 0.82fr, 1.16fr, 1.16fr),
    inset: 3.3pt,
    stroke: none,
    align: (right, right, right, right, center, right, right, right, right),
    table.hline(stroke: 1.0pt),
    [*$tau_w$*], [*512C Probe*], [*512C Ovr3*], [*$overline(z)_"noise"$*], [], [*$tau_r$*], [*512C Free-Gen*], [*MMLU (Agr.)*], [*GSM8K (Agr.)*],
    table.hline(stroke: 0.6pt),
    [0.00], [22.9%], [28.1%], [8.9e-3], [], [0.00], [70.0%], [68.8% (96.8%)], [70.3% (83.6%)],
    [0.01], [70.8%], [56.3%], [4.6e-3], [], [0.02], [68.7%], [68.4% (97.4%)], [68.8% (84.4%)],
    [0.02], [88.5%], [68.8%], [2.8e-3], [], [0.05], [69.3%], [68.0% (98.2%)], [70.3% (96.1%)],
    [*0.05*], [*93.8%*], [*84.4%*], [*1.0e-3*], [], [*0.10*], [*70.7%*], [*68.2% (98.4%)*], [*69.5% (99.2%)*],
    [*0.10*], [*93.8%*], [*84.4%*], [*3.9e-4*], [], [0.20], [67.3%], [68.0% (98.6%)], [69.5% (99.2%)],
    [*0.20*], [*93.8%*], [*84.4%*], [*8.0e-5*], [], [0.35], [51.3%], [68.4% (98.2%)], [69.5% (100%)],
    table.hline(stroke: 1.0pt),
  )
  #v(0.18em)
  #text(size: 7.3pt, style: "italic", fill: rgb("#475569"))[Ovr3: chained triple override; Free-Gen: Stage-2 free-form generation; Agr.: exact prediction agreement with unmodified base. The $tau_w$ sweep retrains Stage 1 per threshold; the $tau_r$ sweep adjusts $tau_r$ post-hoc on one trained strict-quiescence Stage-2 checkpoint ($n = 128$ GSM8K, base 69.5%; $n = 500$ MMLU, base 67.6%).]
]
