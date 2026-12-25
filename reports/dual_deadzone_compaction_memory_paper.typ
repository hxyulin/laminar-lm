#set page(
  paper: "us-letter",
  margin: (x: 0.56in, y: 0.48in),
  numbering: "1",
)
#set text(font: "Helvetica Neue", size: 8.4pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.51em)
#show table: set par(justify: false)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => [
  #v(0.50em)
  #text(size: 10.1pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(0.14em)
]
#show heading.where(level: 2): it => [
  #v(0.32em)
  #text(size: 9.0pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  #v(0.08em)
]

// Title Banner
#align(center)[
  #text(size: 14.0pt, weight: "bold", fill: rgb("#0f172a"))[
    512 Bytes–1 KB Is Enough: Dual Dead-Zone Residual GRU and Latent-Attention Memory Survives 512 Hard Context Compactions (\~1M Tokens) With Zero Capability Regression
  ]
  #v(0.38em)
  #text(size: 9.0pt, fill: rgb("#334155"))[
    *Technical Report (TechRxiv / arXiv Preprint)* #h(0.9em) · #h(0.9em) `laminar-lm` Research Lab #h(0.9em) · #h(0.9em) December 2026
  ]
  #v(0.18em)
  #text(size: 7.7pt, fill: rgb("#64748b"))[
    Reproducibility: `world_model/{gru_episodic_memory, gru_memory_paper_eval, gru_prefix_llm_eval, qwen3_placement_and_openvocab, phase24a..c, phase25_qwen25_7b_1m_thorough, phase25b_read_gate_gsm8k_fix}.py`
  ]
]

#v(0.32em)
#rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), radius: 4pt, inset: 8.5pt)[
  #text(weight: "bold", size: 8.8pt)[Abstract.]
  #text(size: 8.3pt)[
    Even with `256k–1M` native context windows, long-horizon coding and computer-use agents hit an acute wall on single-GPU hardware (`32 GB` RTX 5090). Benchmarking five production models—dense *`Qwen3-4B-Instruct-2507` (`256k`)*, dense *`Qwen2.5-7B-Instruct-1M` (`1M`)*, hybrid *`Muse-Glimmer-1.5-30B-NVFP4` (`1M`)*, hybrid MoE *`Qwen4-35B-A3B` (`1M`)*, and sparse-attention MoE *`NemoChonk-Nano-95B-A7B` (`512K–1M`)*—uncompacted raw context incurs severe latency and accuracy decay (`56.6 s` at `128k` on `Qwen2.5-7B-1M` at `75.0%` compliance; `168.9 s` at `64k` on `Muse-30B`; `74.4 s` at `511k` and `180.3 s` / `3.0 min` at `~1M` on `Qwen4-35B-A3B`), whereas enabling live prose compaction (`/compact`) triggers severe _ConPACT_ governance decay across every scale: `6.7%` (`Qwen3-4B`), `19.4%` (`Qwen2.5-7B-1M`, `0%` failure trap), `42.9%` (`NemoChonk-95B-A7B`, `0%` conditional, `25%` override), `44.0%` (`Qwen4-35B-A3B` at `128t` sum; `50%` conditional even at `222t` sum), and `71.4%` (`Muse-30B`, `25%` override). We present a *`512 B–1 KB` compaction-frozen Dual Dead-Zone Residual GRU and Latent-Attention sidecar* attached directly to *100% frozen* decoders (`v33_460m`, `Qwen3-4B`, and `Qwen2.5-7B-Instruct-1M`) via *Zero-LoRA Mid-Layer Gated Cross-Attention*. Across seven memory architectures, multi-rule sweeps (`N=4, 8, 12`), `1,000+`-entity open-vocabulary scaling, and extreme *`512`-compaction (`3,853`-turn, `~1M`-token)* stress tests with zero history text in the prompt: (1) `K=1` (`512 B`) beats `G-MemLLM (K=8, 4 KB)` by `+19.5 pts` at `16C` (`96.9%` vs `77.4%`); (2) `1 KB` (`85–128 B/rule`) is Pareto-optimal across `N=4–12` simultaneous rules with `95.5%` unseen pragmatic-trap resistance (`z = 0.000–0.032`); (3) a `4×128d` (`1 KB`, `1.55M`-param) Residual Latent-Attention Workspace lifts compositional `"Do A, UNLESS X → do B"` conditionals at `16C` from `23.8% → 70.2%`; (4) `1,000+`-entity training lifts `1 KB` zero-shot recall on 100% never-seen entities to `72.2%` (`94.5%` unseen trap); (5) a *Write Dead-Zone (`τ_w = 0.05`)* solves the `1M`-token exponential-decay cliff across `512` compactions (*`23.4% → 99.0%`*, `96.9%` chained triple overrides `A→B→C`); and (6) a *Query Read Dead-Zone (`τ_r = 0.10`) + generic-prompt KL preservation* eliminates `GSM8K` capability hijacking (*`2.5% → 67.5%`*, exact `27/40` base parity, `g_read = 0.00000`) while holding *`85.3%` free-form generation at `512C (~1M tokens)`* in *`13.1 ms` TTFT* (`4,319×` faster and `+10.3 pts` higher than native `Qwen2.5-7B-1M` raw `128k`).
  ]
]

#v(0.35em)
#figure(
  image("headline_results.svg", width: 100%),
  caption: text(size: 7.9pt, fill: rgb("#475569"))[
    *Overview of Headline Results.* (A) `Qwen2.5-7B-1M` `512C` (`3,853`-turn / `~1M`-token) Dead-Zone fix (`23.4% → 99.0%` probe, `85.3%` `0`-LoRA free-gen vs `19.4%` native `/compact`), frontier `4B–95B` live `/compact` collapse, `1 KB` `4×128d` conditional recovery (`70.2%`), and `1,000`-entity open-vocab zero-shot (`72.2%` / `94.5%` trap). (B) Single-GPU (`32 GB` RTX 5090) `64k–1M` latency/accuracy wall vs `11.1–13.1 ms` `0`-LoRA sidecar. (C) Real `GSM8K` (`40` problems) non-regression with active `1M` memory continuously attached (`2.5% → 67.5%`, exact base parity).
  ]
)

#v(0.25em)
#columns(2, gutter: 14pt)[

= Introduction & Motivation

Long-running coding and computer-use agents accumulate hundreds of thousands of tokens across repository reads, diffs, compiler traces, and tool outputs. When windows fill—or when KV-cache VRAM and prefill latency exceed interactive budgets—agent harnesses invoke rolling context compaction (`/compact`), replacing conversation history with a short prose summary.

Recent work (_ConPACT_, Wang et al., 2026) showed that prose compaction silently drops standing user preferences, policy overrides, and negative constraints ("never run command X"). A widespread assumption is that native `256k–1M` context windows and `30B–95B` Mixture-of-Experts (MoE) models render latent compaction memory obsolete.

Benchmarking five production models (`4B` to `95B-A7B`, `256k` to `1M` native context) on a single `32 GB` RTX 5090 using PyTorch and `siphon` disproves this assumption on both fronts:
- *Raw Uncompacted Wall:* `Qwen3-4B` (`256k`) takes `23.1 s` at `64k` (`18.0 GB` VRAM) and OOMs at `128k`. `Qwen2.5-7B-1M` (`1M`) takes `56.6 s` at `128k` (`27.4 GB` VRAM) while accuracy already drops from `91.7% → 75.0%` (`50%` on single and chained overrides). `Muse-Glimmer-30B` (`1M` VRAM `Nvfp4` KV) takes `168.9 s` at `64k` (`~380 tok/s`). Even fast hybrid `Qwen4-35B-A3B` (`30` GDN + `10` QSA, `1M` `nvfp4-host`) scales from `5.34 s` (`124k`) → `74.4 s` (`511k`) → *`180.3 s` (`3.0 min`) at `~1M` (`943k`)*.
- *Live `/compact` Decay Across All Scales:* Enabling rolling `/compact` restores low latency (`32–388 ms`) but collapses governance across every model family: `6.7%` (`Qwen3-4B`), `19.4%` (`Qwen2.5-7B-1M` at `16C`, `0%` failure trap), *`42.9%` (`NemoChonk-Nano-95B-A7B` at `8C`, `0%` conditional, `25%` override)*, `44.0%` (`Qwen4-35B-A3B` at `128t` summaries; conditionals still drop `100% → 50%` at `222t` summaries), and `71.4%` (`Muse-30B`, `25%` override).

An effective persistent memory sidecar must satisfy five criteria simultaneously: (1) `O(1)` sub-kilobyte state (`512 B–1 KB`) and `O(1)` latency (`~11–13 ms`); (2) `0` LoRA (`100%` frozen base weights & MoE routers); (3) zero exponential decay across `1M`-token (`4,000`-turn) noisy logs; (4) compositional conditional and pragmatic-trap robustness; and (5) exact `0.0%` regression on unrelated reasoning (`GSM8K`) while memory remains active.

= Related Work

_Textual Compaction & Registers._ _ConPACT_ (Wang et al., 2026) documents `~17%` side-constraint retention under `/compact` and pins an extracted _text_ register. _GRU-Mem_ (Sheng et al., 2026) applies RL update/exit gates over _textual_ memory loops. Both rely on explicit text rewriting; our latent sidecar complements auditable text rules with `O(1)` continuous state that handles dynamic overrides, failure traps, and latent events without growing the prompt.

_Latent Recurrent & Fast-Weight Memory._ _G-MemLLM_ (Xu, 2026) attaches a multi-slot (`K=8`) GRU bank to a frozen LLM for static multi-hop QA; _LatentMem_ (Fu et al., 2026) trains multi-agent latent memories; _RMT_ (Bulatov et al., 2022) passes recurrent Transformer tokens across segments; and _Titans_ (Behrouz et al., 2025) updates fast weights via test-time surprise. We show that single-slot dimension-wise gating (`K=1`, `512 B`) outperforms `K=8` (`4 KB`) by `+19.5 pts` under compaction and unseen paraphrases, and we identify and solve two failure modes overlooked in prior work: `1M`-token continuous-sigmoid write decay and read-side capability hijacking.

_Frozen-Backbone Cross-Attention._ Following _Flamingo_ (Alayrac et al., 2022), we hook gated cross-attention into selected mid/upper decoder layers without modifying base weights, adding a learned per-token *Query Read Dead-Zone Gate* trained with KL preservation.

= Method

== Dual-Tap Per-Token Centering
Sentence-mean pooling of frozen decoder hidden states suffers from narrow-cone anisotropy (`cos = 0.9942` across distinct rules), stalling every tested architecture at `25%` chance. Using strictly training-set statistics ($L <= 64$ tokens):
1. *Dual Lexical + Semantic Tap:* Early layers (`~25%` depth) preserve exact surface tokens while late layers (`~72%` depth) resolve pragmatic intent (negation, lifetime, priority). Per token $j$:
   $ tilde(h)_j = 0.45 "LN"(h_j^("late")) + 0.35 "LN"(h_j^("early")) + 0.20 "LN"(e_j) $
   (`L8+L24+wte` on `36L` `Qwen3-4B`; `L7+L20+wte` on `28L` `Qwen2.5-7B-1M`).
2. *Train-Only Per-Channel Standardization:* $hat(h)_j = "clip"((tilde(h)_j - mu_"train") / sigma_"train", -6, 6)$, flipping rule-vs-distractor cosine from `+0.831` to *`-0.239`*.
3. *Shared `TurnAttentionPool`:* A 4-query attention pooler maps $hat(H)_t in RR^(L times d_"llm")$ into $u_t in RR^(d_"mem")$.

== Write-Side Dead-Zone Residual GRU (`512 B` / `1 KB`)
With persistent state $M_(t-1) in RR^(d_"mem")$ (`256d = 512 B`, `512d = 1 KB` in bf16) and $m_(t-1) = "LN"(M_(t-1))$:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_"raw" = sigma(W_z [u_t, m_(t-1)] + s(u_t)) $
$ z_t = "ReLU"(z_"raw" - tau_w) / (1 - tau_w), quad tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]) $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t $
Keeping `LayerNorm` _outside_ the recurrent transition preserves exact $product (1 - z_tau)$ gradient highways; the residual write aligns write/read spaces from step 1; and freezing $z_t equiv 0$ on `/compact` summaries guarantees exact zero compaction drift.

_Why the Write Dead-Zone ($tau_w = 0.05$) Is Essential at `1M` Scale._ A continuous sigmoid ($tau_w = 0$) with $z_"dist" = 0.0064$ retains $(1 - 0.0064)^(100) = 0.53$ at `16C`, hiding decay on short benchmarks. Across `512` compactions (`3,853` turns, `~925k` tokens), $(1 - 0.0064)^(3853) approx 2 times 10^(-11)$, erasing early state completely. Annealing $tau_w: 0 -> 0.05$ during steps `200–600` snaps sub-threshold noise writes to *exact `0.0000`*, cutting mean $z_"dist"$ by `25×` (`0.0064 → 0.00026`).

== `4×128d` (`1 KB`) Residual Latent-Attention Workspace
For compositional conditionals (`"Do A, UNLESS event X happened → do B"`), pooling a rule turn into one vector blends `A` and `B`. Keeping the *exact `1 KB` budget* (`4` latent tokens $times$ `128d`, `1.55M` params—`4×` smaller than `FlatGRU`), `ResLatentAttn_1KB` adds: (1) token-level cross-attention write $u_"lat" = u_t + 0.5 "CrossAttn"("LN"(Z_(t-1) + P_"anch"), H_t)$ so distinct slots extract `default A`, `fallback B`, and `event X`; (2) per-slot salience `Linear(d_lat, 4)` so event slots open independently of flat rules; and (3) a *Zero-Init 2-Layer Transformer* at readout (`O(1)`, `<0.1 ms`):
$ h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0, Z_1, Z_2, Z_3, q])_(-1) $
Initializing $alpha = 0$ preserves step-1 shared-space alignment (`h_base`) while unlocking 2-hop conditional branching.

== Two-Stage Training, `0`-LoRA Injection & Read Dead-Zone
Because direct LM backprop through `24–36` frozen layers attenuated GRU gate gradients (`z_dist = 0.434`), we decouple into *Stage 1* (`37–70s` balanced per-slot GRU warmup with intermediate compaction-boundary queries) and *Stage 2* (`40–104s` frozen-GRU alignment into the frozen LLM), ablating: *(A)* `L0` soft prefix (`8` tok) + `r=16` LoRA; *(B)* *Zero-LoRA Mid-Layer Cross-Attention* (`L16/24/30` on `Qwen3-4B`; `L14/20/24` on `Qwen2.5-7B-1M`); and *(C)* *Zero-LoRA Top-Layer Direct KV Memory* (`L24..35`).

To prevent *read-side capability hijacking* when active memory remains loaded during unrelated tasks, we add a *per-token Query Read Dead-Zone Gate* ($tau_r = 0.10$ at eval):
$ g_"read" (h) = "ReLU"(sigma(w_g^top "LN"(h) + b_g) - tau_r) / (1 - tau_r) $
$ h <- h + (g_"read" (h) dot tanh(alpha)) dot.o "CrossAttn"("LN"(h), M_"toks") $
On `35%` of Stage-2 steps, we feed generic non-memory chat/coding prompts (`0%` overlap with `GSM8K` test) with active memory $M_T$ loaded and minimize $cal(L)_"preserve" = "KL"(p_"mem" || p_"base") + 0.5 EE[g_"read"]$.

= Experimental Setup

All runs execute on 1× `32 GB` RTX 5090 (`PyTorch 2.9.1`, `transformers 5.20.2`, `siphon 0.3.1`).
- *End-to-End Attached Backbones (`100%` Frozen):* `v33_460m` (`458M`, `24L/1280d`), `Qwen3-4B-Instruct-2507` (`4B`, `36L/2560d`, `256k`), and `Qwen2.5-7B-Instruct-1M` (`7.6B`, `28L/3584d`, `1,010,000`).
- *Unmodified `1M` Inference Baselines (`siphon`):* `Muse-Glimmer-1.5-30B-NVFP4` (`30B`, `52L` hybrid sliding `2048`+global, `1M` VRAM `Nvfp4` KV in `3.73 GiB`), `Qwen4-35B-A3B` (`35B-A3B`, `30` GDN + `10` QSA, `1M` `nvfp4-host`), and `NemoChonk-Nano-95B-A7B` (`95B-A7B`, `72L` DSA, `512K` VRAM / `1M` UVA `Nvfp4`).
- *Zero-Leakage Protocol:* Training uses only short `2–3`-compaction episodes (`~21–25` turns, template set A); evaluation uses *100% unseen paraphrases (set B)*, *unseen realistic git-diff/stack-trace/JSON log turns*, *unseen pragmatic decoys* (ephemeral, rejected, counterfactual), *chained triple overrides (`A → B → C`)*, and *zero history text* in the prompt. Zero-shot open-vocab evaluation uses `100%` never-seen entities (`rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`). Non-regression is tested on `40` real `openai/gsm8k` test problems (`greedy`, `max_new_tokens=256`).

= Results

]

#v(0.2em)
#figure(
  image("figure2_scaling_and_pareto.svg", width: 100%),
  caption: text(size: 7.9pt, fill: rgb("#475569"))[
    *Scaling Laws & Bandwidth Pareto Frontier.* (A) Zero-shot horizon extrapolation on `Qwen2.5-7B-Instruct-1M` from `4C` (`33` turns) to `512C` (`3,853` realistic noisy log/diff turns, `~925k` tokens): continuous sigmoid gating collapses (`98.6% → 23.4%`), whereas Write Dead-Zone (`τ_w = 0.05`) holds flat at `99.0%` probe and `85.3%` `0`-LoRA free-gen (`13.1 ms`). (B) Multi-rule recall vs. state bandwidth (`256 B → 4 KB`) across `N = 4, 8, 12` simultaneous policies on `Qwen3-4B`, showing the sharp `1 KB` (`85–128 B/rule`) optimum.
  ]
)
#v(0.2em)

#columns(2, gutter: 14pt)[

== Seven-Architecture Benchmark (`v33_460m`, Phase 21)

#block(breakable: false)[
  #set text(size: 7.5pt)
  #table(
    columns: (1.42fr, auto, auto, auto, auto, auto),
    inset: 2.8pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 6 { rgb("#e0f2fe") } else { white },
    align: (left, right, right, right, right, right),
    [*`v33_460m` Method*], [*State*], [*4C*], [*8C*], [*16C*], [*0-Shot*],
    [No Memory (Hard `/compact`)], [0 B], [22.6%], [24.6%], [24.1%], [24.0%],
    [ConPACT Lossy `17%`], [4+2t], [29.0%], [26.2%], [24.4%], [25.8%],
    [RMT (`K=4`)], [2 KB], [22.3%], [24.8%], [24.2%], [23.6%],
    [Titans Fast-Wt TTT], [8 KB], [29.8%], [27.9%], [27.3%], [27.7%],
    [G-MemLLM (`K=8`)], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
    [*Ours Single-Slot GRU (`K=1`)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
    [Surprise Dual-Slot (`K=2`)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
  )
  #v(0.08em)
  #set text(size: 8.1pt)
  _Table 1._ Phase 21B (`200` eps/split, `16C = 107t`). End-to-end `v33_460m` free-gen (`8` prefix tok, `0` history): *`76.7 / 76.7 / 77.0%`* (`90–95%` trap) vs `22.7–26.0%` No-Mem (`z_dist = 0.0009`).
]

== Write-Tap, Open-Vocab & `0`-LoRA Placement (`Qwen3-4B`)

#block(breakable: false)[
  #set text(size: 7.45pt)
  #table(
    columns: (1.65fr, auto, auto, auto, auto),
    inset: 2.7pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 3 { rgb("#e0f2fe") } else if y == 5 { rgb("#ecfdf5") } else if y == 7 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right),
    [*`Qwen3-4B` Ablation (Phase 23A)*], [*State*], [*4C/8C/16C*], [*0-Shot*], [*TTFT*],
    [Write-Tap `L8` (`20` train ent.)], [512 B], [91.3/90.6/89.6], [40.2%], [`<1 ms`],
    [Write-Tap `L24` (`20` train ent.)], [512 B], [95.1/92.2/88.1], [44.8%], [`<1 ms`],
    [*Dual Tap `L8+L24+wte` (`20` ent.)*], [*512 B*], [*99.3/98.5/95.0*], [*51.7%*], [`<1 ms`],
    [Open-Vocab `1,000+` ent. (`512 B`)], [512 B], [—], [64.3/59.8], [`<1 ms`],
    [*Open-Vocab `1,000+` ent. (`1 KB`)*], [*1 KB*], [—], [*72.2/71.6*], [`<1 ms`],
    [Place A: `L0` Prefix + `r=16` LoRA], [512 B], [87.6/88.0/86.8], [100% trap], [13.1 ms],
    [*Place B: Mid XAttn (`0` LoRA)*], [*512 B*], [*86.0/84.8/87.2*], [*100% trap*], [*11.1 ms*],
    [Place C: Top KV (`0` LoRA, `L24..35`)], [512 B], [85.6/86.0/83.6], [100% trap], [11.3 ms],
  )
  #v(0.08em)
  #set text(size: 8.1pt)
  _Table 2._ `Qwen3-4B` ablations. On the same model, native raw `64k` takes `23.1 s` (`91.7%`, `128k` OOMs) and live `/compact` collapses to `13.3% / 6.7%`. Open-vocab `1 KB` hits *`94.5%`* unseen failure-trap recall at `8C`.
]

== Pragmatic Traps, Bandwidth Law & Conditionals (Phase 24)

On `N=8` concurrent rules with unseen ephemeral, negated, and counterfactual lexical traps (Phase 24A), `early_only (L8)` collapsed (`26.2%`, `z_dist = 1.000`) and `late_only (L28)` lost lexical precision (`25.1%`). By contrast, `naive_dual (L8+L24+wte)` achieved *`95.5%` retention, `82.8%` permanent override, and `95.5%` unseen pragmatic-trap resistance* (`74.8%` overall), shutting its unsupervised write gate to `z = 0.000` (negated), `0.001` (hypothetical), `0.002` (distractor), and `0.032` (ephemeral) vs `0.320` on binding rules—because `0.45·L24` already encodes pragmatic priority and lifetime.

Sweeping `256 B → 4 KB` across `N = 4, 8, 12` simultaneous policies (Figure 2B), *`1 KB` (`512d`, `85–128 B/rule`)* is the sharp Pareto optimum (`N=4: 70.2% / 73.2% @ 8C`, `N=8: 74.8%`, `N=12: 70.2%` with `88.2%` ret and `86.8%` trapR). Below `~64 B/rule`, overrides collapse first (`12–22%`); above `2 KB`, over-parameterization degrades generalization.

#block(breakable: false)[
  #set text(size: 7.4pt)
  #table(
    columns: (1.65fr, auto, auto, auto, auto),
    inset: 2.7pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 4 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right),
    [*`N=8` Conditional Arch. (Phase 24C)*], [*State*], [*4C COND*], [*8C COND*], [*16C COND*],
    [`FlatGRU` (`1×512d`, `5.91M`, no FQ)], [1 KB], [28.3%], [23.3%], [23.8%],
    [`BilinearGRU + FQ` (`12.21M`)], [1 KB], [34.2%], [34.0%], [35.0%],
    [`ResLatentAttn` (`4×128d`, zero FQ)], [1 KB], [47.7%], [50.8%], [47.8%],
    [*`ResLatentAttn + FQ` (`1.55M`)*], [*1 KB*], [*69.2%*], [*69.6%*], [*70.2%*],
    [`ResLatentAttn + FQ` (`8×128d`)], [2 KB], [56.2%], [58.3%], [49.0%],
  )
  #v(0.08em)
  #set text(size: 8.1pt)
  _Table 3._ Conditional `"Do A, UNLESS X → do B"` recovery (`Qwen3-4B`). `4×128d` (`1 KB`, `1.55M` params) jumps `+46.4 pts` at `16C` with zero decay (`z_rule=0.398, z_condE=0.153` vs `z_eph=0.013, z_neg=0.011`).
]

== `512C (~1M Tok)` Attachment & `GSM8K` Non-Regression (`Qwen2.5-7B-1M`)

#block(breakable: false)[
  #set text(size: 7.35pt)
  #table(
    columns: (1.58fr, auto, auto, auto, auto, auto),
    inset: 2.6pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 5 { rgb("#e0f2fe") } else if y == 7 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right, right),
    [*`Qwen2.5-7B-1M` Mode*], [*Horizon*], [*All*], [*Ovr3*], [*TTFT*], [*GSM8K*],
    [Native Raw `4k / 64k`], [`4k/64k`], [91.7/91.7], [75/100], [0.3/16.4s], [67.5%],
    [Native Raw `128k` (`27.4 GB`)], [`128k`], [75.0%], [50.0%], [56.6 s], [67.5%],
    [Native Live `/compact` `4C/16C`], [`4C/16C`], [37.5/19.4], [75/16.7], [52.2 ms], [67.5%],
    [Cont. Sigmoid `512 B` Probe], [`16C→512C`], [98.6→23.4], [97→34], [`<1 ms`], [—],
    [*Dead-Zone `512 B` (`τ_w=.05`)*], [*`512C (~1M)`*], [*99.0%*], [*96.9%*], [*`<1 ms`*], [—],
    [`0`-LoRA XAttn (Static Gate)], [`16C/512C`], [88.7/86.0], [84/88], [12.8 ms], [2.5%],
    [*`0`-LoRA Dual DZ + KL*], [*`16C/512C`*], [*86.7/85.3*], [*84/88*], [*13.1 ms*], [*67.5%*],
  )
  #v(0.08em)
  #set text(size: 8.1pt)
  _Table 4._ Phase 25/25B on `Qwen/Qwen2.5-7B-Instruct-1M` (`3,853` realistic noisy log/diff turns at `512C`, `0` history tok). Dual Dead-Zone achieves exact `27/40` `GSM8K` parity (`g_read=0.00000`) while running `4,319×` faster and `+10.3 pts` higher than raw `128k`, and `+65.9 pts` over live `/compact` `16C`.
]

== Unmodified `30B–95B` `1M` Siphon Baselines (Phase 24B)

#block(breakable: false)[
  #set text(size: 7.35pt)
  #table(
    columns: (1.72fr, auto, auto, auto, auto),
    inset: 2.6pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else { white },
    align: (left, right, right, right, right),
    [*Unmodified `1M` Siphon Model*], [*Horizon*], [*All*], [*Ovr / Cond*], [*TTFT*],
    [`Qwen4-35B` Raw `124k/511k/943k`], [`124k–1M`], [100%], [100 / 100%], [5.3/74/180s],
    [`Qwen4-35B` `/compact` `128t` (`8C`)], [`8C`], [44.0%], [40 / 40%], [32.2 ms],
    [`Qwen4-35B` `/compact` `222t` (`1M`)], [`16×64k`], [92.9%], [100 / 50%], [36.2 ms],
    [`NemoChonk-95B` Raw `13k`], [`13k`], [100%], [100 / 100%], [16.9 s],
    [`NemoChonk-95B` `/compact` `4C/8C`], [`4C/8C`], [64/42.9], [0–25 / 0%], [388 ms],
    [`Muse-30B` Raw `13k` (`64k`:`169s`)], [`13k`], [100%], [100 / 100%], [15.5 s],
    [`Muse-30B` `/compact` `4C/8C`], [`4C/8C`], [64/71.4], [0–25 / 50%], [309 ms],
  )
  #v(0.08em)
  #set text(size: 8.1pt)
  _Table 5._ Unmodified `30B–95B` `1M` Siphon baselines on 1× RTX 5090. Even a `95B-A7B` MoE collapses to `42.9%` (`0%` conditional, `25%` override) at `8C` `/compact`.
]

= Discussion, Deployment Recipe & Limitations

_The Dual Dead-Zone Symmetry._ Continuous sigmoid gates leak $epsilon approx 10^(-3)$–$10^(-1)$ everywhere: across `3,853` noisy turns, write leakage erases early constraints (`23.4%`); during unrelated reasoning, read leakage hijacks outputs (`GSM8K: 67.5% → 2.5%`). Symmetric dead-zone thresholds on *both* write ($tau_w = 0.05$) and query read ($tau_r = 0.10$ + KL preservation) achieve exact silence on irrelevant turns and prompts (`z_dist = 0.00026`, `g_read = 0.00000`) while holding `85.3%` free-gen across `512` compactions (`~1M` tokens) in `13.1 ms`.

_Practical Deployment Recipe._ Pair an auditable _ConPACT_ text constraint register for hard safety rules with a compaction-frozen `512 B–1 KB` Dual Dead-Zone GRU / `4×128d` Latent-Attention sidecar attached via `0`-LoRA Mid-Layer Cross-Attention (or Top-Layer Direct KV Memory for KV-splicing engines such as `siphon`).

_Limitations & Future Work._ (1) End-to-end attachment was trained across a `16.6×` backbone scale span (`458M → 4B → 7.6B`), whereas `30B–95B` Siphon models were evaluated as unmodified inference baselines because `modelopt` NVFP4 checkpoints lack PyTorch autograd on a single `32 GB` GPU; notably, since `0`-LoRA Mid-Layer Cross-Attention leaves base weights and MoE routers untouched, scaling attachment to `30B–95B` MoEs requires only a lightweight runtime mid-layer hook rather than base-weight LoRA fine-tuning. (2) Open-vocab zero-shot (`72.2%`), `1 KB` conditionals (`70.2%`), and `512C` Dual Dead-Zone gating (`85.3%`) were evaluated on structured multi-rule + noisy coding-log traces; extending to unconstrained multi-hour `SWE-bench` and `OSWorld` trajectories remains future work.

= References

#text(size: 7.8pt, fill: rgb("#334155"))[
  - Alayrac, J.-B. et al. (2022). _Flamingo: a Visual Language Model for Few-Shot Learning._ NeurIPS.
  - Behrouz, A., Zhong, P., & Mirrokni, V. (2025). _Titans: Learning to Memorize at Test Time._ Google Research.
  - Bulatov, A., Kuratov, Y., & Burtsev, M. (2022). _Recurrent Memory Transformer._ NeurIPS.
  - Fu, Y. et al. (2026). _LatentMem: Customizing Latent Memory for Multi-Agent Systems._ arXiv:2602.03036.
  - Sheng, J. et al. (2026). _When to Memorize and When to Stop: Gated Recurrent Memory for Long-Context Reasoning (GRU-Mem)._ arXiv:2602.10560.
  - Wang, L. et al. (2026). _Lost in Context Compaction: When LLM Systems Drop Side Constraints (ConPACT)._ arXiv:2608.11242.
  - Xu, Z. (2026). _G-MemLLM: Gated Latent Memory Augmentation for Long-Context Reasoning in Large Language Models._ arXiv:2602.00015.
]
]
