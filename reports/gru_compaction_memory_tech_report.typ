#set page(
  paper: "us-letter",
  margin: (x: 0.62in, y: 0.6in),
  numbering: "1",
)
#set text(font: "Helvetica Neue", size: 9pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.55em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => [
  #v(0.65em)
  #text(size: 10.6pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(0.2em)
]
#show heading.where(level: 2): it => [
  #v(0.4em)
  #text(size: 9.5pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  #v(0.15em)
]

// Title Banner
#align(center)[
  #text(size: 15.5pt, weight: "bold", fill: rgb("#0f172a"))[
    512 Bytes Is Enough: Single-Slot Residual GRU Memory Survives 16 Hard Context Compactions in Frozen LLMs
  ]
  #v(0.4em)
  #text(size: 9.2pt, fill: rgb("#334155"))[
    *Technical Report (TechRxiv / arXiv Preprint Style)* #h(0.8em) · #h(0.8em) `laminar-lm` Research Lab #h(0.8em) · #h(0.8em) December 2026
  ]
  #v(0.25em)
  #text(size: 8.2pt, fill: rgb("#64748b"))[
    Reproducibility: `world_model/{gru_episodic_memory, gru_memory_paper_eval, gru_prefix_llm_eval}.py`
  ]
]

#v(0.35em)
#rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), radius: 4pt, inset: 8.5pt)[
  #text(weight: "bold", size: 9pt)[Abstract.]
  #text(size: 8.6pt)[
    Long-horizon LLM agents invoke _context compaction_ (`/compact` or sliding-window resets) to stay within token and latency budgets, yet recent benchmarks (_ConPACT_, 2026) show textual summarization drops ~83% of standing user constraints (_governance decay_). We test whether a compact differentiable *GRU-gated latent state* attached to a frozen 458M decoder (`v33_460m`) can retain pinned requirements, execute mid-session overrides, and blacklist runtime failure traps across *4–16 hard compactions (29–107 turns)* with *zero prior text* in the active prompt. Across seven architectures—including lossy compaction (_ConPACT_), Recurrent Memory Transformers (_RMT_), test-time fast weights (_Titans_), and multi-slot gated memory (_G-MemLLM_, `K=8`)—a *`512-byte` single-slot dimension-wise Residual GRU (`K=1`, `256d`)* achieves *`98.8%`* (4C), *`99.1%`* (8C), and *`96.9%`* (16C, `5.2×` train horizon) on unseen paraphrases and distractors, beating `G-MemLLM (K=8, 4 KB)` by *`+19.5 pts`* using *`8×` less state*. Trained solely from task loss with zero gate supervision, it learns a *`19×–327×`* write-gate drop on distractors and compaction markers. Projected into `8` soft prefix tokens on `v33_460m`, it lifts exact *free-form greedy token generation* from `22.7–26.0%` to *`76.7% → 76.7% → 77.0%`* (zero decay from 4C to 16C; *`90–95%`* multi-token trap recall).
  ]
]

#v(0.45em)
#figure(
  image("headline_results.svg", width: 100%),
  caption: text(size: 8pt, fill: rgb("#475569"))[
    (A) Seven-architecture compaction benchmark across 4, 8, and 16 hard compactions (`29–107` turns) plus zero-shot never-seen entities, alongside end-to-end `v33_460m` free-form greedy generation (`8` soft prefix tokens from `512 B` GRU, zero history text). (B) Unsupervised write-gate shutdown learned purely from downstream task loss (`145×–327×` drop on distractors and compaction boundaries).
  ]
)
#v(0.35em)

#columns(2, gutter: 14pt)[

= Motivation & Related Work

Autonomous coding and computer-use agents routinely exceed dozens of tool turns per session. When harnesses invoke `/compact` summarization, three operational state types decay silently: (1) _pinned negative constraints_ (`"never touch /etc/vpn"`), (2) _mid-session policy overrides_ (`"switch YAML to JSON"`), and (3) _runtime failure traps_ (`"quick-sync --force corrupted state"`).

Recent 2025–2026 work addresses fragments of this challenge: _ConPACT_ (Wang et al., 2026) documents `~17%` standing-constraint retention under standard compactors and proposes a _textual_ side-constraint extractor; _G-MemLLM_ (Xu, 2026) attaches a multi-slot GRU latent bank to a frozen LLM for static multi-hop QA (_HotpotQA_, _ZsRE_); _GRU-Mem_ (Sheng et al., 2026) trains RL update/exit gates over _textual_ memory loops with explicit gating rewards; _Titans_ (Google, 2025) updates a fast-weight MLP via test-time surprise gradient descent; and _RMT_ passes recurrent memory tokens through Transformer blocks. None combine a sub-kilobyte frozen-backbone latent GRU with compaction-proof constraint retention, mid-session overrides, and failure-trap blacklisting without gate supervision.

= Method: Per-Token Residual GRU

== Eliminating Frozen-Decoder Anisotropy
Sentence-mean pooling of frozen `v33_460m` Layer-18 states (`d=1280`) collapsed all architectures to `25%` chance: distinct rules (`uv` vs. `pixi`) exhibited *`cos = 0.9942`* due to shared boilerplate energy. We fix this using training-only statistics (zero test leakage):
1. Combine normalized Layer-18 and embedding states per token ($L <= 32$): $tilde(h)_j = 0.65 "LN"(h_j^((18))) + 0.35 "LN"(e_j)$.
2. Center per dimension on train tokens: $hat(h)_j = (tilde(h)_j - mu_"train") / sigma_"train"$, dropping rule-vs-distractor cosine from `+0.831` to *`-0.239`*.
3. Distill variable-length turns into $u_t in RR^(256)$ via a shared 4-query `TurnAttentionPool`.

== Single-Slot Dimension-Wise Residual GRU (`512 B`)
With persistent state $M_(t-1) in RR^(256)$ (`512 B` in `bf16`) and $m_(t-1) = "LN"(M_(t-1))$:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_t = sigma(W_z [u_t, m_(t-1)] + s(u_t)) $
$ tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]) $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t $
Keeping `LayerNorm` _outside_ the recurrent update preserves exact gradient highways $product (1 - z_tau)$ across `100+` turns; the residual write $u_t + 0.5 tanh(dot)$ keeps write/read spaces aligned from step 1; and an additive salience logit $s(u_t)$ avoids multiplicative-sigmoid vanishing gates.

== Two-Stage Soft-Prefix Injection (`v33_460m`)
Jointly backpropagating causal LM loss through 24 Transformer layers into a random 20-step GRU attenuated gate gradients (`distractor z = 0.434`, `14.3%` free-gen). Decoupling training into *Stage 1* (`42s` per-slot masked GRU state warmup, `aux_loss -> 0.0000`) followed by *Stage 2* (`49s` frozen-GRU alignment of $M_T |-> P_T in RR^(8 times 1280)$ + `r=16` LoRA on `L0..23`) yields clean free-form generation (`0` history tokens).

= Experimental Protocol

All models share frozen `v33_460m` (`458M`, `24L/1280d`) on 1× RTX 5090. Training uses `2000` episodes of `2–3` compactions (`avg 20.8` turns, template set A) with 5 pinned rules, 2 mid-session overrides, 1 runtime failure trap, and distractor turns. Evaluation uses *100% unseen paraphrases (template set B)* and *unseen distractors*, queried strictly after the final compaction with *zero prior text*: `4C` (`29t`), `8C` (`59t`, `2.8×`), `16C` (`107t`, `5.2×`), and `Zero-Shot 4C` (100% never-seen values: `rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`).

= Results & Analysis

#table(
  columns: (auto, auto, auto, auto, auto, auto),
  inset: 3.8pt,
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 6 { rgb("#e0f2fe") } else { white },
  align: (left, right, right, right, right, right),
  [*Method*], [*State*], [*4C*], [*8C*], [*16C*], [*0-Shot*],
  [No Memory], [0 B], [22.6%], [24.6%], [24.1%], [24.0%],
  [ConPACT Lossy], [4+2t], [29.0%], [26.2%], [24.4%], [25.8%],
  [RMT (`K=4`)], [2 KB], [22.3%], [24.8%], [24.2%], [23.6%],
  [Titans TTT], [8 KB], [29.8%], [27.9%], [27.3%], [27.7%],
  [G-MemLLM (`K=8`)], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
  [*Ours GRU (`K=1`)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
  [Surprise (`K=2`)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
)

_Table 1._ Phase 21B controlled 7-architecture comparison (`200` episodes/split). At `16C (107t)`, `Ours GRU (K=1)` hits `96.5%` retention, `97.5%` override, `98.0%` trap avoidance, and `95.5%` compound 2-rule accuracy.

#v(0.25em)
#block(breakable: false)[
  #table(
    columns: (auto, auto, auto, auto, auto),
    inset: 3.8pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 2 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right),
    [*`v33_460m` Free-Gen (`0` hist)*], [*4C*], [*8C*], [*16C*], [*Trap (8C)*],
    [No Memory (`r=16` LoRA)], [22.7%], [25.0%], [26.0%], [16.7%],
    [*`512 B` GRU → `8` Prefix Tok*], [*76.7%*], [*76.7%*], [*77.0%*], [*95.0%*],
  )
  #v(0.15em)
  _Table 2._ Phase 21C exact greedy token generation on unseen query phrasings (`300` generations/split). Zero accuracy decay from 4C to 16C (`107` turns); unsupervised write gates drop `145×` on distractors (`0.0009`) and `327×` on compactions (`0.0004`).
]

== Why `K=1` Beats Multi-Slot `K=8`
Explicit content-addressed slot routing (`softmax(Q K^T)`) introduces a brittle routing boundary that drifts under unseen paraphrases, causing `8×` higher distractor leakage (`0.077` vs. `0.0094`) and override collapse (`68.2%` vs. `97.5%`). By contrast, a single `256d` vector with *dimension-wise GRU gates* operates as `256` continuous, un-routed micro-slots in superposition—eliminating routing drift while slashing state size `8×`. Meanwhile, pure Transformer recurrence (`RMT`, `24.2%`) washes out early signals without linear forgetting gates, and scalar-step fast weights (`Titans`, `27.3%`) lock onto only the single highest-salience event (`trap: 64%`).

= Significance & Limitations

_Significance._ A serializable `512 B` GRU sidecar preserves standing rules, mid-session overrides, and learned failure traps across 16+ hard compactions at `<0.1 ms/turn` and zero prompt bloat. Pairing an auditable text constraint register (_ConPACT_) for hard safety boundaries with this `512 B` GRU latent state for dynamic overrides and failure traps offers a practical, ultra-fast memory layer for small computer-use agents.

_Limitations._ (1) Zero-shot transfer to completely unseen entity values (`46.3%`, `+22.3 pts` above chance) still trails seen-vocabulary accuracy (`98.8%`) because training used only `20` unique entity strings; scaling to `1,000+` synthetic entities is the clear next step. (2) Larger rule sets (`50+` invariants) will likely need wider hidden states (`1024d = 2 KB`). (3) Real multi-hour coding/GUI traces (SWE-bench / OSWorld) remain to be tested.

#v(0.25em)
#text(size: 7.8pt, fill: rgb("#475569"))[
  *References.* Wang et al. (2026) _ConPACT_, arXiv:2608.11242 · Sheng et al. (2026) _GRU-Mem_, arXiv:2602.10560 · Xu (2026) _G-MemLLM_, arXiv:2602.00015 · Fu et al. (2026) _LatentMem_, arXiv:2602.03036 · Behrouz et al. (2025) _Titans_ · Bulatov et al. (2022) _RMT_.
]
]
