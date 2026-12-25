#set page(
  paper: "us-letter",
  margin: (x: 0.58in, y: 0.54in),
  numbering: "1",
)
#set text(font: "Helvetica Neue", size: 8.6pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.53em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => [
  #v(0.5em)
  #text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(0.15em)
]
#show heading.where(level: 2): it => [
  #v(0.32em)
  #text(size: 9.1pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  #v(0.1em)
]

// Title Banner
#align(center)[
  #text(size: 14.2pt, weight: "bold", fill: rgb("#0f172a"))[
    512 Bytes Is Enough: Single-Slot Residual GRU Memory Survives 16 Hard Context Compactions Across 458M, 4B (256k), and 35B-A3B (1M MoE) LLMs
  ]
  #v(0.32em)
  #text(size: 8.8pt, fill: rgb("#334155"))[
    *Technical Report (TechRxiv / arXiv Preprint Style)* #h(0.8em) · #h(0.8em) `laminar-lm` Research Lab #h(0.8em) · #h(0.8em) December 2026
  ]
  #v(0.18em)
  #text(size: 7.8pt, fill: rgb("#64748b"))[
    Code: `world_model/{gru_episodic_memory, gru_memory_paper_eval, gru_prefix_llm_eval, qwen3_256k_gru_eval, qwen3_placement_and_openvocab, qwen4_35b_moe_eval}.py`
  ]
]

#v(0.28em)
#rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), radius: 4pt, inset: 7.5pt)[
  #text(weight: "bold", size: 8.6pt)[Abstract.]
  #text(size: 8.2pt)[
    Even with `256k–1M` native context windows, long-horizon agents hit a sharp wall on single-GPU hardware. Benchmarking dense *`Qwen3-4B-Instruct-2507` (`256k`)* and hybrid MoE *`Qwen4-35B-A3B` (`1M`, `30` Gated DeltaNet + `10` QSA layers, via `siphon`)* on a `32 GB` RTX 5090, raw uncompacted context hits `23.1 s` TTFT at `64k` (and OOMs at `128k`) on `Qwen3-4B` and `3.77 s` at `128k` on `Qwen4-35B-A3B`, while real live `/compact` prose summarization causes severe _ConPACT_ governance decay on both scales—collapsing to *`6.7%`* at 8 compactions on `Qwen3-4B` and dropping *`-56 pts` (`100% → 44%`)* on `Qwen4-35B-A3B`. We show that a *`512 B–1 KB` single-slot dimension-wise Residual GRU (`K=1`)* attached to a frozen decoder survives *4–16 hard compactions (`29–107` turns)* with *zero history text* in the prompt: (1) `K=1` beats multi-slot `G-MemLLM (K=8, 4 KB)` by `+19.5 pts` at `16C` on `v33_460m` (`96.9%` vs `77.4%`) and hits *`99.3% / 98.5% / 95.0%`* on `Qwen3-4B` via a dual lexical+semantic tap (`L8+L24+wte`); (2) trained purely from task loss with zero gate labels, it learns a *`58×–1,797×`* write-gate shutdown on distractors and compaction markers; (3) *Zero-LoRA Mid-Layer Gated Cross-Attention (`L16/24/30`, 100% frozen base)* hits *`87.2%`* exact free-form greedy generation (`100.0%` trap recall) at `16C` in *`11.1 ms` TTFT* (`2,079×` faster than `Qwen3` `64k`, `339×` faster than `Qwen4` `128k`, `+43.2 pts` over `Qwen4` live `/compact`); and (4) scaling training to `1,000+` entities lifts a `1 KB` GRU to *`72.2%` (4C) / `71.6%` (8C)* on *100% never-seen entities* (*`94.5%`* unseen trap recall).
  ]
]

#v(0.35em)
#figure(
  image("headline_results.svg", width: 100%),
  caption: text(size: 7.8pt, fill: rgb("#475569"))[
    (A) Real live `/compact` collapse on `Qwen3-4B` (`13.3% → 6.7%`) and `Qwen4-35B-A3B` (`66% → 44%`) vs. our `512 B` GRU `0`-LoRA free-gen (`86.0% / 84.8% / 87.2%`), `L8+L24` probe (`99.3% → 95.0%`), and `1,000`-entity open-vocab zero-shot scaling (`72.2%` 4C / `71.6%` 8C / `94.5%` unseen trap recall). (B) Single-GPU (`32 GB` RTX 5090) latency/VRAM trade-off across `4B` dense and `35B-A3B` `1M` MoE. (C) Injection placement ablation (`0`-LoRA Mid-Layer XAttn & Top-Layer KV Memory match `L0` LoRA while training `2×` faster and leaving early MoE routers untouched).
  ]
)
#v(0.25em)

#columns(2, gutter: 13pt)[

= Motivation: The `256k–1M` Context Wall

Long-context windows alone do not eliminate compaction in interactive local agents. Benchmarking `Qwen3-4B-Instruct-2507` (`256k` dense) and `Qwen4-35B-A3B` (`1M` hybrid MoE via `siphon`) on a `32 GB` RTX 5090:
- *Dense `256k` Wall:* At `64k` tokens of realistic coding/tool logs, `Qwen3-4B` takes *`23.1 s` TTFT* (`18.0 GB` VRAM, overrides dip `91.7% → 83.3%`) and *OOMs at `128k`*.
- *`1M` MoE Still Suffers `/compact` Decay:* `Qwen4-35B-A3B` (`30` GDN + `10` QSA, FP8 KV) achieves `100.0%` at `128k` (`3.77 s` TTFT), yet enabling real live `/compact` (`~128` tok summary) still plunges compliance to *`66.0%`* (4C) and *`44.0%`* (8C; `40%` override/trap)—confirming _ConPACT_ governance decay (Wang et al., 2026) persists at `35B`-MoE scale.

Prior work tackles pieces separately: _G-MemLLM_ (Xu, 2026) adds a multi-slot GRU bank for static multi-hop QA; _GRU-Mem_ (Sheng et al., 2026) applies RL gating over _textual_ memory; _ConPACT_ pins extracted _text_ rules; _Titans_ (Google, 2025) updates fast weights via test-time surprise; and _RMT_ uses recurrent Transformer tokens.

= Method: Dual-Tap Residual GRU & Zero-LoRA Placement

== Dual-Tap Per-Token Centering
Sentence-mean pooling of frozen decoders stalled at `25%` chance (`cos = 0.9942` across rules). Using train-only stats: (1) combine LayerNormed early lexical (`L8`), late semantic (`L24`), and embedding (`wte`) states per token ($L <= 32$): $tilde(h)_j = 0.45 "LN"(h_j^((24))) + 0.35 "LN"(h_j^((8))) + 0.20 "LN"(e_j)$; (2) standardize $hat(h)_j = (tilde(h)_j - mu_"train") / sigma_"train"$ (flipping rule-vs-distractor cosine `+0.831 → -0.239`); (3) pool each turn via a 4-query `TurnAttentionPool` into $u_t in RR^(d_"mem")$.

== Single-Slot Dimension-Wise Residual GRU (`512 B` / `1 KB`)
With persistent state $M_(t-1) in RR^(d_"mem")$ (`256d = 512 B`, `512d = 1 KB` in bf16) and $m_(t-1) = "LN"(M_(t-1))$:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_t = sigma(W_z [u_t, m_(t-1)] + s(u_t)) $
$ tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]) $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t $
Keeping `LayerNorm` _outside_ the recurrent transition preserves exact $product (1 - z_tau)$ gradient highways; the residual write aligns write/read spaces from step 1; and an additive salience logit $s(u_t)$ avoids vanishing gates. Explicitly _freezing the GRU during compaction_ (`z = 0` on `/compact` summaries) guarantees exact zero compaction drift.

== Two-Stage Training & Injection Placements
Because direct LM backprop through 24–36 frozen layers attenuated GRU gate gradients (`distractor z = 0.434`), we decouple into *Stage 1* (`37s` balanced per-slot masked GRU warmup, `aux_loss → 0.0000`) and *Stage 2* (`40–87s` frozen-GRU alignment), ablating three placements: *(A)* `L0` soft prefix (`8` tok) + `r=16` LoRA; *(B)* *Zero-LoRA Mid-Layer Gated Cross-Attention* ($h <- h + tanh(alpha) dot "CrossAttn"("LN"(h), M_"toks")$) at `L16/24/30`; and *(C)* *Zero-LoRA Top-Layer Direct KV Memory* (`L24..35`).

= Results

Training uses `2–3` compactions (`avg 20.8` turns, template set A); evaluation uses *100% unseen paraphrases (set B)* and *unseen distractors*, queried strictly after the final compaction with `0` prior text (`4C = 29t`, `8C = 59t`, `16C = 107t`, plus `Zero-Shot` on 100% never-seen values: `rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`).

#block(breakable: false)[
  #set text(size: 7.8pt)
  #table(
    columns: (1.25fr, auto, auto, auto, auto, auto),
    inset: 3.1pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 6 { rgb("#e0f2fe") } else { white },
    align: (left, right, right, right, right, right),
    [*`v33_460m` Method*], [*State*], [*4C*], [*8C*], [*16C*], [*0-Shot*],
    [No Memory], [0 B], [22.6%], [24.6%], [24.1%], [24.0%],
    [ConPACT Lossy], [4+2t], [29.0%], [26.2%], [24.4%], [25.8%],
    [RMT (`K=4`)], [2 KB], [22.3%], [24.8%], [24.2%], [23.6%],
    [Titans TTT], [8 KB], [29.8%], [27.9%], [27.3%], [27.7%],
    [G-MemLLM (`K=8`)], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
    [*Ours GRU (`K=1`)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
    [Surprise (`K=2`)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
  )
  #v(0.1em)
  #set text(size: 8.4pt)
  _Table 1._ Phase 21B on `v33_460m` (`200` eps/split). End-to-end `v33_460m` free-gen (`8` prefix tok, `0` hist): *`76.7% / 76.7% / 77.0%`* (`90–95%` trap) vs. `22.7–26.0%` No-Mem.
]

#v(0.2em)
#block(breakable: false)[
  #set text(size: 7.7pt)
  #table(
    columns: (1.45fr, auto, auto, auto, auto),
    inset: 3.1pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 3 { rgb("#e0f2fe") } else if y == 5 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right),
    [*`Qwen3-4B` Tap / Open-Vocab*], [*State*], [*4C/8C/16C*], [*0-Shot 4C*], [*0-Shot 8C*],
    [Tap `L8` (`20` train ent.)], [512 B], [91.3/90.6/89.6], [40.2%], [—],
    [Tap `L24` (`20` train ent.)], [512 B], [95.1/92.2/88.1], [44.8%], [—],
    [*Dual `L8+L24` (`20` ent.)*], [*512 B*], [*99.3/98.5/95.0*], [*51.7%*], [—],
    [Open `1,000+` ent. (`512 B`)], [512 B], [—], [64.3%], [59.8%],
    [*Open `1,000+` ent. (`1 KB`)*], [*1 KB*], [—], [*72.2%*], [*71.6%*],
  )
  #v(0.1em)
  #set text(size: 8.4pt)
  _Table 2._ Phase 23A on frozen `Qwen3-4B`. Scaling training to `1,000+` entities lifts `1 KB` `K=1` GRU to *`72.2%` (4C) / `71.6%` (8C)* on 100% never-seen entities (*`94.5%`* unseen failure-trap recall).
]

#v(0.2em)
#block(breakable: false)[
  #set text(size: 7.45pt)
  #table(
    columns: (1.75fr, auto, auto, auto, auto),
    inset: 2.8pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 6 { rgb("#ecfdf5") } else if y == 7 { rgb("#e0f2fe") } else { white },
    align: (left, right, right, right, right),
    [*Model & Mode (32 GB GPU)*], [*Base*], [*Acc (%)*], [*Trap*], [*TTFT*],
    [`Qwen3-4B` Raw `64k/128k`], [Frz], [91.7 / OOM], [100%], [23.1 s],
    [`Qwen3-4B` `/compact` 4C/8C], [Frz], [13.3 / 6.7], [8.3%], [~35 ms],
    [`Qwen4-35B` Raw `64k/128k`], [Frz], [97.5 / 100], [100%], [1.75/3.77s],
    [`Qwen4-35B` `/compact` 4C/8C], [Frz], [66.0 / 44.0], [60/40%], [32.2 ms],
    [`Qwen3` *A.* `L0` Pref+LoRA], [LoRA], [87.6/88.0/86.8], [100%], [13.1 ms],
    [*`Qwen3` B. Mid XAttn*], [*0 LoRA*], [*86.0/84.8/87.2*], [*100%*], [*11.1 ms*],
    [*`Qwen3` C. Top KV Mem*], [*0 LoRA*], [*85.6/86.0/83.6*], [*100%*], [*11.3 ms*],
  )
  #v(0.1em)
  #set text(size: 8.4pt)
  _Table 3._ Phases 22 & 23 cross-scale & placement comparison (GRU rows show `4C / 8C / 16C` exact free-gen, `0` history tokens, `8.34–8.60 GB` VRAM).
]

= Analysis, Significance & Limitations

_Why `K=1` & Zero-LoRA Mid-Layer Placement Win._ Multi-slot $op("softmax")(Q K^top)$ routing drifts under unseen paraphrases (`8×` higher distractor leakage), whereas a single `256d–512d` vector with dimension-wise GRU gates acts as continuous un-routed micro-slots in superposition. Injecting via *Zero-LoRA Mid-Layer Cross-Attn (`L16/24/30`)* or *Top-Layer KV Memory (`L24..35`)* trains `2×` faster (`40–43s`), leaves early MoE routers untouched, hits *`87.2%`* free-gen (`100.0%` trap recall) at `16C` in *`11.1 ms`* (`2,079×` faster than `Qwen3` `64k`, `339×` faster than `Qwen4` `128k`, `+43.2 pts` above `Qwen4-35B` live `/compact` at `8C`).

_Significance & Limitations._ Pairing an auditable _ConPACT_ text constraint register for hard safety rules with a compaction-frozen `512 B–1 KB` GRU sidecar delivers `O(1)` latency, flat VRAM, and zero compaction drift. Scaling from structured open-vocab entities (`72.2%`, `94.5%` trap recall) to arbitrary prose constraints on multi-hour SWE-bench / OSWorld traces and direct mid-layer injection on `35B+` MoEs remain future work.

#v(0.2em)
#text(size: 7.4pt, fill: rgb("#475569"))[
  *References.* Wang et al. (2026) _ConPACT_, arXiv:2608.11242 · Sheng et al. (2026) _GRU-Mem_, arXiv:2602.10560 · Xu (2026) _G-MemLLM_, arXiv:2602.00015 · Fu et al. (2026) _LatentMem_, arXiv:2602.03036 · Behrouz et al. (2025) _Titans_ · Bulatov et al. (2022) _RMT_.
]
]
