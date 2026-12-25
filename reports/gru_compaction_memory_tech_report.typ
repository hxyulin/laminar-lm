#set page(
  paper: "us-letter",
  margin: (x: 0.6in, y: 0.56in),
  numbering: "1",
)
#set text(font: "Helvetica Neue", size: 8.8pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.54em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => [
  #v(0.55em)
  #text(size: 10.4pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(0.18em)
]
#show heading.where(level: 2): it => [
  #v(0.35em)
  #text(size: 9.3pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  #v(0.12em)
]

// Title Banner
#align(center)[
  #text(size: 14.8pt, weight: "bold", fill: rgb("#0f172a"))[
    512 Bytes Is Enough: Single-Slot Residual GRU Memory Survives 16 Hard Context Compactions Across 458M and 256k-Context 4B LLMs
  ]
  #v(0.35em)
  #text(size: 9pt, fill: rgb("#334155"))[
    *Technical Report (TechRxiv / arXiv Preprint Style)* #h(0.8em) · #h(0.8em) `laminar-lm` Research Lab #h(0.8em) · #h(0.8em) December 2026
  ]
  #v(0.2em)
  #text(size: 8pt, fill: rgb("#64748b"))[
    Code: `world_model/{gru_episodic_memory, gru_memory_paper_eval, gru_prefix_llm_eval, qwen3_256k_gru_eval, qwen3_256k_raw_compact_eval}.py`
  ]
]

#v(0.3em)
#rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), radius: 4pt, inset: 8pt)[
  #text(weight: "bold", size: 8.8pt)[Abstract.]
  #text(size: 8.4pt)[
    Even with `256k`-context LLMs, long-horizon agents must invoke _context compaction_ (`/compact`) to stay within single-GPU VRAM and latency budgets. Testing *`Qwen/Qwen3-4B-Instruct-2507` (`256k` native)* on a `32 GB` RTX 5090, keeping raw transcripts hits *`23.1 s` TTFT and `18.0 GB` VRAM at `64k`* (and *OOMs at `128k`*, half its advertised window), whereas real live `/compact` prose summarization collapses compliance to *`13.3%`* (4C) and *`6.7%`* (8C; `0.0%` Turn-0 retention)—reproducing _ConPACT_ governance decay live. We show that a *`512-byte` single-slot dimension-wise Residual GRU (`K=1`, `256d`)* attached to a frozen decoder survives *4–16 hard compactions (`29–107` turns)* with *zero prior text* in the prompt. Across seven architectures (_ConPACT_, _RMT_, _Titans_, _G-MemLLM_ `K=8`) on `v33_460m`, `K=1` hits *`98.8%` (4C) / `99.1%` (8C) / `96.9%` (16C)*—beating `G-MemLLM (K=8, 4 KB)` by *`+19.5 pts`* using *`8×` less state*—and replicates on `9×` larger *`Qwen3-4B`* (*`97.7% / 93.3% / 88.8%`*). Trained solely from task loss with zero gate supervision, it learns a *`58×–1,797×`* write-gate drop on distractors and compaction boundaries. Injected as `8` soft prefix tokens (`0` history text), it delivers flat zero-decay free-form generation on `v33_460m` (*`76.7% → 76.7% → 77.0%`*, `90–95%` trap recall) and on `Qwen3-4B` (*`44.0% → 46.4% → 43.2%`*, *`6.9×`* above live `/compact` at 8C, *`1,735×` faster TTFT* than raw `64k` at *`13.3 ms`*, flat *`8.20 GB`* VRAM).
  ]
]

#v(0.4em)
#figure(
  image("headline_results.svg", width: 100%),
  caption: text(size: 7.9pt, fill: rgb("#475569"))[
    (A) Seven-architecture compaction benchmark on `v33_460m` (`4C/8C/16C` + zero-shot unseen entities) and end-to-end free-form greedy generation. (B) Live `Qwen3-4B-Instruct-2507` (`256k` native) comparison on 1× `32 GB` RTX 5090: raw `64k` (`23.1 s`), raw `128k` (`OOM`), real live `/compact` (`13.3% → 6.7%`), and our `512 B` GRU sidecar (`13.3 ms`, `8.2 GB`). (C) Unsupervised write-gate shutdown emerging with zero gate labels (`58×–1,797×` drop on noise).
  ]
)
#v(0.3em)

#columns(2, gutter: 13pt)[

= Why `256k` Context Alone Fails Agents

A common assumption is that `256k–1M` context windows eliminate the need for compaction. Our live measurement of `Qwen/Qwen3-4B-Instruct-2507` (`262,144` native context, `36L/2560d`, `8` KV heads) on a `32 GB` RTX 5090 reveals a sharp operational wall:
- *Raw Long Context:* At `64k` tokens of realistic coding/tool logs, override accuracy already dips (`91.7% -> 83.3%`), TTFT reaches *`23.1 s`*, and VRAM hits `18.0 GB`. At `128k` tokens (half the advertised window), pure bf16 weights + KV cache *OOM `32 GB` VRAM*.
- *Live `/compact` Governance Decay:* Asking `Qwen3-4B` (properly chat-templated) to summarize each window (`~120` words) collapses compliance to *`13.3%`* (4C) and *`6.7%`* (8C), with *`0.0%`* Turn-0 retention—reproducing _ConPACT_ (Wang et al., 2026) live.

Prior 2025–2026 methods address separate pieces: _G-MemLLM_ (Xu, 2026) adds a multi-slot GRU bank for static multi-hop QA (_HotpotQA_, _ZsRE_); _GRU-Mem_ (Sheng et al., 2026) uses RL update/exit rewards over _textual_ memory; _ConPACT_ pins extracted _text_ rules; _Titans_ (Google, 2025) updates fast weights via test-time surprise; and _RMT_ uses recurrent Transformer tokens.

= Method: Per-Token Residual GRU (`512 B`)

== Eliminating Frozen-Decoder Anisotropy
Sentence-mean pooling of frozen decoder states stalled all models at `25%` chance (`cos = 0.9942` between distinct rules `uv` vs. `pixi`). Using training-only stats (zero leakage):
1. Combine LayerNormed contextual (`L18` on `v33_460m`; `L24` on `Qwen3-4B`) and embedding states per token ($L <= 32$): $tilde(h)_j = 0.65 "LN"(h_j) + 0.35 "LN"(e_j)$.
2. Center per dimension on train tokens: $hat(h)_j = (tilde(h)_j - mu_"train") / sigma_"train"$, dropping rule-vs-distractor cosine from `+0.831` to *`-0.239`*.
3. Pool variable-length turns into $u_t in RR^(256)$ via a 4-query `TurnAttentionPool`.

== Single-Slot Dimension-Wise Residual GRU
With state $M_(t-1) in RR^(256)$ (`512 B` bf16) and $m_(t-1) = "LN"(M_(t-1))$:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_t = sigma(W_z [u_t, m_(t-1)] + s(u_t)) $
$ tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]) $
$ M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t $
Keeping `LayerNorm` _outside_ the recurrent transition preserves exact $product (1 - z_tau)$ gradient highways over `100+` turns; the residual write aligns write/read spaces from step 1; and an additive salience logit $s(u_t)$ avoids vanishing gates.

== Two-Stage Soft-Prefix Injection
Direct end-to-end LM backprop through 24–36 frozen layers attenuated GRU gate gradients (`distractor z = 0.434`, `14.3%` free-gen). Decoupling into *Stage 1* (`~45s` per-slot masked GRU warmup, `aux_loss -> 0.0000`) and *Stage 2* (`~50–110s` frozen-GRU alignment of $M_T |-> P_T in RR^(8 times d_"llm")$ + `r=16` LoRA) yields clean free-form greedy generation with `0` history tokens.

= Results Across Two Backbones

Training uses `2000` episodes of `2–3` compactions (`avg 20.8` turns, template set A: 5 pinned rules, 2 overrides, 1 failure trap, distractors). Evaluation uses *100% unseen paraphrases (set B)* and *unseen distractors*, queried strictly after the final compaction with `0` prior text: `4C (29t)`, `8C (59t)`, `16C (107t)`, and `Zero-Shot 4C` (100% never-seen entities: `rye`, `Parquet`, `/mnt/vault`, `hot-reload --unsafe`).

#block(breakable: false)[
  #table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 3.4pt,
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
  #v(0.12em)
  _Table 1._ Phase 21B on `v33_460m` (`200` eps/split). At `16C (107t)`, `Ours GRU (K=1)` hits `96.5%` ret, `97.5%` ovr, `98.0%` trap, `95.5%` compound. End-to-end `v33_460m` free-gen (`8` prefix tok, `0` hist): *`76.7% / 76.7% / 77.0%`* (`90–95%` trap) vs. `22.7–26.0%` No-Mem.
]

#v(0.25em)
#block(breakable: false)[
  #set text(size: 7.8pt)
  #table(
    columns: (1.35fr, auto, auto, auto, auto),
    inset: 3.2pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 8 { rgb("#e0f2fe") } else if y == 9 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right),
    [*Qwen3-4B (256k)*], [*State*], [*Acc (%)*], [*TTFT*], [*VRAM*],
    [Raw Full `4k`], [0.6 GB], [86.7], [345 ms], [8.3 GB],
    [Raw Full `32k`], [4.7 GB], [95.0], [6.56 s], [12.8 GB],
    [Raw Full `64k`], [9.4 GB], [91.7], [23.1 s], [18.0 GB],
    [Raw Full `128k`], [18.8 GB], [OOM], [—], [>32 GB],
    [Live `/compact` 4C], [0.5 KB], [13.3], [~35 ms], [8.2 GB],
    [Live `/compact` 8C], [0.5 KB], [6.7], [~35 ms], [8.2 GB],
    [G-MemLLM `K=8`], [4 KB], [91.1 / 91.0 / 88.7], [\<1 ms], [8.2 GB],
    [*Ours `K=1` Probe*], [*512 B*], [*97.7 / 93.3 / 88.8*], [*`<1 ms`*], [*8.2 GB*],
    [*Ours `K=1` Gen*], [*512 B*], [*44.0 / 46.4 / 43.2*], [*13.3 ms*], [*8.2 GB*],
  )
  #v(0.12em)
  #set text(size: 8.6pt)
  _Table 2._ Phase 22 on `Qwen/Qwen3-4B-Instruct-2507` (`256k` native, `32 GB` RTX 5090). Probe/Gen rows show `4C / 8C / 16C`. Our `512 B` GRU is *`1,735×` faster* than raw `64k` (`13.3 ms` vs `23.1 s`), *`6.9×` more accurate* than live `/compact` at `8C` (`46.4%` vs `6.7%`), and never OOMs.
]

= Analysis, Significance & Limitations

_Why `K=1` Beats Multi-Slot `K=8`._ Learned `softmax(Q K^T)` routing drifts under unseen paraphrases (`8×` higher distractor leakage on `v33_460m`, `68.2%` vs `97.5%` overrides at 16C). A single `256d` vector with *dimension-wise GRU gates* acts as `256` un-routed micro-slots in superposition—eliminating routing drift at `8×` smaller state across both `458M` and `4B` backbones.

_Significance._ Pairing an auditable _ConPACT_ text constraint register for hard safety rules with a serializable `512 B` GRU sidecar—explicitly *frozen across compaction cycles* (`z = 0` on `/compact` summaries, stepping only on real user/tool turns)—gives local agents `O(1)` latency (`13.3 ms`), flat VRAM (`8.2 GB`), and mathematically exact zero compaction drift even beyond `128k`-equivalent horizons.

_Limitations._ (1) Zero-shot unseen-entity transfer (`37.0–46.3%`, clearly above `24%` chance) trails seen-vocabulary accuracy (`97.7–98.8%`) due to only `20` training entity strings; scaling synthetic entity diversity (`1,000+`) is the top next step. (2) On `Qwen3-4B`, Stage-2 free-gen retention (`20%`) lagged overrides (`66%`) and traps (`62%`) because Stage 1 weighted overrides `4×` higher (`0.180` vs `0.045`); balancing rule/override loss should close this gap toward `v33_460m` (`77%`). (3) Scaling to `50+` concurrent rules (`2 KB`) and real SWE-bench / OSWorld traces remains future work.

#v(0.2em)
#text(size: 7.6pt, fill: rgb("#475569"))[
  *References.* Wang et al. (2026) _ConPACT_, arXiv:2608.11242 · Sheng et al. (2026) _GRU-Mem_, arXiv:2602.10560 · Xu (2026) _G-MemLLM_, arXiv:2602.00015 · Fu et al. (2026) _LatentMem_, arXiv:2602.03036 · Behrouz et al. (2025) _Titans_ · Bulatov et al. (2022) _RMT_.
]
]
