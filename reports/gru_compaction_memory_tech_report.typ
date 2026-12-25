#set page(
  paper: "us-letter",
  margin: (x: 0.56in, y: 0.52in),
  numbering: "1",
)
#set text(font: "Helvetica Neue", size: 8.5pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.52em)
#show table: set par(justify: false)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => [
  #v(0.45em)
  #text(size: 10.1pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(0.14em)
]
#show heading.where(level: 2): it => [
  #v(0.30em)
  #text(size: 9.0pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  #v(0.08em)
]

// Title Banner
#align(center)[
  #text(size: 13.8pt, weight: "bold", fill: rgb("#0f172a"))[
    512 B–1 KB Is Enough: Residual GRU & Latent-Attention Memory Survives 16 Hard Compactions Across 458M, 4B (256k), 30B–35B (1M), and 95B-A7B MoE LLMs
  ]
  #v(0.30em)
  #text(size: 8.6pt, fill: rgb("#334155"))[
    *Technical Report (TechRxiv / arXiv Preprint Style)* #h(0.8em) · #h(0.8em) `laminar-lm` Research Lab #h(0.8em) · #h(0.8em) December 2026
  ]
  #v(0.16em)
  #text(size: 7.6pt, fill: rgb("#64748b"))[
    Code: `world_model/{gru_episodic_memory, gru_memory_paper_eval, gru_prefix_llm_eval, qwen3_placement_and_openvocab, phase24a_multirule_and_gate_ablation, phase24b_siphon_1m_compaction, phase24c_conditional_latent_attn}.py`
  ]
]

#v(0.25em)
#rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), radius: 4pt, inset: 7pt)[
  #text(weight: "bold", size: 8.5pt)[Abstract.]
  #text(size: 8.1pt)[
    Even with `256k–1M` native context windows, long-horizon agents hit a sharp wall on single-GPU hardware (`32 GB` RTX 5090). Benchmarking four production long-context models via `siphon` and PyTorch—dense *`Qwen3-4B` (`256k`)*, hybrid *`Muse-Glimmer-1.5-30B` (`1M`)*, hybrid MoE *`Qwen4-35B-A3B` (`1M`)*, and sparse-attention MoE *`NemoChonk-Nano-95B-A7B` (`512K–1M`)*—we observe both halves of this wall live: raw uncompacted context hits `23.1 s` at `64k` (and OOMs at `128k`) on `Qwen3-4B`, `168.9 s` at `64k` on `Muse-30B`, and *`74.4 s` (`511k`) → `180.3 s` (`943k`, `3.0 min`)* on `Qwen4-35B-A3B`; yet enabling live `/compact` causes severe governance decay across every scale—collapsing to *`6.7%`* (`Qwen3-4B`), *`42.9%`* (`NemoChonk-95B-A7B`, `0%` conditional / `25%` override), *`71.4%`* (`Muse-30B`, `25%` override), and *`44.0%`* (`128t` sum) / `50%` conditional (`222t` sum) on `Qwen4-35B-A3B`. We show that a *`512 B–1 KB` compaction-frozen Residual GRU / Latent-Attention sidecar* attached to a frozen decoder survives *4–16 hard compactions (`29–107` turns)* with *zero history text*: (1) `K=1` beats `G-MemLLM (K=8, 4 KB)` by `+19.5 pts` at `16C` (`96.9%` vs `77.4%`) and hits *`99.3% → 95.0%`* on `Qwen3-4B` via dual tap (`L8+L24+wte`); (2) trained with zero gate labels, it shuts out distractors, negated, hypothetical, and ephemeral traps (`z = 0.000–0.032`, `95.5%` trap resistance); (3) *Zero-LoRA Mid-Layer Cross-Attn (`L16/24/30`, 100% frozen base)* hits *`87.2%`* exact free-gen (`100.0%` trap recall) at `16C` in *`11.1 ms` TTFT* (`16,240×` faster than `Qwen4` `1M` raw); (4) `1,000+`-entity training lifts `1 KB` zero-shot recall to *`72.2%` (4C) / `71.6%` (8C)* (`94.5%` unseen trap); and (5) upgrading `1×512d` to a *`4×128d` (`1 KB`, `1.55M`-param) Residual Latent-Attention Workspace* lifts compositional `"Do A, UNLESS X → do B"` conditionals at `16C` from *`23.8% → 70.2%`* (`+46.4 pts`, zero horizon decay).
  ]
]

#v(0.30em)
#figure(
  image("headline_results.svg", width: 100%),
  caption: text(size: 7.7pt, fill: rgb("#475569"))[
    (A) Live `/compact` collapse across `Qwen3-4B` (`6.7%`), `NemoChonk-95B-A7B` (`42.9%`, `0%` cond), `Qwen4-35B` (`44.0%`), and `Muse-30B` (`71.4%`) vs. our `0`-LoRA `512 B` GRU (`87.2%`), `1 KB` `4×128d` Latent-Attn conditional recovery (`23.8% → 70.2%` at `16C`), and `1,000`-entity open-vocab zero-shot (`72.2%` / `94.5%` trap). (B) Single-GPU (`32 GB` RTX 5090) `64k–1M` latency/VRAM wall vs `11.1 ms` `0`-LoRA sidecar. (C) Injection placement & `N=4/8/12` bandwidth sweet spot (`1 KB` = `85–128 B/rule`).
  ]
)
#v(0.20em)

#columns(2, gutter: 13pt)[

= Motivation: The `256k–1M` Context Wall

Long-context windows alone do not eliminate compaction in interactive single-GPU agents. Benchmarking four native `256k–1M` models on a `32 GB` RTX 5090 (`siphon` & PyTorch):
- *Dense & Sliding-Window Prefill Wall:* `Qwen3-4B` (`256k`) takes `23.1 s` at `64k` (`18 GB` VRAM) and *OOMs at `128k`*; `Muse-Glimmer-30B` (`1M` VRAM `Nvfp4` KV in `3.73 GiB`) hits *`168.9 s` at `64k`* (`~380 tok/s`).
- *True `512k–1M` Hybrid MoE Still Hits Latency & `/compact` Walls:* `Qwen4-35B-A3B` (`1M` `nvfp4-host`) achieves `100.0%` raw up to *`943,477` tokens*, but cold prefill jumps from `5.34 s` (`124k`) → *`74.4 s` (`511k`)* → *`180.3 s` (`3.0 min` at `~1M`)*. Enabling live `/compact` drops `Qwen4-35B` to `44.0%` (`128t` sum) or breaks conditionals (`50.0%` even at `222t` sum), while frontier *`NemoChonk-Nano-95B-A7B`* collapses to *`42.9%` at `8C`* (`0%` conditional, `25%` override).

Prior work tackles pieces separately: _G-MemLLM_ (Xu, 2026) adds a multi-slot GRU bank for static QA; _GRU-Mem_ (Sheng et al., 2026) gates _textual_ memory; _ConPACT_ pins _text_ rules; _Titans_ (Google, 2025) updates fast weights via surprise; _RMT_ passes recurrent Transformer tokens.

= Method: Dual-Tap Residual GRU, Zero-LoRA Placement & `1 KB` Latent Attention

== Dual-Tap Per-Token Centering & Pragmatic Gating
Sentence-mean pooling of frozen decoders stalled at `25%` chance (`cos = 0.9942`). Using train-only stats ($L <= 64$): (1) combine LayerNormed lexical (`L8`), semantic (`L24`), and embedding (`wte`) states per token: $tilde(h)_j = 0.45 "LN"(h_j^((24))) + 0.35 "LN"(h_j^((8))) + 0.20 "LN"(e_j)$; (2) standardize $hat(h)_j = (tilde(h)_j - mu_"train") / sigma_"train"$ (flipping rule-vs-distractor cosine `+0.831 → -0.239`); (3) pool via `TurnAttentionPool` into $u_t in RR^(d_"mem")$.

== Single-Slot Residual GRU (`512 B` / `1 KB`)
With persistent state $M_(t-1) in RR^(d_"mem")$ and $m_(t-1) = "LN"(M_(t-1))$:
$ r_t = sigma(W_r [u_t, m_(t-1)]), quad z_t = sigma(W_z [u_t, m_(t-1)] + s(u_t)) $
$ tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]), quad M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t $
Keeping `LayerNorm` _outside_ the recurrent transition preserves exact $product (1 - z_tau)$ gradient highways; explicitly _freezing the GRU during compaction_ (`z = 0` on `/compact` summaries) guarantees exact zero compaction drift.

== `4×128d` (`1 KB`) Residual Latent-Attention Workspace
For compositional conditional rules (`"Do A, UNLESS event X happened → do B"`), pooling a rule turn into a single vector blends `A` and `B`. Keeping the *exact `1 KB` byte budget* (`4` latent tokens $times$ `128d`, `1.55M` params—`4×` fewer than `FlatGRU`), `ResLatentAttn_1KB` adds: (1) token-level cross-attention write $u_"lat" = u_t + 0.5 "CrossAttn"(Z_(t-1), H_t)$ so distinct slots extract `default A`, `fallback B`, and `event X`; (2) per-slot salience `Linear(d_lat, 4)` so event slots open independently of flat rules; and (3) a *Zero-Init 2-Layer Transformer Reasoning Block* at readout:
$ h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0..Z_3, q])_(-1) $
Starting at $alpha = 0$ preserves step-1 shared-space alignment (`h_base`) while unlocking 2-hop conditional branching.

== Two-Stage Training & Zero-LoRA Injection
Decoupling into *Stage 1* (`37s` balanced per-slot GRU warmup) and *Stage 2* (`40–87s` frozen-GRU alignment), we ablate: *(A)* `L0` soft prefix (`8` tok) + `r=16` LoRA; *(B)* *Zero-LoRA Mid-Layer Gated Cross-Attention* ($h <- h + tanh(alpha) dot "CrossAttn"("LN"(h), M_"toks")$) at `L16/24/30`; and *(C)* *Zero-LoRA Top-Layer Direct KV Memory* (`L24..35`).

= Results

Training uses `2–3` compactions (`avg 21` turns, set A); evaluation uses *100% unseen paraphrases (set B)*, *unseen distractors*, and *unseen pragmatic traps* with `0` prior text (`4C = 29t`, `8C = 59t`, `16C = 107t`).

#block(breakable: false)[
  #set text(size: 7.6pt)
  #table(
    columns: (1.28fr, auto, auto, auto, auto, auto),
    inset: 2.9pt,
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
  #v(0.08em)
  #set text(size: 8.2pt)
  _Table 1._ Phase 21B on `v33_460m`. Free-gen (`8` prefix tok, `0` hist): *`76.7 / 76.7 / 77.0%`* (`90–95%` trap) vs `22.7–26.0%` No-Mem.
]

#v(0.18em)
#block(breakable: false)[
  #set text(size: 7.5pt)
  #table(
    columns: (1.5fr, auto, auto, auto, auto),
    inset: 2.8pt,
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
  #v(0.08em)
  #set text(size: 8.2pt)
  _Table 2._ Phase 23A on `Qwen3-4B`. `1,000+` training entities lifts `1 KB` `K=1` GRU to *`72.2%` / `71.6%`* on 100% never-seen entities (*`94.5%`* unseen trap).
]

#v(0.18em)
#block(breakable: false)[
  #set text(size: 7.35pt)
  #table(
    columns: (1.65fr, auto, auto, auto, auto),
    inset: 2.7pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 4 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right),
    [*`N=8` Conditional Arch.*], [*State*], [*4C COND*], [*8C COND*], [*16C COND*],
    [`FlatGRU` (`1×512d`, `5.9M`)], [1 KB], [28.3%], [23.3%], [23.8%],
    [`BilinearGRU + FQ` (`12.2M`)], [1 KB], [34.2%], [34.0%], [35.0%],
    [`ResLatentAttn` (`4×128d`)], [1 KB], [47.7%], [50.8%], [47.8%],
    [*`ResLatentAttn + FQ` (`1.5M`)*], [*1 KB*], [*69.2%*], [*69.6%*], [*70.2%*],
    [`ResLatentAttn + FQ` (`8×128d`)], [2 KB], [56.2%], [58.3%], [49.0%],
  )
  #v(0.08em)
  #set text(size: 8.2pt)
  _Table 3._ Phase 24C conditional `"Do A, UNLESS X → do B"` recovery on `Qwen3-4B`. `4×128d` (`1 KB`, `1.55M` params) jumps `+46.4 pts` at `16C` (`z_rule=0.398, z_condE=0.153` vs `z_eph=0.013, z_neg=0.011`).
]

#v(0.18em)
#block(breakable: false)[
  #set text(size: 7.25pt)
  #table(
    columns: (1.75fr, auto, auto, auto, auto),
    inset: 2.6pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 9 { rgb("#ecfdf5") } else if y == 10 { rgb("#e0f2fe") } else { white },
    align: (left, right, right, right, right),
    [*Model & Mode (32 GB GPU)*], [*Base*], [*Acc (%)*], [*Cond/Trap*], [*TTFT*],
    [`Qwen3-4B` Raw `64k/128k`], [Frz], [91.7 / OOM], [100%], [23.1 s],
    [`Qwen3-4B` `/compact` 4C/8C], [Frz], [13.3 / 6.7], [8.3%], [~35 ms],
    [`Qwen4-35B` Raw `124k/511k/1M`], [Frz], [100/100/100], [100%], [5.3/74/180s],
    [`Qwen4-35B` `/compact` `128t`], [Frz], [66.0 / 44.0], [60/40%], [32.2 ms],
    [`Qwen4-35B` `/compact` `512k/1M`], [Frz], [92.9 / 92.9], [50/50%], [36.2 ms],
    [`NemoChonk-95B` `/compact` 4C/8C], [Frz], [64.3 / 42.9], [50/0%], [388 ms],
    [`Muse-30B` `/compact` 4C/8C], [Frz], [64.3 / 71.4], [50/50%], [309 ms],
    [`Qwen3` *A.* `L0` Pref+LoRA], [LoRA], [87.6/88.0/86.8], [100%], [13.1 ms],
    [*`Qwen3` B. Mid XAttn*], [*0 LoRA*], [*86.0/84.8/87.2*], [*100%*], [*11.1 ms*],
    [*`Qwen3` C. Top KV Mem*], [*0 LoRA*], [*85.6/86.0/83.6*], [*100%*], [*11.3 ms*],
  )
  #v(0.08em)
  #set text(size: 8.2pt)
  _Table 4._ Phases 22–24B cross-scale `64k–1M` & placement comparison (GRU rows: `4C/8C/16C` free-gen, `0` history tok, `8.34–8.60 GB` VRAM).
]

= Analysis, Bandwidth Law & Limitations

_Dual Write-Tap Is Not a Pragmatic Trap._ On `N=8` concurrent rules with unseen ephemeral, negated, and counterfactual lexical traps (Phase 24A), `early_only (L8)` collapsed (`26.2%`) and `late_only (L28)` lost lexical precision (`25.1%`), whereas `naive_dual (L8+L24+wte)` hit *`95.5%` retention, `82.8%` override, and `95.5%` trap resistance*, shutting its gate to `z = 0.000` (negated), `0.001` (hypothetical), `0.002` (distractor), and `0.032` (ephemeral)—because `0.45·L24` already encodes priority and lifetime.

_Bandwidth Sweet Spot (`85–128 B/rule`)._ Sweeping `256 B → 4 KB` across `N = 4, 8, 12` simultaneous rules, *`1 KB` (`512d`)* is the sharp Pareto optimum (`N=4: 73.2%`, `N=8: 74.8%`, `N=12: 70.2%` with `88.2%` ret / `86.8%` trapR). Below `~64 B/rule`, overrides collapse first (`12–22%`); above `2 KB`, over-parameterization hurts generalization.

_Why `0`-LoRA Mid-Layer Injection & `4×128d` Latent Attention Win._ Leaving `L0..L15` untouched trains `2×` faster (`40–43s`), protects MoE routers, hits `87.2%` free-gen (`100%` trap) in `11.1 ms` (*`16,240×` faster* than `Qwen4` `1M` raw `180.3 s` and `+44.3 pts` above `NemoChonk-95B` `/compact`). Pairing an auditable _ConPACT_ text constraint register with a compaction-frozen `1 KB` GRU/Latent-Attention sidecar gives `O(1)` latency and flat VRAM.

_Limitations._ Open-vocab zero-shot (`72.2%`, `94.5%` trap) and `1 KB` conditional reasoning (`70.2%` at `16C`) were tested on synthetic multi-rule traces; scaling to arbitrary prose constraints on multi-hour `SWE-bench` / `OSWorld` traces and direct `35B–95B` MoE mid-layer training remain future work. `Muse-30B` (`168.9 s` at `64k`) and `NemoChonk-95B` (`785 tok/s` prefill) also show severe raw-prefill latency walls well before `512k`, limiting `512k–1M` raw benchmarks to `Qwen4-35B-A3B`.

#v(0.15em)
#text(size: 7.3pt, fill: rgb("#475569"))[
  *References.* Wang et al. (2026) _ConPACT_, arXiv:2608.11242 · Sheng et al. (2026) _GRU-Mem_, arXiv:2602.10560 · Xu (2026) _G-MemLLM_, arXiv:2602.00015 · Fu et al. (2026) _LatentMem_, arXiv:2602.03036 · Behrouz et al. (2025) _Titans_ · Bulatov et al. (2022) _RMT_.
]
]
