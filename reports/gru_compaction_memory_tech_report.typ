#set page(
  paper: "us-letter",
  margin: (x: 0.54in, y: 0.50in),
  numbering: "1",
)
#set text(font: "Helvetica Neue", size: 8.4pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.51em)
#show table: set par(justify: false)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => [
  #v(0.42em)
  #text(size: 10.0pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(0.12em)
]
#show heading.where(level: 2): it => [
  #v(0.28em)
  #text(size: 8.9pt, weight: "bold", fill: rgb("#1e293b"))[#it]
  #v(0.08em)
]

// Title Banner
#align(center)[
  #text(size: 13.6pt, weight: "bold", fill: rgb("#0f172a"))[
    512 B–1 KB Is Enough: Dual Dead-Zone Residual GRU & Latent-Attention Memory Survives 512 Hard Compactions (~1M Tokens) With Zero Capability Regression
  ]
  #v(0.26em)
  #text(size: 8.5pt, fill: rgb("#334155"))[
    *Technical Report (TechRxiv / arXiv Preprint Style)* #h(0.8em) · #h(0.8em) `laminar-lm` Research Lab #h(0.8em) · #h(0.8em) December 2026
  ]
  #v(0.14em)
  #text(size: 7.4pt, fill: rgb("#64748b"))[
    Code: `world_model/{gru_episodic_memory, gru_memory_paper_eval, qwen3_placement_and_openvocab, phase24a..c, phase25_qwen25_7b_1m_thorough, phase25b_read_gate_gsm8k_fix}.py`
  ]
]

#v(0.22em)
#rect(fill: rgb("#f8fafc"), stroke: 0.6pt + rgb("#cbd5e1"), radius: 4pt, inset: 6.5pt)[
  #text(weight: "bold", size: 8.4pt)[Abstract.]
  #text(size: 8.0pt)[
    Long-context windows (`256k–1M`) do not eliminate compaction on single-GPU hardware (`32 GB` RTX 5090). Benchmarking five production models—*`Qwen3-4B` (`256k`)*, *`Qwen2.5-7B-1M` (`1M`)*, *`Muse-30B` (`1M`)*, *`Qwen4-35B-A3B` (`1M` MoE)*, and *`NemoChonk-95B-A7B` (`512K–1M` MoE)*—raw uncompacted context hits `56.6 s` at `128k` on `Qwen2.5-7B-1M` (`75.0%`), `168.9 s` at `64k` on `Muse-30B`, and `180.3 s` (`3.0 min`) at `~1M` on `Qwen4-35B`, while live `/compact` collapses to `6.7%` (`Qwen3-4B`), `19.4%` (`Qwen2.5-7B-1M`), `42.9%` (`NemoChonk-95B`, `0%` conditional), and `44.0%` (`Qwen4-35B`, `128t` sum). Attaching a *`512 B–1 KB` compaction-frozen Residual GRU / Latent-Attention sidecar* directly onto `100%` frozen *`v33_460m`*, *`Qwen3-4B`*, and *`Qwen2.5-7B-Instruct-1M`* via *Zero-LoRA Mid-Layer Cross-Attention*: (1) beats `G-MemLLM (K=8, 4 KB)` by `+19.5 pts` at `16C` (`96.9%` vs `77.4%`); (2) resists `95.5%` of unseen ephemeral/negated/counterfactual traps (`z = 0.000–0.032`) with `1 KB` (`85–128 B/rule`) optimal across `N=4–12` concurrent rules; (3) recovers compositional `"Do A, UNLESS X → do B"` conditionals (`23.8% → 70.2%` at `16C`) via a `4×128d` (`1 KB`, `1.55M`-param) Residual Latent-Attention Workspace; (4) scales `1 KB` open-vocab zero-shot to `72.2%` (`94.5%` unseen trap); and (5) uncovers and solves two production failure modes on `Qwen2.5-7B-1M` via *Dual Dead-Zone Gating*: a *write dead-zone (`τ_w=0.05`)* eliminates the `1M`-token exponential-decay cliff across `512` compactions (`3,853` turns, *`23.4% → 99.0%`*), and a *query read dead-zone (`τ_r=0.10`) + KL preservation* eliminates `GSM8K` capability hijacking (*`2.5% → 67.5%`*, exact `27/40` base parity, `g_read = 0.00000`) while holding *`85.3%` free-gen at `512C (~1M tok)`* in *`13.1 ms` TTFT* (`4,319×` faster than `Qwen2.5-7B-1M` raw `128k`).
  ]
]

#v(0.26em)
#figure(
  image("headline_results.svg", width: 100%),
  caption: text(size: 7.5pt, fill: rgb("#475569"))[
    (A) Write-Side Dead-Zone Gate (`τ_w=0.05`) on `Qwen2.5-7B-1M` solves the `512C` (`3,853`-turn / `~1M`-tok) exponential-decay cliff (`23.4% → 99.0%` probe, `85.3%` `0`-LoRA free-gen vs `19.4%` native `/compact`), alongside `1 KB` `4×128d` conditional recovery (`70.2%`) and `NemoChonk-95B` `/compact` collapse (`42.9%`). (B) Single-GPU (`32 GB` RTX 5090) `64k–1M` latency/accuracy wall vs `11.1–13.1 ms` `0`-LoRA sidecar. (C) Read-Side Query Gate + KL Preservation fixes `GSM8K` hijacking (`2.5% → 67.5%`, bit-identical base parity, `g_read = 0.00000`).
  ]
)
#v(0.18em)

#columns(2, gutter: 12pt)[

= Motivation: The `256k–1M` Context & `/compact` Wall

Long-context windows alone do not solve agentic governance on single-GPU hardware (`32 GB` RTX 5090):
- *Raw Prefill & Attention Degradation:* `Qwen3-4B` (`256k`) takes `23.1 s` at `64k` and OOMs at `128k`; `Qwen2.5-7B-1M` (`1M`) takes *`56.6 s` at `128k`* (`27.4 GB` VRAM) while accuracy already drops to *`75.0%`* (`50%` on single & triple overrides); `Muse-30B` hits *`168.9 s` at `64k`*; and even fast `Qwen4-35B-A3B` (`siphon`) takes `74.4 s` (`511k`) → *`180.3 s` (`3.0 min` at `~1M`)*.
- *Live `/compact` Decay Persists up to `95B`:* Rolling prose compaction collapses compliance on `Qwen3-4B` (`6.7%`), `Qwen2.5-7B-1M` (`19.4%` at `16C`, `0%` fail-trap), `NemoChonk-95B-A7B` (`42.9%` at `8C`, `0%` conditional, `25%` override), `Qwen4-35B` (`44.0%` at `128t` sum; `50%` conditional at `222t` sum), and `Muse-30B` (`71.4%`, `25%` override).

Prior work tackles pieces separately: _G-MemLLM_ (Xu, 2026) adds a multi-slot GRU for static QA; _GRU-Mem_ (Sheng et al., 2026) gates _textual_ memory; _ConPACT_ pins extracted _text_ rules; _Titans_ (Google, 2025) updates fast weights via surprise; _RMT_ uses recurrent Transformer tokens.

= Method: Dual Dead-Zone Gating & `1 KB` Latent Attention

== Dual-Tap Centering & Write-Side Dead-Zone GRU
Sentence-mean pooling stalled at `25%` chance (`cos = 0.9942`). Using train-only stats ($L <= 64$), we fuse early lexical (`~25%` depth), late semantic (`~72%` depth), and `wte` per token: $tilde(h)_j = 0.45 "LN"(h_j^("late")) + 0.35 "LN"(h_j^("early")) + 0.20 "LN"(e_j)$, standardize $hat(h)_j = (tilde(h)_j - mu_"train") / sigma_"train"$, and pool via `TurnAttentionPool` into $u_t in RR^(d_"mem")$. With persistent state $M_(t-1)$ (`512 B` / `1 KB`) and $m_(t-1) = "LN"(M_(t-1))$:
$ z_"raw" = sigma(W_z [u_t, m_(t-1)] + s(u_t)), quad z_t = "ReLU"(z_"raw" - tau_w) / (1 - tau_w) $
$ tilde(M)_t = u_t + 0.5 tanh(W_h [u_t, r_t dot.o m_(t-1)]), quad M_t = (1 - z_t) dot.o M_(t-1) + z_t dot.o tilde(M)_t $
_Why the write dead-zone ($tau_w = 0.05$) is critical at `1M` scale:_ a continuous sigmoid with $z_"dist" = 0.0064$ looks harmless at `16C` ($0.9936^(100) = 0.53$), but decays catastrophically across `3,853` turns / `~1M` tokens ($0.9936^(3853) approx 10^(-11)$). The dead-zone zeroes noise turns cleanly ($z_"dist" = 0.00026$) and freezing $z_t = 0$ on `/compact` markers yields zero compaction drift.

== `4×128d` (`1 KB`) Residual Latent-Attention Workspace
For conditional rules (`"Do A, UNLESS X happened → do B"`), single-vector pooling blends `A` and `B`. Keeping the *exact `1 KB` budget* (`4×128d`, `1.55M` params—`4×` fewer than `FlatGRU`), `ResLatentAttn_1KB` uses token-level cross-attention writes, per-slot salience `Linear(d_lat, 4)`, and a *Zero-Init 2-Layer Transformer* at readout: $h_q = h_"base" + tanh(alpha) dot "Transformer"([Z_0..Z_3, q])_(-1)$.

== Read-Side Query Dead-Zone Gate & KL Preservation
Attaching `0`-LoRA Mid-Layer Cross-Attention (`L14/20/24` on `Qwen2.5-7B-1M`; `L16/24/30` on `Qwen3-4B`) leaves `100%` of base weights and early MoE routers untouched. However, training solely on short memory QA causes *read-side capability hijacking* (`GSM8K` drops `67.5% → 2.5%`). Replacing static $tanh(alpha)$ with a *per-token Query Read Dead-Zone Gate*:
$ g_"read" (h) = "ReLU"(sigma(w_g^top "LN"(h) + b_g) - tau_r) / (1 - tau_r), quad tau_r = 0.10 $
and mixing `35%` generic non-memory chat/coding prompts (`0%` `GSM8K` overlap) with active memory loaded under $cal(L)_"preserve" = "KL"(p_"mem" || p_"base") + 0.5 EE[g_"read"]$ shuts `g_read = 0.00000` on unrelated reasoning while keeping `g_read = 0.323` on memory queries.

= Results

#block(breakable: false)[
  #set text(size: 7.3pt)
  #table(
    columns: (1.55fr, auto, auto, auto, auto, auto),
    inset: 2.5pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 5 { rgb("#e0f2fe") } else if y == 7 { rgb("#ecfdf5") } else { white },
    align: (left, right, right, right, right, right),
    [*`Qwen2.5-7B-1M` Mode (Same Model)*], [*Horizon*], [*All*], [*Ovr3*], [*TTFT*], [*GSM8K*],
    [Native Raw `4k / 64k`], [`4k/64k`], [91.7/91.7], [75/100], [0.3/16.4s], [67.5%],
    [Native Raw `128k` (`27.4 GB`)], [`128k`], [75.0%], [50.0%], [56.6 s], [67.5%],
    [Native Live `/compact` `4C/16C`], [`4C/16C`], [37.5/19.4], [75/16.7], [52.2 ms], [67.5%],
    [Cont. Sigmoid `512 B` Probe], [`16C→512C`], [98.6→23.4], [97→34], [\<1 ms], [—],
    [*Dead-Zone `512 B` Probe (`τ_w=.05`)*], [*`512C (~1M)`*], [*99.0%*], [*96.9%*], [*`<1 ms`*], [—],
    [`0`-LoRA XAttn (Static Gate)], [`16C/512C`], [88.7/86.0], [84/88], [12.8 ms], [2.5%],
    [*`0`-LoRA Dual Dead-Zone + KL*], [*`16C/512C`*], [*86.7/85.3*], [*84/88*], [*13.1 ms*], [*67.5%*],
  )
  #v(0.06em)
  #set text(size: 8.0pt)
  _Table 1._ Phase 25/25B on `Qwen/Qwen2.5-7B-Instruct-1M` (`3,853` noisy log/diff turns at `512C`, `0` history tok). Dual Dead-Zone achieves exact `27/40` `GSM8K` parity (`g_read=0.00000`) while running `4,319×` faster and `+10.3 pts` higher than raw `128k`.
]

#v(0.16em)
#block(breakable: false)[
  #set text(size: 7.25pt)
  #table(
    columns: (1.45fr, auto, auto, auto, auto, auto),
    inset: 2.5pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 5 { rgb("#e0f2fe") } else { white },
    align: (left, right, right, right, right, right),
    [*`v33_460m` Architecture*], [*State*], [*4C*], [*8C*], [*16C*], [*0-Shot*],
    [No Memory / ConPACT], [0 B / 4t], [22.6/29.0], [24.6/26.2], [24.1/24.4], [24/26],
    [RMT (`K=4`) / Titans TTT], [2 / 8 KB], [22.3/29.8], [24.8/27.9], [24.2/27.3], [24/28],
    [G-MemLLM (`K=8`)], [4 KB], [83.2%], [79.3%], [77.4%], [44.8%],
    [Surprise GRU (`K=2`)], [1 KB], [61.8%], [57.6%], [60.0%], [35.2%],
    [*Ours Single-Slot GRU (`K=1`)*], [*512 B*], [*98.8%*], [*99.1%*], [*96.9%*], [*46.3%*],
  )
  #v(0.06em)
  #set text(size: 8.0pt)
  _Table 2._ Phase 21B baseline comparison on `v33_460m` (`16C = 107t`). End-to-end `v33_460m` free-gen: `77.0%` at `16C` (`95%` trap) vs `26.0%` No-Mem.
]

#v(0.16em)
#block(breakable: false)[
  #set text(size: 7.25pt)
  #table(
    columns: (1.65fr, auto, auto, auto, auto),
    inset: 2.5pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else if y == 3 { rgb("#ecfdf5") } else if y == 5 { rgb("#e0f2fe") } else { white },
    align: (left, right, right, right, right),
    [*`Qwen3-4B` Ablation (Phases 23–24)*], [*State*], [*4C*], [*8C*], [*16C*],
    [Dual Tap `L8+L24` Probe (`20` ent.)], [512 B], [99.3%], [98.5%], [95.0%],
    [Open-Vocab `1,000+` ent. (0-Shot)], [1 KB], [72.2%], [71.6%], [94.5% trap],
    [*`0`-LoRA Mid XAttn (`L16/24/30`)*], [*512 B*], [*86.0%*], [*84.8%*], [*87.2% (`11ms`)*],
    [`FlatGRU` (`1×512d`, `N=8` COND)], [1 KB], [28.3%], [23.3%], [23.8%],
    [*`ResLatentAttn` (`4×128d`, COND)*], [*1 KB*], [*69.2%*], [*69.6%*], [*70.2%*],
  )
  #v(0.06em)
  #set text(size: 8.0pt)
  _Table 3._ `Qwen3-4B` ablations. Bandwidth sweep (`N=4/8/12`): `1 KB` (`85–128 B/rule`) is Pareto-optimal; `naive_dual` resists `95.5%` of unseen pragmatic traps (`z_neg=0.000, z_eph=0.032`).
]

#v(0.16em)
#block(breakable: false)[
  #set text(size: 7.2pt)
  #table(
    columns: (1.72fr, auto, auto, auto, auto),
    inset: 2.5pt,
    stroke: 0.4pt + rgb("#cbd5e1"),
    fill: (x, y) => if y == 0 { rgb("#f1f5f9") } else { white },
    align: (left, right, right, right, right),
    [*Unmodified `1M` Siphon Baselines*], [*Horizon*], [*All*], [*Ovr / Cond*], [*TTFT*],
    [`Qwen4-35B` Raw `124k/511k/943k`], [`124k–1M`], [100%], [100 / 100%], [5.3/74/180s],
    [`Qwen4-35B` `/compact` `128t` (`8C`)], [`8C`], [44.0%], [40 / 40%], [32.2 ms],
    [`Qwen4-35B` `/compact` `222t` (`1M`)], [`16×64k`], [92.9%], [100 / 50%], [36.2 ms],
    [`NemoChonk-95B` `/compact` `4C/8C`], [`4C/8C`], [64/42.9], [0–25 / 0%], [388 ms],
    [`Muse-30B` `/compact` (`64k`:`169s`)], [`4C/8C`], [64/71.4], [0–25 / 50%], [309 ms],
  )
  #v(0.06em)
  #set text(size: 8.0pt)
  _Table 4._ Unmodified `30B–95B` `1M` Siphon baselines on 1× RTX 5090 (Phase 24B). Even a `95B-A7B` MoE collapses to `42.9%` (`0%` conditional) at `8C` `/compact`.
]

= Analysis, Practical Recipe & Limitations

_The Dual Dead-Zone Principle._ Continuous sigmoid gates leak $epsilon approx 10^(-3)$–$10^(-1)$ everywhere: on the write side, $0.9936^(3853) approx 0$ destroys memory by `1M` tokens; on the read side, active cross-attention hijacks unrelated reasoning (`GSM8K: 67.5% → 2.5%`). Adding lightweight dead-zone thresholds to *both* write ($tau_w = 0.05$) and query read ($tau_r = 0.10$ + KL preservation) yields exact silence on irrelevant turns/prompts while holding `85.3%` free-gen at `512C (~1M tokens)` in `13.1 ms`.

_Practical Deployment._ Pair an auditable _ConPACT_ text constraint register for hard safety rules with a compaction-frozen `512 B–1 KB` Dual Dead-Zone GRU / `4×128d` Latent-Attention sidecar attached via `0`-LoRA Mid-Layer Cross-Attention.

_Limitations._ Sidecar attachment was trained end-to-end on `v33_460m`, `Qwen3-4B`, and `Qwen2.5-7B-1M`, while `30B–95B` models were evaluated as unmodified inference baselines. Scaling open-vocab zero-shot (`72.2%`) and `1 KB` conditionals (`70.2%`) from synthetic multi-rule logs to multi-hour `SWE-bench` / `OSWorld` trajectories remains future work.

#v(0.12em)
#text(size: 7.2pt, fill: rgb("#475569"))[
  *References.* Wang et al. (2026) _ConPACT_, arXiv:2608.11242 · Sheng et al. (2026) _GRU-Mem_, arXiv:2602.10560 · Xu (2026) _G-MemLLM_, arXiv:2602.00015 · Fu et al. (2026) _LatentMem_, arXiv:2602.03036 · Behrouz et al. (2025) _Titans_ · Bulatov et al. (2022) _RMT_.
]
]
