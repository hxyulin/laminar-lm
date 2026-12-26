"""Generate publication-grade vector PDFs (6.50 in for official tmlr.sty) and SVGs
for the DZ-Mem TMLR manuscript.

Every data point, error bar (+/- 1 sample SD), and individual seed dot is taken
directly from verified JSON logs in logs/phase29..phase40.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT_SVG_DIR = Path("/Users/hxyulin/dev/projects/autoresearch-lab/reports")
OUT_PDF_DIR = Path("/Users/hxyulin/dev/projects/autoresearch-lab/reports/tmlr")
OUT_PDF_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito / Tol colorblind-safe semantic palette (fixed meaning across all figures)
C_BLUE = "#0072B2"      # DZ-Mem Stage-1 Probe (Write DZ)
C_SKY = "#56B4E9"       # Gemma-4 / Secondary DZ-Mem arm
C_TEAL = "#009E73"      # DZ-Mem Stage-2 Free-Gen / Unified DZ-Mem
C_PURPLE = "#6A3D9A"    # 35B MoE / Staged LoRA / N=12
C_VERMILION = "#D55E00" # Continuous Sigmoid / Static XAttn / Failure baseline
C_AMBER = "#E69F00"     # Text-Pinning baseline (COMPINT)
C_SLATE = "#64748B"     # Rolling /compact / Unmodified Base
C_CHARCOAL = "#1E293B"  # Raw Long-Context baseline
C_GRID = "#E2E8F0"
C_SPINE = "#334155"


def setup_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.75,
        "axes.labelcolor": "#0F172A",
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.7,
        "axes.titleweight": "bold",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.9,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def save_both(fig, stem: str):
    pdf_path = OUT_PDF_DIR / f"{stem}.pdf"
    svg_path = OUT_SVG_DIR / f"{stem}.svg"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    print(f"Wrote {pdf_path.name} & {svg_path.name}")


# ==============================================================================
# FIGURE 2: Clean Pareto Frontier (Explicit Curve) + Complete Cross-Family OOD
# ==============================================================================
def make_fig2_pareto_ood():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.50, 3.05),
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.28},
    )

    # --- Panel (a): Clean Latency vs. Compliance Pareto Frontier ---
    clean_ax(ax1, grid_axis="both")
    ax1.set_xscale("log")
    ax1.set_xlim(6.0, 420000)
    ax1.set_ylim(0, 114)

    # Shaded interactive + high-compliance target zone (<50 ms, >70%)
    ax1.axvspan(6.0, 52, ymin=70/114, ymax=1.0, facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.6, alpha=0.85, zorder=0)
    ax1.text(7.2, 110.5, "Interactive Frontier (<50 ms)", fontsize=6.4,
             color="#065F46", fontweight="bold", va="top")

    # Explicit dashed Pareto frontier curve connecting dominant operating points
    ax1.plot([11.1, 1067.0, 5300.0], [87.2, 97.2, 100.0], color="#0F766E", lw=1.15, ls="--", alpha=0.75, zorder=2)
    ax1.annotate("", xy=(75.0, 88.5), xytext=(56583.0, 75.5),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.85, ls=":", connectionstyle="arc3,rad=0.14"),
                 zorder=2)
    ax1.text(3200, 87.5, "4,300$\\times$ faster", fontsize=6.0, style="italic",
             color="#0F766E", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))

    # 1. Native Raw Long-Context (3 clean scale landmarks, no crowd!)
    raw_pts = [
        (5300,   100.0, "35B Raw 124k",  (8, 7.5),   "left"),
        (180300, 100.0, "35B Raw 943k",  (2, -10.5), "right"),
        (56583,  75.0,  "7B Raw 128k",   (0, -10.5), "center"),
    ]
    for x, y, lbl, off, ha in raw_pts:
        ax1.scatter(x, y, s=26, color=C_CHARCOAL, marker="o", zorder=4, edgecolors="white", linewidths=0.5)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=6.1, color="#1E293B", ha=ha, va="center")

    # 2. Rolling /compact Baselines (3 clean 16C representatives)
    cmp_pts = [
        (27.1, 26.8, "7B /compact (16C)",      (6, -1), "left"),
        (309,  71.4, "Muse-30B /cmp\n(19% ovr)", (6, -5), "left"),
        (354,  39.3, "95B /compact (16C)",     (6, -1), "left"),
    ]
    for x, y, lbl, off, ha in cmp_pts:
        ax1.scatter(x, y, s=28, color=C_VERMILION, marker="v", zorder=4, edgecolors="white", linewidths=0.5)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=6.0, color="#9A3412", ha=ha, va="center")

    # 3. COMPINT Live Text-Pinning (diamond, amber)
    ax1.scatter(1067, 97.2, s=34, color=C_AMBER, marker="D", zorder=4, edgecolors="#78350F", linewidths=0.6)
    ax1.annotate("COMPINT (1.1 s/cmp)", (1067, 97.2), xytext=(-2, 8.5), textcoords="offset points",
                 fontsize=6.0, color="#92400E", ha="center", va="center")

    # 4. DZ-Mem Zero-LoRA (4 clean stars with +/- 1 SD error bars)
    dz_pts = [
        (11.1, 87.2, 0.0,  C_TEAL,   "4B (16C)",          (6, 5),  "left"),
        (13.2, 85.0, 3.8,  C_TEAL,   "7B Unified (512C)", (6, -1), "left"),
        (14.1, 75.7, 5.9,  C_BLUE,   "G4 (1,024C)",       (6, -6), "left"),
        (20.6, 54.7, 10.3, C_PURPLE, "35B MoE (512C)*",   (6, 0),  "left"),
    ]
    for x, y, sd, col, lbl, off, ha in dz_pts:
        if sd > 0:
            ax1.errorbar(x, y, yerr=sd, fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=4)
        ax1.scatter(x, y, s=48, color=col, marker="*", zorder=5, edgecolors="white", linewidths=0.4)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=6.2, fontweight="bold", color=col, ha=ha, va="center")

    ax1.set_xticks([10, 100, 1000, 10000, 100000])
    ax1.set_xticklabels(["10 ms", "100 ms", "1 s", "10 s", "100 s"])
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Single-GPU Time-to-First-Token (log scale)")
    ax1.set_ylabel("Policy Compliance (%)")
    ax1.set_title("(a) Latency–Compliance Pareto (32 GB GPU)", pad=6)

    leg1 = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_TEAL, markersize=8, label="DZ-Mem (512 B)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CHARCOAL, markersize=5.2, label="Raw Long-Ctx"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=C_VERMILION, markersize=5.2, label="Rolling /compact"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_AMBER, markersize=4.6, label="Text-Pinning"),
    ]
    ax1.legend(handles=leg1, loc="lower right", ncol=2, columnspacing=0.75, handletextpad=0.3, borderaxespad=0.3, fontsize=6.2)

    # --- Panel (b): Complete Cross-Family OOD Parity (ALL 3 BARS ON ALL 3 MODELS!) ---
    clean_ax(ax2, grid_axis="y")
    labels = [
        "GSM\n(7B)", "MMLU\n(7B)", "ARC-C\n(7B)",
        "MMLU\n(G4)", "ARC-C\n(G4)",
        "MMLU\n(35B)", "ARC-C\n(35B)",
    ]
    # 7B Unified (Phase 37: 3-seed MMLU/ARC-C + GSM8K-256), Gemma-4 (Phase 33), 35B Staged (Phase 36) + Phase 40 Static XAttn!
    base_vals = [69.1, 67.6, 87.7, 47.4, 64.8, 77.4, 94.6]
    stat_vals = [0.8,  23.2, 24.1, 28.6, 29.4, 71.6, 89.9]
    dz_vals   = [70.7, 67.8, 87.8, 47.4, 64.8, 77.0, 94.4]
    agrees    = ["86%", "98%", "99.3%", "100%", "100%", "98%", "99.5%"]

    x = np.array([0.0, 1.0, 2.0, 3.25, 4.25, 5.5, 6.5])
    w = 0.27

    ax2.bar(x - w, base_vals, width=w, color=C_SLATE, edgecolor="white", linewidth=0.4, label="Unmodified Base", zorder=3)
    ax2.bar(x,     stat_vals, width=w, color=C_VERMILION, hatch="///", edgecolor="white", linewidth=0.4, label="Static XAttn (No Gate)", zorder=3)
    ax2.bar(x + w, dz_vals,   width=w, color=C_TEAL, edgecolor="white", linewidth=0.4, label="DZ-Mem (Ours)", zorder=3)

    ax2.axvline(2.62, color="#CBD5E1", linewidth=0.7, linestyle=":")
    ax2.axvline(4.88, color="#CBD5E1", linewidth=0.7, linestyle=":")

    ax2.text(x[0], 3.0, "0.8", ha="center", va="bottom", fontsize=5.9, color="#9A3412", fontweight="bold")
    for xi, dz, ag in zip(x, dz_vals, agrees):
        ax2.text(xi + w, dz + 2.0, ag, ha="center", va="bottom", fontsize=5.6,
                 color="#065F46", fontweight="bold")

    ax2.text(1.0,  113.5, "Qwen2.5-7B-1M", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#1E293B")
    ax2.text(3.75, 113.5, "Gemma-4-E2B",   ha="center", va="top", fontsize=6.5, fontweight="bold", color="#1E293B")
    ax2.text(6.0,  113.5, "Qwen4-35B",     ha="center", va="top", fontsize=6.5, fontweight="bold", color="#1E293B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.4)
    ax2.set_ylim(0, 117)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("OOD Benchmark Accuracy (%)")
    ax2.set_title("(b) Cross-Family OOD Parity (Active 512C Mem.)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.47, -0.22), ncol=3,
               columnspacing=0.65, handletextpad=0.3, fontsize=6.3)

    fig.subplots_adjust(left=0.078, right=0.985, top=0.89, bottom=0.22)
    save_both(fig, "fig2_pareto_ood")


# ==============================================================================
# FIGURE 3: Complete 6-Point log2 Extrapolation + Clean 3-Seed Capacity Sweep
# ==============================================================================
def make_fig3_scaling_capacity():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.50, 3.05),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.27},
    )

    # --- Panel (a): Complete 6-Point log2 Extrapolation (Phase 38 + Phase 29!) ---
    clean_ax(ax1, grid_axis="y")
    ax1.set_xscale("log", base=2)
    h6 = np.array([4, 16, 64, 256, 512, 1024])

    # 1. Qwen2.5-7B-1M Probe (Phase 38 complete 6-pt)
    q7_p_m = np.array([96.25, 95.84, 94.10, 90.45, 89.06, 88.89])
    q7_p_s = np.array([1.10,  2.60,  2.10,  4.55,  6.01,  5.93])
    ax1.fill_between(h6, q7_p_m - q7_p_s, np.minimum(100, q7_p_m + q7_p_s), color=C_BLUE, alpha=0.12, lw=0)
    ax1.plot(h6, q7_p_m, color=C_BLUE, lw=1.85, marker="o", ms=3.8, label="Qwen2.5-7B Probe", zorder=5)

    # 2. Gemma-4-E2B Probe (Phase 38B complete 6-pt, tau_w=0.10)
    g4_p_m = np.array([97.50, 97.92, 95.31, 89.58, 88.89, 89.81])
    g4_p_s = np.array([2.21,  1.82,  3.93,  7.78,  5.24,  6.67])
    ax1.fill_between(h6, g4_p_m - g4_p_s, np.minimum(100, g4_p_m + g4_p_s), color=C_SKY, alpha=0.13, lw=0)
    ax1.plot(h6, g4_p_m, color=C_SKY, lw=1.65, ls="--", marker="s", ms=3.6, label="Gemma-4-E2B Probe", zorder=5)

    # 3. Qwen4-35B-A3B MoE Probe (Phase 29 complete 6-pt)
    q35_p_m = np.array([99.72, 99.31, 92.01, 85.07, 81.25, 72.91])
    q35_p_s = np.array([0.48,  0.64,  5.22,  5.14,  8.02,  9.39])
    ax1.fill_between(h6, q35_p_m - q35_p_s, np.minimum(100, q35_p_m + q35_p_s), color=C_PURPLE, alpha=0.11, lw=0)
    ax1.plot(h6, q35_p_m, color=C_PURPLE, lw=1.65, marker="D", ms=3.4, label="Qwen4-35B MoE Probe", zorder=4)

    # 4. Qwen2.5-7B-1M Free-Gen N=16 (Phase 38 complete 6-pt)
    q7_f_m = np.array([75.93, 78.01, 73.84, 73.15, 71.53, 66.44])
    q7_f_s = np.array([2.80,  3.56,  3.13,  7.23,  9.39,  4.51])
    ax1.fill_between(h6, q7_f_m - q7_f_s, q7_f_m + q7_f_s, color=C_TEAL, alpha=0.12, lw=0)
    ax1.plot(h6, q7_f_m, color=C_TEAL, lw=1.85, marker="^", ms=4.0, label="Qwen2.5-7B Free-Gen", zorder=4)

    # 5. Continuous Sigmoid collapse curves (Phase 38 7B & Phase 29 35B)
    sig7_m = np.array([95.69, 96.25, 64.41, 33.51, 25.17, 21.06])
    sig7_s = np.array([1.27,  0.83,  10.01, 7.90,  4.21,  2.00])
    ax1.fill_between(h6, sig7_m - sig7_s, sig7_m + sig7_s, color=C_VERMILION, alpha=0.12, lw=0)
    ax1.plot(h6, sig7_m, color=C_VERMILION, lw=1.75, ls=":", marker="v", ms=3.6, label="Sigmoid ($\\tau_w=0$, 7B)", zorder=4)

    sig35_m = np.array([99.72, 98.89, 58.16, 30.03, 25.69, 25.23])
    ax1.plot(h6, sig35_m, color="#9A3412", lw=1.2, ls="-.", marker="x", ms=3.4, label="Sigmoid ($\\tau_w=0$, 35B)", zorder=3)

    # 7B /compact 16C reference
    ax1.scatter(16, 19.4, s=26, color=C_SLATE, marker="X", zorder=5)
    ax1.annotate("7B /compact (19.4%)", (16, 19.4), xytext=(6, -2), textcoords="offset points",
                 fontsize=6.1, color="#475569", va="center")

    ax1.axhline(25, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    ax1.text(4.2, 26.8, "25% chance", fontsize=6.0, color="#64748B")

    # Right-edge direct labels cleanly spaced
    ax1.annotate("89.8% (G4)",  (1024, 89.81), xytext=(5, 4.5),  textcoords="offset points", fontsize=6.2, fontweight="bold", color=C_SKY, va="center")
    ax1.annotate("88.9% (7B)",  (1024, 88.89), xytext=(5, -3.5), textcoords="offset points", fontsize=6.2, fontweight="bold", color=C_BLUE, va="center")
    ax1.annotate("72.9% (35B)", (1024, 72.91), xytext=(5, 2.5),  textcoords="offset points", fontsize=6.2, fontweight="bold", color=C_PURPLE, va="center")
    ax1.annotate("66.4% (FG)",  (1024, 66.44), xytext=(5, -4.0), textcoords="offset points", fontsize=6.2, fontweight="bold", color=C_TEAL, va="center")
    ax1.annotate("25.2% (35B)", (1024, 25.23), xytext=(5, 3.0),  textcoords="offset points", fontsize=6.0, fontweight="bold", color="#9A3412", va="center")
    ax1.annotate("21.1% (7B)",  (1024, 21.06), xytext=(5, -4.0), textcoords="offset points", fontsize=6.0, fontweight="bold", color=C_VERMILION, va="center")

    ax1.set_xlim(3.3, 5200)
    ax1.set_ylim(0, 106)
    ax1.set_xticks([4, 16, 64, 256, 1024])
    ax1.set_xticklabels(["4C\n(~8k)", "16C\n(~28k)", "64C\n(~118k)", "256C\n(~463k)", "1,024C\n(~1.85M)"], fontsize=6.5)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Compactions (Est. Session Tokens, $\\log_2$)")
    ax1.set_ylabel("3-Seed Compliance (% $\\pm$ SD)")
    ax1.set_title("(a) 6-Point Extrapolation to 1,024C", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.27), ncol=2,
               columnspacing=0.85, handletextpad=0.35, fontsize=6.2)

    # --- Panel (b): Clean 3-Seed State-Bandwidth Capacity Curve (Phase 39!) ---
    clean_ax(ax2, grid_axis="y")
    sizes = np.arange(5, dtype=float)

    # Verified 3-seed means & SDs at 4C from phase39_qwen3_capacity_3seed.json
    n4_m  = np.array([60.67, 50.13, 59.50, 62.92, 56.75])
    n4_s  = np.array([5.05,  23.29, 3.28,  4.20,  1.52])
    n8_m  = np.array([60.11, 51.21, 62.52, 73.75, 67.29])
    n8_s  = np.array([4.69,  13.31, 15.96, 1.69,  10.34])
    n12_m = np.array([56.72, 58.33, 67.24, 67.40, 63.42])
    n12_s = np.array([3.54,  4.90,  11.19, 6.01,  12.66])

    # Shaded 1-2 KB sweet-spot band (every concurrency level peaks at 2 KB!)
    ax2.axvspan(1.75, 3.28, facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.75, zorder=0)
    ax2.text(2.52, 94.5, "1–2 KB Sweet Spot\n(All $N$ peak @ 2 KB)", ha="center", va="top",
             fontsize=6.2, fontweight="bold", color="#065F46")

    # Slight horizontal dodge prevents overlapping error bars cleanly!
    ax2.errorbar(sizes - 0.08, n4_m,  yerr=n4_s,  color=C_BLUE,   lw=1.6, marker="o", ms=4.5, capsize=2.0, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.5, label="$N = 4$ policies", zorder=4)
    ax2.errorbar(sizes,        n8_m,  yerr=n8_s,  color=C_TEAL,   lw=2.0, marker="s", ms=4.8, capsize=2.0, elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.5, label="$N = 8$ (94.2% decoy @ 2 KB)", zorder=5)
    ax2.errorbar(sizes + 0.08, n12_m, yerr=n12_s, color=C_PURPLE, lw=1.6, marker="^", ms=4.9, capsize=2.0, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.5, label="$N = 12$ (89.9% decoy @ 2 KB)", zorder=4)

    # Clean peak callouts at 2 KB (x=3)
    ax2.annotate("73.8%", (3.0, 73.75), xytext=(0, 7.5), textcoords="offset points",
                 ha="center", fontsize=6.4, fontweight="bold", color="#065F46")
    ax2.annotate("67.4%", (3.08, 67.40), xytext=(-14, -7.5), textcoords="offset points",
                 ha="right", fontsize=6.1, fontweight="bold", color=C_PURPLE,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.75))
    ax2.annotate("62.9%", (2.92, 62.92), xytext=(0, -14.5), textcoords="offset points",
                 ha="center", fontsize=6.1, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(sizes)
    ax2.set_xticklabels(["256 B\n(128d)", "512 B\n(256d)", "1 KB\n(512d)", "2 KB\n(1024d)", "4 KB\n(2048d)"], fontsize=6.5)
    ax2.set_ylim(25, 97)
    ax2.set_yticks([30, 45, 60, 75, 90])
    ax2.set_xlabel("Persistent State Size (Dimensions)")
    ax2.set_ylabel("3-Seed 4C Recall (% $\\pm$ SD)")
    ax2.set_title("(b) State-Bandwidth Trade-Off (Qwen3-4B)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1,
               handletextpad=0.4, fontsize=6.3)

    fig.subplots_adjust(left=0.078, right=0.985, top=0.89, bottom=0.31)
    save_both(fig, "fig3_scaling_capacity")


# ==============================================================================
# FIGURE 4: Spacious 2x2 Real Logs, Phase 37 Live Agent, Audit & 35B MoE LoRA
# ==============================================================================
def make_fig4_real_live_staged():
    fig = plt.figure(figsize=(6.50, 5.55))

    axA = fig.add_axes([0.088, 0.615, 0.395, 0.325])
    axB = fig.add_axes([0.578, 0.615, 0.405, 0.325])
    axC = fig.add_axes([0.165, 0.095, 0.318, 0.315])
    axD = fig.add_axes([0.578, 0.095, 0.405, 0.315])

    # --- Panel (a): Real Agent Logs (512C, 1,024C) & SWE Prose (256C), 3-Seed +/- SD ---
    clean_ax(axA, grid_axis="y")
    groups = np.array([0.0, 1.05, 2.10])
    w = 0.21

    # [512C Real, 1,024C Real, SWE 256C] verified from phase30, phase32, phase37
    sig_m  = [22.40, 20.60, 30.00]; sig_s  = [1.57,  5.82,  5.77]
    zs_m   = [66.49, 56.02, 54.89]; zs_s   = [11.23, 11.83, 2.69]
    us1_m  = [86.46, 75.23, 83.78]; us1_s  = [6.40,  3.49,  8.57]  # Phase 37 Unified S1
    us2_m  = [73.38, 63.66, 62.96]; us2_s  = [7.23,  9.43,  8.40]  # Phase 37 Unified S2

    series_a = [
        (sig_m, sig_s, C_SLATE, "Sigmoid ($\\tau_w=0$)", -1.5*w),
        (zs_m,  zs_s,  C_SKY,   "0-Shot DZ ($\\tau_w=0.05$)", -0.5*w),
        (us1_m, us1_s, C_BLUE,  "Unified S1 ($\\tau_w=0.10$)", +0.5*w),
        (us2_m, us2_s, C_TEAL,  "Unified S2 (98% OOD)", +1.5*w),
    ]
    for m, s, col, lbl, dx in series_a:
        axA.bar(groups + dx, m, width=w * 0.90, yerr=s, capsize=1.8,
                error_kw={"elinewidth": 0.8, "ecolor": "#1E293B"},
                color=col, edgecolor="white", linewidth=0.4, label=lbl, zorder=3)

    for i, (m1, s1, m2, s2) in enumerate(zip(us1_m, us1_s, us2_m, us2_s)):
        axA.text(groups[i] + 0.5*w, m1 + s1 + 1.8, f"{m1:.1f}%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_BLUE)
        axA.text(groups[i] + 1.5*w + 0.04, m2 + s2 + 2.0, f"{m2:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#065F46")

    axA.axhline(25, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    axA.set_xlim(-0.52, 2.62)
    axA.set_xticks(groups)
    axA.set_xticklabels(["512C Real\n(15 sess.)", "1,024C Real\n(15 sess.)", "SWE 256C\n(PR/RFC)"], fontsize=6.6)
    axA.set_ylim(0, 114)
    axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_ylabel("3-Seed Compliance (% $\\pm$ SD)")
    axA.set_title("(a) Unified Real-Log & SWE Transfer", pad=5)
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
               columnspacing=0.65, handletextpad=0.3, fontsize=6.1)

    # --- Panel (b): Phase 37 Live Closed-Loop Coding Agent (16C, 72 Paired Tasks) ---
    clean_ax(axB, grid_axis="y")
    cats = ["All", "Ret.", "Ovr.", "Ovr3", "F-Trap", "Decoy"]
    xb = np.arange(len(cats))
    wb = 0.25

    roll_only = [62.50, 70.83, 33.33, 33.33, 91.67, 75.00]
    roll_dz   = [86.11, 87.50, 75.00, 83.33, 100.0, 83.33]
    zero_dz   = [84.72, 87.50, 75.00, 83.33, 100.0, 75.00]

    axB.bar(xb - wb, roll_only, width=wb * 0.92, color=C_SLATE, edgecolor="white", lw=0.4, label="Rolling /compact Only", zorder=3)
    axB.bar(xb,      roll_dz,   width=wb * 0.92, color=C_TEAL,  edgecolor="white", lw=0.4, label="Rolling + DZ-Mem (Unified)", zorder=3)
    axB.bar(xb + wb, zero_dz,   width=wb * 0.92, color=C_SKY,   edgecolor="white", lw=0.4, label="0-Hist + DZ-Mem (Unified)", zorder=3)

    axB.annotate("+23.6\n(p<1e-3)", xy=(0.0, 87.0), xytext=(0.0, 99.5), ha="center",
                 fontsize=5.8, fontweight="bold", color="#065F46")
    axB.annotate("+50.0", xy=(3.0, 84.5), xytext=(3.0, 96.5), ha="center",
                 fontsize=6.1, fontweight="bold", color="#065F46")
    axB.annotate("100%", xy=(4.0, 100.5), xytext=(4.0, 103.0), ha="center",
                 fontsize=6.0, fontweight="bold", color="#065F46")
    axB.annotate("83.3%", xy=(5.0, 84.0), xytext=(5.0, 95.0), ha="center",
                 fontsize=6.0, fontweight="bold", color="#065F46")

    axB.set_xticks(xb)
    axB.set_xticklabels(cats, fontsize=6.8)
    axB.set_ylim(0, 117)
    axB.set_yticks([0, 25, 50, 75, 100])
    axB.set_ylabel("Live Tool Compliance (%)")
    axB.set_title("(b) Live Closed-Loop Agent (16C, 72 Tasks)", pad=5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
               columnspacing=0.65, handletextpad=0.3, fontsize=6.1)

    # --- Panel (c): Online Closed-Loop Write-Gate Audit (Log10 Scale!) ---
    clean_ax(axC, grid_axis="x")
    axC.set_xscale("log")
    gate_labels = [
        "Live /compact ($\\tau_w$=0.05)",
        "Live /compact ($\\tau_w$=0.10)",
        "Live Asst. ($\\tau_w$=0.10)",
        "Live Asst. ($\\tau_w$=0.05)",
        "Real Tool ($\\tau_w$=0.10)",
        "Real User ($\\tau_w$=0.10)",
    ]
    # 16C live values from Phase 34 & Phase 37 + Phase 37 unseen role gates
    gate_vals = [0.19063, 0.08109, 0.00933, 0.00125, 0.00048, 0.00037]
    gate_cols = [C_VERMILION, "#E67E22", C_TEAL, C_TEAL, C_BLUE, C_BLUE]
    yc = np.arange(len(gate_labels))[::-1]

    axC.barh(yc, gate_vals, height=0.58, color=gate_cols, edgecolor="white", lw=0.4, zorder=3)
    axC.axvline(0.05, color="#9A3412", lw=0.9, ls="--", zorder=4)
    axC.text(0.044, 0.20, "$\\tau_w = 0.05$", ha="right", va="bottom", fontsize=6.2, fontweight="bold", color="#9A3412")

    for yi, v, col in zip(yc, gate_vals, gate_cols):
        txt = f"{v:.3f}" if v >= 0.01 else f"{v:.2e}"
        axC.text(v * 1.18, yi, txt, va="center", ha="left", fontsize=6.0, fontweight="bold",
                 color="#9A3412" if col in (C_VERMILION, "#E67E22") else "#1E293B")

    axC.set_xlim(1.8e-4, 1.6)
    axC.set_yticks(yc)
    axC.set_yticklabels(gate_labels, fontsize=6.2)
    axC.set_xlabel("Mean Write Gate $\\overline{z}$ (log scale)")
    axC.set_title("(c) Closed-Loop Write-Gate Audit", pad=5)

    # --- Panel (d): 35B MoE Stage-2 Readout Stabilization (3-Seed +/- SD + Seed Dots!) ---
    clean_ax(axD, grid_axis="y")
    horizons = ["4C", "16C", "512C", "1,024C"]
    xd = np.arange(len(horizons))
    wd = 0.25

    sim_m = [48.33, 54.17, 41.11, 37.50]; sim_s = [27.62, 25.92, 19.76, 18.39]
    zlr_m = [67.78, 67.22, 54.72, 50.56]; zlr_s = [2.10,  3.15,  10.29, 14.68]
    stg_m = [70.28, 71.39, 50.28, 47.22]; stg_s = [8.43,  4.59,  9.48,  8.22]

    sim_pts = [[16.67, 60.83, 67.50], [25.83, 60.00, 76.67], [20.00, 44.17, 59.17], [20.00, 35.83, 56.67]]
    zlr_pts = [[70.00, 65.83, 67.50], [65.83, 65.00, 70.83], [43.33, 57.50, 63.33], [35.00, 52.50, 64.17]]
    stg_pts = [[65.00, 65.83, 80.00], [66.67, 71.67, 75.83], [47.50, 42.50, 60.83], [43.33, 41.67, 56.67]]

    axD.bar(xd - wd, sim_m, width=wd * 0.90, yerr=sim_s, capsize=2.0,
            error_kw={"elinewidth": 0.8, "ecolor": "#7C2D12"},
            color=C_VERMILION, alpha=0.82, edgecolor="white", lw=0.4, label="Sim. $r=8$ LoRA", zorder=3)
    axD.bar(xd,      zlr_m, width=wd * 0.90, yerr=zlr_s, capsize=2.0,
            error_kw={"elinewidth": 0.8, "ecolor": "#064E3B"},
            color=C_TEAL, alpha=0.85, edgecolor="white", lw=0.4, label="4-Tap Zero-LoRA", zorder=3)
    axD.bar(xd + wd, stg_m, width=wd * 0.90, yerr=stg_s, capsize=2.0,
            error_kw={"elinewidth": 0.8, "ecolor": "#3B0764"},
            color=C_PURPLE, alpha=0.88, edgecolor="white", lw=0.4, label="Staged $r=8$ LoRA", zorder=3)

    jitter = np.array([-0.045, 0.0, 0.045])
    for i in range(4):
        axD.scatter(xd[i] - wd + jitter, sim_pts[i], s=11, color="#FFFFFF", edgecolor="#7C2D12", lw=0.75, zorder=5)
        axD.scatter(xd[i]      + jitter, zlr_pts[i], s=11, color="#FFFFFF", edgecolor="#064E3B", lw=0.75, zorder=5)
        axD.scatter(xd[i] + wd + jitter, stg_pts[i], s=11, color="#FFFFFF", edgecolor="#3B0764", lw=0.75, zorder=5)

    axD.annotate("1 seed\n$g_{\\mathrm{dec}}=0$", xy=(0 - wd - 0.045, 16.67), xytext=(0.42, 10.5),
                 fontsize=6.0, fontweight="bold", color="#9A3412", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#9A3412", lw=0.75))

    axD.set_xticks(xd)
    axD.set_xticklabels(horizons, fontsize=6.9)
    axD.set_ylim(0, 106)
    axD.set_yticks([0, 25, 50, 75, 100])
    axD.set_ylabel("35B MoE Free-Gen (% $\\pm$ SD)")
    axD.set_title("(d) 35B MoE Stage-2 Stabilization (3 Seeds)", pad=5)
    axD.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), ncol=1, handletextpad=0.35, fontsize=6.2)

    save_both(fig, "fig4_real_live_staged")


if __name__ == "__main__":
    setup_rc()
    make_fig2_pareto_ood()
    make_fig3_scaling_capacity()
    make_fig4_real_live_staged()
