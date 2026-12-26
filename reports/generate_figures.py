"""Generate publication-grade vector SVGs for the DZ-Mem TMLR manuscript.

All figures are sized directly to the 6.66-inch Typst text width (US Letter minus
0.92 in left/right margins) with native 7.5-9.0 pt typography (STIXGeneral),
Okabe-Ito colorblind-safe semantics, true log-scale axes, explicit 3-seed +/- 1 SD
uncertainty bars/bands, and verified numbers from logs/phase*.json.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT_DIR = Path("/Users/hxyulin/dev/projects/autoresearch-lab/reports")

# Okabe-Ito / Tol colorblind-safe semantic palette (consistent across all figures)
C_BLUE = "#0072B2"      # DZ-Mem Stage-1 Probe (Write DZ)
C_SKY = "#56B4E9"       # Gemma-4 / Secondary DZ-Mem arm
C_TEAL = "#009E73"      # DZ-Mem Stage-2 Free-Gen (Zero-LoRA)
C_PURPLE = "#6A3D9A"    # 35B MoE / Staged LoRA / 4x128d Workspace
C_VERMILION = "#D55E00" # Continuous Sigmoid / Static XAttn / Failure baseline
C_AMBER = "#E69F00"     # Text-Pinning baseline
C_SLATE = "#64748B"     # Rolling /compact / Unmodified Base bar
C_CHARCOAL = "#1E293B"  # Raw Long-Context baseline
C_GRID = "#E2E8F0"
C_SPINE = "#334155"


def setup_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "path",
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
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


# ==============================================================================
# FIGURE 2: Latency-Compliance Pareto Frontier + Cross-Family OOD Non-Regression
# ==============================================================================
def make_fig2_pareto_ood():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.66, 3.00),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.28},
    )

    # --- Panel (a): Single-GPU Latency (log10 TTFT) vs Compliance Pareto ---
    clean_ax(ax1, grid_axis="both")
    ax1.set_xscale("log")
    ax1.set_xlim(6.5, 420000)
    ax1.set_ylim(0, 112)

    # Shaded interactive + high-compliance target zone
    ax1.axvspan(6.5, 55, ymin=68/112, ymax=1.0, facecolor="#ECFDF5", edgecolor="none", alpha=0.85, zorder=0)
    ax1.text(7.5, 108.5, "Interactive + High Compliance", fontsize=6.5,
             color="#065F46", fontweight="bold", va="top")

    # 1. Native Raw Long-Context (circles, charcoal) - carefully separated offsets
    raw_pts = [
        (5300,   100.0, "35B 124k", (-2, 8), "center"),
        (74400,  100.0, "35B 511k", (-4, -10), "center"),
        (180300, 100.0, "35B 943k", (2, 8), "right"),
        (16400,  91.7,  "7B 64k",   (-6, 1), "right"),
        (22300,  85.7,  "4B 64k",   (-6, -5), "right"),
        (56583,  75.0,  "7B 128k",  (0, -10), "center"),
    ]
    for x, y, lbl, off, ha in raw_pts:
        ax1.scatter(x, y, s=25, color=C_CHARCOAL, marker="o", zorder=4, edgecolors="white", linewidths=0.5)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=6.1, color="#1E293B", ha=ha, va="center")

    # 2. Rolling /compact Baselines (downward triangles, vermilion)
    cmp_pts = [
        (19.4,  32.1, "4B /cmp", (5, 2), "left"),
        (27.1,  26.8, "7B /cmp (16C)", (5, -2), "left"),
        (32.2,  44.0, "35B 128t /cmp", (5, 0), "left"),
        (309,   71.4, "Muse-30B /cmp\n(19% ovr)", (6, -3), "left"),
        (354,   39.3, "95B /cmp", (5, -1), "left"),
    ]
    for x, y, lbl, off, ha in cmp_pts:
        ax1.scatter(x, y, s=28, color=C_VERMILION, marker="v", zorder=4, edgecolors="white", linewidths=0.5)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=6.0, color="#9A3412", ha=ha, va="center")

    # 3. COMPINT Live Text-Pinning (diamond, amber)
    ax1.scatter(1067, 97.2, s=32, color=C_AMBER, marker="D", zorder=4, edgecolors="#78350F", linewidths=0.6)
    ax1.annotate("COMPINT [1]\n(1.1 s/cmp)", (1067, 97.2), xytext=(-5, -13), textcoords="offset points",
                 fontsize=6.0, color="#92400E", ha="right", va="center")

    # 4. DZ-Mem Zero-LoRA (stars, teal/blue/purple with +/- 1 SD error bars)
    dz_pts = [
        (11.1, 87.2, 0.0,  C_TEAL,   "4B (16C)",       (6, 2), "left"),
        (13.2, 76.4, 3.0,  C_TEAL,   "7B (1,024C)",    (6, 7), "left"),
        (14.1, 75.7, 5.9,  C_BLUE,   "G4 (1,024C)",    (6, -7), "left"),
        (20.6, 54.7, 10.3, C_PURPLE, "35B (512C)*",    (6, 2), "left"),
    ]
    for x, y, sd, col, lbl, off, ha in dz_pts:
        if sd > 0:
            ax1.errorbar(x, y, yerr=sd, fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=4)
        ax1.scatter(x, y, s=46, color=col, marker="*", zorder=5, edgecolors="white", linewidths=0.4)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                     fontsize=6.2, fontweight="bold", color=col, ha=ha, va="center")

    ax1.set_xticks([10, 100, 1000, 10000, 100000])
    ax1.set_xticklabels(["10 ms", "100 ms", "1 s", "10 s", "100 s"])
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Single-GPU Time-to-First-Token (log scale)")
    ax1.set_ylabel("Policy Compliance (%)")
    ax1.set_title("(a) Latency vs. Compliance Pareto (32 GB GPU)", pad=6)

    leg1 = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_TEAL, markersize=8, label="DZ-Mem (512 B)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CHARCOAL, markersize=5.2, label="Raw Long-Ctx"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor=C_VERMILION, markersize=5.2, label="Rolling /compact"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_AMBER, markersize=4.6, label="Text-Pinning"),
    ]
    ax1.legend(handles=leg1, loc="lower right", ncol=2, columnspacing=0.75, handletextpad=0.3, borderaxespad=0.3, fontsize=6.3)

    # --- Panel (b): Cross-Family OOD Non-Regression (Grouped Bar Chart) ---
    clean_ax(ax2, grid_axis="y")
    labels = [
        "GSM\n(7B)", "MMLU\n(7B)", "ARC-C\n(7B)",
        "MMLU\n(G4)", "ARC-C\n(G4)",
        "MMLU\n(35B)", "ARC-C\n(35B)",
    ]
    base_vals = [66.9, 67.6, 87.7, 47.4, 64.8, 77.4, 94.6]
    stat_vals = [0.8, 23.2, 24.1, 28.6, 29.4, np.nan, np.nan]
    dz_vals   = [67.6, 68.2, 89.3, 47.4, 64.8, 77.0, 94.4]
    agrees    = ["", "93%", "98%", "100%", "100%", "98%", "99.5%"]

    x = np.array([0.0, 1.0, 2.0, 3.25, 4.25, 5.5, 6.5])
    w = 0.27

    ax2.bar(x - w, base_vals, width=w, color=C_SLATE, edgecolor="white", linewidth=0.4, label="Unmodified Base", zorder=3)
    stat_mask = ~np.isnan(stat_vals)
    ax2.bar(x[stat_mask], np.array(stat_vals)[stat_mask], width=w, color=C_VERMILION,
            hatch="///", edgecolor="white", linewidth=0.4, label="Static XAttn (No Gate)", zorder=3)
    ax2.bar(x + w, dz_vals, width=w, color=C_TEAL, edgecolor="white", linewidth=0.4, label="DZ-Mem (Ours)", zorder=3)

    ax2.axvline(2.62, color="#CBD5E1", linewidth=0.7, linestyle=":")
    ax2.axvline(4.88, color="#CBD5E1", linewidth=0.7, linestyle=":")

    ax2.text(x[0], 3.2, "0.8", ha="center", va="bottom", fontsize=6.0, color="#9A3412", fontweight="bold")
    for xi, dz, ag in zip(x, dz_vals, agrees):
        if ag:
            ax2.text(xi + w, dz + 2.0, ag, ha="center", va="bottom", fontsize=5.8,
                     color="#065F46", fontweight="bold")

    ax2.text(1.0, 113.5, "Qwen2.5-7B-1M", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1E293B")
    ax2.text(3.75, 113.5, "Gemma-4-E2B", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1E293B")
    ax2.text(6.0, 113.5, "Qwen4-35B", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1E293B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.5)
    ax2.set_ylim(0, 117)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("OOD Benchmark Accuracy (%)")
    ax2.set_title("(b) Cross-Family OOD Parity (Active 512C Mem.)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.47, -0.22), ncol=3,
               columnspacing=0.65, handletextpad=0.3, fontsize=6.4)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.22)
    out = OUT_DIR / "fig2_pareto_ood.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    print("Wrote", out)


# ==============================================================================
# FIGURE 3: True log2 Horizon Extrapolation (3-Seed +/- SD) + Capacity Pareto
# ==============================================================================
def make_fig3_scaling_capacity():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.66, 3.05),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.27},
    )

    # --- Panel (a): True log2 X-Axis 3-Seed Extrapolation to 1,024C ---
    clean_ax(ax1, grid_axis="y")
    ax1.set_xscale("log", base=2)

    h4 = np.array([4, 16, 512, 1024])
    h6 = np.array([4, 16, 64, 256, 512, 1024])

    q7_p_m = np.array([94.72, 94.31, 93.57, 93.29])
    q7_p_s = np.array([2.92, 2.06, 2.87, 2.89])
    ax1.fill_between(h4, q7_p_m - q7_p_s, q7_p_m + q7_p_s, color=C_BLUE, alpha=0.13, linewidth=0)
    ax1.plot(h4, q7_p_m, color=C_BLUE, lw=1.9, marker="o", ms=4.0, label="Qwen2.5-7B Probe", zorder=5)

    g4_p_m = np.array([97.50, 97.92, 88.89, 89.81])
    g4_p_s = np.array([2.21, 1.82, 5.24, 6.67])
    ax1.fill_between(h4, g4_p_m - g4_p_s, g4_p_m + g4_p_s, color=C_SKY, alpha=0.14, linewidth=0)
    ax1.plot(h4, g4_p_m, color=C_SKY, lw=1.7, ls="--", marker="s", ms=3.8, label="Gemma-4-E2B Probe", zorder=4)

    q7_f_m = np.array([78.00, 80.44, 76.44, 76.39])
    q7_f_s = np.array([7.69, 3.36, 1.39, 3.02])
    ax1.fill_between(h4, q7_f_m - q7_f_s, q7_f_m + q7_f_s, color=C_TEAL, alpha=0.13, linewidth=0)
    ax1.plot(h4, q7_f_m, color=C_TEAL, lw=1.9, marker="^", ms=4.2, label="Qwen2.5-7B Free-Gen", zorder=5)

    q35_p_m = np.array([99.72, 99.31, 92.01, 85.07, 81.25, 72.91])
    q35_p_s = np.array([0.48, 0.64, 5.22, 5.14, 8.02, 9.39])
    ax1.fill_between(h6, q35_p_m - q35_p_s, q35_p_m + q35_p_s, color=C_PURPLE, alpha=0.12, linewidth=0)
    ax1.plot(h6, q35_p_m, color=C_PURPLE, lw=1.7, marker="D", ms=3.5, label="Qwen4-35B MoE Probe", zorder=4)

    sig_m = np.array([99.72, 98.89, 58.16, 30.03, 25.69, 25.23])
    sig_s = np.array([0.48, 0.64, 3.18, 2.17, 1.97, 6.95])
    ax1.fill_between(h6, sig_m - sig_s, sig_m + sig_s, color=C_VERMILION, alpha=0.13, linewidth=0)
    ax1.plot(h6, sig_m, color=C_VERMILION, lw=1.8, ls=":", marker="v", ms=3.8, label="Sigmoid ($\\tau_w=0$, 35B)", zorder=4)

    ax1.errorbar(1024, 19.44, yerr=4.56, fmt="D", color="#9A3412", ms=4.0, elinewidth=0.9, capsize=2.0, zorder=5)
    ax1.scatter(16, 19.4, s=26, color=C_SLATE, marker="X", zorder=5)
    ax1.annotate("7B /compact (19.4%)", (16, 19.4), xytext=(6, -2), textcoords="offset points",
                 fontsize=6.3, color="#475569", va="center")

    ax1.axhline(25, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    ax1.text(4.2, 26.8, "25% chance", fontsize=6.1, color="#64748B")

    ax1.annotate("93.3%", (1024, 93.29), xytext=(5, 2.5), textcoords="offset points",
                 fontsize=6.7, fontweight="bold", color=C_BLUE, va="center")
    ax1.annotate("89.8%", (1024, 89.81), xytext=(5, -4.5), textcoords="offset points",
                 fontsize=6.5, fontweight="bold", color=C_SKY, va="center")
    ax1.annotate("76.4%", (1024, 76.39), xytext=(5, 2.5), textcoords="offset points",
                 fontsize=6.7, fontweight="bold", color=C_TEAL, va="center")
    ax1.annotate("72.9%", (1024, 72.91), xytext=(5, -5.0), textcoords="offset points",
                 fontsize=6.5, fontweight="bold", color=C_PURPLE, va="center")
    ax1.annotate("25.2% (35B)", (1024, 25.23), xytext=(5, 3.0), textcoords="offset points",
                 fontsize=6.2, fontweight="bold", color=C_VERMILION, va="center")
    ax1.annotate("19.4% (7B)", (1024, 19.44), xytext=(5, -4.5), textcoords="offset points",
                 fontsize=6.2, fontweight="bold", color="#9A3412", va="center")

    ax1.set_xlim(3.3, 4800)
    ax1.set_ylim(0, 106)
    ax1.set_xticks([4, 16, 64, 256, 1024])
    ax1.set_xticklabels(["4C\n(~8k)", "16C\n(~28k)", "64C\n(~118k)", "256C\n(~463k)", "1,024C\n(~1.85M)"], fontsize=6.7)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Compactions (Est. Session Tokens, $\\log_2$)")
    ax1.set_ylabel("3-Seed Compliance (% $\\pm$ SD)")
    ax1.set_title("(a) Extrapolation to 1,024 Compactions", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.27), ncol=2,
               columnspacing=0.9, handletextpad=0.4, fontsize=6.5)

    # --- Panel (b): Multi-Rule Recall vs. State Bandwidth (Qwen3-4B, 4C, Seed 42) ---
    clean_ax(ax2, grid_axis="y")
    sizes = np.arange(5)
    n4  = [47.9, 65.4, 70.2, 57.0, 72.4]
    n8  = [59.0, 39.1, 74.8, 68.6, 63.0]
    n12 = [59.4, 61.5, 70.2, 64.3, 53.1]

    ax2.axvspan(1.68, 2.32, facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.8, zorder=0)
    ax2.text(2.0, 91.5, "Pareto Opt.\n(1 KB)", ha="center", va="top",
             fontsize=6.6, fontweight="bold", color="#065F46")

    ax2.plot(sizes, n4,  color=C_BLUE,   lw=1.7, marker="o", ms=5.0, markeredgecolor="white", markeredgewidth=0.6, label="$N = 4$ policies", zorder=4)
    ax2.plot(sizes, n8,  color=C_TEAL,   lw=2.0, marker="s", ms=5.2, markeredgecolor="white", markeredgewidth=0.6, label="$N = 8$ (95.5% decoy res.)", zorder=5)
    ax2.plot(sizes, n12, color=C_PURPLE, lw=1.7, marker="^", ms=5.4, markeredgecolor="white", markeredgewidth=0.6, label="$N = 12$ (85 B/rule @ 1 KB)", zorder=4)

    ax2.annotate("74.8%", (2, 74.8), xytext=(0, 5.5), textcoords="offset points",
                 ha="center", fontsize=6.7, fontweight="bold", color="#065F46")
    ax2.annotate("70.2%\n(N=4, 12)", (2, 70.2), xytext=(0, -17), textcoords="offset points",
                 ha="center", fontsize=6.2, fontweight="bold", color=C_PURPLE,
                 bbox=dict(boxstyle="round,pad=0.12", fc="#ECFDF5", ec="none", alpha=0.92))
    ax2.annotate("72.4%", (4, 72.4), xytext=(0, 5.5), textcoords="offset points",
                 ha="center", fontsize=6.4, color=C_BLUE, fontweight="bold")
    ax2.annotate("53.1%", (4, 53.1), xytext=(0, -10.5), textcoords="offset points",
                 ha="center", fontsize=6.4, color=C_PURPLE, fontweight="bold")

    ax2.set_xticks(sizes)
    ax2.set_xticklabels(["256 B\n(128d)", "512 B\n(256d)", "1 KB\n(512d)", "2 KB\n(1024d)", "4 KB\n(2048d)"], fontsize=6.7)
    ax2.set_ylim(25, 94)
    ax2.set_yticks([30, 45, 60, 75, 90])
    ax2.set_xlabel("Persistent State Size (Dimensions)")
    ax2.set_ylabel("4C Multi-Rule Recall (%)")
    ax2.set_title("(b) State-Bandwidth Pareto (Qwen3-4B, 1-Seed)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1,
               handletextpad=0.4, fontsize=6.5)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.31)
    out = OUT_DIR / "fig3_scaling_capacity.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    print("Wrote", out)


# ==============================================================================
# FIGURE 4: Spacious 2x2 Real Logs, Live Agent, Write-Gate Audit & 35B MoE LoRA
# ==============================================================================
def make_fig4_real_live_staged():
    fig = plt.figure(figsize=(6.66, 5.55))

    # Explicit axes positioning gives Panel (c) extra left margin for horizontal labels
    # and generous vertical whitespace between Row 1 legends and Row 2 titles.
    axA = fig.add_axes([0.085, 0.615, 0.395, 0.325])
    axB = fig.add_axes([0.575, 0.615, 0.405, 0.325])
    axC = fig.add_axes([0.155, 0.095, 0.325, 0.315])
    axD = fig.add_axes([0.575, 0.095, 0.405, 0.315])

    # --- Panel (a): Real Coding-Agent Logs (512C) & SWE Prose (256C), 3-Seed +/- SD ---
    clean_ax(axA, grid_axis="y")
    groups = np.array([0.0, 1.32])
    w = 0.20

    sig_m   = [22.40, 30.00]; sig_s   = [1.57, 5.77]
    zs_m    = [66.49, 54.89]; zs_s    = [11.23, 2.69]
    sfix_m  = [86.28, 75.55]; sfix_s  = [3.14, 5.67]
    js1_m   = [96.53, 82.22]; js1_s   = [2.67, 7.00]
    js2_m   = [76.89, 63.33]; js2_s   = [3.67, 5.34]

    series_a = [
        (sig_m,  sig_s,  C_SLATE,   "Sigmoid ($\\tau_w=0$)", -2*w),
        (zs_m,   zs_s,   C_SKY,     "0-Shot DZ", -w),
        (sfix_m, sfix_s, "#2B8CBE", "Single Fix (+Cal/+Para)", 0.0),
        (js1_m,  js1_s,  C_BLUE,    "Joint Cal.+Para. S1", +w),
        (js2_m,  js2_s,  C_TEAL,    "Joint S2 Free-Gen", +2*w),
    ]
    for m, s, col, lbl, dx in series_a:
        axA.bar(groups + dx, m, width=w * 0.90, yerr=s, capsize=2.0,
                error_kw={"elinewidth": 0.85, "ecolor": "#1E293B"},
                color=col, edgecolor="white", linewidth=0.4, label=lbl, zorder=3)

    for i, (m1, s1, m2, s2) in enumerate(zip(js1_m, js1_s, js2_m, js2_s)):
        axA.text(groups[i] + w,   m1 + s1 + 1.8, f"{m1:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_BLUE)
        axA.text(groups[i] + 2*w, m2 + s2 + 1.8, f"{m2:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#065F46")

    axA.axhline(25, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    axA.text(-0.56, 26.8, "25%", fontsize=6.0, color="#64748B", ha="left")
    axA.set_xlim(-0.62, 1.92)
    axA.set_xticks(groups)
    axA.set_xticklabels(["512C Real Logs\n(15 unseen sessions)", "SWE 256C Prose\n(Unseen PR/RFC/Slack)"], fontsize=6.9)
    axA.set_ylim(0, 114)
    axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_ylabel("3-Seed Compliance (% $\\pm$ SD)")
    axA.set_title("(a) Real Logs & SWE Prose Calibration", pad=5)
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
               columnspacing=0.75, handletextpad=0.32, fontsize=6.2)

    # --- Panel (b): Live Closed-Loop Coding Agent @ 16 Live Compactions ---
    clean_ax(axB, grid_axis="y")
    cats = ["All", "Ret.", "Ovr.", "Ovr3", "F-Trap", "Decoy"]
    xb = np.arange(len(cats))
    wb = 0.25

    roll_only = [59.72, 66.67, 16.67, 41.67, 91.67, 75.00]
    roll_dz   = [75.00, 79.17, 75.00, 66.67, 100.0, 50.00]
    zero_dz   = [68.06, 62.50, 91.67, 66.67, 91.67, 33.33]

    axB.bar(xb - wb, roll_only, width=wb * 0.92, color=C_SLATE, edgecolor="white", lw=0.4, label="Rolling /compact Only", zorder=3)
    axB.bar(xb,      roll_dz,   width=wb * 0.92, color=C_TEAL,  edgecolor="white", lw=0.4, label="Rolling + DZ-Mem", zorder=3)
    axB.bar(xb + wb, zero_dz,   width=wb * 0.92, color=C_SKY,   edgecolor="white", lw=0.4, label="0-Hist + DZ-Mem", zorder=3)

    axB.annotate("+58.3", xy=(2.0, 75.5), xytext=(1.75, 97.5), ha="center",
                 fontsize=6.4, fontweight="bold", color="#065F46",
                 arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.75))
    axB.annotate("100%", xy=(4, 100.0), xytext=(4, 102.5), ha="center",
                 fontsize=6.3, fontweight="bold", color="#065F46")
    axB.annotate("trade-off", xy=(5, 50.0), xytext=(5.02, 84.0), ha="center",
                 fontsize=6.0, style="italic", color="#9A3412",
                 arrowprops=dict(arrowstyle="->", color="#9A3412", lw=0.75))

    axB.set_xticks(xb)
    axB.set_xticklabels(cats, fontsize=6.9)
    axB.set_ylim(0, 114)
    axB.set_yticks([0, 25, 50, 75, 100])
    axB.set_ylabel("Live Tool Compliance (%)")
    axB.set_title("(b) Live Closed-Loop Agent (16C, 72 Tasks)", pad=5)
    axB.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2,
               columnspacing=0.8, handletextpad=0.35, fontsize=6.3)

    # --- Panel (c): Online Closed-Loop Write-Gate Audit (Log10 Scale!) ---
    clean_ax(axC, grid_axis="x")
    axC.set_xscale("log")
    gate_labels = [
        "Live /compact (8C)",
        "Live /compact (16C)",
        "Live Asst. Replies",
        "Real Log: Asst.",
        "Real Log: User",
        "Real Log: Tool",
    ]
    gate_vals = [0.19608, 0.19063, 0.00131, 0.00101, 0.00096, 0.00068]
    gate_cols = [C_VERMILION, C_VERMILION, C_TEAL, C_BLUE, C_BLUE, C_BLUE]
    yc = np.arange(len(gate_labels))[::-1]

    axC.barh(yc, gate_vals, height=0.58, color=gate_cols, edgecolor="white", lw=0.4, zorder=3)
    axC.axvline(0.05, color="#9A3412", lw=0.95, ls="--", zorder=4)
    axC.text(0.043, 0.25, "$\\tau_w = 0.05$", ha="right", va="bottom", fontsize=6.5, fontweight="bold", color="#9A3412")

    for yi, v, col in zip(yc, gate_vals, gate_cols):
        txt = f"{v:.3f}" if v >= 0.01 else f"{v:.2e}"
        axC.text(v * 1.18, yi, txt, va="center", ha="left", fontsize=6.3, fontweight="bold",
                 color="#9A3412" if col == C_VERMILION else "#1E293B")

    axC.set_xlim(2.5e-4, 1.45)
    axC.set_yticks(yc)
    axC.set_yticklabels(gate_labels, fontsize=6.6)
    axC.set_xlabel("Mean Write Gate $\\overline{z}$ (log scale)")
    axC.set_title("(c) Write-Gate Audit (~150$\\times$ Gap)", pad=5)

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
                 fontsize=6.1, fontweight="bold", color="#9A3412", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#9A3412", lw=0.75))

    axD.set_xticks(xd)
    axD.set_xticklabels(horizons, fontsize=7.0)
    axD.set_ylim(0, 105)
    axD.set_yticks([0, 25, 50, 75, 100])
    axD.set_ylabel("35B MoE Free-Gen (% $\\pm$ SD)")
    axD.set_title("(d) 35B MoE Stage-2 Stabilization (3 Seeds)", pad=5)
    axD.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), ncol=1, handletextpad=0.35, fontsize=6.4)

    out = OUT_DIR / "fig4_real_live_staged.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    setup_rc()
    make_fig2_pareto_ood()
    make_fig3_scaling_capacity()
    make_fig4_real_live_staged()
