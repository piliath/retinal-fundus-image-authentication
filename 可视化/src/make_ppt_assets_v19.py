"""
Generate v19 refined Chapter 4 charts:
  1. p49_aa_pareto.png:     Remove '高准高效区间' -> '高准确率、低耗时区域'
  2. p51_knn_clean.png:     Clean single-axis KNN threshold vs FIRE matching latency (ms), NO dual-axis, NO floating green box!
  3. p52_cascade_clean.png: Visually spotlight Top-15 on BOTH Accuracy (%) and Latency (ms) subplots!
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_RES = PROJECT_DIR / "module5" / "results"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

sys.path.insert(0, str(PROJECT_DIR / "src"))
from make_ppt_assets_33 import draw_top_rounded_bar

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

C_INK    = "#181C24"
C_BODY   = "#3E4756"
C_MUTED  = "#6D7787"
C_BLUE   = "#1E4E8C"
C_ORANGE = "#D16A47"
C_GREEN  = "#2B8A56"
C_VIOLET = "#6B4C9A"
C_TEAL   = "#0E8A91"
C_RED    = "#C62828"


def make_p49_pareto_v19():
    fig, ax = plt.subplots(figsize=(10.6, 4.15), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.add_patch(Rectangle((0.15, 85.0), 59.85, 22.0, facecolor="#EFF8F2", edgecolor="none", alpha=0.80, zorder=0))
    ax.text(0.19, 104.0, "高准确率、低耗时区域", fontsize=9.0, fontweight="bold", color=C_GREEN, va="top", zorder=1)

    pts = [
        (0.35,  87.8, "2.1 HOG\n(0.35 ms · 87.8%)",                     C_BLUE,    1.22, -4.2, "left"),
        (0.42,  65.9, "2.2 ResNet50\n(0.42 ms · 65.9%)",                C_ORANGE,  1.25,  0.0, "left"),
        (45.2, 100.0, "3.3 SuperRetina (knn=0.80)\n(45.2 ms · 100.0%)", C_VIOLET,  0.72, -8.4, "right"),
        (91.3,  97.6, "3.2 血管结构\n(91.3 ms · 97.6%)",                 C_GREEN,   1.00, -8.8, "center"),
        (143.2,100.0, "3.3 SuperRetina (原版 0.90)\n(143.2 ms · 100.0%)", "#9678C4", 1.15, -6.5, "left"),
    ]

    ax.plot([0.35, 45.2, 143.2], [87.8, 100.0, 100.0], ls=":", lw=1.8, color="#4A5568", zorder=2)
    ax.annotate("", xy=(51.0, 102.0), xytext=(132.0, 102.0),
                arrowprops=dict(arrowstyle="-|>", color=C_VIOLET, lw=1.6, mutation_scale=12), zorder=4)
    ax.text(81.0, 103.0, "knn 提速 3.2×", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_VIOLET)

    for lat, acc, lbl, col, xm, dy, ha in pts:
        ax.scatter([lat], [acc], s=95, color=col, edgecolor="white", lw=1.6, zorder=5)
        ax.text(lat * xm, acc + dy, lbl, ha=ha, va="center", fontsize=8.9, fontweight="bold", color=col, linespacing=1.25, zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.15, 420.0); ax.set_ylim(58, 107)
    ax.set_xticks([0.2, 0.5, 1, 5, 10, 50, 100, 200])
    ax.set_xticklabels(["0.2 ms", "0.5 ms", "1 ms", "5 ms", "10 ms", "50 ms", "100 ms", "200 ms"], fontsize=9.4, color=C_INK)
    ax.set_yticks([60, 70, 80, 90, 100]); ax.tick_params(axis="y", labelsize=9.6, colors=C_MUTED)
    ax.set_xlabel("FIRE 1:81 匹配耗时（对数刻度）", fontsize=10.0, color=C_BODY, labelpad=6)
    ax.set_ylabel("FIRE Top-1 准确率 (%)", fontsize=10.2, color=C_BODY)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(True, which="major", axis="y", ls="--", alpha=0.35, color="#B8C2CE", zorder=0)
    ax.grid(True, which="major", axis="x", ls=":", alpha=0.25, color="#CFD6DF", zorder=0)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE,   ms=8, label="2.1 传统全局 (HOG)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, ms=8, label="2.2 深度全局 (ResNet50)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN,  ms=8, label="3.2 血管结构关键点"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VIOLET, ms=8, label="3.3 SuperRetina"),
        Line2D([0], [0], ls=":", color="#4A5568", lw=1.8, label="Pareto 前沿"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=5, fontsize=9.0, handletextpad=0.45, columnspacing=1.35)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(ASSETS_DIR / "p49_aa_pareto.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v19] p49_aa_pareto.png")


def make_p51_knn_clean():
    """Minimalist single-axis KNN threshold vs FIRE full-gallery matching latency (ms). ZERO dual-axis, ZERO boxes!"""
    exp2 = json.load((M5_RES / "exp2_sensitivity_threshold.json").open(encoding="utf-8"))
    rows = exp2["knn_sweep"]
    knns = [r["knn_thresh"] for r in rows]
    f_ms = [r["f_sec"] / 41.0 * 1000.0 for r in rows]
    f_imp = [int(r["f_imp_max"]) for r in rows]

    fig, ax = plt.subplots(figsize=(5.68, 2.74), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.plot(knns, f_ms, color=C_BLUE, lw=2.4, marker="o", ms=5.8, zorder=3)
    # Highlight recommended knn = 0.80 with crisp green dot & clean vertical dashed line
    i80 = knns.index(0.80)
    i90 = knns.index(0.90)
    ax.axvline(0.80, color=C_GREEN, ls="--", lw=1.5, zorder=2)
    ax.scatter([0.80], [f_ms[i80]], s=82, color=C_GREEN, edgecolor="white", lw=1.6, zorder=5)
    ax.scatter([0.90], [f_ms[i90]], s=68, color=C_RED, edgecolor="white", lw=1.4, zorder=4)

    ax.text(0.792, 225, f"推荐 knn = 0.80\n耗时 {f_ms[i80]:.0f} ms（约提速 3 倍）\n陌生人上限 {f_imp[i90]} → {f_imp[i80]} 点",
            fontsize=8.3, fontweight="bold", color=C_GREEN, ha="right", va="center", linespacing=1.42)
    ax.text(0.892, f_ms[i90] + 16, f"默认 0.90\n({f_ms[i90]:.0f} ms)", fontsize=8.0, color=C_RED, ha="right", va="bottom")

    ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.92])
    ax.set_xticklabels(["0.70", "0.75", "0.80", "0.85", "0.90", "0.92"], fontsize=8.5, color=C_INK)
    ax.set_xlabel("KNN 比例阈值（各档位 FIRE Top-1 均为 100.0%）", fontsize=8.8, color=C_BODY, labelpad=4)
    ax.set_ylabel("单图匹配耗时 (ms)", fontsize=9.0, color=C_BODY)
    ax.set_xlim(0.688, 0.935); ax.set_ylim(0, 375); ax.set_yticks([0, 100, 200, 300])
    ax.tick_params(axis="y", labelsize=8.6, colors=C_MUTED)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p51_knn_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v19] p51_knn_clean.png")


def make_p52_cascade_spotlight():
    """Spotlight Top-15 strongly on BOTH FIRE Accuracy (%) and Latency (ms) subplots!"""
    exp9 = json.load((M5_RES / "exp9_hog_cascade.json").open(encoding="utf-8"))
    curve = exp9["FIRE_Clean"]["curve"]
    pick_ks = [1, 5, 10, 15, 81]
    sel = [next(c for c in curve if c["K"] == k) for k in pick_ks]

    labels = ["仅 HOG", "Top-5", "Top-10", "Top-15", "全库"]
    accs = [c["cascade_top1"] * 100 for c in sel]
    lats = [exp9["FIRE_Clean"]["s1_ms_per_q"] if c["K"] == 1 else c["ms_knn80"] for c in sel]

    # Mute all non-Top-15 bars so Top-15 pops immediately!
    cols = ["#B8C4D4", "#B8C4D4", "#B8C4D4", C_TEAL, "#B8A8D0"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 4.30), dpi=300)
    fig.patch.set_facecolor("white")
    xs = np.arange(len(sel), dtype=float)
    bw = 0.58

    # Left: Accuracy (%) with Top-15 spotlight band + star
    ax1.set_facecolor("white")
    ax1.set_title("FIRE Top-1 准确率（%）", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax1.axvspan(3 - 0.44, 3 + 0.44, color="#E8F6F6", alpha=0.95, zorder=0)
    for i, (a, col) in enumerate(zip(accs, cols)):
        draw_top_rounded_bar(ax1, xs[i], a, bw, col, rx=0.075, ry=2.6, zorder=3)
        if i == 3:
            ax1.text(xs[i], a + 1.1, f"★ {a:.1f}%", ha="center", va="bottom",
                     fontsize=9.2, fontweight="bold", color=C_TEAL, zorder=5)
        else:
            ax1.text(xs[i], a + 1.1, f"{a:.1f}%", ha="center", va="bottom",
                     fontsize=8.6, fontweight="bold", color=C_MUTED if i < 3 else C_VIOLET, zorder=5)
    ax1.set_xticks(xs); ax1.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=C_MUTED)
    ax1.get_xticklabels()[3].set_color(C_TEAL)
    ax1.get_xticklabels()[3].set_fontsize(9.6)
    ax1.tick_params(axis="x", length=0, pad=6)
    ax1.set_xlim(-0.58, len(sel) - 1 + 0.58); ax1.set_ylim(75, 105.5); ax1.set_yticks([80, 85, 90, 95, 100])
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CFD6DF"); ax1.spines["bottom"].set_color("#CFD6DF")
    ax1.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax1.tick_params(axis="y", labelsize=9.0, colors=C_MUTED)

    # Right: Latency (ms) with Top-15 spotlight band + star
    ax2.set_facecolor("white")
    ax2.set_title("FIRE 单图匹配耗时（ms）", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    ax2.axvspan(3 - 0.44, 3 + 0.44, color="#E8F6F6", alpha=0.95, zorder=0)
    for i, (ms, col) in enumerate(zip(lats, cols)):
        draw_top_rounded_bar(ax2, xs[i], ms, bw, col, rx=0.075, ry=1.4, zorder=3)
        txt = f"{ms:.2f}" if ms < 1.0 else f"{ms + 1e-6:.1f}"
        if i == 3:
            ax2.text(xs[i], ms + 1.1, f"★ {txt} ms", ha="center", va="bottom",
                     fontsize=9.2, fontweight="bold", color=C_TEAL, zorder=5)
        else:
            ax2.text(xs[i], ms + 1.0, txt, ha="center", va="bottom",
                     fontsize=8.6, fontweight="bold", color=C_MUTED if i < 3 else C_VIOLET, zorder=5)
    ax2.set_xticks(xs); ax2.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=C_MUTED)
    ax2.get_xticklabels()[3].set_color(C_TEAL)
    ax2.get_xticklabels()[3].set_fontsize(9.6)
    ax2.tick_params(axis="x", length=0, pad=6)
    ax2.set_xlim(-0.58, len(sel) - 1 + 0.58); ax2.set_ylim(0, 53); ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CFD6DF"); ax2.spines["bottom"].set_color("#CFD6DF")
    ax2.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax2.tick_params(axis="y", labelsize=9.0, colors=C_MUTED)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(ASSETS_DIR / "p52_cascade_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v19] p52_cascade_clean.png (Top-15 strongly spotlighted!)")


if __name__ == "__main__":
    make_p49_pareto_v19()
    make_p51_knn_clean()
    make_p52_cascade_spotlight()
    print("All v19 charts generated successfully!")
