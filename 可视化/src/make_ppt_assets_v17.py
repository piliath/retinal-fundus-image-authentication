"""
Generate clean, minimalist, zero-AI-clutter visual assets for v17:
  1. Refresh 3.3 charts (remove all '外部未见' labels):
     - p42_rot_decay_clean.png
     - p43_rot_rescue_clean.png
     - p46_aa_4routes.png
  2. Chapter 4 clean charts:
     - p49_aa_pareto.png:         4 standalone routes ONLY (no cascade spoiler!)
     - p51_stage1_recall.png:     Clean 2-line FIRE Stage-1 Recall@K (2.1 HOG vs 2.2 ResNet50)
     - p52_cascade_clean.png:     2 clean single-unit subplots on FIRE (Left: Top-1 %; Right: Latency ms)
     - p53_score_sep_compare.png: Clean dot-strip + IQR separation compare (2.1 HOG overlap vs 3.3 SuperRetina zero-overlap)
     - p54_far_frr_compare.png:   Clean 2-panel FAR/FRR curves (Left: 2.1 HOG X-crossing EER=7.4%; Right: SuperRetina T=35)
"""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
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


def refresh_33_charts():
    """Remove '外部未见' from P43, P45, P46 charts while keeping exact verified data."""
    exp7 = json.load((M5_RES / "exp7_rotation_curve_and_tta.json").open(encoding="utf-8"))
    exp8 = json.load((M5_RES / "exp8_rotation_finetune.json").open(encoding="utf-8"))
    angles = exp7["angles"]
    y_off  = [r["top1"] * 100 for r in exp7["SuperRetina_V3_single"]]
    y_tta5 = [r["top1"] * 100 for r in exp7["SuperRetina_V3_TTA5"]]
    y_ft   = [r["top1"] * 100 for r in exp8["fire_rotation_curve"]]

    # 1. p42_rot_decay_clean.png
    fig, ax = plt.subplots(figsize=(6.0, 2.55), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.axvspan(0, 7, color="#EAF2FB", alpha=0.85, zorder=0)
    ax.axvspan(15, 22, color="#FDECEC", alpha=0.65, zorder=0)
    ax.text(3.5, 16, "台式相机\n< 7°", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax.text(18.5, 16, "临界区间", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)
    ax.plot(angles, y_off, color=C_RED, lw=2.4, marker="o", ms=5.8, zorder=4)
    ax.text(0, 105, "100.0%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK)
    ax.text(15, 105, "100.0%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_INK)
    ax.text(18.8, 78, "87.8%", ha="right", va="center", fontsize=8.2, fontweight="bold", color=C_RED)
    ax.text(26.2, 28, "22.0%", ha="left", va="bottom", fontsize=8.2, fontweight="bold", color=C_RED)
    ax.text(30, 17, "9.8%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_RED)
    ax.text(45, 17, "9.8%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_RED)
    ax.set_xticks(angles)
    ax.set_xticklabels([f"{a}°" for a in angles], fontsize=8.6, color=C_INK)
    ax.set_xlabel("FIRE 查询图旋转角度", fontsize=9.0, color=C_BODY)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=9.0, color=C_BODY)
    ax.set_xlim(-2, 47.5); ax.set_ylim(-2, 118); ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p42_rot_decay_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    # 2. p43_rot_rescue_clean.png
    fig, ax = plt.subplots(figsize=(5.7, 3.35), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.axvspan(0, 7, color="#EAF2FB", alpha=0.80, zorder=0)
    ax.plot(angles, y_tta5, color=C_BLUE, lw=2.0, ls="--", marker="D", ms=4.8, label="TTA-5 对照（5× 耗时）", zorder=3)
    ax.plot(angles, y_off, color=C_RED, lw=2.2, ls="--", marker="o", ms=5.5, label="官方原版单次", zorder=4)
    ax.plot(angles, y_ft, color=C_GREEN, lw=2.6, marker="s", ms=5.8, label="Rot-FT 微调单次（1×）", zorder=5)
    ax.annotate("", xy=(30, 96), xytext=(30, 14), arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=2.0, mutation_scale=14), zorder=6)
    ax.text(31.2, 55, "单次推理\n+90.2%", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_GREEN)
    ax.text(30, 104, "100.0%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_GREEN)
    ax.text(30, 2.5, "9.8%", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_RED)
    ax.text(45, 54, "61.0%", ha="right", va="top", fontsize=8.6, fontweight="bold", color=C_GREEN)
    ax.set_xticks(angles)
    ax.set_xticklabels([f"{a}°" for a in angles], fontsize=8.8, color=C_INK)
    ax.set_xlabel("FIRE 查询图旋转角度", fontsize=9.2, color=C_BODY)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=9.2, color=C_BODY)
    ax.set_xlim(-1.5, 47.0); ax.set_ylim(-5, 114); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.14), fontsize=8.2)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p43_rot_rescue_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    # 3. p46_aa_4routes.png (clean FIRE title, zero '外部未见')
    v_entries = [
        {"rid": "3.2", "label": "3.2 血管结构", "val": 100.0, "col": C_GREEN},
        {"rid": "2.1", "label": "2.1 HOG",      "val": 100.0, "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50", "val": 95.0,  "col": C_ORANGE},
    ]
    f_entries = [
        {"rid": "3.3", "label": "3.3 SuperRetina", "val": 100.0, "col": C_VIOLET},
        {"rid": "3.2", "label": "3.2 血管结构",    "val": 97.6,  "col": C_GREEN},
        {"rid": "2.1", "label": "2.1 HOG",         "val": 87.8,  "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50",    "val": 65.9,  "col": C_ORANGE},
    ]
    bw, xlim_pad, y_max_lim = 0.56, 0.64, 118.0
    span_v = (len(v_entries) - 1) + 2 * xlim_pad
    span_f = (len(f_entries) - 1) + 2 * xlim_pad
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.25), dpi=300, sharey=True,
                                   gridspec_kw={"width_ratios": [span_v, span_f]})
    fig.patch.set_facecolor("white")
    rx = 0.068
    ry = rx * (y_max_lim / span_f) * (5.8 / 3.4)
    for ax, ds_title, entries in [
        (ax1, "Vistel（40 眼 · 纯 RGB 输入）", v_entries),
        (ax2, "FIRE（41 眼 · 纯 RGB 输入）",   f_entries),
    ]:
        ax.set_facecolor("white")
        ax.set_title(ds_title, fontsize=12.4, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DCE2EA"); ax.spines["bottom"].set_color("#C5CDD8"); ax.spines["bottom"].set_linewidth(1.1)
        xs = np.arange(len(entries), dtype=float)
        for i, e in enumerate(entries):
            draw_top_rounded_bar(ax, xs[i], e["val"], bw, e["col"], rx=rx, ry=ry, zorder=3)
            ax.text(xs[i], e["val"] * 0.50, f"{e['val']:.1f}", ha="center", va="center",
                    fontsize=11.8, fontweight="bold", color="white", zorder=4)
            if e["rid"] == "3.3":
                ax.text(xs[i], e["val"] + 2.6, "★ 100%", ha="center", va="bottom",
                        fontsize=10.0, fontweight="bold", color=C_VIOLET, zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels([e["label"] for e in entries], fontsize=10.0, fontweight="bold", color=C_INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-xlim_pad, (len(entries) - 1) + xlim_pad)
        ax.set_ylim(0, y_max_lim); ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.8, colors=C_MUTED)
    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.8, color=C_BODY)
    legend_handles = [
        Patch(facecolor=C_VIOLET, label="3.3 深度关键点 (SuperRetina)"),
        Patch(facecolor=C_GREEN,  label="3.2 血管结构关键点"),
        Patch(facecolor=C_BLUE,   label="2.1 传统全局 (HOG)"),
        Patch(facecolor=C_ORANGE, label="2.2 深度全局 (ResNet50)"),
    ]
    fig.legend(handles=legend_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=4, fontsize=9.6, handlelength=1.15, handleheight=0.9, columnspacing=1.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.4)
    plt.savefig(ASSETS_DIR / "p46_aa_4routes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v17] Refreshed 3.3 charts (p42, p43, p46) cleanly.")


def make_p49_pareto_clean():
    """ONLY the 4 standalone routes on FIRE (ZERO cascade spoiler, ZERO '外部未见')."""
    fig, ax = plt.subplots(figsize=(10.6, 4.15), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.add_patch(Rectangle((0.15, 85.0), 59.85, 22.0, facecolor="#EFF8F2", edgecolor="none", alpha=0.80, zorder=0))
    ax.text(0.19, 104.0, "高准高效区间", fontsize=9.2, fontweight="bold", color=C_GREEN, va="top", zorder=1)

    pts = [
        (0.35,  87.8, "2.1 HOG\n(0.35 ms · 87.8%)",                  C_BLUE,    1.22, -4.2, "left"),
        (0.42,  65.9, "2.2 ResNet50\n(0.42 ms · 65.9%)",             C_ORANGE,  1.25,  0.0, "left"),
        (45.2, 100.0, "3.3 SuperRetina (knn=0.80)\n(45.2 ms · 100.0%)", C_VIOLET, 0.72, -8.4, "right"),
        (91.3,  97.6, "3.2 血管结构\n(91.3 ms · 97.6%)",              C_GREEN,   1.00, -8.8, "center"),
        (143.2,100.0, "3.3 SuperRetina (原版 0.90)\n(143.2 ms · 100.0%)", "#9678C4", 1.15, -6.5, "left"),
    ]

    # Pareto frontier connecting 2.1 HOG -> SuperRetina knn=0.80 -> SuperRetina 0.90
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
    print("  [v17] p49_aa_pareto.png (4 standalone routes only!)")


def make_p51_stage1_recall():
    """Simple, clean 2-line chart comparing Stage-1 FIRE Recall@K: 2.1 HOG vs 2.2 ResNet50."""
    exp6 = json.load((M5_RES / "exp6_unified_cascade.json").open(encoding="utf-8"))
    exp9 = json.load((M5_RES / "exp9_hog_cascade.json").open(encoding="utf-8"))
    ks = [1, 5, 10, 15, 20, 30]
    r_hog = [next(c["stage1_recall"] * 100 for c in exp9["FIRE_Clean"]["curve"] if c["K"] == k) for k in ks]
    r_res = [next(c["stage1_recall_at_K"] * 100 for c in exp6["FIRE_Clean"]["curve"] if c["K"] == k) for k in ks]

    fig, ax = plt.subplots(figsize=(5.65, 2.72), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.plot(ks, r_hog, color=C_BLUE, lw=2.5, marker="o", ms=6.0, label="2.1 HOG 粗排（0.35 ms）", zorder=4)
    ax.plot(ks, r_res, color=C_ORANGE, lw=2.2, ls="--", marker="s", ms=5.5, label="2.2 ResNet50 粗排（0.42 ms）", zorder=3)

    for k, vh, vr in [(1, r_hog[0], r_res[0]), (15, r_hog[3], r_res[3]), (30, r_hog[5], r_res[5])]:
        ax.text(k, vh + 2.2, f"{vh:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_BLUE)
        ax.text(k, vr - 3.2, f"{vr:.1f}%", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_ORANGE)

    ax.set_xticks(ks)
    ax.set_xticklabels([f"Top-{k}" for k in ks], fontsize=8.6, color=C_INK)
    ax.set_ylabel("FIRE 粗排召回率 (%)", fontsize=9.2, color=C_BODY)
    ax.set_xlim(0, 32.5); ax.set_ylim(58, 106); ax.set_yticks([60, 70, 80, 90, 100])
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p51_stage1_recall.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v17] p51_stage1_recall.png")


def make_p52_cascade_clean():
    """Crystal-clear 2-panel chart on FIRE: Left = Top-1 Accuracy (%), Right = Latency (ms). ZERO mixed units!"""
    exp9 = json.load((M5_RES / "exp9_hog_cascade.json").open(encoding="utf-8"))
    curve = exp9["FIRE_Clean"]["curve"]
    pick_ks = [1, 5, 10, 15, 81]
    sel = [next(c for c in curve if c["K"] == k) for k in pick_ks]

    labels = ["仅 HOG", "Top-5", "Top-10", "Top-15", "全库"]
    accs = [c["cascade_top1"] * 100 for c in sel]
    # Note: for K=1 (仅 HOG), latency is pure Stage-1 HOG 0.35 ms (no SuperRetina call needed!)
    lats = [exp9["FIRE_Clean"]["s1_ms_per_q"] if c["K"] == 1 else c["ms_knn80"] for c in sel]
    cols = [C_BLUE, "#6CA8AC", "#6CA8AC", C_TEAL, C_VIOLET]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 4.25), dpi=300)
    fig.patch.set_facecolor("white")
    xs = np.arange(len(sel), dtype=float)
    bw = 0.58

    # Left: Accuracy ONLY (%)
    ax1.set_facecolor("white")
    ax1.set_title("FIRE Top-1 准确率（%）", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    for i, (a, col) in enumerate(zip(accs, cols)):
        draw_top_rounded_bar(ax1, xs[i], a, bw, col, rx=0.075, ry=2.6, zorder=3)
        ax1.text(xs[i], a + 1.4, f"{a:.1f}%", ha="center", va="bottom",
                 fontsize=9.0, fontweight="bold", color=C_TEAL if i == 3 else C_INK, zorder=5)
    ax1.set_xticks(xs); ax1.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=C_INK)
    ax1.tick_params(axis="x", length=0, pad=6)
    ax1.set_xlim(-0.58, len(sel) - 1 + 0.58); ax1.set_ylim(75, 105); ax1.set_yticks([80, 85, 90, 95, 100])
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CFD6DF"); ax1.spines["bottom"].set_color("#CFD6DF")
    ax1.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax1.tick_params(axis="y", labelsize=9.0, colors=C_MUTED)

    # Right: Latency ONLY (ms)
    ax2.set_facecolor("white")
    ax2.set_title("FIRE 单图匹配耗时（ms）", fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
    for i, (ms, col) in enumerate(zip(lats, cols)):
        draw_top_rounded_bar(ax2, xs[i], ms, bw, col, rx=0.075, ry=1.4, zorder=3)
        txt = f"{ms:.2f}" if ms < 1.0 else f"{ms + 1e-6:.1f}"
        ax2.text(xs[i], ms + 1.0, txt, ha="center", va="bottom",
                 fontsize=9.0, fontweight="bold", color=C_TEAL if i == 3 else C_INK, zorder=5)
    ax2.set_xticks(xs); ax2.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=C_INK)
    ax2.tick_params(axis="x", length=0, pad=6)
    ax2.set_xlim(-0.58, len(sel) - 1 + 0.58); ax2.set_ylim(0, 53); ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CFD6DF"); ax2.spines["bottom"].set_color("#CFD6DF")
    ax2.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax2.tick_params(axis="y", labelsize=9.0, colors=C_MUTED)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(ASSETS_DIR / "p52_cascade_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v17] p52_cascade_clean.png (separate Accuracy % and Latency ms!)")


def make_p53_score_sep_compare():
    """
    Ultra-clean 2-panel horizontal strip + IQR distribution on FIRE:
      Left:  2.1 HOG (genuine vs impostor visibly OVERLAP!)
      Right: 3.3 SuperRetina (genuine vs impostor COMPLETELY SEPARATED!)
    ZERO dual y-axes, ZERO floating rounded boxes, ZERO arrow clutter!
    """
    z = np.load(M5_RES / "ch4_fire_score_matrices.npz")
    same = z["same"]
    hog_g, hog_i = z["hog_cos"][same], z["hog_cos"][~same]
    sr_g,  sr_i  = z["sr_inliers"][same], z["sr_inliers"][~same]

    rng = np.random.default_rng(42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.85), dpi=300)
    fig.patch.set_facecolor("white")

    # Helper to draw clean 2-row strip + median/IQR
    def plot_panel(ax, gen, imp, title, xlabel, gen_col, x_lim, shade_range, shade_col, shade_lbl):
        ax.set_facecolor("white")
        ax.set_title(title, fontsize=11.6, fontweight="bold", color=C_INK, pad=10)
        # Subtle shaded region (red tint for overlap on HOG; green tint for clean gap on SuperRetina)
        ax.axvspan(shade_range[0], shade_range[1], color=shade_col, alpha=0.85, zorder=0)
        if shade_col == "#FCEAEA":
            ax.text(0.5 * (shade_range[0] + shade_range[1]), 1.50, shade_lbl,
                    ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_RED, zorder=5)
        else:
            ax.text(shade_range[0] + 2.0, 1.50, shade_lbl,
                    ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_GREEN, zorder=5)

        # Subsample impostors (500 random points out of 3240) for crisp clean dot cloud + plot ALL 81 genuine points
        imp_sub = rng.choice(imp, size=500, replace=False)
        y_imp = 0.0 + rng.uniform(-0.18, 0.18, size=len(imp_sub))
        y_gen = 1.0 + rng.uniform(-0.18, 0.18, size=len(gen))

        ax.scatter(imp_sub, y_imp, s=12, color=C_RED, alpha=0.22, edgecolors="none", zorder=2)
        ax.scatter(gen, y_gen, s=22, color=gen_col, alpha=0.65, edgecolors="none", zorder=3)

        # Crisp IQR horizontal bar + median diamond for both rows
        for vals, y0, col in [(imp, 0.0, C_RED), (gen, 1.0, gen_col)]:
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            ax.plot([q25, q75], [y0, y0], color=col, lw=3.2, solid_capstyle="round", zorder=4)
            ax.scatter([q50], [y0], s=48, color="white", edgecolor=col, lw=2.0, zorder=5)

        ax.set_yticks([0.0, 1.0])
        ax.set_yticklabels(["陌生眼\n(3240 对)", "真同眼\n(81 对)"], fontsize=9.8, fontweight="bold", color=C_INK)
        ax.set_ylim(-0.48, 1.72)
        ax.set_xlim(*x_lim)
        ax.set_xlabel(xlabel, fontsize=9.6, color=C_BODY, labelpad=6)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="x", ls="--", alpha=0.30, zorder=0)

    # HOG overlap range: [gen.min(), imp.max()]
    hog_ov = (float(np.percentile(hog_g, 2)), float(np.percentile(hog_i, 99.5)))
    plot_panel(
        ax1, hog_g, hog_i,
        "2.1 HOG（全局路线）", "余弦相似度得分（FIRE）", C_BLUE,
        (0.05, 0.78), hog_ov, "#FCEAEA", "重叠区（必有误识或拒识）"
    )
    plot_panel(
        ax2, sr_g, sr_i,
        "3.3 SuperRetina（局部路线）", "RANSAC 内点数（FIRE）", C_VIOLET,
        (-8, 435), (12.5, 74.5), "#EAF7EE", "零重叠间隔 [13, 75]"
    )

    plt.tight_layout(w_pad=2.8)
    plt.savefig(ASSETS_DIR / "p53_score_sep_compare.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v17] p53_score_sep_compare.png")


def make_p54_far_frr_compare():
    """
    Ultra-clean 2-panel FAR / FRR comparison on FIRE:
      Left:  2.1 HOG -> Textbook X-shaped FAR/FRR crossing at EER = 7.4% (T = 0.35)
      Right: 3.3 SuperRetina -> Zero-overlap gap [13, 75] with single clean T = 35 line
    ZERO floating boxes, ZERO arrow clutter!
    """
    z = np.load(M5_RES / "ch4_fire_score_matrices.npz")
    same = z["same"]
    hog_g, hog_i = z["hog_cos"][same], z["hog_cos"][~same]
    sr_g,  sr_i  = z["sr_inliers"][same], z["sr_inliers"][~same]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.85), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    # Left: 2.1 HOG X-shaped FAR/FRR curve
    ts_h = np.linspace(0.15, 0.58, 300)
    far_h = np.array([(hog_i >= t).mean() * 100 for t in ts_h])
    frr_h = np.array([(hog_g < t).mean() * 100 for t in ts_h])
    eer_idx = int(np.argmin(np.abs(far_h - frr_h)))
    eer_t, eer_v = ts_h[eer_idx], 0.5 * (far_h[eer_idx] + frr_h[eer_idx])

    ax1.set_facecolor("white")
    ax1.set_title("2.1 HOG（EER = 7.4%）", fontsize=11.4, fontweight="bold", color=C_INK, pad=10)
    ax1.plot(ts_h, far_h, color=C_RED, lw=2.4, label="FAR 误识率（陌生人误通过）", zorder=4)
    ax1.plot(ts_h, frr_h, color=C_BLUE, lw=2.4, label="FRR 拒识率（本人被误拒绝）", zorder=4)
    ax1.axvline(eer_t, color=C_MUTED, ls=":", lw=1.3, zorder=2)
    ax1.scatter([eer_t], [eer_v], s=68, color=C_INK, edgecolor="white", lw=1.5, zorder=5)
    ax1.text(eer_t + 0.015, eer_v + 7.0, f"交叉点 EER = {eer_v:.1f}%\n(T = {eer_t:.2f})",
             fontsize=9.0, fontweight="bold", color=C_INK, ha="left", va="bottom")
    ax1.set_xlim(0.15, 0.58); ax1.set_ylim(-3, 88); ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_xlabel("判定阈值 T（HOG 余弦相似度）", fontsize=9.6, color=C_BODY, labelpad=6)
    ax1.set_ylabel("错误率 (%)", fontsize=10.0, color=C_BODY)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CFD6DF"); ax1.spines["bottom"].set_color("#CFD6DF")
    ax1.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    # Right: 3.3 SuperRetina clean FAR/FRR curve (T = 0..220 so FRR visibly climbs to ~40%!)
    ts_s = np.arange(0, 225, 1)
    far_s = np.array([(sr_i >= t).mean() * 100 for t in ts_s])
    frr_s = np.array([(sr_g < t).mean() * 100 for t in ts_s])

    ax2.set_facecolor("white")
    ax2.set_title("3.3 SuperRetina（EER = 0%）", fontsize=11.4, fontweight="bold", color=C_INK, pad=10)
    ax2.axvspan(13, 75, color="#EAF7EE", alpha=0.92, zorder=0)
    ax2.plot(ts_s, far_s, color=C_RED, lw=2.4, zorder=4)
    ax2.plot(ts_s, frr_s, color=C_BLUE, lw=2.4, zorder=4)
    ax2.axvline(35, color=C_GREEN, ls="--", lw=1.8, zorder=3)
    ax2.scatter([35], [0.0], s=72, color=C_GREEN, edgecolor="white", lw=1.5, zorder=5)
    ax2.text(44, 62, "零误差区间 [13, 75]\n推荐阈值 T = 35", fontsize=9.2, fontweight="bold", color=C_GREEN, ha="left", va="center")
    ax2.set_xlim(0, 222); ax2.set_xticks([0, 35, 75, 120, 160, 200])
    ax2.set_xlabel("判定阈值 T（RANSAC 内点数）", fontsize=9.6, color=C_BODY, labelpad=6)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CFD6DF"); ax2.spines["bottom"].set_color("#CFD6DF")
    ax2.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.03), ncol=2, fontsize=9.6)
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
    plt.savefig(ASSETS_DIR / "p54_far_frr_compare.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [v17] p54_far_frr_compare.png")


if __name__ == "__main__":
    refresh_33_charts()
    make_p49_pareto_clean()
    make_p51_stage1_recall()
    make_p52_cascade_clean()
    make_p53_score_sep_compare()
    make_p54_far_frr_compare()
    print("All v17 clean minimalist charts generated successfully!")
