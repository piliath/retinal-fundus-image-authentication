"""
Generate all Chapter 4 (P47-P56) high-resolution visual assets:
  - p49_aa_pareto.png:     Artificial Analysis-style FIRE Top-1 Accuracy vs 1:81 Matching Latency (log ms) + Pareto frontier
  - p51_cascade_q/c1/c2/c3.png: Real circular fundus thumbnails for the intuitive 2-stage cascade flow
  - p51_knn_speed.png:     Clean knn threshold (0.70..0.92) vs latency & impostor upper bound
  - p52_cascade_dual.png:  Clean rounded-top Vistel & FIRE cascade Top-K accuracy + speedup chart
  - p53_fire_score_dist.png: Real external unseen FIRE genuine vs impostor inlier distribution (zero-overlap band [13, 75])
  - p54_fire_far_frr.png:  Real external unseen FIRE FAR & FRR curves over T=0..120 with T*=35 & security/convenience shifts
"""
import sys
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_DIR = PROJECT_DIR / "module5"
M5_RES = M5_DIR / "results"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

sys.path.insert(0, str(M5_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from clean_loader_m5 import load_clean_vistel, load_clean_fire_split, imread_bgr
from make_ppt_assets_32 import to_circle_rgba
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
C_GRAY   = "#8E98A8"


def save_circle_png(rgb_u8: np.ndarray, out_name: str, radius_frac: float = 0.466):
    rgba = to_circle_rgba(rgb_u8, radius_frac=radius_frac)
    Image.fromarray(rgba, mode="RGBA").save(ASSETS_DIR / out_name)
    print("  [ASSET Ch4]", out_name)


def make_p49_aa_pareto():
    """Artificial Analysis-style Accuracy vs. 1:81 Matching Latency (Log ms) on unseen FIRE."""
    fig, ax = plt.subplots(figsize=(10.8, 4.35), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Subtle green optimal quadrant (top-left: high accuracy >= 85%, fast <= 60 ms)
    ax.add_patch(Rectangle((0.06, 85.0), 59.94, 21.0, facecolor="#ECF7F0", edgecolor="none", alpha=0.80, zorder=0))
    ax.text(0.085, 103.5, "高效高准区间", fontsize=9.4, fontweight="bold", color=C_GREEN, va="top", zorder=1)

    # Measured exact data points on FIRE (41x81, gallery pre-extracted):
    # (latency_ms, fire_top1_pct, label, color, marker, dx_mult, dy, ha)
    pts = [
        (0.12,  87.8, "2.1 HOG\n(0.12 ms · 87.8%)",          C_BLUE,   "o", 1.22, -4.8, "left"),
        (0.42,  65.9, "2.2 ResNet50\n(0.42 ms · 65.9%)",      C_ORANGE, "o", 1.25, -1.0, "left"),
        (6.0,   85.4, "两阶段级联 Top-10\n(6.0 ms · 85.4%)",   C_TEAL,   "D", 1.00, -7.8, "center"),
        (45.2, 100.0, "3.3 SuperRetina (knn=0.80)\n(45.2 ms · 100.0%)", C_VIOLET, "o", 0.72, -6.5, "right"),
        (91.3,  97.6, "3.2 血管结构\n(91.3 ms · 97.6%)",       C_GREEN,  "o", 1.00, -8.5, "center"),
        (143.2, 100.0,"3.3 SuperRetina (原版 0.90)\n(143.2 ms · 100.0%)", "#9678C4", "o", 1.15, -6.5, "left"),
    ]

    # Pareto frontier dotted line: (0.12, 87.8) -> (45.2, 100.0) -> (143.2, 100.0)
    px_f = [0.12, 45.2, 143.2]
    py_f = [87.8, 100.0, 100.0]
    ax.plot(px_f, py_f, ls=":", lw=1.8, color="#4A5568", zorder=2, label="Pareto 前沿")

    # Speedup arrow from knn=0.90 (143.2 ms) -> knn=0.80 (45.2 ms)
    ax.annotate(
        "", xy=(51.0, 101.8), xytext=(132.0, 101.8),
        arrowprops=dict(arrowstyle="-|>", color=C_VIOLET, lw=1.6, mutation_scale=12),
        zorder=4,
    )
    ax.text(81.0, 102.9, "knn 提速 3.2×", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_VIOLET)

    for lat, acc, lbl, col, mk, xm, dy, ha in pts:
        ms = 92 if mk == "o" else 88
        ax.scatter([lat], [acc], s=ms, color=col, edgecolor="white", lw=1.5, marker=mk, zorder=5)
        tx = lat * xm
        ty = acc + dy
        ax.text(tx, ty, lbl, ha=ha, va="center", fontsize=8.9, fontweight="bold", color=col, linespacing=1.25, zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.06, 420.0)
    ax.set_ylim(58, 107)
    ax.set_xticks([0.1, 0.5, 1, 5, 10, 50, 100, 200])
    ax.set_xticklabels(["0.1 ms", "0.5 ms", "1 ms", "5 ms", "10 ms", "50 ms", "100 ms", "200 ms"], fontsize=9.4, color=C_INK)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.tick_params(axis="y", labelsize=9.6, colors=C_MUTED)
    ax.set_xlabel("FIRE 1:81 检索匹配耗时（对数刻度，底库特征预提取）", fontsize=10.2, color=C_BODY, labelpad=6)
    ax.set_ylabel("外部未见 FIRE Top-1 准确率 (%)", fontsize=10.4, color=C_BODY)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(True, which="major", axis="y", ls="--", alpha=0.35, color="#B8C2CE", zorder=0)
    ax.grid(True, which="major", axis="x", ls=":", alpha=0.25, color="#CFD6DF", zorder=0)

    # Clean top legend matching AA style
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE,   ms=8, label="2.1 传统全局 (HOG)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, ms=8, label="2.2 深度全局 (ResNet50)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN,  ms=8, label="3.2 血管结构关键点"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VIOLET, ms=8, label="3.3 SuperRetina"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_TEAL,   ms=7, label="两阶段级联"),
        Line2D([0], [0], ls=":", color="#4A5568", lw=1.8, label="Pareto 前沿"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=6, fontsize=8.8, handletextpad=0.45, columnspacing=1.15)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(ASSETS_DIR / "p49_aa_pareto.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET Ch4] p49_aa_pareto.png")


def make_p51_cascade_visuals():
    """Real fundus thumbnails for P51 cascade flow + clean knn speed/impostor chart."""
    vistel = load_clean_vistel()
    q0 = vistel["queries"][0]  # vistel0_left_0
    same_g = next(g for g in vistel["gallery"] if g["eye_id"] == q0["eye_id"])
    diff_g1 = next(g for g in vistel["gallery"] if g["eye_id"] == "vistel3_left")
    diff_g2 = next(g for g in vistel["gallery"] if g["eye_id"] == "vistel7_left")

    for rec, out_name in [
        (q0, "p51_cascade_q.png"),
        (same_g, "p51_cascade_c1.png"),
        (diff_g1, "p51_cascade_c2.png"),
        (diff_g2, "p51_cascade_c3.png"),
    ]:
        bgr = imread_bgr(rec["path"])
        rgb = cv2.cvtColor(cv2.resize(bgr, (400, 400)), cv2.COLOR_BGR2RGB)
        save_circle_png(rgb, out_name, radius_frac=0.466)

    # Clean knn threshold sweep chart (exact verified values from exp2_sensitivity_threshold.json)
    knns = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92]
    f_ms = [1.98 / 41 * 1000, 1.95 / 41 * 1000, 2.13 / 41 * 1000, 2.71 / 41 * 1000, 6.07 / 41 * 1000, 13.73 / 41 * 1000]
    f_imp = [4, 4, 6, 8, 12, 13]

    fig, ax1 = plt.subplots(figsize=(5.75, 2.78), dpi=300)
    fig.patch.set_facecolor("white"); ax1.set_facecolor("white")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)

    l1 = ax1.plot(knns, f_ms, color=C_BLUE, lw=2.3, marker="o", ms=5.5, label="FIRE 单次全库耗时 (ms)")
    l2 = ax2.plot(knns, f_imp, color=C_RED, lw=2.0, ls="--", marker="s", ms=5.2, label="陌生人最高内点数")
    ax1.axvline(0.80, color=C_GREEN, ls=":", lw=1.6, zorder=1)
    ax1.text(0.806, 265, "推荐 knn = 0.80\n耗时降 68% · 误配减半", fontsize=8.4, fontweight="bold", color=C_GREEN,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF7F0", edgecolor="#B7DFC2", lw=0.8), zorder=8)

    ax1.set_xlabel("KNN 比例检验阈值（全区间 FIRE Top-1 均为 100.0%）", fontsize=9.0, color=C_BODY)
    ax1.set_ylabel("单图匹配耗时 (ms)", fontsize=9.2, color=C_BLUE)
    ax2.set_ylabel("陌生人内点上限", fontsize=9.2, color=C_RED)
    ax1.set_ylim(0, 360)
    ax2.set_ylim(0, 16)
    ax1.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90])
    ax1.tick_params(axis="x", labelsize=8.8)
    ax1.tick_params(axis="y", labelsize=8.6, colors=C_BLUE)
    ax2.tick_params(axis="y", labelsize=8.6, colors=C_RED)
    ax1.spines["top"].set_visible(False)
    ax1.spines["left"].set_color(C_BLUE)
    ax1.spines["right"].set_color(C_RED)
    ax1.spines["bottom"].set_color("#CFD6DF")
    ax1.grid(axis="y", ls="--", alpha=0.30, zorder=0)

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="upper left", fontsize=8.4)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p51_knn_speed.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET Ch4] p51_knn_speed.png")


def make_p52_cascade_dual():
    """Clean rounded-top dual-dataset Cascade Top-K accuracy & speedup bar chart."""
    exp6 = json.load((M5_RES / "exp6_unified_cascade.json").open(encoding="utf-8"))
    keep_ks = [1, 5, 10, 30]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 4.35), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    bw = 0.62
    xlim_pad = 0.58
    y_max_lim = 118.0
    rx = 0.08
    ry = rx * (y_max_lim / 5.16) * (3.2 / 3.4)

    for ax, ds_key, ttl in [(ax1, "Vistel", "Vistel 级联（158 图底库）"), (ax2, "FIRE_Clean", "FIRE 级联（81 图底库）")]:
        ax.set_facecolor("white")
        curve = exp6[ds_key]["curve"]
        sel = [c for c in curve if c["K"] in keep_ks or c["is_full"]]
        xlbls = [f"Top-{c['K']}" if not c["is_full"] else "全库" for c in sel]
        accs = [c["cascade_top1_knn80"] * 100 for c in sel]
        spds = [c["speedup_vs_full90_using_knn80"] for c in sel]
        ms_q = [c["ms_per_q_knn80"] for c in sel]
        xs = np.arange(len(sel), dtype=float)

        for i, (a, sp, ms) in enumerate(zip(accs, spds, ms_q)):
            if i == 0:
                col = C_ORANGE  # Ch.2 ResNet50 Top-1 alone
            elif sel[i]["K"] == 10:
                col = C_TEAL    # Highlighted Top-10 cascade sweet spot
            elif sel[i]["is_full"]:
                col = C_VIOLET  # Full SuperRetina
            else:
                col = "#7BB9BD"
            draw_top_rounded_bar(ax, xs[i], a, bw, col, rx=rx, ry=ry, zorder=3)
            ax.text(xs[i], a + 2.2, f"{a:.1f}%", ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color=C_TEAL if sel[i]["K"] == 10 else C_INK, zorder=5)
            if sel[i]["K"] == 10:
                ax.text(xs[i], a * 0.48, f"{ms:.1f} ms\n{sp:.0f}×", ha="center", va="center",
                        fontsize=8.2, fontweight="bold", color="white", zorder=4)
            elif i == 0:
                ax.text(xs[i], a * 0.48, "粗排\n基线", ha="center", va="center",
                        fontsize=7.8, fontweight="bold", color="white", zorder=4)
            elif not sel[i]["is_full"]:
                ax.text(xs[i], a * 0.48, f"{sp:.0f}×", ha="center", va="center",
                        fontsize=8.6, fontweight="bold", color="white", zorder=4)
            else:
                ax.text(xs[i], a * 0.48, f"{ms:.0f} ms", ha="center", va="center",
                        fontsize=7.6, fontweight="bold", color="white", zorder=4)

        ax.set_title(ttl, fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls, fontsize=9.0, fontweight="bold", color=C_INK)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_xlim(-xlim_pad, (len(sel) - 1) + xlim_pad)
        ax.set_ylim(0, y_max_lim)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.2, colors=C_MUTED)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CFD6DF")
        ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.0, color=C_BODY)
    handles = [
        Patch(facecolor=C_ORANGE, label="仅第 2 章粗排 (Top-1)"),
        Patch(facecolor=C_TEAL,   label="推荐级联 (Top-10)"),
        Patch(facecolor=C_VIOLET, label="全库 SuperRetina"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02), ncol=3, fontsize=8.8)
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.6)
    plt.savefig(ASSETS_DIR / "p52_cascade_dual.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET Ch4] p52_cascade_dual.png")


def make_p53_and_p54_threshold_charts():
    """Generate real external unseen FIRE genuine/impostor score histogram (P53) + full FAR/FRR curve (P54)."""
    fire = load_clean_fire_split()
    z = np.load(M5_RES / "exp1_scores.npz")
    S = z["sr_v3_homo_fire_cs"]  # (41, 81) exact verified inlier counts

    q_ids = [q["eye_id"] for q in fire["queries"]]
    g_ids = [g["eye_id"] for g in fire["gallery"]]
    same = np.array([[qi == gi for gi in g_ids] for qi in q_ids], dtype=bool)

    gen = S[same]
    imp = S[~same]
    print(f"  [FIRE THRESHOLD VERIFY] gen_n={len(gen)} min={gen.min():.0f} med={np.median(gen):.0f} max={gen.max():.0f} | "
          f"imp_n={len(imp)} max={imp.max():.0f} p99={np.percentile(imp, 99):.0f}")

    # ---- P53: Genuine vs Impostor Score Distribution Histogram ----
    fig, ax = plt.subplots(figsize=(6.85, 4.35), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    # Zero-overlap safe band [13, 75]
    ax.axvspan(imp.max() + 0.5, gen.min() - 0.5, color="#EAF7EE", alpha=0.90, zorder=0)
    ax.axvline(imp.max(), color=C_RED, ls="--", lw=1.4, zorder=3)
    ax.axvline(gen.min(), color=C_BLUE, ls="--", lw=1.4, zorder=3)

    # Normalized density histograms (bin width = 10 for genuine, fine bin width = 2 for impostor)
    ax.hist(imp, bins=np.arange(0, 22, 2), density=True, color=C_RED, alpha=0.68, edgecolor="white", lw=0.6,
            label=f"陌生眼对（共 {len(imp)} 对，最高 {int(imp.max())} 点）", zorder=4)
    ax.hist(gen, bins=np.arange(60, 440, 14), density=True, color=C_VIOLET, alpha=0.72, edgecolor="white", lw=0.6,
            label=f"真同眼对（共 {len(gen)} 对，最低 {int(gen.min())} 点）", zorder=4)

    # Note: impostor density peak is much taller (~0.25) than genuine (~0.008), so use broken/log or dual-y!
    # Wait: dual-y OR plotting frequency / clipped density makes BOTH shapes crystal clear!
    plt.close()

    # Re-plot with clean twin y-axis (left: Impostor % of pairs, right: Genuine % of pairs) so BOTH distributions are super clear!
    fig, ax1 = plt.subplots(figsize=(6.95, 4.35), dpi=300)
    fig.patch.set_facecolor("white"); ax1.set_facecolor("white")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)

    ax1.axvspan(12.5, 74.5, color="#EAF7EE", alpha=0.92, zorder=0)
    ax1.axvline(12, color=C_RED, ls="--", lw=1.35, zorder=3)
    ax1.axvline(75, color=C_VIOLET, ls="--", lw=1.35, zorder=3)

    w_imp = np.ones_like(imp) / len(imp) * 100.0
    w_gen = np.ones_like(gen) / len(gen) * 100.0
    ax1.hist(imp, bins=np.arange(0, 18, 2), weights=w_imp, color=C_RED, alpha=0.74, edgecolor="white", lw=0.6,
             label="陌生眼对分布（左轴）", zorder=4)
    ax2.hist(gen, bins=np.arange(65, 435, 16), weights=w_gen, color=C_VIOLET, alpha=0.74, edgecolor="white", lw=0.6,
             label="真同眼对分布（右轴）", zorder=4)

    ax1.text(43.5, 78.0, "零重叠安全带\n[13, 75]\n宽度 63 点", ha="center", va="center",
             fontsize=9.0, fontweight="bold", color=C_GREEN,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#A8D8B5", lw=1.1), zorder=6)
    ax1.annotate("上限 12", xy=(12, 46), xytext=(22, 46), fontsize=8.4, fontweight="bold", color=C_RED,
                 va="center", arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3), zorder=6)
    ax1.annotate("真同眼下限 75", xy=(75, 62), xytext=(102, 68), fontsize=8.6, fontweight="bold", color=C_VIOLET,
                 va="center", arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=1.3), zorder=6)
    ax2.axvline(np.median(gen), color=C_VIOLET, ls=":", lw=1.3, alpha=0.8, zorder=3)
    ax2.text(np.median(gen) + 6, 13.0, f"真同眼中位 {int(np.median(gen))} 点", fontsize=8.6, fontweight="bold", color=C_VIOLET)

    ax1.set_xlim(-3, 435)
    ax1.set_ylim(0, 96)
    ax2.set_ylim(0, 15.5)
    ax1.set_xlabel("RANSAC 几何内点数（外部未见 FIRE 41×81 全部配对）", fontsize=9.8, color=C_BODY)
    ax1.set_ylabel("陌生眼对占比 (%)", fontsize=9.6, color=C_RED)
    ax2.set_ylabel("真同眼对占比 (%)", fontsize=9.6, color=C_VIOLET)
    ax1.spines["top"].set_visible(False)
    ax1.spines["left"].set_color(C_RED)
    ax1.spines["right"].set_color(C_VIOLET)
    ax1.spines["bottom"].set_color("#CFD6DF")
    ax1.tick_params(axis="y", colors=C_RED, labelsize=9.0)
    ax2.tick_params(axis="y", colors=C_VIOLET, labelsize=9.0)
    ax1.tick_params(axis="x", labelsize=9.2)
    ax1.grid(axis="y", ls="--", alpha=0.25, zorder=0)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p53_fire_score_dist.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET Ch4] p53_fire_score_dist.png")

    # ---- P54: Full FAR & FRR Tradeoff Curve over T = 0..140 ----
    ts = np.arange(0, 145, 1)
    fars = np.array([(imp >= t).mean() * 100.0 for t in ts])
    frrs = np.array([(gen < t).mean() * 100.0 for t in ts])

    fig, ax = plt.subplots(figsize=(6.85, 4.35), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.axvspan(13, 75, color="#EAF7EE", alpha=0.90, zorder=0)
    ax.plot(ts, fars, color=C_RED, lw=2.5, label="FAR 误识率（陌生人被误放行）", zorder=4)
    ax.plot(ts, frrs, color=C_BLUE, lw=2.5, label="FRR 拒识率（本人被误拒绝）", zorder=4)

    # Highlight recommended operating point T* = 35
    ax.axvline(35, color=C_GREEN, ls="--", lw=1.9, zorder=5)
    ax.scatter([35], [0.0], s=85, color=C_GREEN, edgecolor="white", lw=1.6, zorder=6)
    ax.annotate(
        "推荐阈值 T* = 35\nFAR = 0% · FRR = 0%",
        xy=(35, 1.5), xytext=(48, 36),
        fontsize=9.2, fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#9AD0A8", lw=1.1),
        arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.6),
        zorder=7,
    )

    # Zero-error band cleanly placed to the right of x=35 dashed line (ZERO overlap!)
    ax.text(55.5, 68, "零误差区间 [13, 75]\nFAR = FRR = 0%", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=C_GREEN)
    ax.text(13, -7.2, "13", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_RED)
    ax.text(75, -7.2, "75", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_BLUE)

    # Clean non-overlapping directional arrows left & right of T*=35 (clear of diagonal green arrow!)
    ax.annotate("", xy=(15, 13), xytext=(32, 13),
                arrowprops=dict(arrowstyle="-|>", color=C_MUTED, lw=1.4), zorder=6)
    ax.text(23.5, 16.5, "偏便捷 / 抗模糊", fontsize=8.0, fontweight="bold", color=C_BODY, ha="center", va="bottom", zorder=6)
    ax.annotate("", xy=(72, 13), xytext=(48, 13),
                arrowprops=dict(arrowstyle="-|>", color=C_MUTED, lw=1.4), zorder=6)
    ax.text(60.5, 16.5, "偏高保密场景", fontsize=8.0, fontweight="bold", color=C_BODY, ha="center", va="bottom", zorder=6)

    ax.set_xlim(0, 142)
    ax.set_ylim(-3, 82)
    ax.set_xticks([0, 20, 35, 60, 80, 100, 120, 140])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("判定阈值 T（RANSAC 内点数）", fontsize=10.0, color=C_BODY, labelpad=8)
    ax.set_ylabel("错误率 (%)", fontsize=10.0, color=C_BODY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="upper right", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p54_fire_far_frr.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET Ch4] p54_fire_far_frr.png")


if __name__ == "__main__":
    make_p49_aa_pareto()
    make_p51_cascade_visuals()
    make_p52_cascade_dual()
    make_p53_and_p54_threshold_charts()
    print("All Chapter 4 assets generated successfully!")
