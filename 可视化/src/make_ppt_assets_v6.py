"""
Generate upgraded v6 visual assets:
  1. p22_aa_bench_21.png        — AA-benchmark style vertical bar chart (Baseline -> Final + gain arrow) for 2.1
  2. p29_aa_bench_21_22.png     — AA-benchmark style cumulative vertical bar chart for 2.1 + 2.2
  3. p26_pca_geom_flow.png      — Crisp geometric intuition diagram of raw cone -> center + drop-k -> spread
  4. p26_pos_neg_before_after.png — Real BOTH same-eye (positive) & different-eye (negative) cosine histograms before/after drop5!
  5. p27_drop_k_clean.png       — Clean k=0..40 curve with zero AI buzzwords
"""
import os
import sys
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
REPO_M2 = os.path.join(PROJECT_DIR, "ref_repos", "DeepGlobal", "模块二")
PATH_RES = Path(os.path.join(PROJECT_DIR, "module2_results_path_ablation"))
ASSETS_DIR = os.path.join(PROJECT_DIR, "ppt_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

sys.path.insert(0, REPO_M2)
from module2_mask_preprocess import l2_normalize
from module2_path_ablation import load_embeddings, postprocess_drop_k

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#1E4E8C"
C_RED = "#C62828"
C_GREEN = "#1E7A3E"
C_GRAY_BAR = "#CBD4DF"
C_GRAY = "#7A828E"
C_INK = "#14171A"
C_BODY = "#3D444D"


def draw_aa_benchmark(methods, out_name, figsize=(11.4, 4.15)):
    """
    AA-Benchmark style dual-panel vertical bar chart:
      Left panel: Vistel Top-1 (%)
      Right panel: FIRE Top-1 (%)
    Each method: Baseline (light gray bar) next to Final (bold colored bar) + clean upward gain arrow!
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    n = len(methods)
    x = np.arange(n)
    bw = 0.28 if n == 1 else 0.30
    gap = 0.05

    for ax, ds_title, k_b, k_f in [
        (ax1, "Vistel（40 眼）", "v_base", "v_final"),
        (ax2, "FIRE（41 眼）", "f_base", "f_final"),
    ]:
        ax.set_facecolor("white")
        ax.set_title(ds_title, fontsize=12.5, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
        ax.spines["left"].set_color("#CFD6DF")
        ax.spines["bottom"].set_color("#CFD6DF")

        for i, m in enumerate(methods):
            vb, vf, col = m[k_b], m[k_f], m["color"]
            xb = i - bw / 2 - gap / 2
            xf = i + bw / 2 + gap / 2
            ax.bar(xb, vb, width=bw, color=C_GRAY_BAR, zorder=3, label="基线" if i == n - 1 else "")
            ax.bar(xf, vf, width=bw, color=col, alpha=0.92, zorder=3, label="最终方案" if i == n - 1 else "")

            # Exact value labels cleanly right above bar tops
            ax.text(xb, vb + 2.2, f"{vb:.1f}%", ha="center", va="bottom", fontsize=10.2,
                    fontweight="bold", color=C_GRAY, zorder=4)
            ax.text(xf, vf + 2.2, f"{vf:.1f}%", ha="center", va="bottom", fontsize=10.8,
                    fontweight="bold", color=col, zorder=4)

            # Upward gain arrow strictly ABOVE both percentage labels with generous white clearance
            gain = vf - vb
            y_start = vb + 15.0
            y_end = vf + 16.5
            ax.annotate(
                "", xy=(xf - 0.01, y_end), xytext=(xb + 0.01, y_start),
                arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.9, mutation_scale=13,
                                connectionstyle="arc3,rad=-0.20"),
                zorder=5,
            )
            ax.text((xb + xf) * 0.5 - 0.03, max(y_start, y_end) + 5.0, f"+{gain:.1f}%",
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=C_RED, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels([m["label"] for m in methods], fontsize=11, fontweight="bold", color=C_INK)
        ax.set_xlim(-0.68, n - 0.32)
        ax.set_ylim(0, 142)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=10, colors=C_BODY)

    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=11, color=C_BODY)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.02),
               ncol=2, fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.8)
    plt.savefig(os.path.join(ASSETS_DIR, out_name), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET v6]", out_name)


def make_pca_geom_flow():
    """Crisp 2-panel geometric intuition on pure white: Raw cone -> Centered + drop-k spread."""
    rng = np.random.default_rng(42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 3.05), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Raw feature cone around common fundus mean direction mu
    ax1.set_facecolor("white")
    ax1.set_xlim(-1.15, 1.15); ax1.set_ylim(-1.15, 1.15); ax1.set_aspect("equal"); ax1.axis("off")
    ax1.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#D8DFE8", lw=1.2, ls="--"))
    ax1.axhline(0, color="#ECEFF4", lw=0.8); ax1.axvline(0, color="#ECEFF4", lw=0.8)
    # Common direction mu at 38 deg
    mu_ang = np.deg2rad(38)
    ax1.add_patch(FancyArrowPatch((0, 0), (0.94 * np.cos(mu_ang), 0.94 * np.sin(mu_ang)),
                                  arrowstyle="-|>", mutation_scale=15, lw=2.2, color=C_RED, zorder=5))
    ax1.text(0.32, 0.72, "共同偏移 μ", fontsize=9.5, fontweight="bold", color=C_RED, ha="right")
    # Strangers (red) & same-eye pair (blue) all crammed inside narrow cone (22..54 deg)
    ang_neg = np.deg2rad(rng.uniform(18, 58, 22))
    ax1.scatter(np.cos(ang_neg), np.sin(ang_neg), s=24, color="#D97777", alpha=0.85, zorder=4, label="陌生眼")
    ang_pos = np.deg2rad([34, 41])
    ax1.scatter(np.cos(ang_pos), np.sin(ang_pos), s=52, color=C_BLUE, zorder=6, label="同眼")
    for a in [np.deg2rad(20), np.deg2rad(56)]:
        ax1.plot([0, np.cos(a)], [0, np.sin(a)], color="#E6B8B8", lw=1.0, ls=":")
    ax1.set_title("原始特征：挤在窄锥体内", fontsize=11, fontweight="bold", color=C_INK, pad=6)
    ax1.text(0, -1.22, "夹角都很小 → 陌生眼余弦也高达 0.75", ha="center", fontsize=9.2, color=C_BODY)
    ax1.legend(frameon=False, loc="lower left", fontsize=8.5)

    # Right: After F - mu and dropping top-k common axes -> spread across unit sphere!
    ax2.set_facecolor("white")
    ax2.set_xlim(-1.15, 1.15); ax2.set_ylim(-1.15, 1.15); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#D8DFE8", lw=1.2, ls="--"))
    ax2.axhline(0, color="#ECEFF4", lw=0.8); ax2.axvline(0, color="#ECEFF4", lw=0.8)
    ang_neg2 = np.deg2rad(np.linspace(15, 345, 22) + rng.uniform(-6, 6, 22))
    # Exclude neighborhood of positive pair (65 deg) so separation reads clearly
    ang_neg2 = np.array([a for a in ang_neg2 if abs(((a - np.deg2rad(65) + np.pi) % (2 * np.pi)) - np.pi) > 0.35])
    ax2.scatter(np.cos(ang_neg2), np.sin(ang_neg2), s=24, color="#D97777", alpha=0.85, zorder=4)
    ang_pos2 = np.deg2rad([61, 70])
    ax2.scatter(np.cos(ang_pos2), np.sin(ang_pos2), s=52, color=C_BLUE, zorder=6)
    for a in ang_pos2:
        ax2.plot([0, np.cos(a)], [0, np.sin(a)], color=C_BLUE, lw=1.2, alpha=0.7)
    ax2.set_title("去共性后：向量向四周散开", fontsize=11, fontweight="bold", color=C_BLUE, pad=6)
    ax2.text(0, -1.22, "陌生眼趋近正交 (≈0)，同眼保持聚拢", ha="center", fontsize=9.2, color=C_BLUE, fontweight="bold")

    # Big arrow between ax1 and ax2
    fig.text(0.50, 0.52, "→", ha="center", va="center", fontsize=22, fontweight="bold", color=C_BLUE)
    fig.text(0.50, 0.41, "减 μ\n丢前 k 维", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_BODY)
    plt.tight_layout(w_pad=2.4)
    plt.savefig(os.path.join(ASSETS_DIR, "p26_pca_geom_flow.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET v6] p26_pca_geom_flow.png")


def make_pos_neg_hist():
    """Real BOTH same-eye (positive) AND different-eye (negative) cosine distributions before vs after drop5!"""
    emb_v = load_embeddings(PATH_RES / "embeddings", "vistel", "resnet50", "clahe_od_roi")

    def get_sims(emb, k):
        q, g, qe, ge = emb["query"], emb["gallery"], emb["query_eyes"], emb["gallery_eyes"]
        qp, gp = (l2_normalize(q), l2_normalize(g)) if k < 0 else postprocess_drop_k(q, g, k)
        sim = qp @ gp.T
        same = qe[:, None] == ge[None, :]
        return sim[same], sim[~same]

    p0, n0 = get_sims(emb_v, -1)
    p5, n5 = get_sims(emb_v, 5)
    gap0 = p0.mean() - n0.mean()
    gap5 = p5.mean() - n5.mean()
    print(f"  [POS vs NEG Vistel] RAW: pos={p0.mean():.3f}, neg={n0.mean():.3f}, gap={gap0:.3f} | drop5: pos={p5.mean():.3f}, neg={n5.mean():.3f}, gap={gap5:.3f}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.35), dpi=300, sharex=True)
    fig.patch.set_facecolor("white")
    bins = np.linspace(-0.35, 1.0, 52)

    for ax, pos, neg, ttl, gap, is_after in [
        (ax1, p0, n0, f"原始特征（陌生眼均值 {n0.mean():.2f}，同眼均值 {p0.mean():.2f}）", gap0, False),
        (ax2, p5, n5, f"drop5 后（陌生眼均值 {n5.mean():.2f}，同眼均值 {p5.mean():.2f}）", gap5, True),
    ]:
        ax.set_facecolor("white")
        ax.hist(neg, bins=bins, density=True, alpha=0.52, color=C_RED, label="陌生眼")
        ax.hist(pos, bins=bins, density=True, alpha=0.58, color=C_BLUE, label="同眼")
        ymax = ax.get_ylim()[1]
        y_arr = ymax * 1.08
        ax.set_ylim(0, ymax * 1.34)
        # Stop mean dashed lines cleanly at the double-arrow level so labels sit in pure white space!
        ax.plot([neg.mean(), neg.mean()], [0, y_arr], color=C_RED, ls="--", lw=1.35)
        ax.plot([pos.mean(), pos.mean()], [0, y_arr], color=C_BLUE, ls="--", lw=1.35)
        ax.annotate("", xy=(pos.mean(), y_arr), xytext=(neg.mean(), y_arr),
                    arrowprops=dict(arrowstyle="<->", color=C_GREEN if is_after else C_INK, lw=1.8))
        x_mid = (pos.mean() + neg.mean()) * 0.5
        ax.text(x_mid if is_after else min(x_mid, 0.80), y_arr + ymax * 0.06,
                f"均值间距 Δ = {gap:.2f}", ha="center", va="bottom", fontsize=9.8,
                fontweight="bold", color=C_GREEN if is_after else C_INK)
        ax.set_title(ttl, fontsize=10.6, fontweight="bold", color=C_BLUE if is_after else C_INK, loc="left", pad=6)
        ax.set_ylabel("密度", fontsize=9.5, color=C_BODY)
        ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="y", ls="--", alpha=0.28)
        if not is_after:
            ax.legend(frameon=False, loc="upper left", fontsize=9.2, ncol=2)

    ax2.set_xlabel("余弦相似度（Vistel · ResNet50 · CLAHE + OD ROI）", fontsize=9.5, color=C_BODY)
    ax2.set_xlim(-0.36, 1.02)
    plt.tight_layout(h_pad=1.3)
    plt.savefig(os.path.join(ASSETS_DIR, "p26_pos_neg_before_after.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET v6] p26_pos_neg_before_after.png")


def make_drop_k_clean():
    """Clean k=0..40 sensitivity curve with ZERO AI buzzwords."""
    k_rows = list(csv.DictReader((PATH_RES / "drop_k_sweep.csv").open(encoding="utf-8-sig")))
    fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    for ds_key, col, lbl, mp_lbl in [
        ("vistel", C_BLUE, "Vistel Rank-1", "Vistel mAP"),
        ("fire", C_RED, "FIRE Rank-1", "FIRE mAP"),
    ]:
        sub = [r for r in k_rows if r["dataset"] == ds_key and r["input"] == "clahe_od_roi" and int(r["k"]) <= 40]
        sub.sort(key=lambda r: int(r["k"]))
        ks = [int(r["k"]) for r in sub]
        r1 = [float(r["rank1"]) * 100 for r in sub]
        mp = [float(r["map"]) * 100 for r in sub]
        ax.plot(ks, r1, color=col, lw=2.3, marker="o", ms=5, label=lbl)
        ax.plot(ks, mp, color=col, lw=1.3, ls="--", alpha=0.65, label=mp_lbl)
    ax.axvline(5, color=C_GRAY, ls=":", lw=1.4, zorder=1)
    ax.text(5.8, 80.5, "采用 k = 5", fontsize=10, fontweight="bold", color=C_INK)
    ax.set_xlabel("丢弃前 k 个主成分（k = 0 为仅中心化）", fontsize=10, color=C_BODY)
    ax.set_ylabel("准确率 / mAP (%)", fontsize=10, color=C_BODY)
    ax.set_xlim(-1, 41)
    ax.set_ylim(28, 105)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="none",
              loc="lower left", fontsize=9.2, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p27_drop_k_clean.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET v6] p27_drop_k_clean.png")


if __name__ == "__main__":
    draw_aa_benchmark(
        [{"label": "2.1 传统全局 (HOG)", "v_base": 77.5, "v_final": 100.0, "f_base": 41.5, "f_final": 87.8, "color": C_BLUE}],
        "p22_aa_bench_21.png",
    )
    draw_aa_benchmark(
        [
            {"label": "2.1 传统全局\n(HOG)", "v_base": 77.5, "v_final": 100.0, "f_base": 41.5, "f_final": 87.8, "color": "#5C7FA8"},
            {"label": "2.2 深度全局\n(ResNet50)", "v_base": 80.0, "v_final": 95.0, "f_base": 46.3, "f_final": 65.9, "color": C_BLUE},
        ],
        "p29_aa_bench_21_22.png",
    )
    make_pca_geom_flow()
    make_pos_neg_hist()
    make_drop_k_clean()
    print("All v6 assets generated successfully!")
