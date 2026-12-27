"""
Generate clean single-panel FAR / FRR curve for the HOG + SuperRetina Top-15 Cascade on FIRE (1:N gate protocol).
ZERO floating rounded boxes, ZERO dual axes, ZERO arrow clutter.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_RES = PROJECT_DIR / "module5" / "results"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

C_INK   = "#181C24"
C_BODY  = "#3E4756"
C_MUTED = "#6D7787"
C_BLUE  = "#1E4E8C"
C_GREEN = "#2B8A56"
C_RED   = "#C62828"


def main():
    z = np.load(M5_RES / "ch4_fire_score_matrices.npz")
    same = z["same"]
    hog_z = z["hog_z"]
    sr = z["sr_inliers"]
    Q, G = sr.shape

    # Exact HOG Top-15 + SuperRetina cascade score matrix (outside Top-15 => 0)
    cas_sc = np.zeros_like(sr)
    for i in range(Q):
        topk = np.argsort(-hog_z[i])[:15]
        cas_sc[i, topk] = sr[i, topk]

    # 1:N gate authentication evaluation across the 41 FIRE queries:
    # - Genuine attempt: best score among true same-eye gallery entries (0 if missed by Top-15)
    # - Impostor attempt: highest score among all non-matching gallery entries (worst-case stranger)
    gen_q = np.array([cas_sc[i, same[i]].max() for i in range(Q)])
    imp_q = np.array([cas_sc[i, ~same[i]].max() for i in range(Q)])

    ts = np.arange(0, 245, 1)
    fars = np.array([(imp_q >= t).mean() * 100.0 for t in ts])
    frrs = np.array([(gen_q < t).mean() * 100.0 for t in ts])

    fig, ax = plt.subplots(figsize=(6.85, 4.35), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Subtle safe interval [13, 88] where FAR = 0% and FRR stays at its 4.9% Top-15 floor
    ax.axvspan(13, 88, color="#EAF7EE", alpha=0.92, zorder=0)
    ax.plot(ts, fars, color=C_RED, lw=2.5, label="FAR 误识率（陌生人误通过）", zorder=4)
    ax.plot(ts, frrs, color=C_BLUE, lw=2.5, label="FRR 拒识率（本人被误拒绝）", zorder=4)

    # Single clean vertical dashed line for recommended gate threshold T = 35
    ax.axvline(35, color=C_GREEN, ls="--", lw=1.8, zorder=3)
    ax.scatter([35, 35], [0.0, 4.88], s=62, color=[C_RED, C_BLUE], edgecolor="white", lw=1.5, zorder=5)

    # Clean plain text labels — NO boxes, NO clutter arrows
    ax.text(44, 62, "安全区间 [13, 88]\n推荐阈值 T = 35\nFAR = 0.0% · FRR = 4.9%",
            fontsize=9.2, fontweight="bold", color=C_GREEN, ha="left", va="center", linespacing=1.45)

    ax.set_xlim(0, 242)
    ax.set_ylim(-3, 105)
    ax.set_xticks([0, 13, 35, 88, 140, 190, 240])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("判定阈值 T（RANSAC 内点数）", fontsize=10.0, color=C_BODY, labelpad=6)
    ax.set_ylabel("错误率 (%)", fontsize=10.0, color=C_BODY)
    ax.tick_params(axis="x", labelsize=9.0, colors=C_INK)
    ax.tick_params(axis="y", labelsize=9.2, colors=C_MUTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    ax.legend(frameon=False, loc="upper right", fontsize=9.0)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p53_cascade_far_frr.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved p53_cascade_far_frr.png successfully!")


if __name__ == "__main__":
    main()
