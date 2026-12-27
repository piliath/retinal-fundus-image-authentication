"""
Generate crisp pure-white REAL fundus visual comparison for P36 (两点相似 RANSAC 几何验证):
  - p36_hungarian_real.png : Real Hungarian 1-to-1 local descriptor matching (green consistent + vivid RED chaotic crossing mismatches!)
  - p36_ransac_real.png    : Exact same fundus pair after 2-point similarity RANSAC (ONLY clean consistent green inliers remain!)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
MOD4_DIR = PROJECT_DIR / "ref_repos" / "DeepGlobal" / "模块四"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"
sys.path.insert(0, str(MOD4_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

import module4_structural_improved as m4
from make_ppt_assets_32 import compute_full_fire, find_ransac_inliers, to_circle_rgba

m4.FIRE_ROOT = PROJECT_DIR / "data_clean" / "fire"


def render_hungarian_vs_ransac(q_id: str, g_id: str, prefix: str):
    cfg = m4.Config()
    rgb_q, _, _, _, _, _, pts_q, desc_q = compute_full_fire(q_id)
    rgb_g, _, _, _, _, _, pts_g, desc_g = compute_full_fire(g_id)

    # 1. Exact RANSAC fit to get ground-truth similarity transform (a, b) & refined inliers
    score_r, n_inliers, ransac_pairs = find_ransac_inliers(pts_q, desc_q, pts_g, desc_g, cfg)

    # Refit (a, b) on ransac_pairs to classify Hungarian pairs as geometrically consistent vs crossing outliers
    qi_r = np.array([p[0] for p in ransac_pairs])
    gi_r = np.array([p[1] for p in ransac_pairs])
    x, y = pts_q[qi_r, 1], pts_q[qi_r, 0]
    u, v = pts_g[gi_r, 1], pts_g[gi_r, 0]
    design = np.zeros((2 * len(qi_r), 4), dtype=np.float64)
    target = np.zeros(2 * len(qi_r), dtype=np.float64)
    design[0::2, 0] = x; design[0::2, 1] = -y; design[0::2, 2] = 1.0
    design[1::2, 0] = y; design[1::2, 1] = x;  design[1::2, 3] = 1.0
    target[0::2] = u; target[1::2] = v
    sol, *_ = np.linalg.lstsq(design, target, rcond=None)
    a, b = complex(sol[0], sol[1]), complex(sol[2], sol[3])

    # 2. Exact Module 4 Hungarian 1-to-1 matching (similarity >= 0.35)
    sim = desc_q @ desc_g.T
    rows, cols = linear_sum_assignment(1.0 - sim)
    hung_inliers, hung_outliers = [], []
    for r, c in zip(rows, cols):
        if sim[r, c] < 0.35:
            continue
        zq = complex(pts_q[r, 1], pts_q[r, 0])
        zg = complex(pts_g[c, 1], pts_g[c, 0])
        err = abs(a * zq + b - zg)
        if err < cfg.ransac_tolerance:
            hung_inliers.append((int(r), int(c)))
        else:
            hung_outliers.append((int(r), int(c)))

    print(
        f"[{q_id} vs {g_id}] Hungarian: total={len(hung_inliers)+len(hung_outliers)} "
        f"(consistent={len(hung_inliers)}, FALSE_CROSSING={len(hung_outliers)}) | "
        f"RANSAC: inliers={n_inliers}, score={score_r:.2f}"
    )

    # Compose pure-white side-by-side canvas
    gap = 56
    H, W = 512, 512 * 2 + gap
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    q_rgba = to_circle_rgba(rgb_q, radius_frac=0.462)
    g_rgba = to_circle_rgba(rgb_g, radius_frac=0.462)
    for rgba, ox in [(q_rgba, 0), (g_rgba, 512 + gap)]:
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        canvas[:, ox:ox+512] = (rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

    # Save Hungarian image (green true lines + vivid red chaotic false matches!)
    fig, ax = plt.subplots(figsize=(6.8, 3.25), dpi=300)
    fig.patch.set_facecolor("white")
    ax.imshow(canvas); ax.axis("off")
    for qi, gi in hung_inliers:
        qy, qx = pts_q[qi, 0], pts_q[qi, 1]
        gy, gx = pts_g[gi, 0], pts_g[gi, 1] + 512 + gap
        ax.plot([qx, gx], [qy, gy], color="#00A870", lw=1.45, alpha=0.88, zorder=4)
        ax.scatter([qx, gx], [qy, gy], s=24, color="#00A870", edgecolor="white", lw=0.7, zorder=5)
    for qi, gi in hung_outliers:
        qy, qx = pts_q[qi, 0], pts_q[qi, 1]
        gy, gx = pts_g[gi, 0], pts_g[gi, 1] + 512 + gap
        ax.plot([qx, gx], [qy, gy], color="#E53935", lw=1.25, alpha=0.82, zorder=3)
        ax.scatter([qx, gx], [qy, gy], s=22, color="#E53935", edgecolor="white", lw=0.7, zorder=5)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / f"{prefix}_hungarian.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close()

    # Save RANSAC image (ONLY clean consistent green inliers!)
    fig, ax = plt.subplots(figsize=(6.8, 3.25), dpi=300)
    fig.patch.set_facecolor("white")
    ax.imshow(canvas); ax.axis("off")
    for qi, gi in ransac_pairs:
        qy, qx = pts_q[qi, 0], pts_q[qi, 1]
        gy, gx = pts_g[gi, 0], pts_g[gi, 1] + 512 + gap
        ax.plot([qx, gx], [qy, gy], color="#00A870", lw=1.55, alpha=0.92, zorder=4)
        ax.scatter([qx, gx], [qy, gy], s=28, color="#00A870", edgecolor="white", lw=0.8, zorder=5)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / f"{prefix}_ransac.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close()


if __name__ == "__main__":
    render_hungarian_vs_ransac("fire_eye_16_img0", "fire_eye_16_img1", "p36_eye16")
    render_hungarian_vs_ransac("fire_eye_00_img0", "fire_eye_00_img1", "p36_eye00")
    print("Done!")
