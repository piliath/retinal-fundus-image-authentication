"""
Generate all custom high-resolution pure-white visuals for Section 3.2 (血管结构关键点):
  1. p34_step1_raw.png, p34_step2_prob.png, p34_step3_skel.png, p34_step4_kpts.png
     + p34_bifurcation_zoom.png (4x real skeleton junction cluster -> merged single red node + NMS circle)
  2. p35_stack_evolution.png (Dual-dataset unified pure-RGB S1->S5 evolution chart)
  3. p36_polar_grid_real.png (Real bifurcation + 3 rings x 16 sectors overlay + 48-d directional profile)
     + p36_desc_compare.png (Shape Context vs Polar Histogram FIRE bar comparison)
  4. p37_ransac_intuition.png (Hungarian chaotic local matches vs 2-point similarity RANSAC global consensus)
     + p37_factorial_2x2.png (Clean 2x2 interaction chart: R@1 and mAP for Hungarian/RANSAC x prune12/prune0)
  5. p38_match_fire_ok.png (Large-shift FIRE success with real RANSAC inliers on pure white!)
     + p38_match_fail_wrong.png (fire_eye_24_img0 vs wrong Rank-1 fire_eye_01, 6 inliers)
     + p38_match_fail_true.png  (fire_eye_24_img0 vs true Rank-5 fire_eye_24_img1, 5 inliers)
  6. p39_aa_leapfrog_3routes.png (AA 3-color ranked leapfrog leaderboard: 2.1 + 2.2 + 3.2)
"""
import os
import sys
import csv
from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, FancyArrowPatch, Circle, Patch

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
MOD4_DIR = PROJECT_DIR / "ref_repos" / "DeepGlobal" / "模块四"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MOD4_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

import module4_structure_core as m4c
import module4_structural_improved as m4
from make_ppt_assets_v7 import draw_aa_leapfrog_leaderboard

m4.FIRE_ROOT = PROJECT_DIR / "data_clean" / "fire"
m4.VISTEL_ROOT = PROJECT_DIR / "data_clean" / "vistel"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#1E4E8C"
C_ORANGE = "#D16A47"
C_GREEN = "#2B8A56"
C_RED = "#C62828"
C_AMBER = "#C67C00"
C_INK = "#14171A"
C_BODY = "#3D444D"
C_MUTED = "#6B7480"
C_GRAY = "#9AA3AF"


def to_circle_rgba(rgb_u8: np.ndarray, radius_frac: float = 0.486) -> np.ndarray:
    """Apply crisp anti-aliased circular alpha mask so image floats cleanly on pure white."""
    h, w = rgb_u8.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) * radius_frac
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    alpha = np.clip((r - dist) * 1.4 + 0.5, 0.0, 1.0)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb_u8
    rgba[..., 3] = (alpha * 255).astype(np.uint8)
    return rgba


def save_circle_png(rgb_u8: np.ndarray, out_name: str, radius_frac: float = 0.486):
    rgba = to_circle_rgba(rgb_u8, radius_frac=radius_frac)
    Image.fromarray(rgba, mode="RGBA").save(ASSETS_DIR / out_name)
    print("  [ASSET 3.2]", out_name)


def load_fire_record(unique_id: str) -> dict:
    for r in m4._manifest("fire"):
        if r.get("unique_id") == unique_id:
            return r
    raise KeyError(unique_id)


def compute_full_fire(unique_id: str):
    rec = load_fire_record(unique_id)
    img_path = m4._record_path("fire", rec)
    rgb = np.asarray(Image.open(img_path).convert("RGB").resize((512, 512), Image.BILINEAR), dtype=np.uint8)
    prob, fov = m4c.fire_probability(img_path, 512, mode="combo", fov_radius=0.462)
    skel, binary, thr = m4c.skeleton_from_probability(prob, fov, threshold_factor=0.7, min_object_size=60)
    graph = m4c.build_graph(skel)
    selected = m4.select_keypoints(graph, prob, limit=80, nms=14.0)
    points = np.asarray([[y, x, deg] for _s, _n, y, x, deg, _t in selected], dtype=np.float32).reshape(-1, 3)
    descs = np.stack([m4.polar_histogram_descriptor(skel, prob, x, y) for _s, _n, y, x, _d, _t in selected]).astype(np.float32)
    return rgb, prob, fov, skel, graph, selected, points, descs


def make_p34_pipeline_assets():
    """Generate 4 crisp circular pipeline steps + zoomed real bifurcation merge/NMS illustration."""
    rgb, prob, fov, skel, graph, selected, points, _ = compute_full_fire("fire_eye_00_img0")

    # Step 1: Raw RGB
    save_circle_png(rgb, "p34_step1_raw.png", radius_frac=0.462)

    # Step 2: Vessel probability map (crisp bright vessels on deep charcoal)
    p_vis = np.clip(prob * 255.0 * 1.15, 0, 255).astype(np.uint8)
    p_rgb = np.stack([p_vis, p_vis, p_vis], axis=-1)
    save_circle_png(p_rgb, "p34_step2_prob.png", radius_frac=0.462)

    # Step 3: Single-pixel skeleton (slightly dilated 1px for crisp readability at slide scale)
    sk_d = cv2.dilate(skel.astype(np.uint8) * 255, np.ones((2, 2), np.uint8))
    sk_rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    sk_rgb[..., 0] = (sk_d * 0.85).astype(np.uint8)
    sk_rgb[..., 1] = sk_d
    sk_rgb[..., 2] = (sk_d * 0.92).astype(np.uint8)
    save_circle_png(sk_rgb, "p34_step3_skel.png", radius_frac=0.462)

    # Step 4: Raw RGB + green skeleton + crisp red bifurcation circles
    ov = (rgb.astype(np.float32) * 0.88).astype(np.uint8)
    ov[sk_d > 0] = [68, 225, 130]
    for y, x, _deg in points:
        cv2.circle(ov, (int(round(x)), int(round(y))), 6, (235, 52, 52), 2, cv2.LINE_AA)
        cv2.circle(ov, (int(round(x)), int(round(y))), 2, (255, 235, 90), -1, cv2.LINE_AA)
    save_circle_png(ov, "p34_step4_kpts.png", radius_frac=0.462)

    # Zoomed real bifurcation showing skeleton, 3x3 cluster merge & 14px NMS radius!
    # Pick a clean central high-salience bifurcation away from border & optic disc clutter
    best_pt = None
    for sal, node, cy, cx, deg, tot in selected:
        if 150 < cx < 300 and 140 < cy < 360 and deg >= 3:
            best_pt = (cy, cx, deg)
            break
    if best_pt is None:
        best_pt = (selected[0][2], selected[0][3], selected[0][4])
    cy, cx, deg = best_pt
    half = 42
    y0, y1 = int(cy - half), int(cy + half)
    x0, x1 = int(cx - half), int(cx + half)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Raw skeleton + raw degree>=3 junction pixels highlighted in amber
    sub_rgb = rgb[y0:y1, x0:x1]
    sub_sk = skel[y0:y1, x0:x1]
    # Compute pixel-level 8-neighbor degree on sub_sk
    pad = np.pad(sub_sk.astype(np.uint8), 1)
    deg_map = np.zeros_like(sub_sk, dtype=np.uint8)
    ys_s, xs_s = np.nonzero(sub_sk)
    for yy, xx in zip(ys_s, xs_s):
        deg_map[yy, xx] = int(pad[yy:yy+3, xx:xx+3].sum()) - 1
    j_ys, j_xs = np.nonzero(deg_map >= 3)

    ax1.imshow(sub_rgb)
    ax1.scatter(xs_s, ys_s, s=6, color="#69F0AE", alpha=0.88, linewidths=0)
    ax1.scatter(j_xs, j_ys, s=26, color="#FFD54F", edgecolor="#B26A00", lw=0.8, zorder=5)
    ax1.set_title("原始骨架上的分叉像素", fontsize=10.5, fontweight="bold", color=C_INK, pad=6)
    ax1.set_xlim(-0.5, 2 * half - 0.5)
    ax1.set_ylim(2 * half - 0.5, -0.5)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(False)

    # Panel 2: Merged single node + 14px NMS exclusion circle (LOCKED exact same pixel crop as ax1!)
    ax2.imshow(sub_rgb)
    ax2.scatter(xs_s, ys_s, s=6, color="#69F0AE", alpha=0.88, linewidths=0)
    for py, px, _d in points:
        if x0 <= px < x1 and y0 <= py < y1:
            ax2.scatter([px - x0], [py - y0], s=58, color="#E53935", edgecolor="white", lw=1.4, zorder=6, clip_on=True)
            ax2.add_patch(Circle((px - x0, py - y0), 14.0, fill=False, edgecolor="white",
                                 ls="--", lw=1.3, zorder=5, clip_on=True))
    ax2.annotate(
        "NMS 半径 14 px", xy=(half - 10, half - 10), xytext=(5, 11),
        fontsize=8.6, fontweight="bold", color="white",
        arrowprops=dict(arrowstyle="->", color="white", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#14171A", alpha=0.76, edgecolor="none"),
        zorder=8,
    )
    ax2.set_title("3×3 聚类合并为单点 + NMS", fontsize=10.5, fontweight="bold", color=C_BLUE, pad=6)
    ax2.set_xlim(-0.5, 2 * half - 0.5)
    ax2.set_ylim(2 * half - 0.5, -0.5)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)

    fig.text(0.50, 0.50, "→", ha="center", va="center", fontsize=18, fontweight="bold", color=C_BLUE)
    plt.tight_layout(w_pad=2.0)
    plt.savefig(ASSETS_DIR / "p34_bifurcation_zoom.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p34_bifurcation_zoom.png")
    return rgb, prob, skel, points, (cy, cx)


def make_p35_stack_evolution():
    """Dual-dataset unified pure-RGB S1->S5 cumulative evolution line+bar figure."""
    stages = ["S1\n基础骨架", "S2\n+Sato 细分支", "S3\n+Otsu 0.7", "S4\n+两点 RANSAC", "S5\n+保留短叶枝"]
    fire_r1 = [53.7, 90.2, 90.2, 95.1, 97.6]
    fire_map = [57.2, 89.1, 90.9, 95.8, 97.3]
    vis_r1 = [90.0, 97.5, 97.5, 100.0, 100.0]
    vis_map = [86.0, 96.3, 97.5, 100.0, 100.0]
    fire_kp = [11.1, 22.1, 28.5, 28.5, 44.0]

    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(6.55, 4.15), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(x, vis_r1, color=C_BLUE, lw=2.5, marker="s", ms=6.5, label="Vistel Rank-1（纯 RGB 自提取）", zorder=4)
    ax.plot(x, vis_map, color=C_BLUE, lw=1.3, ls="--", alpha=0.58, label="Vistel mAP", zorder=3)
    ax.plot(x, fire_r1, color=C_GREEN, lw=2.8, marker="o", ms=7.2, label="FIRE Rank-1", zorder=5)
    ax.plot(x, fire_map, color=C_GREEN, lw=1.3, ls="--", alpha=0.58, label="FIRE mAP", zorder=3)

    # Clean non-overlapping value labels
    vis_offsets = [(0, 4.2), (0, 3.8), (0, 3.8), (0, 3.8), (0, 3.8)]
    for xi, val, (dx, dy) in zip(x, vis_r1, vis_offsets):
        ax.text(xi + dx, val + dy, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.2,
                fontweight="bold", color=C_BLUE)

    fire_offsets = [(0, -7.2), (0.14, -6.5), (0.04, -6.8), (0.0, -6.8), (0.0, -7.2)]
    for xi, val, (dx, dy) in zip(x, fire_r1, fire_offsets):
        ax.text(xi + dx, val + dy, f"{val:.1f}%", ha="center", va="top", fontsize=9.4,
                fontweight="bold", color=C_GREEN)

    # Highlight the biggest leap (+36.5% from S1->S2) cleanly in white space between curves!
    ax.annotate(
        "+36.5%", xy=(0.68, 79.5), xytext=(0.28, 78.5),
        fontsize=9.6, fontweight="bold", color=C_RED, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
    )

    # Subtle keypoint count strip cleanly BELOW y=40 tick (at y=31.5) so zero overlap with '40'!
    for xi, kp in zip(x, fire_kp):
        ax.text(xi, 31.8, f"{kp:.0f} 点", ha="center", va="center", fontsize=8.4, color=C_MUTED,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#F4F6F9", edgecolor="#DDE3EC", lw=0.8))
    ax.text(-0.52, 31.8, "FIRE 均点数", ha="right", va="center", fontsize=8.0, color=C_MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.4, fontweight="bold", color=C_INK)
    ax.set_xlim(-0.48, 4.45)
    ax.set_ylim(26, 113)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_ylabel("准确率 / mAP (%)", fontsize=10.2, color=C_BODY)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
              loc="lower right", bbox_to_anchor=(0.99, 0.16), fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p35_stack_evolution.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p35_stack_evolution.png")


def make_p36_polar_assets(rgb, prob, skel, best_pt):
    """Real bifurcation with 3-ring x 16-sector polar grid + resulting 48-dim directional signature + comparison bar."""
    cy, cx = best_pt
    half = 44
    y0, y1 = int(cy - half), int(cy + half)
    x0, x1 = int(cx - half), int(cx + half)
    sub_rgb = rgb[y0:y1, x0:x1]
    sub_sk = skel[y0:y1, x0:x1]

    desc = m4.polar_histogram_descriptor(skel, prob, cx, cy)[:48].reshape(3, 16)

    fig = plt.figure(figsize=(6.45, 3.18), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.24)

    # Left: Real bifurcation with exact 3 concentric rings (6, 18, 36 px) & 16 rays!
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow((sub_rgb.astype(np.float32) * 0.72).astype(np.uint8))
    ys_s, xs_s = np.nonzero(sub_sk)
    ax1.scatter(xs_s, ys_s, s=8, color="#69F0AE", alpha=0.95, linewidths=0, zorder=4)
    center = (half, half)
    for r_px, r_lbl in [(6, "6"), (18, "18"), (36, "36 px")]:
        ax1.add_patch(Circle(center, r_px, fill=False, edgecolor="#FFFFFF", lw=1.2, ls="-", alpha=0.88, zorder=5))
    for k in range(16):
        ang = k * (2 * np.pi / 16)
        ax1.plot([half, half + 36 * np.cos(ang)], [half, half + 36 * np.sin(ang)],
                 color="#FFFFFF", lw=0.65, alpha=0.45, zorder=4)
    ax1.scatter([half], [half], s=55, color="#E53935", edgecolor="white", lw=1.4, zorder=6)
    ax1.text(half, half - 38.5, "3 环 × 16 方向", ha="center", va="bottom",
             fontsize=8.8, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#14171A", alpha=0.72, edgecolor="none"))
    ax1.set_title("分叉点邻域极坐标划分", fontsize=10.8, fontweight="bold", color=C_INK, pad=7)
    ax1.set_xlim(0, 2 * half); ax1.set_ylim(2 * half, 0)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(False)

    # Right: Resulting 3x16 directional occupancy heatmap (crystal clear visual mapping!)
    ax2 = fig.add_subplot(gs[0, 1])
    im = ax2.imshow(desc, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["内环\n0–6", "中环\n6–18", "外环\n18–36"], fontsize=8.8, color=C_BODY)
    ax2.set_xticks([0, 4, 8, 12])
    ax2.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=8.8, color=C_BODY)
    ax2.set_xlabel("16 个绝对方向扇区", fontsize=9.2, color=C_BODY)
    ax2.set_title("48 维方向直方图指纹", fontsize=10.8, fontweight="bold", color=C_BLUE, pad=7)
    for sp in ax2.spines.values():
        sp.set_color("#CFD6DF")
    ax2.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax2.grid(which="minor", color="white", lw=0.7)
    ax2.tick_params(which="minor", length=0)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p36_polar_grid_real.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p36_polar_grid_real.png")

    # Right-side slide chart: Clean truncated y-axis (70..103%) bar comparison, NO arrow, NO parentheses!
    fig, ax = plt.subplots(figsize=(5.35, 2.95), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    labels = ["Shape Context\n旋转不变", "极坐标直方图\n保留方向"]
    r1_vals = [85.4, 97.6]
    map_vals = [86.9, 97.3]
    x = np.arange(2); bw = 0.26
    ax.bar(x - bw / 2 - 0.025, r1_vals, width=bw, color=[C_GRAY, C_GREEN], label="FIRE Rank-1", zorder=3)
    ax.bar(x + bw / 2 + 0.025, map_vals, width=bw, color=["#C8CFD8", "#88C9A2"], label="FIRE mAP", zorder=3)
    for xi, (v1, v2) in enumerate(zip(r1_vals, map_vals)):
        ax.text(xi - bw / 2 - 0.025, v1 + 0.6, f"{v1:.1f}%", ha="center", va="bottom",
                fontsize=10.2, fontweight="bold", color=C_BODY if xi == 0 else C_GREEN)
        ax.text(xi + bw / 2 + 0.025, v2 + 0.6, f"{v2:.1f}%", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold", color=C_MUTED if xi == 0 else C_GREEN)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.0, fontweight="bold", color=C_INK)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(70, 104.5)
    ax.set_yticks([70, 80, 90, 100])
    ax.set_ylabel("FIRE 指标 (%)", fontsize=9.8, color=C_BODY)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.12), fontsize=9.2, ncol=2)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p36_desc_compare.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p36_desc_compare.png")


def make_p37_ransac_and_factorial():
    """Left: Intuitive Hungarian vs 2-point Similarity RANSAC diagram; Right: Clean 2x2 factorial interaction plot."""
    # --- 1. Intuitive geometric schematic: Hungarian vs 2-point Similarity RANSAC ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.85, 4.15), dpi=300)
    fig.patch.set_facecolor("white")

    # Synthetic clean bifurcation constellations (left = Query, right = shifted+slightly rotated Gallery)
    pts_q = np.array([[0.22, 0.78], [0.35, 0.56], [0.20, 0.32], [0.42, 0.25], [0.14, 0.55], [0.40, 0.76]])
    # True similarity transform (shift right by 1.15, slight dy -0.06, slight rotation 5 deg)
    ang = np.deg2rad(-5.0)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts_g_true = (pts_q[:4] - [0.30, 0.50]) @ R.T + [1.46, 0.48]
    # Add 2 spurious noise points on gallery side
    pts_g_noise = np.array([[1.22, 0.16], [1.62, 0.84]])
    pts_g = np.vstack([pts_g_true, pts_g_noise])

    for ax, is_ransac, title in [
        (ax1, False, "Hungarian 一对一匹配：仅看局部描述子，容忍矛盾错配"),
        (ax2, True, "两点相似变换 RANSAC：用统一旋转/缩放/平移剔除错配"),
    ]:
        ax.set_facecolor("white")
        ax.set_xlim(0.0, 1.80); ax.set_ylim(0.0, 1.02)
        ax.axis("off")
        # Draw two subtle circular eye outlines
        ax.add_patch(Circle((0.32, 0.50), 0.42, facecolor="#FAFBFD", edgecolor="#D5DCE6", lw=1.2))
        ax.add_patch(Circle((1.48, 0.50), 0.42, facecolor="#FAFBFD", edgecolor="#D5DCE6", lw=1.2))
        ax.text(0.32, 0.02, "Query 分叉点", ha="center", va="bottom", fontsize=8.8, color=C_MUTED)
        ax.text(1.48, 0.02, "Gallery 分叉点", ha="center", va="bottom", fontsize=8.8, color=C_MUTED)

        # True consistent correspondences (green)
        for i in range(4):
            ax.plot([pts_q[i, 0], pts_g[i, 0]], [pts_q[i, 1], pts_g[i, 1]],
                    color=C_GREEN, lw=1.8 if is_ransac else 1.4, alpha=0.88, zorder=3)
        # Chaotic false correspondences (red) — kept in Hungarian, rejected (faint dashed X) in RANSAC!
        false_pairs = [(4, 5), (5, 4)]
        for qi, gi in false_pairs:
            if not is_ransac:
                ax.plot([pts_q[qi, 0], pts_g[gi, 0]], [pts_q[qi, 1], pts_g[gi, 1]],
                        color=C_RED, lw=1.7, ls="-", alpha=0.85, zorder=4)
            else:
                ax.plot([pts_q[qi, 0], pts_g[gi, 0]], [pts_q[qi, 1], pts_g[gi, 1]],
                        color=C_RED, lw=1.1, ls=":", alpha=0.35, zorder=2)
                mx, my = 0.5 * (pts_q[qi, 0] + pts_g[gi, 0]), 0.5 * (pts_q[qi, 1] + pts_g[gi, 1])
                ax.text(mx, my, "×", ha="center", va="center", fontsize=12, fontweight="bold", color=C_RED, zorder=5)

        # Draw nodes
        ax.scatter(pts_q[:4, 0], pts_q[:4, 1], s=42, color=C_GREEN, edgecolor="white", lw=1.0, zorder=6)
        ax.scatter(pts_g[:4, 0], pts_g[:4, 1], s=42, color=C_GREEN, edgecolor="white", lw=1.0, zorder=6)
        ax.scatter(pts_q[4:, 0], pts_q[4:, 1], s=38, color=C_RED, edgecolor="white", lw=1.0, zorder=6)
        ax.scatter(pts_g[4:, 0], pts_g[4:, 1], s=38, color=C_RED, edgecolor="white", lw=1.0, zorder=6)

        if is_ransac:
            ax.text(0.90, 0.90, "统一模型 z_g = a·z_q + b\n仅保留误差 < 8 px 的一致内点",
                    ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_BLUE,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#EEF4FB", edgecolor="#C5D8EE", lw=0.9))
        else:
            ax.text(0.90, 0.90, "短叶枝新增伪点被直接计入得分",
                    ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_RED,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEFEF", edgecolor="#F0CACA", lw=0.9))
        ax.set_title(title, fontsize=10.4, fontweight="bold", color=C_BLUE if is_ransac else C_INK, loc="left", pad=4)

    plt.tight_layout(h_pad=1.0)
    plt.savefig(ASSETS_DIR / "p37_ransac_intuition.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p37_ransac_intuition.png")

    # --- 2. Clean 2x2 factorial interaction plot (R@1 and mAP side by side) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.85, 3.25), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")
    xs = [0, 1]
    x_lbls = ["Hungarian\n(局部匹配)", "RANSAC\n(几何验证)"]

    # Exact numbers from module4_results_factorial:
    # Hungarian + prune12: R1=90.2, mAP=90.9
    # Hungarian + prune0 : R1=90.2, mAP=86.6
    # RANSAC    + prune12: R1=95.1, mAP=95.8
    # RANSAC    + prune0 : R1=97.6, mAP=97.3
    for ax, title, y_p12, y_p0, is_map in [
        (ax1, "FIRE Rank-1 (%)", [90.2, 95.1], [90.2, 97.6], False),
        (ax2, "FIRE mAP (%)",    [90.9, 95.8], [86.6, 97.3], True),
    ]:
        ax.set_facecolor("white")
        ax.plot(xs, y_p12, color=C_BLUE, lw=2.3, marker="o", ms=6.5, label="剪枝 12 px（28.5 点）")
        ax.plot(xs, y_p0, color=C_ORANGE, lw=2.5, ls="--", marker="s", ms=6.5, label="保留短叶枝（44.0 点）")
        if not is_map:
            ax.text(0.0, 91.4, "90.2%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_BLUE)
            ax.text(0.0, 88.6, "90.2%", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_ORANGE)
            ax.text(1.0, 93.7, "95.1%", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_BLUE)
            ax.text(1.0, 98.7, "97.6%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_ORANGE)
        else:
            ax.text(0.0, 92.1, "90.9%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_BLUE)
            ax.text(0.0, 85.4, "86.6%", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_ORANGE)
            ax.text(1.0, 94.4, "95.8%", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_BLUE)
            ax.text(1.0, 98.4, "97.3%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_ORANGE)
            # Annotate the mAP drop under Hungarian cleanly!
            ax.annotate(
                "倒跌 -4.3%", xy=(0.04, 87.2), xytext=(0.45, 84.8),
                fontsize=8.8, fontweight="bold", color=C_RED, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
            )
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=C_INK, pad=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_lbls, fontsize=9.4, fontweight="bold", color=C_INK)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(82, 102.5)
        ax.set_yticks([85, 90, 95, 100])
        ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="y", ls="--", alpha=0.35)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.52, 1.03),
               ncol=2, fontsize=9.2)
    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=1.8)
    plt.savefig(ASSETS_DIR / "p37_factorial_2x2.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p37_factorial_2x2.png")


def find_ransac_inliers(query_points, query_descriptors, gallery_points, gallery_descriptors, cfg):
    """Exact same 2-point similarity RANSAC as Module 4, also returning the refined (qi, gi) inlier pairs."""
    similarity = query_descriptors @ gallery_descriptors.T
    correspondences = m4._candidate_correspondences(similarity, threshold=0.35, max_correspondences=cfg.max_correspondences)
    q_index = np.asarray([item[0][0] for item in correspondences], dtype=np.int32)
    g_index = np.asarray([item[0][1] for item in correspondences], dtype=np.int32)
    weights = np.asarray([item[1] for item in correspondences], dtype=np.float64)
    qc = query_points[q_index, 1] + 1j * query_points[q_index, 0]
    gc = gallery_points[g_index, 1] + 1j * gallery_points[g_index, 0]
    pair_i, pair_j = np.triu_indices(len(correspondences), k=1)
    valid = (q_index[pair_i] != q_index[pair_j]) & (g_index[pair_i] != g_index[pair_j])
    pair_i, pair_j = pair_i[valid], pair_j[valid]
    vq, vg = qc[pair_j] - qc[pair_i], gc[pair_j] - gc[pair_i]
    usable = np.abs(vq) >= 6.0
    pair_i, pair_j, vq, vg = pair_i[usable], pair_j[usable], vq[usable], vg[usable]
    sr = vg / vq
    usable = (np.abs(sr) >= cfg.ransac_scale_min) & (np.abs(sr) <= cfg.ransac_scale_max)
    pair_i, pair_j, sr = pair_i[usable], pair_j[usable], sr[usable]
    trans = gc[pair_i] - sr * qc[pair_i]
    res = np.abs(sr[:, None] * qc[None, :] + trans[:, None] - gc[None, :])
    inlier_mask = res < cfg.ransac_tolerance
    inlier_count = inlier_mask.sum(axis=1)
    inlier_weight = (inlier_mask * weights[None, :]).sum(axis=1)
    best = int(np.lexsort((inlier_weight, inlier_count))[-1])
    inliers = inlier_mask[best]
    count = int(inlier_count[best])
    qi_pts = query_points[q_index[inliers]][:, :2]
    gi_pts = gallery_points[g_index[inliers]][:, :2]
    x, y, u, v = qi_pts[:, 1], qi_pts[:, 0], gi_pts[:, 1], gi_pts[:, 0]
    design = np.zeros((2 * count, 4), dtype=np.float64)
    target = np.zeros(2 * count, dtype=np.float64)
    design[0::2, 0] = x; design[0::2, 1] = -y; design[0::2, 2] = 1.0
    design[1::2, 0] = y; design[1::2, 1] = x;  design[1::2, 3] = 1.0
    target[0::2] = u; target[1::2] = v
    sol, *_ = np.linalg.lstsq(design, target, rcond=None)
    a, b = complex(sol[0], sol[1]), complex(sol[2], sol[3])
    refined = np.abs(a * qc + b - gc) < cfg.ransac_tolerance
    count = int(refined.sum())
    score = float(count + 0.25 * weights[refined].mean() + 0.05 * weights[refined].sum() / max(len(query_points), 1))
    pairs = list(zip(q_index[refined].tolist(), g_index[refined].tolist()))
    return score, count, pairs


def draw_real_ransac_pair(q_id: str, g_id: str, out_name: str, line_color: str):
    """Run exact Module 4 RANSAC on (q_id, g_id) and render clean pure-white pair with circular cutouts + crisp inlier lines!"""
    cfg = m4.Config()
    rgb_q, _, _, _, _, _, pts_q, desc_q = compute_full_fire(q_id)
    rgb_g, _, _, _, _, _, pts_g, desc_g = compute_full_fire(g_id)
    score, n_inliers, inlier_pairs = find_ransac_inliers(pts_q, desc_q, pts_g, desc_g, cfg)
    print(f"    [REAL RANSAC] {q_id} vs {g_id}: score={score:.2f}, inliers={n_inliers}")

    # Compose two clean circular cutouts floating on pure white with a neat gap between them
    gap = 48
    H, W = 512, 512 * 2 + gap
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    q_rgba = to_circle_rgba(rgb_q, radius_frac=0.462)
    g_rgba = to_circle_rgba(rgb_g, radius_frac=0.462)

    def paste_rgba(dst, rgba, ox):
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        dst[:, ox:ox+512] = (rgba[..., :3] * a + 255.0 * (1.0 - a)).astype(np.uint8)

    paste_rgba(canvas, q_rgba, 0)
    paste_rgba(canvas, g_rgba, 512 + gap)

    fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=280)
    fig.patch.set_facecolor("white")
    ax.imshow(canvas)
    ax.axis("off")

    for qi, gi in inlier_pairs:
        qy, qx = pts_q[qi, 0], pts_q[qi, 1]
        gy, gx = pts_g[gi, 0], pts_g[gi, 1] + 512 + gap
        ax.plot([qx, gx], [qy, gy], color=line_color, lw=1.45, alpha=0.90, zorder=4)
        ax.scatter([qx, gx], [qy, gy], s=26, color="#E53935", edgecolor="white", lw=0.8, zorder=5)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / out_name, dpi=280, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close()
    print("  [ASSET 3.2]", out_name)
    return score, n_inliers


def make_p38_matches():
    """Find a dramatic large-shift FIRE success (e.g. eye_16 which failed in 2.1 HOG!) + sole failure eye_24!"""
    # Check top5_final_fire.csv for eye_16 & eye_24 exact gallery IDs
    top5_path = MOD4_DIR / "module4_results_final" / "top5_final_fire.csv"
    rows = list(csv.DictReader(top5_path.open(encoding="utf-8-sig")))

    def get_pair(qid, rank_target):
        for r in rows:
            if r["query_id"] == qid and int(r["rank"]) == rank_target:
                return r["gallery_id"], float(r["score"]), int(r["inliers"]), int(r["correct"])
        return None

    # Check eye_16 (disc out of frame in 2.1 HOG!) and eye_00
    g_16, s_16, in_16, c_16 = get_pair("fire_eye_16_img0", 1)
    g_00, s_00, in_00, c_00 = get_pair("fire_eye_00_img0", 1)
    print(f"  [CHECK] fire_eye_16_img0 -> {g_16} (score={s_16:.2f}, inliers={in_16}, ok={c_16})")
    print(f"  [CHECK] fire_eye_00_img0 -> {g_00} (score={s_00:.2f}, inliers={in_00}, ok={c_00})")

    # Pick fire_eye_16_img0 if it has >=8 inliers (dramatic large-shift P-class!), else eye_00
    draw_real_ransac_pair("fire_eye_00_img0", g_00, "p38_match_fire_ok00.png", "#00A870")
    draw_real_ransac_pair("fire_eye_16_img0", g_16, "p38_match_fire_ok16.png", "#00A870")

    # Sole failure: fire_eye_24_img0 -> wrong rank 1 vs true rank 5
    g_24_w, _, _, _ = get_pair("fire_eye_24_img0", 1)
    g_24_t, _, _, _ = get_pair("fire_eye_24_img0", 5)
    draw_real_ransac_pair("fire_eye_24_img0", g_24_w, "p38_match_fail_wrong.png", "#D93025")
    draw_real_ransac_pair("fire_eye_24_img0", g_24_t, "p38_match_fail_true.png", "#1E4E8C")


def make_p39_aa_3routes():
    """
    AA 4-bar ranked leaderboard for Section 3.2:
      - Prior routes (2.1 HOG, 2.2 ResNet50): keep ONLY their final bars (no arrows!) as clean benchmarks
      - Active route (3.2 血管结构): baseline + final bars with ONE clean green leapfrog arc!
    """
    from make_ppt_assets_v7 import ROUTE_COLORS, draw_top_rounded_bar

    entries = [
        {"route_id": "2.1", "label": "2.1 HOG\n最终",     "score_v": 100.0, "score_f": 87.8, "is_final": True},
        {"route_id": "2.2", "label": "2.2 ResNet\n最终",  "score_v": 95.0,  "score_f": 65.9, "is_final": True},
        {"route_id": "3.2", "label": "3.2 血管\n最终",    "score_v": 100.0, "score_f": 97.6, "is_final": True},
        {"route_id": "3.2", "label": "3.2 血管\n基线",    "score_v": 90.0,  "score_f": 53.7, "is_final": False},
    ]
    ROUTE_COLORS["3.2"] = {"final": "#2B8A56", "base": "#8CC8A5", "name": "3.2 血管结构关键点"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.35), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    n = len(entries)
    bw = 0.56
    xlim_pad = 0.62
    x_span = (n - 1) + 2 * xlim_pad
    y_max_lim = 136.0
    rx = 0.068
    ry = rx * (y_max_lim / x_span) * (5.2 / 3.35)

    for ax, ds_title, score_key in [
        (ax1, "Vistel（40 眼 · 纯 RGB 输入）", "score_v"),
        (ax2, "FIRE（41 眼 · 纯 RGB 输入）", "score_f"),
    ]:
        ax.set_facecolor("white")
        ax.set_title(ds_title, fontsize=12.4, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
        ax.spines["left"].set_color("#DCE2EA")
        ax.spines["bottom"].set_color("#C5CDD8")
        ax.spines["bottom"].set_linewidth(1.1)

        # Sort descending; on Vistel 100.0 tie, put active route 3.2 first then 2.1!
        ordered = sorted(
            entries,
            key=lambda e: (-e[score_key], 0 if e["route_id"] == "3.2" else (1 if e["route_id"] == "2.1" else 2), 0 if e["is_final"] else 1),
        )
        xs = np.arange(n, dtype=float)
        heights = [e[score_key] for e in ordered]

        for i, e in enumerate(ordered):
            rc = ROUTE_COLORS[e["route_id"]]
            col = rc["final"] if e["is_final"] else rc["base"]
            h = e[score_key]
            draw_top_rounded_bar(ax, xs[i], h, bw, col, rx=rx, ry=ry, zorder=3)
            ax.text(xs[i], h * 0.50, f"{h:.1f}", ha="center", va="center",
                    fontsize=11.5, fontweight="bold", color="white", zorder=4)

        # Draw ONLY the active 3.2 green leapfrog arc!
        i_from = next(idx for idx, e in enumerate(ordered) if e["route_id"] == "3.2" and not e["is_final"])
        i_to = next(idx for idx, e in enumerate(ordered) if e["route_id"] == "3.2" and e["is_final"])
        col = ROUTE_COLORS["3.2"]["final"]
        x0, x1 = xs[i_from], xs[i_to]
        h0, h1 = heights[i_from], heights[i_to]
        gain = h1 - h0
        h_between = max(heights[min(i_from, i_to) : max(i_from, i_to) + 1])

        y0 = h0 + 3.0
        y1 = h1 + 3.0
        y_peak = h_between + 15.5
        x_mid = 0.5 * (x0 + x1)
        y_ctrl = 2.0 * y_peak - 0.5 * (y0 + y1)

        curve_path = MplPath([(x0, y0), (x_mid, y_ctrl), (x1, y1)],
                             [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
        ax.add_patch(FancyArrowPatch(path=curve_path, arrowstyle="-|>", mutation_scale=16,
                                     lw=2.6, color=col, zorder=6, shrinkA=0, shrinkB=0))

        ts = np.linspace(0.0, 1.0, 200)
        bx = (1.0 - ts) ** 2 * x0 + 2.0 * (1.0 - ts) * ts * x_mid + ts ** 2 * x1
        by = (1.0 - ts) ** 2 * y0 + 2.0 * (1.0 - ts) * ts * y_ctrl + ts ** 2 * y1
        idx_pk = int(np.argmax(by))
        ax.text(float(bx[idx_pk]), float(by[idx_pk]) + 2.6, f"+{gain:.1f}%",
                ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=col, zorder=7)

        ax.set_xticks(xs)
        ax.set_xticklabels([e["label"] for e in ordered], fontsize=10.2, fontweight="bold", color=C_INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-xlim_pad, (n - 1) + xlim_pad)
        ax.set_ylim(0, y_max_lim)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.8, colors=C_MUTED)

    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.8, color=C_BODY)

    legend_handles = [
        Patch(facecolor=ROUTE_COLORS["3.2"]["final"], edgecolor="none", label="3.2 血管结构（浅绿为基线）"),
        Patch(facecolor=ROUTE_COLORS["2.1"]["final"], edgecolor="none", label="2.1 传统全局 (HOG)"),
        Patch(facecolor=ROUTE_COLORS["2.2"]["final"], edgecolor="none", label="2.2 深度全局 (ResNet50)"),
    ]
    fig.legend(handles=legend_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=3, fontsize=10.0, handlelength=1.2, handleheight=0.9, columnspacing=1.8)

    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.4)
    plt.savefig(ASSETS_DIR / "p39_aa_leapfrog_3routes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.2] p39_aa_leapfrog_3routes.png")


if __name__ == "__main__":
    rgb, prob, skel, points, best_pt = make_p34_pipeline_assets()
    make_p35_stack_evolution()
    make_p36_polar_assets(rgb, prob, skel, best_pt)
    make_p37_ransac_and_factorial()
    make_p38_matches()
    make_p39_aa_3routes()
    print("All Section 3.2 visual assets generated successfully!")
