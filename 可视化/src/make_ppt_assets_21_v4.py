"""
Generate upgraded, crystal-clear pure-white-canvas visual assets for Section 2.1 (P13-P20 in v4):
  - Intuitive descending 6-feature mean Top-1 accuracy bar chart (HOG #1 longest bar at top!)
  - Real 61.3% extreme shift eye pair (FIRE P15_1 vs P15_2, rot=3.6 deg) + clean range bar chart
  - Clean 3-column vertical grid+zoom shift demo + separate shift-1-cell fix demo
  - Real 3-clue optic-disc localization heatmaps directly from retina/disc.py (bright + dense + point -> peak!)
  - All 3 shifted disc-aligned pairs (fire_eye_06, 10, 17)
  - Full 6-tile structure ablation visual grid (no repeated rotation curve!)
"""
import os
import sys
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
REPO_DIR = os.path.join(PROJECT_DIR, "ref_repos", "GlobalFeature")
DATA_DIR = Path(os.path.join(PROJECT_DIR, "data_clean"))
ASSETS_DIR = os.path.join(PROJECT_DIR, "ppt_assets")
RAW_FIRE_IMG = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\FIRE\Images"
RAW_FIRE_GT = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\FIRE\Ground Truth"
os.makedirs(ASSETS_DIR, exist_ok=True)

sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
from ml_preprocess import imread_bgr, apply_strict_inscribed_circle
from main import DISC_SIDE, STEPS
from retina.data import load
from retina.disc import find_disc, N as DISC_N, W_BRIGHT, W_DENSE, W_POINT
from retina.hog import crop, hog, similarity
from retina.preprocess import circle, enhance_vessels, eye_mask, read, blur_inside, line_response
from parts_test import split, variants

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#1E4E8C"
C_RED = "#C62828"
C_GREEN = "#1E7A3E"
C_AMBER = "#B45309"
C_GRAY = "#8C95A1"
C_INK = "#14171A"
C_BODY = "#3D444D"


def save_png(name: str, arr: np.ndarray):
    path = os.path.join(ASSETS_DIR, name)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(path)
    print("  [ASSET 2.1 v4]", name, arr.shape)


def to_circle_bgra(bgr: np.ndarray, size: int = 360, r_frac: float = 0.466, pad_frac: float = 0.028):
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:size, :size]
    dist = np.hypot(xx - (size - 1) * 0.5, yy - (size - 1) * 0.5)
    alpha = np.clip((r_frac * size - dist + 0.6) / 1.2, 0.0, 1.0)
    pad = int(pad_frac * size)
    return np.dstack([im, (alpha * 255).astype(np.uint8)])[pad:size - pad, pad:size - pad]


def main():
    print("Generating upgraded Section 2.1 v4 assets...")
    vistel = load("Vistel", DATA_DIR)
    fire = load("FIRE", DATA_DIR)
    path_map = {p.stem: p for ds in (vistel, fire) for p in ds.queries + ds.gallery}
    results_dir = Path(REPO_DIR) / "results"
    details = {}
    for r in csv.DictReader((results_dir / "details.csv").open(encoding="utf-8-sig")):
        details[r["步骤"], Path(r["查询"]).stem] = (Path(r["返回"]).stem, r["是否正确"] == "对")

    # ------------------------------------------------------------
    # 1. P13 (Feature selection): Intuitive 6-feature mean Top-1 accuracy bar chart (HOG #1 at top!)
    # ------------------------------------------------------------
    fc = list(csv.DictReader((results_dir / "feature_compare.csv").open(encoding="utf-8-sig")))
    by_feat = defaultdict(list)
    for r in fc:
        v, f = float(r["Vistel 准确率%"]), float(r["FIRE 准确率%"])
        by_feat[r["特征"]].append((v * 40 + f * 41) / 81.0)
    feat_means = sorted([(k, float(np.mean(vs))) for k, vs in by_feat.items()], key=lambda x: x[1])
    # Ascending for barh so highest (HOG) sits at the very TOP!
    disp_map = {"HOG": "HOG（采用）", "Gabor": "Gabor 纹理", "缩略图": "缩略图",
                "DCT": "DCT 频率", "LBP": "LBP 纹理", "颜色直方图": "颜色直方图"}
    f_labels = [disp_map.get(k, k) for k, _ in feat_means]
    f_vals = [v for _, v in feat_means]
    f_cols = [C_BLUE if k == "HOG" else "#B0BAC7" for k, _ in feat_means]

    fig, ax = plt.subplots(figsize=(5.6, 2.70), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y = np.arange(len(f_labels))
    ax.barh(y, f_vals, height=0.54, color=f_cols)
    ax.set_yticks(y)
    ax.set_yticklabels(f_labels, fontsize=10.5, color=C_INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(C_BLUE)
    ax.set_xlim(0, 94)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("双库 81 张查询图平均准确率（%，全条件均值）", fontsize=9.8, color=C_BODY)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="x", ls="--", alpha=0.35)
    for i, (val, (raw_k, _)) in enumerate(zip(f_vals, feat_means)):
        is_hog = (raw_k == "HOG")
        ax.text(val + 1.2, i, f"{val:.1f}%", va="center", fontsize=10,
                fontweight="bold" if is_hog else "normal",
                color=C_BLUE if is_hog else C_BODY)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p13_feature_mean_acc.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1 v4] p13_feature_mean_acc.png")

    # ------------------------------------------------------------
    # 2. P14 (Rotation check -> 61.3% shift): Real P15_1 vs P15_2 extreme shift pair + clean range bars!
    # ------------------------------------------------------------
    p15_1 = apply_strict_inscribed_circle(imread_bgr(os.path.join(RAW_FIRE_IMG, "P15_1.jpg")), 0.462)
    p15_2 = apply_strict_inscribed_circle(imread_bgr(os.path.join(RAW_FIRE_IMG, "P15_2.jpg")), 0.462)
    pts_p15 = np.loadtxt(os.path.join(RAW_FIRE_GT, "control_points_P15_1_2.txt"))
    # Draw crisp shared landmark crosshairs + displacement reference on resized 420x420 images
    sz_p14 = 420
    scale = sz_p14 / 2912.0
    im1 = cv2.resize(p15_1, (sz_p14, sz_p14), interpolation=cv2.INTER_AREA)
    im2 = cv2.resize(p15_2, (sz_p14, sz_p14), interpolation=cv2.INTER_AREA)
    # Highlight 3 well-spaced GT matched vessel landmarks in bright cyan + center crosshair
    c1 = (int(pts_p15[:, 0].mean() * scale), int(pts_p15[:, 1].mean() * scale))
    c2 = (int(pts_p15[:, 2].mean() * scale), int(pts_p15[:, 3].mean() * scale))
    for im_x, pt_c, pts_xy in [(im1, c1, pts_p15[:, :2]), (im2, c2, pts_p15[:, 2:])]:
        # Center dashed-like faint reference crosshair of image frame
        cv2.line(im_x, (sz_p14 // 2 - 14, sz_p14 // 2), (sz_p14 // 2 + 14, sz_p14 // 2), (210, 210, 210), 1, cv2.LINE_AA)
        cv2.line(im_x, (sz_p14 // 2, sz_p14 // 2 - 14), (sz_p14 // 2, sz_p14 // 2 + 14), (210, 210, 210), 1, cv2.LINE_AA)
        # Draw matched landmark cluster bounding highlight so viewer immediately sees the SAME vessel zone jump across the frame!
        xs = pts_xy[:, 0] * scale
        ys = pts_xy[:, 1] * scale
        for xk, yk in zip(xs, ys):
            cv2.circle(im_x, (int(xk), int(yk)), 5, (255, 235, 0), -1, cv2.LINE_AA)
            cv2.circle(im_x, (int(xk), int(yk)), 6, (20, 20, 20), 1, cv2.LINE_AA)
    save_png("p14_shift_p15_1.png", to_circle_bgra(im1, sz_p14, r_frac=0.460))
    save_png("p14_shift_p15_2.png", to_circle_bgra(im2, sz_p14, r_frac=0.460))

    # Clean, instantly readable 2-panel horizontal range summary (mean + max, NO confusing boxplots!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 1.95), dpi=300, gridspec_kw={"width_ratios": [1, 1.35]})
    fig.patch.set_facecolor("white")
    ds_lbls = ["Vistel", "FIRE-P", "FIRE-S/A"]
    y3 = np.arange(3)

    # Left: Rotation (deg) — tiny bars!
    rot_mean = [2.7, 1.9, 1.1]
    rot_max = [5.9, 6.8, 4.7]
    ax1.set_facecolor("white")
    ax1.barh(y3, rot_max, height=0.42, color="#D8E0EB", label="最大")
    ax1.barh(y3, rot_mean, height=0.42, color=C_BLUE, label="均值")
    ax1.axvline(7.0, color=C_RED, ls="--", lw=1.0)
    ax1.set_yticks(y3)
    ax1.set_yticklabels(ds_lbls, fontsize=9.5, color=C_INK)
    ax1.set_xlim(0, 12.8)
    ax1.set_xlabel("同眼旋转角 (°)", fontsize=9.5, color=C_BODY)
    ax1.spines["left"].set_color("#CFD6DF"); ax1.spines["bottom"].set_color("#CFD6DF")
    for i, mx in enumerate(rot_max):
        # Place <=5.9° & <=6.8° cleanly right of the dashed 7.0 line or compact inside? Even cleaner: inside/right with white halo!
        tx = 7.35 if mx >= 5.5 else mx + 0.35
        ax1.text(tx, i, f"≤{mx:.1f}°", va="center", fontsize=8.8, color=C_BODY)
    ax1.text(7.35, 2.38, "全库 < 7°", fontsize=8.8, fontweight="bold", color=C_RED)

    # Right: Center translation shift (%) — huge bars!
    sh_mean = [16.9, 27.6, 1.7]
    sh_max = [59.7, 61.3, 8.9]
    ax2.set_facecolor("white")
    ax2.barh(y3, sh_max, height=0.42, color="#F6CACA", label="最大")
    ax2.barh(y3, sh_mean, height=0.42, color=C_RED, label="均值")
    ax2.set_yticks(y3)
    ax2.set_yticklabels(["", "", ""])
    ax2.set_xlim(0, 82)
    ax2.set_xlabel("同眼中心平移占比 (%)", fontsize=9.5, color=C_BODY)
    ax2.spines["left"].set_color("#CFD6DF"); ax2.spines["bottom"].set_color("#CFD6DF")
    for i, (mn, mx) in enumerate(zip(sh_mean, sh_max)):
        ax2.text(mx + 1.2, i, f"最高 {mx:.1f}%", va="center", fontsize=9,
                 fontweight="bold" if mx > 50 else "normal",
                 color=C_RED if mx > 50 else C_BODY)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.8, ncol=2)
    plt.tight_layout(w_pad=1.6)
    plt.savefig(os.path.join(ASSETS_DIR, "p14_geo_summary_bars.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1 v4] p14_geo_summary_bars.png")

    # ------------------------------------------------------------
    # 3. P16: Real 3-clue optic-disc localization heatmaps from retina/disc.py!
    # ------------------------------------------------------------
    im_d = read(path_map["fire_eye_06_img0"])
    mk_d = eye_mask(im_d)
    g = np.log(cv2.resize(im_d, (DISC_N, DISC_N), interpolation=cv2.INTER_AREA)[..., 1].astype(np.float32) + 8)
    m = (cv2.resize(mk_d, (DISC_N, DISC_N), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    R = np.sqrt(m.sum() / np.pi)
    g = np.where(m > 0, g, blur_inside(g, m, 4))
    bright = blur_inside(g, m, 0.07 * R) - blur_inside(g, m, 0.25 * R)
    (v1, a1), (v2, a2) = line_response(g, 1.2), line_response(g, 2.0)
    vessel, angle = np.maximum(v1, v2), np.where(v2 > v1, a2, a1)
    inner = cv2.erode(m, np.ones((5, 5)))
    vessel = vessel * inner
    vessel = np.minimum(vessel / (np.quantile(vessel[inner > 0], 0.97) + 1e-6), 1)
    vessel[vessel < 0.25] = 0
    dense = blur_inside(vessel, m, 0.10 * R)
    h = (int(1.4 * R) | 1) // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
    dist, direction = np.hypot(xx, yy) / R, np.arctan2(yy, xx)
    ring = np.exp(-((dist - 0.425) / 0.275) ** 2 * 1.5) * (dist > 0.03)
    ring /= ring.sum()
    conv = lambda a, k: cv2.filter2D(a.astype(np.float32), cv2.CV_32F, k.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    point = (conv(vessel * np.cos(2 * angle), ring * np.cos(2 * direction))
             + conv(vessel * np.sin(2 * angle), ring * np.sin(2 * direction))) / np.maximum(conv(m, ring), 0.35)
    norm = lambda a: (a - a[m > 0].mean()) / (a[m > 0].std() + 1e-6)
    score = W_BRIGHT * norm(bright) + W_DENSE * norm(dense) + W_POINT * norm(point)

    def render_clue(arr, cmap=cv2.COLORMAP_INFERNO):
        vals = arr[m > 0]
        lo, hi = np.percentile(vals, [5, 99.5])
        u8 = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        vis = cv2.applyColorMap(u8, cmap)
        vis[m == 0] = 0
        return to_circle_bgra(cv2.resize(vis, (300, 300), interpolation=cv2.INTER_CUBIC), 300, r_frac=0.455)

    save_png("p16_clue_bright.png", render_clue(bright))
    save_png("p16_clue_dense.png", render_clue(dense))
    save_png("p16_clue_point.png", render_clue(point))

    # Final fused score with detected optic-disc yellow box overlaid on real photo!
    cy, cx = np.unravel_index(np.argmax(np.where(m > 0, score, -np.inf)), score.shape)
    c_img = ((cx + 0.5) * im_d.shape[1] / DISC_N, (cy + 0.5) * im_d.shape[0] / DISC_N)
    side_d = DISC_SIDE * circle(mk_d)[2]
    res_im = im_d.copy()
    p1 = (int(c_img[0] - side_d / 2), int(c_img[1] - side_d / 2))
    p2 = (int(c_img[0] + side_d / 2), int(c_img[1] + side_d / 2))
    cv2.rectangle(res_im, p1, p2, (0, 235, 255), 7)
    cv2.circle(res_im, (int(c_img[0]), int(c_img[1])), 8, (0, 235, 255), -1, cv2.LINE_AA)
    save_png("p16_clue_final.png", to_circle_bgra(res_im, 300, r_frac=0.460))

    # ------------------------------------------------------------
    # 4. P17: 3rd shifted aligned pair (fire_eye_17_img0)
    # ------------------------------------------------------------
    def disc_box_and_vessel(stem):
        im = read(path_map[stem])
        mk = eye_mask(im)
        c, side = find_disc(im, mk), DISC_SIDE * circle(mk)[2]
        p1, p2 = (int(c[0] - side / 2), int(c[1] - side / 2)), (int(c[0] + side / 2), int(c[1] + side / 2))
        boxed = im.copy()
        cv2.rectangle(boxed, p1, p2, (0, 235, 255), 6)
        v_crop = crop(enhance_vessels(im, mk), c, side, 260)
        return cv2.resize(boxed, (280, 280), interpolation=cv2.INTER_AREA), v_crop

    g_stem3 = details[STEPS[3], "fire_eye_17_img0"][0]
    bq3, vq3 = disc_box_and_vessel("fire_eye_17_img0")
    bg3, vg3 = disc_box_and_vessel(g_stem3)
    save_png("p14_ex3_q.png", bq3)
    save_png("p14_ex3_g.png", bg3)
    save_png("p14_ex3_vq.png", vq3)
    save_png("p14_ex3_vg.png", vg3)

    # ------------------------------------------------------------
    # 5. P19: Complete 6-tile structure ablation visuals (add only_outline & no_vessel!)
    # ------------------------------------------------------------
    im_p = read(path_map["vistel14_left_0"])
    mk_p = eye_mask(im_p)
    vs_p = enhance_vessels(im_p, mk_p)
    disc_p = find_disc(im_p, mk_p)
    R_p = circle(mk_p)[2]
    side_p = DISC_SIDE * R_p
    vars_p = variants(im_p, mk_p, vs_p, disc_p, R_p, seed=0)
    save_png("p16_part_outline.png", crop(vars_p["只留视盘轮廓"][0], vars_p["只留视盘轮廓"][1], side_p, 240))
    save_png("p16_part_no_vessel.png", crop(vars_p["去掉血管"][0], disc_p, side_p, 240))

    print("All upgraded Section 2.1 v4 assets generated successfully!")


if __name__ == "__main__":
    main()
