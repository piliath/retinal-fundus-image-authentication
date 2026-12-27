"""
Generate clean, pure-white-canvas visual assets for Section 2.1 (Traditional Global Features, Slides P11-P17).
Reuses teammate's GlobalFeature code & real CSV results while stripping all redundant matplotlib titles/labels
so typography remains 100% unified native Microsoft YaHei inside PowerPoint.
"""
import os
import sys
import csv
import json
import math
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
REPO_DIR = os.path.join(PROJECT_DIR, "ref_repos", "GlobalFeature")
DATA_DIR = Path(os.path.join(PROJECT_DIR, "data_clean"))
ASSETS_DIR = os.path.join(PROJECT_DIR, "ppt_assets")
RAW_FIRE_GT = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\FIRE\Ground Truth"
os.makedirs(ASSETS_DIR, exist_ok=True)

sys.path.insert(0, REPO_DIR)
from main import DISC_SIDE, SHIFT, STEPS
from retina.data import load
from retina.disc import find_disc
from retina.hog import crop, hog, similarity
from retina.preprocess import circle, enhance_vessels, eye_mask, read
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
C_GRAY = "#7A828E"
C_INK = "#14171A"
C_BODY = "#3D444D"


def save_png(name: str, bgr_or_bgra: np.ndarray):
    path = os.path.join(ASSETS_DIR, name)
    ok, buf = cv2.imencode(".png", bgr_or_bgra)
    assert ok
    buf.tofile(path)
    print("  [ASSET 2.1]", name, bgr_or_bgra.shape)


def to_circle_bgra(bgr: np.ndarray, size: int = 360, r_frac: float = 0.466, pad_frac: float = 0.028):
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:size, :size]
    dist = np.hypot(xx - (size - 1) * 0.5, yy - (size - 1) * 0.5)
    alpha = np.clip((r_frac * size - dist + 0.6) / 1.2, 0.0, 1.0)
    pad = int(pad_frac * size)
    return np.dstack([im, (alpha * 255).astype(np.uint8)])[pad:size - pad, pad:size - pad]


def draw_hog_rosette(vessel_128: np.ndarray, mask_128: np.ndarray, out_sz: int = 360) -> np.ndarray:
    """Visualize actual 8x8 cell 9-bin gradient orientations directly over the vessel map."""
    f = vessel_128.astype(np.float32)
    dx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(dx, dy)
    mag[cv2.erode(mask_128, np.ones((5, 5), np.uint8)) == 0] = 0
    bins = 9
    ang = np.mod(np.arctan2(dy, dx), np.pi) * (bins / np.pi)
    low = np.floor(ang).astype(int) % bins
    frac = ang - np.floor(ang)
    cell = 16
    n = 128 // cell
    hist = np.zeros((n, n, bins), np.float32)
    for r in range(n):
        for c in range(n):
            m_c = mag[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            l_c = low[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            f_c = frac[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            for b in range(bins):
                hist[r, c, b] += m_c[l_c == b].sum() * (1.0 - f_c[l_c == b]).mean() if (l_c == b).any() else 0
                hist[r, c, (b + 1) % bins] += (m_c[l_c == b] * f_c[l_c == b]).sum()
    # Canvas: dimmed vessel map + crisp 8x8 grid + glowing cyan-gold orientation ticks
    bg = cv2.resize(vessel_128, (out_sz, out_sz), interpolation=cv2.INTER_CUBIC)
    vis = cv2.cvtColor((bg.astype(np.float32) * 0.42).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    step = out_sz / n
    for k in range(1, n):
        p = int(round(k * step))
        cv2.line(vis, (p, 0), (p, out_sz), (65, 72, 82), 1)
        cv2.line(vis, (0, p), (out_sz, p), (65, 72, 82), 1)
    hmax = np.percentile(hist[hist > 0], 96) if (hist > 0).any() else 1.0
    for r in range(n):
        for c in range(n):
            cy = (r + 0.5) * step
            cx = (c + 0.5) * step
            for b in range(bins):
                val = min(hist[r, c, b] / (hmax + 1e-6), 1.0)
                if val < 0.12:
                    continue
                # Line tangent direction is perpendicular to gradient (or plot gradient orientation directly: tangent aligns with vessel!)
                theta = (b + 0.5) * np.pi / bins + np.pi / 2.0
                L = val * (step * 0.44)
                x1, y1 = int(round(cx - L * np.cos(theta))), int(round(cy - L * np.sin(theta)))
                x2, y2 = int(round(cx + L * np.cos(theta))), int(round(cy + L * np.sin(theta)))
                col = (255, int(190 + 65 * val), int(40 + 180 * val))  # bright cyan-gold
                cv2.line(vis, (x1, y1), (x2, y2), col, 2 if val > 0.45 else 1, cv2.LINE_AA)
    return vis


def main():
    print("Generating Section 2.1 assets...")
    vistel = load("Vistel", DATA_DIR)
    fire = load("FIRE", DATA_DIR)
    path_map = {p.stem: p for ds in (vistel, fire) for p in ds.queries + ds.gallery}
    results_dir = Path(REPO_DIR) / "results"
    details = {}
    for r in csv.DictReader((results_dir / "details.csv").open(encoding="utf-8-sig")):
        details[r["步骤"], Path(r["查询"]).stem] = (Path(r["返回"]).stem, r["是否正确"] == "对")

    # ------------------------------------------------------------
    # P11: Feature winrate bar chart + 3-step visual of HOG (Raw -> Vessel -> HOG 8x8 orientations)
    # ------------------------------------------------------------
    feats = ["缩略图", "Gabor 纹理", "DCT 频率", "颜色直方图", "LBP 纹理"]
    wins = [28, 29, 30, 34, 35]
    fig, ax = plt.subplots(figsize=(5.6, 2.55), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y = np.arange(len(feats))
    ax.barh(y, wins, height=0.52, color=C_BLUE, alpha=0.88)
    ax.axvline(36, color="#CFD6DF", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"vs {f}" for f in feats], fontsize=10.5, color=C_INK)
    ax.set_xlim(0, 43)
    ax.set_xticks([0, 12, 24, 36])
    ax.set_xlabel("HOG 胜出条件数（共 36 组外部条件）", fontsize=10, color=C_BODY)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="x", ls="--", alpha=0.35)
    for i, w in enumerate(wins):
        ax.text(w + 0.7, i, f"{w} / 36", va="center", fontsize=10, fontweight="bold", color=C_BLUE)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p11_feature_winrate.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1] p11_feature_winrate.png")

    img0 = read(path_map["vistel0_left_0"])
    m0 = eye_mask(img0)
    v0 = enhance_vessels(img0, m0)
    cx0, cy0, R0 = circle(m0)
    v0_128 = crop(v0, (cx0, cy0), 2 * R0, 128)
    m0_128 = crop(m0, (cx0, cy0), 2 * R0, 128, interp=cv2.INTER_NEAREST)
    save_png("p11_step1_raw.png", to_circle_bgra(img0, 320))
    save_png("p11_step2_vessel.png", to_circle_bgra(cv2.cvtColor(v0, cv2.COLOR_GRAY2BGR), 320))
    save_png("p11_step3_hog_vis.png", to_circle_bgra(draw_hog_rosette(v0_128, m0_128, 320), 320, r_frac=0.485, pad_frac=0.01))

    # ------------------------------------------------------------
    # P12: Rotation vs Shift real boxplot (clean white palette matching Chapter 1!)
    # ------------------------------------------------------------
    v_meta = json.load(open(DATA_DIR / "vistel" / "metadata.json", encoding="utf-8"))
    v_by_eye = {}
    for fn, info in v_meta.items():
        o, fv = info["optic"], info["fovea"]
        ox, oy = (o["x0"] + o["x1"]) * 0.5, (o["y0"] + o["y1"]) * 0.5
        v_by_eye.setdefault(info["eye_id"], []).append((info["od_fovea_angle_deg"], (ox + fv["x"]) * 0.5, (oy + fv["y"]) * 0.5))
    v_rots, v_shifts = [], []
    for pts in v_by_eye.values():
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                v_rots.append(abs(pts[i][0] - pts[j][0]))
                v_shifts.append(math.hypot(pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]) * 100.0)
    f_rots_s, f_shifts_s, f_rots_p, f_shifts_p = [], [], [], []
    for fn in sorted(os.listdir(RAW_FIRE_GT)):
        pair = fn.replace("control_points_", "").replace("_1_2.txt", "")
        if pair == "P37":
            continue
        pts = np.loadtxt(os.path.join(RAW_FIRE_GT, fn))
        M, _ = cv2.estimateAffinePartial2D(pts[:, 2:].astype(np.float32), pts[:, :2].astype(np.float32),
                                           method=cv2.RANSAC, ransacReprojThreshold=50.0)
        if M is not None:
            rot = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
            cm = M @ np.array([1456.0, 1456.0, 1.0])
            sh = math.hypot(cm[0] - 1456.0, cm[1] - 1456.0) / 2912.0 * 100.0
            (f_rots_p if pair[0] == "P" else f_rots_s).append(rot)
            (f_shifts_p if pair[0] == "P" else f_shifts_s).append(sh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.6), dpi=300)
    fig.patch.set_facecolor("white")
    labels = ["FIRE-S/A", "FIRE-P", "Vistel"]
    cols = [C_BLUE, C_RED, C_GREEN]
    for ax, dat, yl, ylim in [(ax1, [f_rots_s, f_rots_p, v_rots], "同眼旋转角 (°)", (0, 12)),
                              (ax2, [f_shifts_s, f_shifts_p, v_shifts], "同眼中心平移占比 (%)", (0, 68))]:
        ax.set_facecolor("white")
        ax.spines["left"].set_color("#CFD6DF")
        ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="y", ls="--", alpha=0.35)
        bp = ax.boxplot(dat, tick_labels=labels, widths=0.45, patch_artist=True,
                        medianprops=dict(color="white", lw=1.8), flierprops=dict(marker="o", markersize=3, alpha=0.4))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.85); patch.set_edgecolor("none")
        ax.set_ylim(*ylim)
        ax.set_ylabel(yl, fontsize=10.5, color=C_INK)
        ax.tick_params(labelsize=9.5, colors=C_BODY)
    ax1.axhline(7.0, color=C_RED, ls="--", lw=1.2, alpha=0.85)
    ax1.text(2.45, 7.5, "全库上限 < 7°", color=C_RED, fontsize=9.5, fontweight="bold", ha="center")
    ax2.annotate("最高 61.3%", xy=(2, 61.3), xytext=(1.15, 57.5), fontsize=9.5, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax2.annotate("最高 59.7%", xy=(3, 59.7), xytext=(2.12, 50.5), fontsize=9.5, fontweight="bold", color=C_GREEN,
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2))
    plt.tight_layout(w_pad=2.0)
    plt.savefig(os.path.join(ASSETS_DIR, "p12_geo_shift_vs_rot.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1] p12_geo_shift_vs_rot.png")

    # ------------------------------------------------------------
    # P13: Shift example (4 clean grid photos + 4 yellow-cell zooms) + Shift decay curve
    # ------------------------------------------------------------
    def shift_views(p, dx=0.0):
        im = read(p)
        mk = eye_mask(im)
        cx, cy, R = circle(mk)
        res = []
        for src, sz, itp in ((im, 512, cv2.INTER_AREA), (enhance_vessels(im, mk), 128, cv2.INTER_AREA),
                             (mk, 128, cv2.INTER_NEAREST), (mk, 512, cv2.INTER_NEAREST)):
            v = crop(src, (cx, cy), 2 * R, sz, itp)
            res.append((cv2.warpAffine(v, np.float32([[1, 0, dx * sz], [0, 1, 0]]), (sz, sz), flags=cv2.INTER_NEAREST), v))
        (ph, _), (vs, _), (m, m0), (big, big0) = res
        m, big = m & m0, big & big0
        return np.where(big[..., None] > 0, ph, 0).astype(np.uint8), hog(np.where(m > 0, vs, 0).astype(np.uint8), m)

    q_ex = next(p for p in fire.queries if p.stem == "fire_eye_06_img0")
    (im0, h0), (im_mv, h_mv) = shift_views(q_ex, 0.0), shift_views(q_ex, 0.10)
    G_f = np.stack([shift_views(p, 0.0)[1] for p in fire.gallery] + [h0])
    s0 = similarity(np.stack([h0, h_mv]), G_f, 0)
    s2 = similarity(np.stack([h0, h_mv]), G_f, 2)
    other_idx = max((j for j, p in enumerate(fire.gallery) if fire.eye[p] != fire.eye[q_ex]), key=lambda j: s0[0, j])
    im_other = shift_views(fire.gallery[other_idx], 0.0)[0]

    r_cell, c_cell = 4, 5
    ex_scores = [1.0, float(s0[1, -1]), float(s0[0, other_idx]), float(s2[1, -1])]
    with open(os.path.join(ASSETS_DIR, "p13_scores.json"), "w", encoding="utf-8") as f:
        json.dump(ex_scores, f)
    print("  [P13 scores]", [round(x, 2) for x in ex_scores])

    for idx, (im_src, col_c) in enumerate([(im0, c_cell), (im_mv, c_cell), (im_other, c_cell), (im_mv, c_cell + 1)]):
        grid_im = im_src.copy()
        for k in range(1, 8):
            cv2.line(grid_im, (0, 64 * k), (512, 64 * k), (220, 220, 220), 1)
            cv2.line(grid_im, (64 * k, 0), (64 * k, 512), (220, 220, 220), 1)
        x0, y0 = 64 * col_c, 64 * r_cell
        cv2.rectangle(grid_im, (x0, y0), (x0 + 64, y0 + 64), (0, 240, 255), 5)
        save_png(f"p13_grid_{idx}.png", cv2.resize(grid_im, (340, 340), interpolation=cv2.INTER_AREA))
        zm = im_src[y0:y0 + 64, x0:x0 + 64]
        zm_up = cv2.resize(zm, (260, 260), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(zm_up, (0, 0), (259, 259), (0, 210, 255), 4)
        save_png(f"p13_zoom_{idx}.png", zm_up)

    # Shift decay curve (exact same real calculation as figures.py)
    percents = [0, 2, 4, 6, 8, 10, 15, 20]
    curves, other_vals = [], []
    # Compute base whole similarity matrices directly (don't depend on scores.npz existing)
    for ds in (vistel, fire):
        q_views = []
        for p in ds.queries:
            im = read(p); mk = eye_mask(im); cx, cy, R = circle(mk)
            q_views.append((crop(enhance_vessels(im, mk), (cx, cy), 2 * R), crop(mk, (cx, cy), 2 * R, interp=cv2.INTER_NEAREST)))
        g_feats = []
        for p in ds.gallery:
            im = read(p); mk = eye_mask(im); cx, cy, R = circle(mk)
            g_feats.append(hog(crop(enhance_vessels(im, mk), (cx, cy), 2 * R), crop(mk, (cx, cy), 2 * R, interp=cv2.INTER_NEAREST)))
        Q_b, G_b = np.stack([hog(*v) for v in q_views]), np.stack(g_feats)
        S0 = similarity(Q_b, G_b, 0)
        mine = np.array([[ds.eye[q] == ds.eye[g] for g in ds.gallery] for q in ds.queries])
        other_vals += list(np.where(mine, -1, S0).max(1))
        curve = []
        for pc in percents:
            M = np.float32([[1, 0, 128 * pc / 100], [0, 1, 0]])
            moved = [(cv2.warpAffine(v, M, (128, 128)), cv2.warpAffine(m, M, (128, 128), flags=cv2.INTER_NEAREST) & m) for v, m in q_views]
            feats = np.stack([hog(np.where(m > 0, v, 0).astype(np.uint8), m) for v, m in moved])
            a, b = feats - Q_b.mean(0), Q_b - Q_b.mean(0)
            a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
            curve.append((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
        curves.append(np.array(curve))
    y_curve = np.concatenate(curves, 1).mean(1)
    stranger_lvl = float(np.mean(other_vals))
    fig, ax = plt.subplots(figsize=(6.0, 2.35), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(percents, y_curve, color=C_BLUE, lw=2.2, marker="o", ms=5.5)
    ax.axhline(stranger_lvl, color=C_RED, lw=1.3, ls="--")
    ax.text(19.8, stranger_lvl + 0.04, f"最像陌生人均值 {stranger_lvl:.2f}", ha="right", color=C_RED, fontsize=9.5, fontweight="bold")
    for k, offset in [(0, (6, 4)), (2, (6, 6)), (5, (-16, -15))]:
        ax.annotate(f"{y_curve[k]:.2f}", (percents[k], y_curve[k]), xytext=offset, textcoords="offset points",
                    fontsize=9.5, fontweight="bold", color=C_INK)
    ax.set_xlabel("照片平移幅度（占眼底直径 %）", fontsize=9.5, color=C_BODY)
    ax.set_ylabel("同眼余弦相似度", fontsize=9.5, color=C_BODY)
    ax.set_ylim(-0.02, 1.12)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p13_shift_curve.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1] p13_shift_curve.png", round(stranger_lvl, 2))

    # ------------------------------------------------------------
    # P14: Disc anchoring visual proof (2 dramatic shifted pairs from 5_fixed)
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

    for k, q_stem in enumerate(["fire_eye_06_img0", "fire_eye_10_img0"], start=1):
        g_stem = details[STEPS[3], q_stem][0]
        bq, vq = disc_box_and_vessel(q_stem)
        bg, vg = disc_box_and_vessel(g_stem)
        save_png(f"p14_ex{k}_q.png", bq)
        save_png(f"p14_ex{k}_g.png", bg)
        save_png(f"p14_ex{k}_vq.png", vq)
        save_png(f"p14_ex{k}_vg.png", vg)

    # ------------------------------------------------------------
    # P15: 5-step evolution bar chart (including verified +0.0% rotation!)
    # ------------------------------------------------------------
    step_labels = ["整图 HOG", "+旋转矫正", "+允许平移", "视盘 HOG", "视盘+整图"]
    v_accs = [77.5, 77.5, 95.0, 100.0, 100.0]
    f_accs = [41.5, 41.5, 73.2, 85.4, 87.8]
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = np.arange(len(step_labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, v_accs, w, color=C_BLUE, alpha=0.90, label="Vistel (40 眼)")
    b2 = ax.bar(x + w / 2, f_accs, w, color=C_RED, alpha=0.88, label="FIRE (41 眼)")
    ax.bar_label(b1, fmt="%.1f", padding=3, fontsize=9.5, fontweight="bold", color=C_BLUE)
    ax.bar_label(b2, fmt="%.1f", padding=3, fontsize=9.5, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=10, color=C_INK)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=10.5, color=C_BODY)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p15_ablation_steps.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1] p15_ablation_steps.png")

    # ------------------------------------------------------------
    # P16: 4 clean ablation tiles (orig, blue/orange split, only vessel, both removed) + Rotation curve
    # ------------------------------------------------------------
    im_p = read(path_map["vistel14_left_0"])
    mk_p = eye_mask(im_p)
    vs_p = enhance_vessels(im_p, mk_p)
    disc_p = find_disc(im_p, mk_p)
    R_p = circle(mk_p)[2]
    side_p = DISC_SIDE * R_p
    _, outline_p, vessel_p = split(im_p, mk_p, vs_p, disc_p, R_p)
    vars_p = variants(im_p, mk_p, vs_p, disc_p, R_p, seed=0)

    # Color overlay: blue = vessel, orange = disc outline on dark background
    ov = np.zeros_like(im_p)
    ov[vessel_p] = (230, 130, 30)      # BGR vivid blue
    ov[outline_p] = (40, 135, 245)     # BGR vivid orange
    save_png("p16_part_orig.png", crop(vs_p, disc_p, side_p, 240))
    save_png("p16_part_mask.png", crop(ov, disc_p, side_p, 240))
    save_png("p16_part_vessel.png", crop(vars_p["只留血管"][0], disc_p, side_p, 240))
    save_png("p16_part_none.png", crop(vars_p["两样都去掉"][0], disc_p, side_p, 240))

    # Rotation curve from results/rotation.csv
    rot_rows = list(csv.DictReader((results_dir / "rotation.csv").open(encoding="utf-8-sig")))
    angs = [int(r["同一只眼转的角度"]) for r in rot_rows if r["方法"] == "视盘 HOG"]
    disc_same = [float(r["同一只眼平均得分"]) for r in rot_rows if r["方法"] == "视盘 HOG"]
    disc_diff = float([r["不同眼平均得分"] for r in rot_rows if r["方法"] == "视盘 HOG"][0])
    whole_same = [float(r["同一只眼平均得分"]) for r in rot_rows if r["方法"] == "整图 HOG"]
    whole_diff = float([r["不同眼平均得分"] for r in rot_rows if r["方法"] == "整图 HOG"][0])

    fig, ax = plt.subplots(figsize=(5.5, 2.85), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axvspan(0, 7, color="#EEF4FC", alpha=0.85, label="真实旋转范围 (< 7°)")
    ax.plot(angs, disc_same, color=C_BLUE, lw=2.3, marker="o", ms=5.5, label="视盘 HOG · 同眼")
    ax.axhline(disc_diff, color=C_BLUE, lw=1.2, ls="--", alpha=0.8)
    ax.text(0.4, disc_diff - 0.055, f"视盘 HOG 陌生人 {disc_diff:.2f}", ha="left", color=C_BLUE, fontsize=8.8)
    ax.plot(angs, whole_same, color=C_GRAY, lw=1.8, marker="s", ms=4.5, label="整图 HOG · 同眼")
    ax.axhline(whole_diff, color=C_GRAY, lw=1.1, ls=":", alpha=0.8)
    ax.text(29.5, whole_diff + 0.025, f"整图 HOG 陌生人 {whole_diff:.2f}", ha="right", color=C_GRAY, fontsize=8.8)
    ax.set_xlabel("同眼人工旋转角度 (°)", fontsize=9.5, color=C_BODY)
    ax.set_ylabel("平均余弦相似度", fontsize=9.5, color=C_BODY)
    ax.set_ylim(0.18, 0.88)
    ax.set_xlim(-1, 31)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p16_rot_curve.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.1] p16_rot_curve.png")

    # ------------------------------------------------------------
    # P17: Remaining 5 FIRE P-class errors (ordered: 4 disc-out-of-frame + 1 lighting!)
    # ------------------------------------------------------------
    err_stems = ["fire_eye_11_img0", "fire_eye_15_img0", "fire_eye_16_img0", "fire_eye_27_img0", "fire_eye_25_img0"]
    # Find best same-eye gallery mate for each
    for idx, q_stem in enumerate(err_stems):
        q_p = path_map[q_stem]
        same_gs = [g for g in fire.gallery if fire.eye[g] == fire.eye[q_p]]
        g_stem = same_gs[0].stem
        bq, _ = disc_box_and_vessel(q_stem)
        bg, _ = disc_box_and_vessel(g_stem)
        save_png(f"p17_err_{idx}_q.png", bq)
        save_png(f"p17_err_{idx}_g.png", bg)

    print("All Section 2.1 assets generated successfully!")


if __name__ == "__main__":
    main()
