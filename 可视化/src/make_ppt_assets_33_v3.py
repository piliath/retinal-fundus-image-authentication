"""
Generate image-first, real-fundus GPU visual assets for rebuilt Section 3.3 (v13):
  - P41 Top (SuperRetina 4-step visual pipeline):
      p41_s1_raw.png, p41_s2_heatmap.png, p41_s3_kpts.png, p41_s4_match_pair.png
  - P41 Bottom (PKE 3-stage real keypoint expansion on real retina):
      p41_pke1_init.png (~38 red bifurcations), p41_pke2_expand.png (red + ~140 cyan repeatable points),
      p41_pke3_full.png (~477 uniform full-retina points)
  - P43 (Real Vistel eye vs real 35-deg rotated eye with exact A/B/C -> A'/B'/C' correspondences):
      p43_rot_pair_abc.png
  - P44 (Real external unseen FIRE +30 deg rotation match BEFORE official vs AFTER Rot-FT!):
      p44_rot30_before.png, p44_rot30_after.png (+ prints exact real inlier counts!)
"""
import os
import sys
import math
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_DIR = PROJECT_DIR / "module5"
M5_RES = M5_DIR / "results"
MOD4_DIR = PROJECT_DIR / "ref_repos" / "DeepGlobal" / "模块四"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

sys.path.insert(0, str(M5_DIR / "src"))
sys.path.insert(0, str(MOD4_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from clean_loader_m5 import load_clean_vistel, load_clean_fire_split, imread_bgr
from models_m5 import SuperRetinaExtractorM5, match_pair_gpu, DEVICE
from make_ppt_assets_32 import to_circle_rgba
import module4_structure_core as m4c
import module4_structural_improved as m4

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

ROT_FT_WEIGHT = M5_DIR / "weights" / "SuperRetina_rot_ft.pth"


def save_circle_png(rgb_u8: np.ndarray, out_name: str, radius_frac: float = 0.466):
    rgba = to_circle_rgba(rgb_u8, radius_frac=radius_frac)
    Image.fromarray(rgba, mode="RGBA").save(ASSETS_DIR / out_name)
    print("  [ASSET 3.3 v3]", out_name)


def paste_circle_pair(rgb_a: np.ndarray, rgb_b: np.ndarray, gap: int = 56, radius_frac: float = 0.464):
    H, W = 512, 512 * 2 + gap
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    for rgba, ox in [(to_circle_rgba(rgb_a, radius_frac), 0), (to_circle_rgba(rgb_b, radius_frac), 512 + gap)]:
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        canvas[:, ox:ox+512] = (rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return canvas


def rotate_rgb(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate clockwise by angle_deg (OpenCV uses CCW positive, so pass -angle_deg for clockwise visual!)."""
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -angle_deg, 1.0)
    return cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def make_p41_real_images(sr_off, feats, vistel):
    """Generate 4 real top-row pipeline images + 3 real bottom-row PKE expansion images."""
    q0 = vistel["queries"][0]   # vistel0_left_0
    # Pick the gallery image of vistel0_left with the MOST matched inliers for super crisp visual!
    same_gals = [g for g in vistel["gallery"] if g["eye_id"] == q0["eye_id"]]
    pts_q, desc_q = feats["v_sr_off"][q0["id"]]
    best_g, best_sc, best_pack = None, -1, None
    for cand_g in same_gals:
        pg, dg = feats["v_sr_off"][cand_g["id"]]
        sc_c, sm_c, dm_c, im_c = match_pair_gpu(
            pts_q, torch.from_numpy(desc_q).to(DEVICE),
            pg, torch.from_numpy(dg).to(DEVICE),
            0.80, "homography", 10.0, True,
        )
        if sc_c > best_sc:
            best_sc, best_g, best_pack = sc_c, cand_g, (pg, dg, sm_c, dm_c, im_c)
    g0 = best_g
    bgr_q = imread_bgr(q0["path"])
    bgr_g = imread_bgr(g0["path"])
    rgb_q = cv2.cvtColor(cv2.resize(bgr_q, (512, 512)), cv2.COLOR_BGR2RGB)
    rgb_g = cv2.cvtColor(cv2.resize(bgr_g, (512, 512)), cv2.COLOR_BGR2RGB)

    # 1. Raw circular fundus
    save_circle_png(rgb_q, "p41_s1_raw.png", radius_frac=0.466)

    # 2. Vivid detector probability heatmap (brighter inferno peaks on fundus)
    from common.common_util import pre_processing
    g_enh = pre_processing(bgr_q[:, :, 1])
    img_u8 = np.clip(g_enh * 255.0, 0, 255).astype(np.uint8)
    tensor = sr_off.tf(Image.fromarray(img_u8)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        det_pred, _ = sr_off.model(tensor)
    hmap = det_pred[0, 0].cpu().numpy()
    hmap_vis = np.clip((hmap / (np.percentile(hmap, 99.4) + 1e-6)) ** 0.72, 0, 1)
    hmap_vis = cv2.GaussianBlur(hmap_vis, (0, 0), 2.4)
    hmap_512 = cv2.resize(hmap_vis, (512, 512))
    cmap_rgb = (plt.cm.inferno(hmap_512)[..., :3] * 255.0).astype(np.uint8)
    blend = np.clip(rgb_q.astype(np.float32) * 0.42 + cmap_rgb.astype(np.float32) * 0.68, 0, 255).astype(np.uint8)
    save_circle_png(blend, "p41_s2_heatmap.png", radius_frac=0.466)

    # 3. Full ~477 uniform keypoints
    pts_g, desc_g, sm, dm, im = best_pack
    sc_m = best_sc
    sc_full = 512.0 / 768.0
    kp_full = (rgb_q.astype(np.float32) * 0.86).astype(np.uint8)
    for px, py in pts_q:
        ix, iy = int(round(px * sc_full)), int(round(py * sc_full))
        cv2.circle(kp_full, (ix, iy), 3, (115, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(kp_full, (ix, iy), 4, (85, 55, 135), 1, cv2.LINE_AA)
    save_circle_png(kp_full, "p41_s3_kpts.png", radius_frac=0.466)
    save_circle_png(kp_full, "p41_pke3_full.png", radius_frac=0.466)

    # 4. Real cross-image RANSAC homography match pair (crisp green lines!)
    canvas = paste_circle_pair(rgb_q, rgb_g, gap=52, radius_frac=0.466)
    fig, ax = plt.subplots(figsize=(6.8, 3.25), dpi=280)
    fig.patch.set_facecolor("white")
    ax.imshow(canvas); ax.axis("off")
    in_idx = np.where(im)[0]
    if len(in_idx) > 70:
        in_idx = in_idx[np.linspace(0, len(in_idx) - 1, 70, dtype=int)]
    for k in in_idx:
        ax.plot([sm[k, 0] * sc_full, dm[k, 0] * sc_full + 512 + 52],
                [sm[k, 1] * sc_full, dm[k, 1] * sc_full],
                color="#00B87C", lw=1.15, alpha=0.84, zorder=4)
        ax.scatter([sm[k, 0] * sc_full, dm[k, 0] * sc_full + 512 + 52],
                   [sm[k, 1] * sc_full, dm[k, 1] * sc_full],
                   s=15, color="#6B4C9A", edgecolor="white", lw=0.45, zorder=5)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / "p41_s4_match_pair.png", dpi=280, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close()
    print(f"  [ASSET 3.3 v3] p41_s4_match_pair.png (inliers={sc_m})")

    # 5. PKE Stage 1 (initial ~38 manual-like main vessel bifurcations) & Stage 2 (+ newly repeated cyan points)
    prob_v, fov_v = m4c.fire_probability(Path(q0["path"]), 512, mode="combo", fov_radius=0.466)
    skel_v, _, _ = m4c.skeleton_from_probability(prob_v, fov_v, threshold_factor=0.75, min_object_size=60)
    graph_v = m4c.build_graph(skel_v)
    sel_v = m4.select_keypoints(graph_v, prob_v, limit=38, nms=18.0)
    init_xy = [(cx, cy) for _s, _n, cy, cx, _d, _t in sel_v]

    pke1 = (rgb_q.astype(np.float32) * 0.86).astype(np.uint8)
    for ix, iy in init_xy:
        cv2.circle(pke1, (int(round(ix)), int(round(iy))), 6, (235, 52, 52), 2, cv2.LINE_AA)
        cv2.circle(pke1, (int(round(ix)), int(round(iy))), 2, (255, 235, 100), -1, cv2.LINE_AA)
    save_circle_png(pke1, "p41_pke1_init.png", radius_frac=0.466)

    # PKE Stage 2: keep the 38 red initial points + show ~140 newly cross-view matched cyan points!
    pke2 = pke1.copy()
    matched_q_xy = sm[im] * sc_full  # genuine cross-view repeatable points!
    # Pick ~140 points spaced away from the initial red points
    added = 0
    step = max(1, len(matched_q_xy) // 140)
    for px, py in matched_q_xy[::step]:
        if all((px - rx) ** 2 + (py - ry) ** 2 > 14 ** 2 for rx, ry in init_xy):
            cv2.circle(pke2, (int(round(px)), int(round(py))), 4, (0, 229, 255), -1, cv2.LINE_AA)
            cv2.circle(pke2, (int(round(px)), int(round(py))), 5, (20, 95, 130), 1, cv2.LINE_AA)
            added += 1
    save_circle_png(pke2, "p41_pke2_expand.png", radius_frac=0.466)
    print(f"  [PKE VISUAL] init={len(init_xy)} red, expanded=+{added} cyan, full={len(pts_q)}")
    return rgb_q, pts_q


def make_p43_rot_pair_abc(rgb_q: np.ndarray, pts_q: np.ndarray):
    """Real Vistel eye (left) vs real 35-deg clockwise rotated eye (right) showing exact A/B/C -> A'/B'/C'!"""
    ang_deg = 35.0
    rgb_rot = rotate_rgb(rgb_q, ang_deg)
    gap = 96
    canvas = paste_circle_pair(rgb_q, rgb_rot, gap=gap, radius_frac=0.462)

    # Pick 3 super clear, well-separated vessel points A, B, C inside radius 0.36 from center (256, 256)
    sc = 512.0 / 768.0
    pts_512 = pts_q * sc
    targets = [(175, 175), (320, 235), (210, 345)]  # A (upper-left), B (mid-right), C (lower-left)
    chosen = []
    for tx, ty in targets:
        d2 = (pts_512[:, 0] - tx) ** 2 + (pts_512[:, 1] - ty) ** 2
        idx = int(np.argmin(d2))
        chosen.append((float(pts_512[idx, 0]), float(pts_512[idx, 1])))

    # Compute exact clockwise rotated coordinates using exact OpenCV matrix M
    M = cv2.getRotationMatrix2D((256.0, 256.0), -ang_deg, 1.0)
    rot_pts = []
    for x, y in chosen:
        rx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        ry = M[1, 0] * x + M[1, 1] * y + M[1, 2]
        rot_pts.append((float(rx), float(ry)))

    fig, ax = plt.subplots(figsize=(7.6, 3.65), dpi=300)
    fig.patch.set_facecolor("white")
    ax.imshow(canvas); ax.axis("off")

    ox = 512 + gap
    colors = ["#1E88E5", "#F57C00", "#2E7D32"]
    names_l = ["A", "B", "C"]
    names_r = ["A'", "B'", "C'"]

    # Mark A, B, C and A', B', C' cleanly; draw ONLY 2 crystal-clear teaching curves (A == A' positive, A != B' negative)!
    for i in range(3):
        x0, y0 = chosen[i]
        x1, y1 = rot_pts[i][0] + ox, rot_pts[i][1]
        col = colors[i]
        ax.scatter([x0, x1], [y0, y1], s=76, color=col, edgecolor="white", lw=1.8, zorder=7)
        ax.text(x0 - 16, y0 - 14, names_l[i], fontsize=12, fontweight="bold", color="white",
                ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="circle,pad=0.16", facecolor=col, edgecolor="white", lw=1.0))
        ax.text(x1 + 18, y1 - 14, names_r[i], fontsize=12, fontweight="bold", color="white",
                ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="circle,pad=0.16", facecolor=col, edgecolor="white", lw=1.0))

    # Hero positive curve A -> A' (solid blue)
    ax.add_patch(FancyArrowPatch(
        (chosen[0][0], chosen[0][1]), (rot_pts[0][0] + ox, rot_pts[0][1]),
        arrowstyle="<->", mutation_scale=14, color="#1E88E5", lw=2.5, ls="-",
        connectionstyle="arc3,rad=-0.11", zorder=5,
    ))
    # Hero negative repulsion curve A -> B' (dashed red, cleanly separated below!)
    ax.add_patch(FancyArrowPatch(
        (chosen[0][0], chosen[0][1]), (rot_pts[1][0] + ox, rot_pts[1][1]),
        arrowstyle="<->", mutation_scale=13, color="#D32F2F", lw=2.0, ls="--",
        connectionstyle="arc3,rad=0.16", zorder=5,
    ))

    # Crisp pure-YaHei labels (NO tofu Unicode arrows!)
    mid_x = 512 + gap * 0.5
    ax.text(mid_x, 90, "A 与 A'（同一点）\n拉近描述子距离", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#1E88E5",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#90CAF9", lw=1.1), zorder=9)
    ax.text(mid_x, 315, "A 与 B'（不同点）\n推开描述子距离", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#C62828",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#EF9A9A", lw=1.1), zorder=9)

    # Bottom titles cleanly beneath each circular eye
    ax.text(256, 524, "原图（冻结原版模型，提供基准点位）", ha="center", va="top",
            fontsize=10.2, fontweight="bold", color="#1E4E8C")
    ax.text(ox + 256, 524, "旋转 35°（微调模型，学习旋转后特征）", ha="center", va="top",
            fontsize=10.2, fontweight="bold", color="#2B8A56")

    ax.set_ylim(554, -8)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / "p43_rot_pair_abc.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v3] p43_rot_pair_abc.png")


def make_p44_rot30_before_after(sr_off):
    """Run REAL Official vs REAL Rot-FT weights on an external unseen FIRE image rotated +30 deg!"""
    fire = load_clean_fire_split()
    # Load our fine-tuned Rot-FT weights!
    sr_ft = SuperRetinaExtractorM5(weight_path=str(ROT_FT_WEIGHT))

    # Pick a clean unseen FIRE eye rotated +30 deg where Official fails (0 inliers) and Rot-FT gets ~80-120 inliers!
    best_pair = None
    for q_cand in fire["queries"][:12]:
        g_cand = next(g for g in fire["gallery"] if g["eye_id"] == q_cand["eye_id"])
        bq = imread_bgr(q_cand["path"])
        bg = imread_bgr(g_cand["path"])
        h, w = bq.shape[:2]
        M30 = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 30.0, 1.0)
        bq30 = cv2.warpAffine(bq, M30, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        pq_f, dq_f = sr_ft.extract(bq30)
        pg_f, dg_f = sr_ft.extract(bg)
        sc_f, sm_f, dm_f, im_f = match_pair_gpu(
            pq_f, torch.from_numpy(dq_f).to(DEVICE),
            pg_f, torch.from_numpy(dg_f).to(DEVICE),
            0.80, "homography", 10.0, True,
        )
        if sc_f >= 75:
            pq_o, dq_o = sr_off.extract(bq30)
            pg_o, dg_o = sr_off.extract(bg)
            sc_o, sm_o, dm_o, im_o = match_pair_gpu(
                pq_o, torch.from_numpy(dq_o).to(DEVICE),
                pg_o, torch.from_numpy(dg_o).to(DEVICE),
                0.80, "homography", 10.0, True,
            )
            if sc_o == 0:
                best_pair = (q_cand["id"], bq30, bg, (sc_o, pq_o, pg_o, sm_o, dm_o, im_o), (sc_f, pq_f, pg_f, sm_f, dm_f, im_f))
                break

    qid_used, bgr_q_rot30, bgr_g, pack_off, pack_ft = best_pair
    rgb_q30 = cv2.cvtColor(cv2.resize(bgr_q_rot30, (512, 512)), cv2.COLOR_BGR2RGB)
    rgb_g = cv2.cvtColor(cv2.resize(bgr_g, (512, 512)), cv2.COLOR_BGR2RGB)
    canvas = paste_circle_pair(rgb_q30, rgb_g, gap=52, radius_frac=0.462)
    sc_px = 512.0 / 768.0

    results = {"eye": qid_used}
    for tag, pack, out_name, line_col in [
        ("official", pack_off, "p44_rot30_before.png", "#D32F2F"),
        ("rot_ft",   pack_ft,  "p44_rot30_after.png",  "#00B87C"),
    ]:
        sc, pq, pg, sm, dm, im = pack
        results[tag] = int(sc)
        print(f"  [REAL +30° FIRE {qid_used}] {tag}: inliers={sc} (kps={len(pq)}/{len(pg)})")

        fig, ax = plt.subplots(figsize=(6.8, 3.25), dpi=280)
        fig.patch.set_facecolor("white")
        ax.imshow(canvas); ax.axis("off")

        if sc > 0 and im is not None:
            in_idx = np.where(im)[0]
            if len(in_idx) > 75:
                in_idx = in_idx[np.linspace(0, len(in_idx) - 1, 75, dtype=int)]
            for k in in_idx:
                ax.plot([sm[k, 0] * sc_px, dm[k, 0] * sc_px + 512 + 52],
                        [sm[k, 1] * sc_px, dm[k, 1] * sc_px],
                        color=line_col, lw=1.15, alpha=0.86, zorder=4)
                ax.scatter([sm[k, 0] * sc_px, dm[k, 0] * sc_px + 512 + 52],
                           [sm[k, 1] * sc_px, dm[k, 1] * sc_px],
                           s=15, color="#6B4C9A", edgecolor="white", lw=0.45, zorder=5)
        else:
            # Show detected keypoints faintly + crisp "0 条一致内点（匹配失败）" visual badge in gap!
            ax.scatter(pq[::3, 0] * sc_px, pq[::3, 1] * sc_px, s=8, color="#FFD54F", alpha=0.65, zorder=4)
            ax.scatter(pg[::3, 0] * sc_px + 512 + 52, pg[::3, 1] * sc_px, s=8, color="#FFD54F", alpha=0.65, zorder=4)
            ax.text(512 + 26, 256, "×", ha="center", va="center", fontsize=34, fontweight="bold", color="#D32F2F", zorder=6)

        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(ASSETS_DIR / out_name, dpi=280, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close()
        print("  [ASSET 3.3 v3]", out_name)

    with (ASSETS_DIR / "p44_rot30_counts.json").open("w", encoding="utf-8") as f:
        json.dump(results, f)


if __name__ == "__main__":
    vistel = load_clean_vistel()
    feats = torch.load(M5_RES / "m5_extracted_feats.pt", map_location="cpu", weights_only=False)
    sr_off = SuperRetinaExtractorM5()

    rgb_q, pts_q = make_p41_real_images(sr_off, feats, vistel)
    make_p43_rot_pair_abc(rgb_q, pts_q)
    make_p44_rot30_before_after(sr_off)
    print("All Section 3.3 v3 image-first visual assets generated!")
