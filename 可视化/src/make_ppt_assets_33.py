"""
Generate all custom pure-white 300 DPI visual assets for Section 3.3 (深度学习关键点 · SuperRetina):
  Unified with PPT v10/v11 aesthetic (pure white #FFFFFF, floating anti-aliased circular fundus cutouts,
  zero black boxes, zero (a)/(b) clutter, zero Slide-XX references, zero AI buzzwords).

Outputs in project/ppt_assets/:
  1. p40_sr_heatmap_circ.png      — Real SuperRetina detector probability heatmap (circular cutout on white)
  2. p40_sr_kpts_circ.png         — Real SuperRetina 477 uniform keypoints on circular fundus cutout
  3. p41_od_mask_ablation.png     — Counterfactual OD black-out ablation: SuperRetina V3 vs SuperPoint
  4. p42_margin_snr.png           — Safety margin & worst-case SNR (SuperPoint vs SuperRetina V0..V3)
  5. p43_rec_eye16.png            — Real FIRE eye_16 recovery (122 inliers, circular cutouts on white)
  6. p43_rec_eye25.png            — Real FIRE eye_25 recovery (165 inliers, circular cutouts on white)
  7. p43_stress_bars.png          — Clinical stress test: Blur / Dark+Noise / +30 deg Rotation
  8. p44_rotation_rescue.png      — Continuous 0..45 deg rotation curve: Official vs Rot-FT vs TTA-5
  9. p45_knn_speed.png            — knn_thresh sweep (0.70..0.92): 3.2x speedup & imp_max halved at 0.80
 10. p45_cascade_dual.png         — Ch2 ResNet50 Stage-1 + SuperRetina Stage-2 cascade accuracy & speedup
 11. p46_aa_4routes.png           — AA 4-color ranked leaderboard: 3.3 Violet + 3.2 Green + 2.1 Blue + 2.2 Orange
"""
import os
import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_DIR = PROJECT_DIR / "module5"
M5_RES = M5_DIR / "results"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(M5_DIR / "src"))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from clean_loader_m5 import load_clean_vistel, imread_bgr
from models_m5 import SuperRetinaExtractorM5, match_pair_gpu, DEVICE
from make_ppt_assets_32 import to_circle_rgba
from make_ppt_assets_v7 import draw_top_rounded_bar

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#1E4E8C"
C_ORANGE = "#D16A47"
C_GREEN = "#2B8A56"
C_VIOLET = "#6B4C9A"
C_VIOLET_LT = "#B19CD0"
C_RED = "#C62828"
C_GRAY = "#9AA3AF"
C_GRAY_LT = "#CBD4DF"
C_INK = "#14171A"
C_BODY = "#3D444D"
C_MUTED = "#6B7480"


def save_circle_png(rgb_u8: np.ndarray, out_name: str, radius_frac: float = 0.466):
    rgba = to_circle_rgba(rgb_u8, radius_frac=radius_frac)
    Image.fromarray(rgba, mode="RGBA").save(ASSETS_DIR / out_name)
    print("  [ASSET 3.3]", out_name)


def make_p40_heatmap_and_kpts(feats):
    """Real SuperRetina probability heatmap + uniform keypoints as crisp circular cutouts on pure white."""
    vistel = load_clean_vistel()
    sample = vistel["queries"][0]  # vistel0_left_0
    bgr = imread_bgr(sample["path"])

    sr_ext = SuperRetinaExtractorM5()
    from common.common_util import pre_processing
    g = pre_processing(bgr[:, :, 1])
    img_u8 = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    tensor = sr_ext.tf(Image.fromarray(img_u8)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        det_pred, _ = sr_ext.model(tensor)
    hmap = det_pred[0, 0].cpu().numpy()
    hmap_vis = np.clip(hmap / (np.percentile(hmap, 99.5) + 1e-6), 0, 1)
    hmap_vis = cv2.GaussianBlur(hmap_vis, (0, 0), 2.8)

    base_rgb = cv2.cvtColor(cv2.resize(bgr, (512, 512)), cv2.COLOR_BGR2RGB)
    hmap_512 = cv2.resize(hmap_vis, (512, 512))
    jet = (plt.cm.inferno(hmap_512)[..., :3] * 255.0).astype(np.uint8)
    blend = np.clip(base_rgb.astype(np.float32) * 0.48 + jet.astype(np.float32) * 0.56, 0, 255).astype(np.uint8)
    save_circle_png(blend, "p40_sr_heatmap_circ.png", radius_frac=0.466)

    # Also render clean uniform keypoints on the same circular fundus cutout
    pts, _ = feats["v_sr_off"][sample["id"]]
    scale = 512.0 / 768.0
    kp_img = (base_rgb.astype(np.float32) * 0.88).astype(np.uint8)
    for px, py in pts:
        ix, iy = int(round(px * scale)), int(round(py * scale))
        cv2.circle(kp_img, (ix, iy), 3, (125, 249, 255), -1, cv2.LINE_AA)
        cv2.circle(kp_img, (ix, iy), 4, (107, 76, 154), 1, cv2.LINE_AA)
    save_circle_png(kp_img, "p40_sr_kpts_circ.png", radius_frac=0.466)


def make_p41_od_mask_ablation(exp5):
    """Clean white-bg grouped bar chart for counterfactual OD black-out ablation: SuperRetina vs SuperPoint."""
    fig, ax = plt.subplots(figsize=(6.1, 3.45), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    conds = ["完整原图", "涂黑视盘\n1.0×OD", "挖空视盘区\n1.5×OD"]
    # FIRE Clean gen_min (hardest true pair) vs imp_max (hardest stranger)
    sr_v = [79, 56, 36]
    sr_f = [75, 54, 43]
    sp_v = [30, 25, 22]
    sp_f = [39, 26, 21]

    x = np.arange(3); bw = 0.19
    ax.bar(x - 1.5 * bw, sr_v, width=bw, color=C_VIOLET, label="SuperRetina · Vistel", zorder=3)
    ax.bar(x - 0.5 * bw, sr_f, width=bw, color="#9678C4", label="SuperRetina · FIRE", zorder=3)
    ax.bar(x + 0.5 * bw, sp_v, width=bw, color=C_GRAY, label="SuperPoint · Vistel", zorder=3)
    ax.bar(x + 1.5 * bw, sp_f, width=bw, color=C_GRAY_LT, label="SuperPoint · FIRE", zorder=3)

    for xi in range(3):
        ax.text(xi - 1.5 * bw, sr_v[xi] + 1.5, f"{sr_v[xi]}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_VIOLET)
        ax.text(xi - 0.5 * bw, sr_f[xi] + 1.5, f"{sr_f[xi]}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_VIOLET)
        ax.text(xi + 0.5 * bw, sp_v[xi] + 1.5, f"{sp_v[xi]}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_BODY)
        ax.text(xi + 1.5 * bw, sp_f[xi] + 1.5, f"{sp_f[xi]}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_MUTED)

    ax.axhline(12, color=C_VIOLET, ls="--", lw=1.3, alpha=0.85, label="SR 陌生人上限 12", zorder=2)
    ax.axhline(16, color=C_RED, ls=":", lw=1.4, alpha=0.90, label="SP 陌生人上限 16", zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=9.8, fontweight="bold", color=C_INK)
    ax.set_xlim(-0.55, 2.52)
    ax.set_ylim(0, 102)
    ax.set_ylabel("最难真同眼几何内点数", fontsize=9.8, color=C_BODY)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="upper right", fontsize=8.0, ncol=2)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p41_od_mask_ablation.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p41_od_mask_ablation.png")


def make_p42_margin_and_snr():
    """Clean dual-panel chart: Safety Margin (gen_min - imp_max) & Worst-case SNR across 6 configs."""
    labels = ["SuperPoint\n原灰度", "SuperPoint\n绿增强", "SR V0\n裸匹配", "SR V1\n+双向验证", "SR V2\n+仿射", "SR V3\n+单应"]
    margin_v = [11, 21, 69, 71, 52, 68]
    margin_f = [26, 30, 52, 55, 46, 63]
    snr_v = [2.4, 3.3, 2.7, 3.6, 6.2, 7.2]
    snr_f = [4.2, 4.3, 2.3, 3.0, 5.6, 6.25]

    x = np.arange(len(labels)); bw = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.65), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, v_vals, f_vals, title, ylabel, fmt, ylim_top in [
        (ax1, margin_v, margin_f, "零错误安全带宽度（真眼最低 − 陌生人最高）", "安全带宽度（内点数）", "{:.0f}", 86),
        (ax2, snr_v, snr_f, "最差信噪比（真眼最低 ÷ 陌生人最高）", "信噪比倍率（×）", "{:.1f}×", 8.6),
    ]:
        ax.set_facecolor("white")
        ax.bar(x - bw / 2 - 0.02, v_vals, width=bw, color=C_BLUE, label="Vistel", zorder=3)
        ax.bar(x + bw / 2 + 0.02, f_vals, width=bw, color=C_VIOLET, label="FIRE", zorder=3)
        ax.axvline(1.5, color="#CBD5E1", ls="--", lw=1.1, zorder=1)
        for xi, (vv, ff) in enumerate(zip(v_vals, f_vals)):
            is_best = (xi == 5)
            ax.text(xi - bw / 2 - 0.02, vv + ylim_top * 0.018, fmt.format(vv), ha="center", va="bottom",
                    fontsize=8.6, fontweight="bold" if is_best else "normal", color=C_BLUE if is_best else C_BODY)
            ax.text(xi + bw / 2 + 0.02, ff + ylim_top * 0.018, fmt.format(ff), ha="center", va="bottom",
                    fontsize=8.6, fontweight="bold" if is_best else "normal", color=C_VIOLET if is_best else C_BODY)
        ax.set_title(title, fontsize=11.0, fontweight="bold", color=C_INK, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color=C_INK)
        ax.set_ylim(0, ylim_top)
        ax.set_ylabel(ylabel, fontsize=9.6, color=C_BODY)
        ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.2)
    # Subtle callout on V0 impostor=40 -> V3 impostor=11
    ax2.annotate(
        "V0 陌生人误配 40 条\nV3 压降至 11 条", xy=(2.0, 2.9), xytext=(2.8, 6.4),
        fontsize=8.4, fontweight="bold", color=C_RED, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEFEF", edgecolor="#F0CACA", lw=0.8),
    )
    plt.tight_layout(w_pad=2.4)
    plt.savefig(ASSETS_DIR / "p42_margin_snr.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p42_margin_snr.png")


def make_p43_recovery_and_stress(exp5, feats):
    """Two crisp pure-white circular SuperRetina recovery pairs (eye_16 & eye_25) + 3-condition stress bars."""
    f_sr = feats["f_sr_off"]
    for eye_key, out_name in [("fire_eye_16", "p43_rec_eye16.png"), ("fire_eye_25", "p43_rec_eye25.png")]:
        rec = next(r for r in exp5["ch2_five_eyes"] if r["eye_id"] == eye_key)
        qa_bgr = imread_bgr(rec["query_path"])
        gb_bgr = imread_bgr(rec["best_true_gallery_path"])
        pa, da = f_sr[rec["query_id"]]
        pb, db = f_sr[rec["best_true_gallery_id"]]
        sc, sm, dm, im = match_pair_gpu(
            pa, torch.from_numpy(da).to(DEVICE), pb, torch.from_numpy(db).to(DEVICE),
            0.90, "homography", 10.0, True
        )
        rgb_a = cv2.cvtColor(cv2.resize(qa_bgr, (512, 512)), cv2.COLOR_BGR2RGB)
        rgb_b = cv2.cvtColor(cv2.resize(gb_bgr, (512, 512)), cv2.COLOR_BGR2RGB)
        gap = 52
        canvas = np.full((512, 512 * 2 + gap, 3), 255, dtype=np.uint8)
        for rgba, ox in [(to_circle_rgba(rgb_a, 0.462), 0), (to_circle_rgba(rgb_b, 0.462), 512 + gap)]:
            alpha = rgba[..., 3:4].astype(np.float32) / 255.0
            canvas[:, ox:ox+512] = (rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

        scale = 512.0 / 768.0
        fig, ax = plt.subplots(figsize=(6.8, 3.25), dpi=280)
        fig.patch.set_facecolor("white")
        ax.imshow(canvas); ax.axis("off")
        in_idx = np.where(im)[0]
        if len(in_idx) > 75:
            in_idx = in_idx[np.linspace(0, len(in_idx) - 1, 75, dtype=int)]
        for k in in_idx:
            ax.plot([sm[k, 0] * scale, dm[k, 0] * scale + 512 + gap],
                    [sm[k, 1] * scale, dm[k, 1] * scale],
                    color="#00B87C", lw=1.05, alpha=0.82, zorder=4)
            ax.scatter([sm[k, 0] * scale, dm[k, 0] * scale + 512 + gap],
                       [sm[k, 1] * scale, dm[k, 1] * scale],
                       s=14, color="#6B4C9A", edgecolor="white", lw=0.45, zorder=5)
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(ASSETS_DIR / out_name, dpi=280, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close()
        print(f"  [ASSET 3.3] {out_name} (inliers={sc})")

    # Clinical stress bar comparison (Blur, Dark+Noise, +30° Rotation on FIRE Clean)
    fig, ax = plt.subplots(figsize=(5.5, 3.55), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    conds = ["严重失焦模糊", "暗光 + 噪声", "大角度旋转 +30°"]
    sp_vals = [80.5, 73.2, 97.6]
    sr_vals = [100.0, 100.0, 9.8]
    x = np.arange(3); bw = 0.30
    ax.bar(x - bw / 2 - 0.02, sp_vals, width=bw, color=C_GRAY, label="SuperPoint 通用基线", zorder=3)
    sr_cols = [C_VIOLET, C_VIOLET, C_RED]
    ax.bar(x + bw / 2 + 0.02, sr_vals, width=bw, color=sr_cols, label="SuperRetina 官方原版", zorder=3)
    for xi, (v1, v2) in enumerate(zip(sp_vals, sr_vals)):
        ax.text(xi - bw / 2 - 0.02, v1 + 2.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_BODY)
        ax.text(xi + bw / 2 + 0.02, v2 + 2.0, f"{v2:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold",
                color=C_RED if xi == 2 else C_VIOLET)
    ax.annotate(
        "旋转短板", xy=(2 + bw / 2 + 0.02, 20.5), xytext=(2 + bw / 2 + 0.02, 48.0),
        fontsize=9.2, fontweight="bold", color=C_RED, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.6),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=9.8, fontweight="bold", color=C_INK)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("FIRE Top-1 准确率 (%)", fontsize=9.8, color=C_BODY)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.09), ncol=2, fontsize=9.0)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p43_stress_bars.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p43_stress_bars.png")


def make_p44_rotation_rescue(exp7, exp8):
    """Continuous 0..45 deg rotation decay & dual rescue (Rot-FT single-pass vs TTA-5) on external FIRE."""
    angles = exp7["angles"]
    y_off = [r["top1"] * 100 for r in exp7["SuperRetina_V3_single"]]
    y_tta5 = [r["top1"] * 100 for r in exp7["SuperRetina_V3_TTA5"]]
    y_ft = [r["top1"] * 100 for r in exp8["fire_rotation_curve"]]
    y_sp = [r["top1"] * 100 for r in exp7["SuperPoint_gclahe"]]

    fig, ax = plt.subplots(figsize=(6.45, 4.05), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.axvspan(0, 7, color="#EAF2FB", alpha=0.85, zorder=0)
    ax.text(3.5, 12.0, "台式相机\n< 7° 安全区", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_BLUE)

    ax.plot(angles, y_tta5, color=C_BLUE, lw=2.2, ls="--", marker="D", ms=5.0, label="TTA-5 多角度（5× 耗时）", zorder=4)
    ax.plot(angles, y_sp, color=C_GRAY, lw=1.6, ls=":", marker="^", ms=4.8, label="SuperPoint 通用基线", zorder=3)
    ax.plot(angles, y_off, color=C_RED, lw=2.5, ls="--", marker="o", ms=6.0, label="SuperRetina 原版单次", zorder=5)
    ax.plot(angles, y_ft, color=C_GREEN, lw=2.8, marker="s", ms=6.2, label="Rot-FT 旋转微调单次", zorder=6)

    # Key annotations with zero collisions
    ax.text(20, 82.0, "87.8%", ha="right", va="top", fontsize=8.8, fontweight="bold", color=C_RED)
    ax.text(25, 25.5, "22.0%", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=C_RED)
    ax.text(30, 3.8, "9.8%", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_RED)
    ax.text(30, 103.5, "100.0%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_GREEN)
    ax.text(45, 55.5, "61.0%", ha="right", va="top", fontsize=9.0, fontweight="bold", color=C_GREEN)

    # Big dramatic +90.2% vertical rescue arrow at +30°
    ax.annotate(
        "", xy=(30, 96.0), xytext=(30, 14.5),
        arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=2.2, mutation_scale=15),
        zorder=7,
    )
    ax.text(31.2, 55.0, "单次推理\n+90.2%", ha="left", va="center", fontsize=9.6, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF7F0", edgecolor="#B7DFC2", lw=0.9))

    ax.set_xticks(angles)
    ax.set_xticklabels([f"{a}°" for a in angles], fontsize=9.4, color=C_INK)
    ax.set_xlabel("外部未见 FIRE 查询图旋转角度", fontsize=10.0, color=C_BODY)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=10.0, color=C_BODY)
    ax.set_xlim(-1.5, 47.0)
    ax.set_ylim(-4, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="none",
              loc="lower left", bbox_to_anchor=(0.02, 0.25), fontsize=8.4)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p44_rotation_rescue.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p44_rotation_rescue.png")


def make_p45_knn_and_cascade(exp6):
    """Left: knn_thresh sweep (0.70..0.92 -> 3.2x speedup + imp_max halved at 0.80); Right: Dual-dataset cascade."""
    # 1. knn_thresh sweep (exact verified numbers from exp2_sensitivity_threshold.json / MODULE5_REPORT.md)
    knns = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92]
    v_time = [3.8, 4.0, 4.2, 5.1, 13.6, 28.2]
    v_imp = [4, 5, 6, 9, 11, 13]

    fig, ax1 = plt.subplots(figsize=(5.35, 3.55), dpi=300)
    fig.patch.set_facecolor("white"); ax1.set_facecolor("white")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)

    l1 = ax1.plot(knns, v_time, color=C_BLUE, lw=2.5, marker="o", ms=6.0, label="Vistel 匹配总耗时 (s)")
    l2 = ax2.plot(knns, v_imp, color=C_RED, lw=2.2, ls="--", marker="s", ms=5.8, label="陌生人最高误匹配数")
    ax1.axvline(0.80, color=C_GREEN, ls=":", lw=1.6, zorder=1)
    ax1.text(0.808, 22.5, "推荐 knn = 0.80\n提速 3.2× · 误配减半", fontsize=8.6, fontweight="bold", color=C_GREEN,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF7F0", edgecolor="#B7DFC2", lw=0.8), zorder=8)

    ax1.set_xlabel("KNN 比例检验阈值（全区间均 100% 准确）", fontsize=9.4, color=C_BODY)
    ax1.set_ylabel("匹配耗时 (秒)", fontsize=9.6, color=C_BLUE)
    ax2.set_ylabel("陌生人上限 (内点数)", fontsize=9.6, color=C_RED)
    ax1.set_ylim(0, 32)
    ax2.set_ylim(0, 16)
    ax1.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90])
    ax1.tick_params(axis="x", labelsize=9.0)
    ax1.tick_params(axis="y", colors=C_BLUE)
    ax2.tick_params(axis="y", colors=C_RED)
    ax1.spines["left"].set_color(C_BLUE); ax1.spines["bottom"].set_color("#CFD6DF")
    ax2.spines["right"].set_color(C_RED)
    ax1.grid(axis="y", ls="--", alpha=0.32, zorder=0)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="upper left", fontsize=8.6)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p45_knn_speed.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p45_knn_speed.png")

    # 2. Dual-dataset Cascade Top-1 & Speedup (Top-1, Top-5, Top-10, Top-30, Full)
    keep_ks = [1, 5, 10, 30]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.55), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    for ax, ds_key, ttl in [(ax1, "Vistel", "Vistel 级联"), (ax2, "FIRE_Clean", "FIRE 级联")]:
        ax.set_facecolor("white")
        curve = exp6[ds_key]["curve"]
        sel = [c for c in curve if c["K"] in keep_ks or c["is_full"]]
        xlbls = [f"Top-{c['K']}" if not c["is_full"] else "全库" for c in sel]
        accs = [c["cascade_top1_knn80"] * 100 for c in sel]
        spds = [c["speedup_vs_full90_using_knn80"] for c in sel]
        ms_q = [c["ms_per_q_knn80"] for c in sel]
        xs = np.arange(len(sel))

        cols = [C_GRAY_LT if i == 0 else (C_VIOLET if sel[i]["K"] == 10 else "#9678C4") for i in range(len(sel))]
        ax.bar(xs, accs, width=0.68, color=cols, zorder=3)
        for i, (a, sp, ms) in enumerate(zip(accs, spds, ms_q)):
            ax.text(xs[i], a + 1.8, f"{a:.1f}%", ha="center", va="bottom",
                    fontsize=8.4, fontweight="bold", color=C_VIOLET if sel[i]["K"] == 10 else C_INK)
            if sel[i]["K"] == 10:
                ax.text(xs[i], a * 0.50, f"{ms:.1f}ms\n{sp:.0f}×", ha="center", va="center",
                        fontsize=7.6, fontweight="bold", color="white", zorder=4)
            elif not sel[i]["is_full"] and i > 0:
                ax.text(xs[i], a * 0.50, f"{sp:.0f}×", ha="center", va="center",
                        fontsize=8.0, fontweight="bold", color="white", zorder=4)
        ax.set_title(ttl, fontsize=10.8, fontweight="bold", color=C_INK, pad=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlbls, fontsize=8.8, fontweight="bold", color=C_INK)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
        ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    ax1.set_ylabel("级联 Top-1 准确率 (%)", fontsize=9.6, color=C_BODY)
    plt.tight_layout(w_pad=1.6)
    plt.savefig(ASSETS_DIR / "p45_cascade_dual.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p45_cascade_dual.png")


def make_p46_aa_4routes():
    """AA 4-color ranked leaderboard: 3.3 SuperRetina (Violet) + 3.2 (Green) + 2.1 (Blue) + 2.2 (Orange)."""
    entries = [
        {"rid": "3.3", "label": "3.3 SuperRetina", "v": 100.0, "f": 100.0, "col": C_VIOLET},
        {"rid": "3.2", "label": "3.2 血管结构",    "v": 100.0, "f": 97.6,  "col": C_GREEN},
        {"rid": "2.1", "label": "2.1 HOG",         "v": 100.0, "f": 87.8,  "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50",    "v": 95.0,  "f": 65.9,  "col": C_ORANGE},
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.25), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    n = len(entries)
    bw = 0.56
    xlim_pad = 0.62
    x_span = (n - 1) + 2 * xlim_pad
    y_max_lim = 118.0
    rx = 0.068
    ry = rx * (y_max_lim / x_span) * (5.2 / 3.4)

    for ax, ds_title, key in [(ax1, "Vistel（40 眼 · 纯 RGB 输入）", "v"), (ax2, "FIRE（41 眼 · 纯 RGB 输入）", "f")]:
        ax.set_facecolor("white")
        ax.set_title(ds_title, fontsize=12.4, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
        ax.spines["left"].set_color("#DCE2EA")
        ax.spines["bottom"].set_color("#C5CDD8")
        ax.spines["bottom"].set_linewidth(1.1)

        ordered = sorted(entries, key=lambda e: (-e[key], ["3.3", "3.2", "2.1", "2.2"].index(e["rid"])))
        xs = np.arange(n, dtype=float)
        for i, e in enumerate(ordered):
            h = e[key]
            draw_top_rounded_bar(ax, xs[i], h, bw, e["col"], rx=rx, ry=ry, zorder=3)
            ax.text(xs[i], h * 0.50, f"{h:.1f}", ha="center", va="center",
                    fontsize=11.8, fontweight="bold", color="white", zorder=4)
            if e["rid"] == "3.3":
                ax.text(xs[i], h + 2.6, "★ 双库 100%", ha="center", va="bottom",
                        fontsize=9.6, fontweight="bold", color=C_VIOLET, zorder=5)

        ax.set_xticks(xs)
        ax.set_xticklabels([e["label"] for e in ordered], fontsize=10.0, fontweight="bold", color=C_INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-xlim_pad, (n - 1) + xlim_pad)
        ax.set_ylim(0, y_max_lim)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.8, colors=C_MUTED)

    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.8, color=C_BODY)

    legend_handles = [
        Patch(facecolor=C_VIOLET, edgecolor="none", label="3.3 深度关键点 (SuperRetina)"),
        Patch(facecolor=C_GREEN, edgecolor="none", label="3.2 血管结构关键点"),
        Patch(facecolor=C_BLUE, edgecolor="none", label="2.1 传统全局 (HOG)"),
        Patch(facecolor=C_ORANGE, edgecolor="none", label="2.2 深度全局 (ResNet50)"),
    ]
    fig.legend(handles=legend_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=4, fontsize=9.6, handlelength=1.15, handleheight=0.9, columnspacing=1.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.4)
    plt.savefig(ASSETS_DIR / "p46_aa_4routes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3] p46_aa_4routes.png")


if __name__ == "__main__":
    exp5 = json.load((M5_RES / "exp5_recovery_and_mechanism.json").open(encoding="utf-8"))
    exp6 = json.load((M5_RES / "exp6_unified_cascade.json").open(encoding="utf-8"))
    exp7 = json.load((M5_RES / "exp7_rotation_curve_and_tta.json").open(encoding="utf-8"))
    exp8 = json.load((M5_RES / "exp8_rotation_finetune.json").open(encoding="utf-8"))
    feats = torch.load(M5_RES / "m5_extracted_feats.pt", map_location="cpu", weights_only=False)

    make_p40_heatmap_and_kpts(feats)
    make_p41_od_mask_ablation(exp5)
    make_p42_margin_and_snr()
    make_p43_recovery_and_stress(exp5, feats)
    make_p44_rotation_rescue(exp7, exp8)
    make_p45_knn_and_cascade(exp6)
    make_p46_aa_4routes()
    print("All Section 3.3 visual assets generated successfully!")
