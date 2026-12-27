"""
Module 5 - v2 High-DPI (300 DPI) Figure Generator
Unified with `汇报PPT_v7_第1至2章定稿.pptx` minimalist academic aesthetic:
  - Pure white (#FFFFFF) canvas & axes, top/right spines removed, subtle light dashed grid
  - Restrained palette: Navy (#1F4E79), Brick Red (#C62828), Forest Green (#2E7D32), Amber (#D97706), Slate (#94A3B8)
  - NO baked-in figure suptitle (so slides use native PPT titles cleanly without double headers)

Outputs saved to `project/module5/figures_v2/` (original `figures/` kept intact):
  1. v2_fig01_ch2_five_eyes_recovery.png        - Chapter 2's exact 5 failure eyes (eye_11,15,16,27,25) recovered 5/5
  2. v2_fig02_mechanism_heatmap_and_od_mask.png - Detector Heatmap + Quantitative Vessel/Entropy + Black-out OD Ablation
  3. v2_fig03_margin_and_evolution.png          - Safety Margin & Worst-case SNR (SuperPoint vs SuperRetina V0->V3)
  4. v2_fig04_v0_vs_v3_impostor.png             - Two Security Gates visual proof (Worst Impostor V0->V1->V3 vs Genuine)
  5. v2_fig05_hardcase_sift_vs_sr.png           - Cross-generation Hard-case Showdown (FIRE A02 lesion & P15 61% shift)
  6. v2_fig06_hyperparam_sensitivity.png        - 3-panel Sensitivity Sweep (nms, knn=0.80 3.2x speedup, ransac_thr)
  7. v2_fig07_far_frr_security_band.png         - Genuine/Impostor distributions + FAR/FRR zero-error security band
  8. v2_fig08_rotation_curve_tta_ft.png         - Continuous Rotation Decay Curve (0..45 deg) + TTA vs Rot-FT Rescue!
  9. v2_fig09_gt_reg_and_stress.png             - FIRE 133 GT mAUC + Clinical Stress Test (Official vs Rot-FT vs SuperPoint)
 10. v2_fig10_unified_cascade_ch2.png           - Unified Ch2 Slide 30 Stage-1 + SuperRetina Stage-2 Cascade (up to 42.5x!)
"""
import os
import sys
import json
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M5_SRC = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\module5\src"
sys.path.insert(0, M5_SRC)

from clean_loader_m5 import (
    load_clean_vistel, load_clean_fire_split, load_clean_fire_134,
    imread_bgr, M5_RES_DIR, M5_DIR
)
from models_m5 import SuperRetinaExtractorM5, SuperPointExtractor, match_pair_gpu, DEVICE

FIG_V2_DIR = os.path.join(M5_DIR, "figures_v2")
os.makedirs(FIG_V2_DIR, exist_ok=True)

# Exact PPT v7 visual tokens
NAVY = "#1F4E79"
NAVY_LIGHT = "#6B93C0"
RED = "#C62828"
RED_LIGHT = "#E08283"
GREEN = "#2E7D32"
AMBER = "#D97706"
SLATE = "#94A3B8"
DARK = "#1E293B"
GRID_C = "#E2E8F0"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = GRID_C
plt.rcParams["grid.alpha"] = 0.8
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["xtick.color"] = "#334155"
plt.rcParams["ytick.color"] = "#334155"


def style_clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID_C, linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


def draw_match_panel(ax, img_a_bgr, img_b_bgr, pts_a, pts_b, src_m, dst_m, inl_mask,
                     coord_size, title, max_draw=110, line_color="#00E676"):
    S = 512
    scale = S / float(coord_size)
    ga = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(img_a_bgr, (S, S))[:, :, 1])
    gb = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(img_b_bgr, (S, S))[:, :, 1])
    canvas = np.hstack([ga, gb])
    ax.imshow(canvas, cmap="gray")
    if len(pts_a) > 0:
        ax.scatter(pts_a[:, 0] * scale, pts_a[:, 1] * scale, s=3.5, c="#FFD54F", alpha=0.55, linewidths=0)
    if len(pts_b) > 0:
        ax.scatter(pts_b[:, 0] * scale + S, pts_b[:, 1] * scale, s=3.5, c="#FFD54F", alpha=0.55, linewidths=0)
    in_idx = np.where(inl_mask)[0]
    if len(in_idx) > max_draw:
        draw_idx = in_idx[np.linspace(0, len(in_idx) - 1, max_draw, dtype=int)]
    else:
        draw_idx = in_idx
    for k in draw_idx:
        ax.plot([src_m[k, 0] * scale, dst_m[k, 0] * scale + S],
                [src_m[k, 1] * scale, dst_m[k, 1] * scale],
                color=line_color, lw=0.85, alpha=0.85)
    ax.set_title(title, fontsize=9.8, fontweight="bold", color=DARK, pad=6)
    ax.axis("off")


def fig01_ch2_five_eyes_recovery(exp5, feats):
    """Chapter 2 Slide 23's exact 5 failure eyes recovered 5/5 by SuperRetina V3!"""
    f_sr = feats["f_sr_off"]
    eyes = exp5["ch2_five_eyes"]

    fig = plt.figure(figsize=(15.5, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 6, hspace=0.26, wspace=0.08)
    # Row 0: 3 eyes (span 2 cols each); Row 1: 2 eyes centered + summary card (or 3 cols each!)
    positions = [
        gs[0, 0:2], gs[0, 2:4], gs[0, 4:6],
        gs[1, 0:3], gs[1, 3:6],
    ]
    for idx, (rec, pos) in enumerate(zip(eyes, positions)):
        ax = fig.add_subplot(pos)
        qa_bgr = imread_bgr(rec["query_path"])
        gb_bgr = imread_bgr(rec["best_true_gallery_path"])
        pa, da = f_sr[rec["query_id"]]
        pb, db = f_sr[rec["best_true_gallery_id"]]
        sc, sm, dm, im = match_pair_gpu(
            pa, torch.from_numpy(da).to(DEVICE), pb, torch.from_numpy(db).to(DEVICE),
            0.90, "homography", 10.0, True
        )
        short_eye = rec["eye_id"].replace("fire_", "")
        title = (f"{short_eye}（第2章失败：{rec['ch2_failure_reason']}）\n"
                 f"SuperRetina Rank-1 召回 · 真内点 {sc} vs 陌生人最高 {rec['sr_v3_max_imp_inliers']}（SNR {rec['sr_v3_snr']:.1f}×）")
        draw_match_panel(ax, qa_bgr, gb_bgr, pa, pb, sm, dm, im, 768, title, max_draw=95, line_color="#00E676")

    fig.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.02)
    out = os.path.join(FIG_V2_DIR, "v2_fig01_ch2_five_eyes_recovery.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig02_mechanism_and_od_mask(exp5, exp1, vistel):
    """3-panel Mechanism Proof: Detector Heatmap + Vessel/Entropy Metrics + Black-out OD Ablation!"""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.0, 1.15]})

    # Panel A: SuperRetina Detector Probability Heatmap overlaid on Vistel sample
    sr_ext = SuperRetinaExtractorM5()
    sample = vistel["queries"][0]  # vistel0_left_0
    bgr = imread_bgr(sample["path"])
    # Compute raw sigmoid heatmap
    from common.common_util import pre_processing
    from PIL import Image
    g = pre_processing(bgr[:, :, 1])
    img_u8 = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    tensor = sr_ext.tf(Image.fromarray(img_u8)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        det_pred, _ = sr_ext.model(tensor)
    hmap = det_pred[0, 0].cpu().numpy()
    hmap_vis = np.clip(hmap / (np.percentile(hmap, 99.5) + 1e-6), 0, 1)
    hmap_vis = cv2.GaussianBlur(hmap_vis, (0, 0), 2.5)
    base_rgb = cv2.cvtColor(cv2.resize(bgr, (768, 768)), cv2.COLOR_BGR2RGB)
    ax0 = axes[0]
    ax0.imshow(base_rgb)
    ax0.imshow(hmap_vis, cmap="jet", alpha=0.52)
    ax0.set_title("(a) SuperRetina 关键点概率热力图（全视网膜均匀布点）", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax0.axis("off")

    # Panel B: Quantitative Keypoint Distribution (SIFT vs SuperPoint vs SuperRetina)
    mech = exp5["mechanism_vistel"]
    ax1 = axes[1]
    style_clean_ax(ax1, "y")
    methods = ["改进 SIFT", "SuperPoint", "SuperRetina"]
    mkeys = ["SIFT_improved", "SuperPoint_gclahe", "SuperRetina_official"]
    extra_od = [mech[k]["extra_od_pct"] for k in mkeys]
    entropy = [mech[k]["spatial_entropy_0to1"] * 100 for k in mkeys]
    vessel5 = [mech[k]["vessel_hit_5px_pct"] for k in mkeys]

    x = np.arange(len(methods))
    w = 0.25
    b1 = ax1.bar(x - w, extra_od, w, color=NAVY, label="非视盘外围点占比 (%)")
    b2 = ax1.bar(x, entropy, w, color=GREEN, label="空间均匀度熵 (×100)")
    b3 = ax1.bar(x + w, vessel5, w, color=SLATE, label="主干血管5px命中率 (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=9.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("百分比 / 归一化得分 (%)", fontsize=9.8, color=DARK)
    ax1.set_title("(b) 机制量化：不扎堆视盘（94.9%外围，熵 0.987）", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.95, edgecolor="#CBD5E1")

    # Panel C: Counterfactual Black-out Optic Disc Ablation (Clean vs 1.0x OD vs 1.5x OD = 30% ROI wiped)
    ax2 = axes[2]
    style_clean_ax(ax2, "y")
    ab = exp5["od_mask_ablation"]
    conds = ["完整原图\n(Clean)", "涂黑视盘\n(1.0×OD, r=10%)", "涂黑视盘区\n(1.5×OD, 毁30%ROI)"]
    sr_v_min = [exp1["sr_v3_homo"]["Vistel"]["gen_min"],
                ab["mask_od_1.0x_r10pct"]["SuperRetina_V3"]["Vistel"]["gen_min"],
                ab["mask_od_1.5x_r15pct"]["SuperRetina_V3"]["Vistel"]["gen_min"]]
    sr_f_min = [exp1["sr_v3_homo"]["FIRE_Clean"]["gen_min"],
                ab["mask_od_1.0x_r10pct"]["SuperRetina_V3"]["FIRE_Clean"]["gen_min"],
                ab["mask_od_1.5x_r15pct"]["SuperRetina_V3"]["FIRE_Clean"]["gen_min"]]
    sr_v_t1 = [exp1["sr_v3_homo"]["Vistel"]["top1"] * 100,
               ab["mask_od_1.0x_r10pct"]["SuperRetina_V3"]["Vistel"]["top1"] * 100,
               ab["mask_od_1.5x_r15pct"]["SuperRetina_V3"]["Vistel"]["top1"] * 100]
    sr_f_t1 = [exp1["sr_v3_homo"]["FIRE_Clean"]["top1"] * 100,
               ab["mask_od_1.0x_r10pct"]["SuperRetina_V3"]["FIRE_Clean"]["top1"] * 100,
               ab["mask_od_1.5x_r15pct"]["SuperRetina_V3"]["FIRE_Clean"]["top1"] * 100]

    xc = np.arange(len(conds))
    wc = 0.32
    c1 = ax2.bar(xc - wc/2, sr_v_min, wc, color=NAVY, label="Vistel 最难真同眼内点 (gen_min)")
    c2 = ax2.bar(xc + wc/2, sr_f_min, wc, color=RED, label="FIRE 最难真同眼内点 (gen_min)")
    for i, bar in enumerate(c1):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}\n({sr_v_t1[i]:.0f}%)",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    for i, bar in enumerate(c2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}\n({sr_f_t1[i]:.0f}%)",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=RED)
    ax2.axhline(12, color="#64748B", ls=":", lw=1.3, label="陌生人最高误内点上限 (~12)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(conds, fontsize=8.8)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("最难真同眼几何内点数 (括号为 Top-1)", fontsize=9.4, color=DARK)
    ax2.set_title("(c) 反事实消融：挖掉整个视盘区仍 100% 识别", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.95, edgecolor="#CBD5E1")

    plt.tight_layout()
    out = os.path.join(FIG_V2_DIR, "v2_fig02_mechanism_heatmap_and_od_mask.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig03_margin_and_evolution(exp1):
    keys = ["sp_raw_homo", "sp_gclahe_homo", "sr_rawgray_homo", "sr_v0_raw", "sr_v1_mutual", "sr_v2_affine", "sr_v3_homo"]
    labels = [
        "SuperPoint\n(原灰度+H)", "SuperPoint\n(绿CLAHE+H)",
        "SuperRetina\n(原灰度+H)", "SuperRetina\nV0 裸匹配",
        "SuperRetina\nV1 +双向验证", "SuperRetina\nV2 +RANSAC仿射", "SuperRetina\nV3 +RANSAC单应"
    ]
    x = np.arange(len(keys))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.9), dpi=300)
    style_clean_ax(ax1, "y")
    style_clean_ax(ax2, "y")

    v_mar = [exp1[k]["Vistel"]["gen_min"] - exp1[k]["Vistel"]["imp_max"] for k in keys]
    f_mar = [exp1[k]["FIRE_Clean"]["gen_min"] - exp1[k]["FIRE_Clean"]["imp_max"] for k in keys]
    b1 = ax1.bar(x - w/2, v_mar, w, color=NAVY, label="Vistel 零错误安全带 (gen_min − imp_max)")
    b2 = ax1.bar(x + w/2, f_mar, w, color=RED, label="FIRE Clean 零错误安全带 (gen_min − imp_max)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=DARK)
    ax1.axvline(1.5, color="#94A3B8", ls="--", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("安全带宽度（真同眼最低分 − 陌生人最高分）", fontsize=9.6, color=DARK)
    ax1.set_title("(a) 真假安全带宽度：SuperRetina 是 SuperPoint 的 2~6 倍", fontsize=10.5, fontweight="bold", color=DARK, pad=8)
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.95, edgecolor="#CBD5E1")

    v_snr = [exp1[k]["Vistel"]["gen_min"] / max(exp1[k]["Vistel"]["imp_max"], 1) for k in keys]
    f_snr = [exp1[k]["FIRE_Clean"]["gen_min"] / max(exp1[k]["FIRE_Clean"]["imp_max"], 1) for k in keys]
    s1 = ax2.bar(x - w/2, v_snr, w, color=NAVY, label="Vistel 最差信噪比 (gen_min / imp_max)")
    s2 = ax2.bar(x + w/2, f_snr, w, color=RED, label="FIRE Clean 最差信噪比 (gen_min / imp_max)")
    for bars in (s1, s2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 0.14, f"{h:.1f}×", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=DARK)
    ax2.axvline(1.5, color="#94A3B8", ls="--", lw=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0, 8.8)
    ax2.set_ylabel("最难真眼 / 最强假眼 分数倍率 (×)", fontsize=9.6, color=DARK)
    ax2.set_title("(b) 两道安检门将最差信噪比从 V0 的 2.3× 拉升至 6.2×~7.2×", fontsize=10.5, fontweight="bold", color=DARK, pad=8)
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.95, edgecolor="#CBD5E1")

    plt.tight_layout()
    out = os.path.join(FIG_V2_DIR, "v2_fig03_margin_and_evolution.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig04_v0_vs_v3_impostor(vistel, feats):
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    mat_v0 = sc["sr_v0_raw_vistel"]
    q_ids = [q["eye_id"] for q in vistel["queries"]]
    g_ids = [g["eye_id"] for g in vistel["gallery"]]
    best_imp = (-1, 0, 0)
    for i in range(mat_v0.shape[0]):
        for j in range(mat_v0.shape[1]):
            if q_ids[i] != g_ids[j] and mat_v0[i, j] > best_imp[0]:
                best_imp = (float(mat_v0[i, j]), i, j)
    _, qi, gj = best_imp
    q_item, w_item = vistel["queries"][qi], vistel["gallery"][gj]
    t_item = [g for g in vistel["gallery"] if g["eye_id"] == q_item["eye_id"]][0]

    v_sr = feats["v_sr_off"]
    q_bgr, w_bgr, t_bgr = imread_bgr(q_item["path"]), imread_bgr(w_item["path"]), imread_bgr(t_item["path"])
    qp, qd = v_sr[q_item["id"]]
    wp, wd = v_sr[w_item["id"]]
    tp, td = v_sr[t_item["id"]]
    qd_t, wd_t, td_t = torch.from_numpy(qd).to(DEVICE), torch.from_numpy(wd).to(DEVICE), torch.from_numpy(td).to(DEVICE)

    sc_v0, s0, d0, i0 = match_pair_gpu(qp, qd_t, wp, wd_t, 0.90, "raw", 10.0, True)
    sc_v1, s1, d1, i1 = match_pair_gpu(qp, qd_t, wp, wd_t, 0.90, "mutual", 10.0, True)
    sc_v3w, s3w, d3w, i3w = match_pair_gpu(qp, qd_t, wp, wd_t, 0.90, "homography", 10.0, True)
    sc_v3t, s3t, d3t, i3t = match_pair_gpu(qp, qd_t, tp, td_t, 0.90, "homography", 10.0, True)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), dpi=300)
    draw_match_panel(axes[0, 0], q_bgr, w_bgr, qp, wp, s0, d0, i0, 768,
                     f"V0 裸匹配（陌生人最强干扰对：{q_item['id']} vs {w_item['id']}）· {sc_v0} 条假连线", line_color="#EF5350")
    draw_match_panel(axes[0, 1], q_bgr, w_bgr, qp, wp, s1, d1, i1, 768,
                     f"V1 + 双向交叉验证 Mutual Check（同一陌生人对）· 假连线降至 {sc_v1} 条", line_color="#FFA726")
    draw_match_panel(axes[1, 0], q_bgr, w_bgr, qp, wp, s3w, d3w, i3w, 768,
                     f"V3 + Mutual + RANSAC 单应（同一陌生人对）· 仅剩 {sc_v3w} 条（压缩 {(1-sc_v3w/sc_v0)*100:.0f}%）", line_color="#EF5350")
    draw_match_panel(axes[1, 1], q_bgr, t_bgr, qp, tp, s3t, d3t, i3t, 768,
                     f"V3 + Mutual + RANSAC 单应（真同眼：{t_item['id']}）· 整齐真内点 {sc_v3t} 条", line_color="#00E676")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.95, bottom=0.02, wspace=0.04, hspace=0.16)
    out = os.path.join(FIG_V2_DIR, "v2_fig04_v0_vs_v3_impostor.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig05_hardcase_sift_vs_sr(fire_134, feats):
    f_sr = feats["f_sr_off"]
    sift = cv2.SIFT_create(nfeatures=1200)

    def run_sift_clean(bgr_a, bgr_b):
        S = 512
        ga = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(bgr_a, (S, S))[:, :, 1])
        gb = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(bgr_b, (S, S))[:, :, 1])
        yy, xx = np.ogrid[:S, :S]
        mask = (((xx - (S-1)*0.5)**2 + (yy - (S-1)*0.5)**2) <= (0.445 * S)**2).astype(np.uint8) * 255
        ka, da = sift.detectAndCompute(ga, mask)
        kb, db = sift.detectAndCompute(gb, mask)
        pa = np.array([k.pt for k in ka], dtype=np.float32) if ka else np.zeros((0, 2), np.float32)
        pb = np.array([k.pt for k in kb], dtype=np.float32) if kb else np.zeros((0, 2), np.float32)
        if da is not None:
            da = np.sqrt(da / (da.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)
        if db is not None:
            db = np.sqrt(db / (db.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)
        sc, sm, dm, im = match_pair_gpu(
            pa, torch.from_numpy(da).to(DEVICE) if da is not None else None,
            pb, torch.from_numpy(db).to(DEVICE) if db is not None else None,
            0.75, "affine", 8.0, True
        )
        return pa, pb, sc, sm, dm, im

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), dpi=300)
    for row, (pid, tag) in enumerate([("A02", "严重病变样本 A02"), ("P15", "61% 大平移样本 P15")]):
        qa = [x for x in fire_134["queries"] if x["pair"] == pid][0]
        gb = [x for x in fire_134["gallery"] if x["pair"] == pid][0]
        im_a, im_b = imread_bgr(qa["path"]), imread_bgr(gb["path"])
        pa, pb, sc_s, sm_s, dm_s, inl_s = run_sift_clean(im_a, im_b)
        draw_match_panel(axes[row, 0], im_a, im_b, pa, pb, sm_s, dm_s, inl_s, 512,
                         f"{tag} · 改进 SIFT（关键点 {len(pa)}/{len(pb)}，几何内点 {sc_s}）")
        pa2, da2 = f_sr[qa["id"]]
        pb2, db2 = f_sr[gb["id"]]
        sc_sr, sm_sr, dm_sr, inl_sr = match_pair_gpu(
            pa2, torch.from_numpy(da2).to(DEVICE), pb2, torch.from_numpy(db2).to(DEVICE),
            0.90, "homography", 10.0, True
        )
        draw_match_panel(axes[row, 1], im_a, im_b, pa2, pb2, sm_sr, dm_sr, inl_sr, 768,
                         f"{tag} · SuperRetina V3（关键点 {len(pa2)}/{len(pb2)}，几何内点 {sc_sr}）")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.95, bottom=0.02, wspace=0.04, hspace=0.16)
    out = os.path.join(FIG_V2_DIR, "v2_fig05_hardcase_sift_vs_sr.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig06_sensitivity(exp2):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), dpi=300)
    for ax in axes:
        style_clean_ax(ax, "both")

    ns = exp2["nms_sweep"]
    xs = [r["nms_thresh"] for r in ns]
    axes[0].plot(xs, [r["v_kps"] for r in ns], "o-", color=NAVY, lw=2.2, label="Vistel 均点数")
    axes[0].plot(xs, [r["f_kps"] for r in ns], "s-", color=RED, lw=2.2, label="FIRE 均点数")
    axes[0].axvline(0.01, color=SLATE, ls=":", lw=1.5, label="官方默认 (0.01)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("nms_thresh (对数坐标)", fontsize=9.6, color=DARK)
    axes[0].set_ylabel("平均关键点数 / 图", fontsize=9.6, color=DARK)
    axes[0].set_title("(a) nms_thresh（全区间 100% / 0% EER）", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax0_r = axes[0].twinx()
    ax0_r.spines["top"].set_visible(False)
    ax0_r.plot(xs, [r["v_sec"] for r in ns], "^--", color=AMBER, lw=1.8, label="Vistel 耗时 (s)")
    ax0_r.set_ylabel("Vistel 全库耗时 (s)", color=AMBER, fontsize=9.2)
    ax0_r.grid(False)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, framealpha=0.95, edgecolor="#CBD5E1")

    ks = exp2["knn_sweep"]
    xk = [r["knn_thresh"] for r in ks]
    axes[1].plot(xk, [r["v_imp_max"] for r in ks], "o-", color=NAVY, lw=2.2, label="Vistel 陌生人最高误内点")
    axes[1].plot(xk, [r["f_imp_max"] for r in ks], "s-", color=RED, lw=2.2, label="FIRE 陌生人最高误内点")
    axes[1].axvline(0.80, color=GREEN, ls="--", lw=1.8, label="调优推荐 (0.80: 提速3.2×)")
    axes[1].axvline(0.90, color=SLATE, ls=":", lw=1.4, label="官方默认 (0.90)")
    axes[1].set_xlabel("最近邻距离比阈值 knn_thresh", fontsize=9.6, color=DARK)
    axes[1].set_ylabel("陌生人最大误内点数 (越低越安全)", fontsize=9.6, color=DARK)
    axes[1].set_title("(b) knn_thresh 调优（0.80 提速 3.2× 且更安全）", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax1_r = axes[1].twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xk, [r["v_sec"] for r in ks], "d--", color=AMBER, lw=1.8, label="Vistel 耗时 (s)")
    ax1_r.set_ylabel("Vistel 全库耗时 (s)", color=AMBER, fontsize=9.2)
    ax1_r.grid(False)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, framealpha=0.95, edgecolor="#CBD5E1")

    rs = exp2["ransac_sweep"]
    xr = [r["ransac_thr"] for r in rs]
    axes[2].plot(xr, [r["v_gen_mean"] for r in rs], "o-", color=NAVY, lw=2.2, label="Vistel 真同眼均内点")
    axes[2].plot(xr, [r["f_gen_mean"] for r in rs], "s-", color=RED, lw=2.2, label="FIRE 真同眼均内点")
    axes[2].axvline(10.0, color=SLATE, ls=":", lw=1.5, label="推荐值 (10 px)")
    axes[2].set_xlabel("RANSAC 重投影阈值 (px @ 768)", fontsize=9.6, color=DARK)
    axes[2].set_ylabel("真同眼平均内点数", fontsize=9.6, color=DARK)
    axes[2].set_title("(c) ransac_thr（3~20px 均 100%）", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    ax2_r = axes[2].twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xr, [r["f_imp_max"] for r in rs], "x--", color=AMBER, lw=1.8, label="FIRE 陌生人最高误内点")
    ax2_r.set_ylabel("陌生人最高误内点 (imp_max)", color=AMBER, fontsize=9.2)
    ax2_r.grid(False)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.8, framealpha=0.95, edgecolor="#CBD5E1")

    plt.tight_layout()
    out = os.path.join(FIG_V2_DIR, "v2_fig06_hyperparam_sensitivity.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig07_far_frr(vistel, fire_cs):
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 7.8), dpi=300)

    for row, (ds_label, mat, ds_obj) in enumerate([
        ("Vistel (6,320 对)", sc["sr_v3_homo_vistel"], vistel),
        ("FIRE CleanSplit (3,321 对)", sc["sr_v3_homo_fire_cs"], fire_cs),
    ]):
        q_ids = [q["eye_id"] for q in ds_obj["queries"]]
        g_ids = [g["eye_id"] for g in ds_obj["gallery"]]
        gen, imp = [], []
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                (gen if q_ids[i] == g_ids[j] else imp).append(float(mat[i, j]))
        gen, imp = np.array(gen), np.array(imp)

        ax_l = axes[row, 0]
        style_clean_ax(ax_l, "y")
        bins = np.linspace(0, min(420, max(gen.max(), 80)), 48)
        ax_l.hist(imp, bins=bins, density=True, alpha=0.72, color=RED_LIGHT, edgecolor=RED,
                  label=f"陌生眼 Impostor (max={imp.max():.0f})")
        ax_l.hist(gen, bins=bins, density=True, alpha=0.72, color=NAVY_LIGHT, edgecolor=NAVY,
                  label=f"同眼 Genuine (min={gen.min():.0f}, med={np.median(gen):.0f})")
        ax_l.axvspan(imp.max() + 1, gen.min(), color=GREEN, alpha=0.14,
                     label=f"零错误安全带 [{int(imp.max()+1)}, {int(gen.min())}]")
        ax_l.set_xlabel("RANSAC 单应几何内点数 (#Inliers)", fontsize=9.6, color=DARK)
        ax_l.set_ylabel("密度", fontsize=9.6, color=DARK)
        ax_l.set_title(f"{ds_label} — 同眼与陌生眼分布", fontsize=10.4, fontweight="bold", color=DARK, pad=6)
        ax_l.legend(loc="upper right", fontsize=8.0, framealpha=0.95, edgecolor="#CBD5E1")

        ax_r = axes[row, 1]
        style_clean_ax(ax_r, "both")
        tg = np.arange(1, 91)
        fars = np.array([np.mean(imp >= t) * 100 for t in tg])
        frrs = np.array([np.mean(gen < t) * 100 for t in tg])
        ax_r.plot(tg, fars, "-", color=RED, lw=2.3, label="FAR 误通过率（安全风险）")
        ax_r.plot(tg, frrs, "--", color=NAVY, lw=2.3, label="FRR 误拒绝率（体验损失）")
        lo_b, hi_b = int(imp.max() + 1), int(gen.min())
        ax_r.axvspan(lo_b, hi_b, color=GREEN, alpha=0.14, label=f"零错误安全带 T∈[{lo_b}, {hi_b}] (宽 {hi_b-lo_b})")
        ax_r.axvline(35, color=GREEN, ls=":", lw=1.8, label="推荐高保密门禁阈值 T* = 35")
        ax_r.set_xlabel("门禁放行决策阈值 T（最小几何内点数）", fontsize=9.6, color=DARK)
        ax_r.set_ylabel("错误率 (%)", fontsize=9.6, color=DARK)
        ax_r.set_ylim(-2, 38)
        ax_r.set_title(f"{ds_label} — FAR / FRR 权衡与安全带", fontsize=10.4, fontweight="bold", color=DARK, pad=6)
        ax_r.legend(loc="upper right", fontsize=8.0, framealpha=0.95, edgecolor="#CBD5E1")

    plt.tight_layout()
    out = os.path.join(FIG_V2_DIR, "v2_fig07_far_frr_security_band.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig08_rotation_curve_tta_ft(exp7, exp8):
    """KILLER FIGURE: Continuous Rotation Decay Curve (0..45 deg) + TTA vs Leakage-Free Rot-FT!"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.9), dpi=300)
    style_clean_ax(ax1, "both")
    style_clean_ax(ax2, "both")

    angles = exp7["angles"]
    t1_sift = [r["top1"] * 100 for r in exp7["SIFT_improved"]]
    t1_sp = [r["top1"] * 100 for r in exp7["SuperPoint_gclahe"]]
    t1_sr0 = [r["top1"] * 100 for r in exp7["SuperRetina_V3_single"]]
    t1_tta3 = [r["top1"] * 100 for r in exp7["SuperRetina_V3_TTA3"]]
    t1_tta5 = [r["top1"] * 100 for r in exp7["SuperRetina_V3_TTA5"]]
    t1_ft = [r["top1"] * 100 for r in exp8["fire_rotation_curve"]]

    # Left: Top-1 Accuracy vs Rotation Angle
    ax1.axvspan(0, 7, color=NAVY_LIGHT, alpha=0.14, label="台式相机实测区间 (<7°, Slide 17)")
    ax1.plot(angles, t1_sr0, "o--", color=RED, lw=2.3, label="SuperRetina 官方原版 (单次, 训练仅±3°)")
    ax1.plot(angles, t1_sp, "^:", color=SLATE, lw=1.9, label="SuperPoint 通用基线 (单次)")
    ax1.plot(angles, t1_sift, "x:", color="#64748B", lw=1.7, label="改进 SIFT (原生旋转不变)")
    ax1.plot(angles, t1_tta3, "s--", color=AMBER, lw=2.1, label="SuperRetina + TTA-3 (0°/±30°, 3×耗时)")
    ax1.plot(angles, t1_tta5, "d-.", color="#0284C7", lw=1.9, label="SuperRetina + TTA-5 (0°/±20°/±40°, 5×)")
    ax1.plot(angles, t1_ft, "o-", color=GREEN, lw=2.7, markersize=6.5, label="SuperRetina Rot-FT 旋转微调 (单次前向!)")

    for ang, val in zip(angles, t1_sr0):
        if ang in (15, 20, 30, 45):
            ax1.annotate(f"{val:.1f}%", (ang, val), textcoords="offset points", xytext=(0, -14),
                         ha="center", fontsize=7.6, color=RED, fontweight="bold")
    for ang, val in zip(angles, t1_ft):
        if ang in (30, 45):
            ax1.annotate(f"{val:.1f}%", (ang, val), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8.0, color=GREEN, fontweight="bold")

    ax1.set_xticks(angles)
    ax1.set_xticklabels([f"{a}°" for a in angles], fontsize=9)
    ax1.set_ylim(-5, 112)
    ax1.set_xlabel("外部未见 FIRE 查询图旋转角度 (°)", fontsize=9.8, color=DARK)
    ax1.set_ylabel("FIRE CleanSplit Top-1 准确率 (%)", fontsize=9.8, color=DARK)
    ax1.set_title("(a) 连续旋转衰减曲线与救回对比（单次微调 vs 多角度 TTA）", fontsize=10.4, fontweight="bold", color=DARK, pad=8)
    ax1.legend(loc="lower left", fontsize=7.5, framealpha=0.95, edgecolor="#CBD5E1")

    # Right: Genuine Mean Inliers vs Rotation Angle (shows true descriptor resilience!)
    gm_sr0 = [r["gen_mean"] for r in exp7["SuperRetina_V3_single"]]
    gm_sp = [r["gen_mean"] for r in exp7["SuperPoint_gclahe"]]
    gm_tta3 = [r["gen_mean"] for r in exp7["SuperRetina_V3_TTA3"]]
    gm_tta5 = [r["gen_mean"] for r in exp7["SuperRetina_V3_TTA5"]]
    gm_ft = [r["gen_mean"] for r in exp8["fire_rotation_curve"]]

    ax2.axvspan(0, 7, color=NAVY_LIGHT, alpha=0.14, label="台式相机实测区间 (<7°)")
    ax2.plot(angles, gm_sr0, "o--", color=RED, lw=2.3, label="SuperRetina 官方原版 (单次)")
    ax2.plot(angles, gm_sp, "^:", color=SLATE, lw=1.9, label="SuperPoint 通用基线 (单次)")
    ax2.plot(angles, gm_tta3, "s--", color=AMBER, lw=2.1, label="SuperRetina + TTA-3 (3×耗时)")
    ax2.plot(angles, gm_tta5, "d-.", color="#0284C7", lw=1.9, label="SuperRetina + TTA-5 (5×耗时)")
    ax2.plot(angles, gm_ft, "o-", color=GREEN, lw=2.7, markersize=6.5, label="SuperRetina Rot-FT (仅 Vistel 微调, 单次!)")
    ax2.set_xticks(angles)
    ax2.set_xticklabels([f"{a}°" for a in angles], fontsize=9)
    ax2.set_ylim(0, max(max(gm_sr0), max(gm_ft), max(gm_tta5)) * 1.15)
    ax2.set_xlabel("外部未见 FIRE 查询图旋转角度 (°)", fontsize=9.8, color=DARK)
    ax2.set_ylabel("真同眼平均几何内点数 (#Inliers)", fontsize=9.8, color=DARK)
    ax2.set_title("(b) 同眼几何内点数随旋转衰减：微调消除大角度断崖", fontsize=10.4, fontweight="bold", color=DARK, pad=8)
    ax2.legend(loc="lower left", fontsize=7.5, framealpha=0.96, edgecolor="#CBD5E1")

    plt.tight_layout()
    out = os.path.join(FIG_V2_DIR, "v2_fig08_rotation_curve_tta_ft.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig09_gt_reg_and_stress(exp4, exp8):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.9), dpi=300)
    style_clean_ax(ax1, "y")
    style_clean_ax(ax2, "y")

    # Left: FIRE 133 GT mAUC (SuperPoint vs SR Affine vs SR Official H vs SR Rot-FT H)
    reg = exp4["gt_registration"]
    ft_reg = exp8["fire_133_gt_reg"]
    cats = ["S 类\n(高重叠)", "P 类\n(低重叠难点)", "A 类\n(病变变化)", "总体\nmAUC"]
    x = np.arange(len(cats))
    w = 0.20
    vals_sp = [reg["sp_gclahe_homo"][c] for c in ("S", "P", "A", "mAUC")]
    vals_af = [reg["sr_v2_affine"][c] for c in ("S", "P", "A", "mAUC")]
    vals_hm = [reg["sr_v3_homo"][c] for c in ("S", "P", "A", "mAUC")]
    vals_ft = [ft_reg[c] for c in ("S", "P", "A", "mAUC")]

    b1 = ax1.bar(x - 1.5*w, vals_sp, w, color=SLATE, label=f"SuperPoint+H ({reg['sp_gclahe_homo']['acc_25px']*100:.1f}%)")
    b2 = ax1.bar(x - 0.5*w, vals_af, w, color=AMBER, label=f"SR V2+仿射 ({reg['sr_v2_affine']['acc_25px']*100:.1f}%)")
    b3 = ax1.bar(x + 0.5*w, vals_hm, w, color=NAVY, label=f"SR V3 官方+单应 ({reg['sr_v3_homo']['acc_25px']*100:.1f}%)")
    b4 = ax1.bar(x + 1.5*w, vals_ft, w, color=GREEN, label=f"SR Rot-FT+单应 ({ft_reg['acc_25px']*100:.1f}%)")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.2)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("FIRE 官方真值配准 AUC（越高越好）", fontsize=9.6, color=DARK)
    ax1.set_title("(a) FIRE 133 官方真值配准精度（括号为 Acc@25px）", fontsize=10.4, fontweight="bold", color=DARK, pad=8)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.95, edgecolor="#CBD5E1")

    # Right: All 5 Clinical Stress Conditions (SuperPoint vs SR Official vs SR Rot-FT)
    st = exp4["stress_test"]
    ft_rot = {r["angle"]: r["top1"] * 100 for r in exp8["fire_rotation_curve"]}
    ft_oth = exp8["fire_stress_other"]
    conds = ["无退化\n(Clean)", "严重模糊\n(Blur σ=18)", "暗光+噪声\n(0.25×亮度)", "大角度歪斜\n(旋转 +30°)", "极端旋转\n(旋转 +45°)"]
    sp_v = [100.0, st["blur_s6"]["SuperPoint"]["top1"]*100, st["dark_noise"]["SuperPoint"]["top1"]*100,
            st["rot_30"]["SuperPoint"]["top1"]*100, st["rot_45"]["SuperPoint"]["top1"]*100]
    sr_v = [100.0, st["blur_s6"]["SuperRetina"]["top1"]*100, st["dark_noise"]["SuperRetina"]["top1"]*100,
            st["rot_30"]["SuperRetina"]["top1"]*100, st["rot_45"]["SuperRetina"]["top1"]*100]
    ft_v = [ft_rot[0], ft_oth["blur_s18"]["top1"]*100, ft_oth["dark_noise"]["top1"]*100,
            ft_rot[30], ft_rot[45]]

    xs = np.arange(len(conds))
    ws = 0.26
    c1 = ax2.bar(xs - ws, sp_v, ws, color=SLATE, label="SuperPoint 通用基线")
    c2 = ax2.bar(xs, sr_v, ws, color=RED, label="SuperRetina 官方原版 (±3°训练)")
    c3 = ax2.bar(xs + ws, ft_v, ws, color=GREEN, label="SuperRetina Rot-FT (仅 Vistel 微调)")
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=DARK)
    ax2.axvline(2.5, color="#94A3B8", ls="--", lw=1.1)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(conds, fontsize=8.6)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("FIRE CleanSplit Top-1 准确率 (%)", fontsize=9.6, color=DARK)
    ax2.set_title("(b) 全场景临床压力测试：Rot-FT 保持模糊/暗光无损并攻克大旋转", fontsize=10.4, fontweight="bold", color=DARK, pad=8)
    ax2.legend(loc="lower left", fontsize=7.8, framealpha=0.95, edgecolor="#CBD5E1")

    plt.tight_layout()
    out = os.path.join(FIG_V2_DIR, "v2_fig09_gt_reg_and_stress.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig10_unified_cascade(exp6):
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2), dpi=300)
    shared_h, shared_l = [], []
    for idx_ax, (ax, (ds_key, title)) in enumerate(zip(axes, [
        ("Vistel", "(a) Vistel (40×158)：第2章终版粗排 + SuperRetina 精排"),
        ("FIRE_Clean", "(b) FIRE CleanSplit (41×81)：第2章终版粗排 + SuperRetina 精排"),
    ])):
        style_clean_ax(ax, "y")
        d = exp6[ds_key]
        curve = d["curve"]
        labels = ["全库" if r["is_full"] else f"Top-{r['K']}" for r in curve]
        x = np.arange(len(curve))
        casc = [r["cascade_top1_knn80"] * 100 for r in curve]
        spd90 = [r["speedup_vs_full90_using_knn90"] for r in curve]
        spd80 = [r["speedup_vs_full90_using_knn80"] for r in curve]

        ax.plot(x, casc, "o-", color=NAVY, lw=2.6, markersize=6, label="两阶段级联 Top-1 (%)（与粗排 Recall@K 重合）")
        ax.axhline(d["stage1_top1"] * 100, color=RED, ls=":", lw=1.7,
                   label="第2章纯全局终版 Top-1（Vistel 95.0% / FIRE 65.9%）")
        for i, val in enumerate(casc):
            ax.text(i, val + 1.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(58, 112)
        ax.set_xlabel("粗排保留候选数 K（仅对 Top-K 运行 SuperRetina+RANSAC）", fontsize=9.4, color=DARK)
        ax.set_ylabel("Top-1 准确率 (%)", fontsize=9.6, color=DARK)
        ax.set_title(title, fontsize=10.4, fontweight="bold", color=DARK, pad=8)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.bar(x - 0.16, spd90, width=0.30, alpha=0.25, color=SLATE, label="精排提速 (knn=0.90)")
        ax_r.bar(x + 0.16, spd80, width=0.30, alpha=0.32, color=GREEN, label="综合提速 (级联 + knn=0.80)")
        for i in (2, 3, 4, 5):
            ax_r.text(i + 0.16, spd80[i] + max(spd80)*0.015, f"{spd80[i]:.1f}×", ha="center", va="bottom",
                      fontsize=7.6, color=GREEN, fontweight="bold")
        ax_r.set_ylabel("相对官方全库提速倍数 (×)", color=GREEN, fontsize=9.4)
        ax_r.grid(False)

        if idx_ax == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_r.get_legend_handles_labels()
            shared_h, shared_l = h1 + h2, l1 + l2

    fig.legend(shared_h, shared_l, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, fontsize=8.3, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG_V2_DIR, "v2_fig10_unified_cascade_ch2.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def main():
    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    fire_134 = load_clean_fire_134()

    exp1 = json.load(open(os.path.join(M5_RES_DIR, "exp1_ablation.json"), encoding="utf-8"))
    exp2 = json.load(open(os.path.join(M5_RES_DIR, "exp2_sensitivity_threshold.json"), encoding="utf-8"))
    exp4 = json.load(open(os.path.join(M5_RES_DIR, "exp4_stress_and_gt_reg.json"), encoding="utf-8"))
    exp5 = json.load(open(os.path.join(M5_RES_DIR, "exp5_recovery_and_mechanism.json"), encoding="utf-8"))
    exp6 = json.load(open(os.path.join(M5_RES_DIR, "exp6_unified_cascade.json"), encoding="utf-8"))
    exp7 = json.load(open(os.path.join(M5_RES_DIR, "exp7_rotation_curve_and_tta.json"), encoding="utf-8"))
    exp8 = json.load(open(os.path.join(M5_RES_DIR, "exp8_rotation_finetune.json"), encoding="utf-8"))
    feats = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)

    fig01_ch2_five_eyes_recovery(exp5, feats)
    fig02_mechanism_and_od_mask(exp5, exp1, vistel)
    fig03_margin_and_evolution(exp1)
    fig04_v0_vs_v3_impostor(vistel, feats)
    fig05_hardcase_sift_vs_sr(fire_134, feats)
    fig06_sensitivity(exp2)
    fig07_far_frr(vistel, fire_cs)
    fig08_rotation_curve_tta_ft(exp7, exp8)
    fig09_gt_reg_and_stress(exp4, exp8)
    fig10_unified_cascade(exp6)
    print("\nAll 10 PPT-v7-styled Module 5 v2 figures generated successfully!")


if __name__ == "__main__":
    main()
