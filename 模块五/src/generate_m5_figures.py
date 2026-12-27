"""
Module 5 - Generate 8 High-Resolution (300 DPI) Presentation Figures strictly from `data_clean/` experiments:
  1. m5_fig1_margin_and_evolution.png             - Safety Margin (gen_min vs imp_max) & SNR across SuperPoint vs SuperRetina V0->V3
  2. m5_fig2_v0_impostor_vs_v3_ransac.png         - Worst-case Impostor Pair: V0 (40 false matches!) wiped out by Mutual + RANSAC-H
  3. m5_fig3_superpoint_vs_superretina_keypoints.png - SuperPoint vs SuperRetina visual match comparison (Vistel 48% shift + FIRE A02 lesion)
  4. m5_fig4_hardcase_sift_vs_superretina.png     - Hard-case showdown: Improved SIFT vs SuperRetina on FIRE A02 lesion & P15 61% shift
  5. m5_fig5_hyperparam_sensitivity.png           - 3-panel sensitivity sweep (nms_thresh, knn_thresh -> 3.2x speedup!, ransac_thr)
  6. m5_fig6_far_frr_security_threshold.png       - Genuine/Impostor distributions + FAR/FRR & Zero-FAR Perfect Security Band
  7. m5_fig7_cascade_speed_accuracy.png           - Two-Stage Cascade (Global Coarse Top-K + SuperRetina Fine) Accuracy vs Speedup
  8. m5_fig8_stress_and_gt_registration.png       - FIRE 133 GT Registration mAUC + Clinical Stress Test (Blur, Dark+Noise, 30°/45° Rotation)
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
    imread_bgr, M5_RES_DIR, M5_FIG_DIR
)
from models_m5 import match_pair_gpu, DEVICE

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFA"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["grid.linestyle"] = "--"


def draw_match_panel(ax, img_a_bgr, img_b_bgr, pts_a, pts_b, src_m, dst_m, inl_mask,
                     coord_size, title, max_draw=120, line_color="#00E676"):
    S = 512
    scale = S / float(coord_size)
    ga = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(img_a_bgr, (S, S))[:, :, 1])
    gb = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(img_b_bgr, (S, S))[:, :, 1])
    canvas = np.hstack([ga, gb])
    ax.imshow(canvas, cmap="gray")

    if len(pts_a) > 0:
        ax.scatter(pts_a[:, 0] * scale, pts_a[:, 1] * scale, s=4, c="#FFEB3B", alpha=0.55, linewidths=0)
    if len(pts_b) > 0:
        ax.scatter(pts_b[:, 0] * scale + S, pts_b[:, 1] * scale, s=4, c="#FFEB3B", alpha=0.55, linewidths=0)

    in_idx = np.where(inl_mask)[0]
    if len(in_idx) > max_draw:
        pick = np.linspace(0, len(in_idx) - 1, max_draw, dtype=int)
        draw_idx = in_idx[pick]
    else:
        draw_idx = in_idx
    for k in draw_idx:
        ax.plot([src_m[k, 0] * scale, dst_m[k, 0] * scale + S],
                [src_m[k, 1] * scale, dst_m[k, 1] * scale],
                color=line_color, lw=0.9, alpha=0.85)

    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=6)
    ax.axis("off")


def fig1_margin_and_evolution(exp1):
    """Breaks the 100% Top-1 saturation by comparing Safety Margin, Impostor Max & Signal-to-Noise Ratio!"""
    keys = ["sp_raw_homo", "sp_gclahe_homo", "sr_rawgray_homo", "sr_v0_raw", "sr_v1_mutual", "sr_v2_affine", "sr_v3_homo"]
    labels = [
        "SuperPoint\n(原灰度+H)", "SuperPoint\n(绿CLAHE+H)",
        "SuperRetina\n(原灰度+H)", "SuperRetina\nV0 裸匹配",
        "SuperRetina\nV1 +双向验证", "SuperRetina\nV2 +RANSAC仿射", "SuperRetina\nV3 +RANSAC单应"
    ]
    x = np.arange(len(keys))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.6), dpi=300)

    # Left: Safety Margin (gen_min - imp_max) & Imp Max overlay
    v_mar = [exp1[k]["Vistel"]["gen_min"] - exp1[k]["Vistel"]["imp_max"] for k in keys]
    f_mar = [exp1[k]["FIRE_Clean"]["gen_min"] - exp1[k]["FIRE_Clean"]["imp_max"] for k in keys]
    b1 = ax1.bar(x - w/2, v_mar, w, label="Vistel 零错误安全带宽度 (gen_min - imp_max)", color="#42A5F5")
    b2 = ax1.bar(x + w/2, f_mar, w, label="FIRE Clean 安全带宽度 (gen_min - imp_max)", color="#26A69A")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.axvline(1.5, color="#888888", ls="--", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("安全带宽度（真同眼最低分 − 陌生人最高分）", fontsize=10)
    ax1.set_title("(a) 打破 100% 平局：真假安全带宽度（SuperRetina 是 SuperPoint 的 3~6 倍）", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # Right: Worst-case Signal-to-Noise Ratio (gen_min / imp_max) & imp_max
    v_snr = [exp1[k]["Vistel"]["gen_min"] / max(exp1[k]["Vistel"]["imp_max"], 1) for k in keys]
    f_snr = [exp1[k]["FIRE_Clean"]["gen_min"] / max(exp1[k]["FIRE_Clean"]["imp_max"], 1) for k in keys]
    s1 = ax2.bar(x - w/2, v_snr, w, label="Vistel 信噪比 (gen_min / imp_max)", color="#5C6BC0")
    s2 = ax2.bar(x + w/2, f_snr, w, label="FIRE Clean 信噪比 (gen_min / imp_max)", color="#EF5350")
    for bars in (s1, s2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 0.15, f"{h:.1f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.axvline(1.5, color="#888888", ls="--", lw=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(0, 9.2)
    ax2.set_ylabel("最难真眼 / 最强假眼 分数倍率 (×)", fontsize=10)
    ax2.set_title("(b) 双向验证 + RANSAC 单应将信噪比从 V0 的 2.3× 拉升至 6.2×~7.2×", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    out = os.path.join(M5_FIG_DIR, "m5_fig1_margin_and_evolution.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig2_v0_impostor_vs_v3(vistel, feats):
    """Visualizes the WORST-CASE Impostor Pair under V0 (40 false matches!) vs V1 (Mutual) vs V3 (Mutual + RANSAC-H)."""
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    mat_v0 = sc["sr_v0_raw_vistel"]
    q_ids = [q["eye_id"] for q in vistel["queries"]]
    g_ids = [g["eye_id"] for g in vistel["gallery"]]

    # Find highest-scoring impostor pair in V0!
    best_imp = (-1, 0, 0)
    for i in range(mat_v0.shape[0]):
        for j in range(mat_v0.shape[1]):
            if q_ids[i] != g_ids[j] and mat_v0[i, j] > best_imp[0]:
                best_imp = (float(mat_v0[i, j]), i, j)
    _, qi, gj = best_imp
    q_item = vistel["queries"][qi]
    w_item = vistel["gallery"][gj]
    # Also find true gallery match for q_item
    t_item = [g for g in vistel["gallery"] if g["eye_id"] == q_item["eye_id"]][0]

    v_sr = feats["v_sr_off"]
    q_bgr, w_bgr, t_bgr = imread_bgr(q_item["path"]), imread_bgr(w_item["path"]), imread_bgr(t_item["path"])
    qp, qd = v_sr[q_item["id"]]
    wp, wd = v_sr[w_item["id"]]
    tp, td = v_sr[t_item["id"]]
    qd_t, wd_t, td_t = torch.from_numpy(qd).to(DEVICE), torch.from_numpy(wd).to(DEVICE), torch.from_numpy(td).to(DEVICE)

    sc_v0, s0, d0, i0 = match_pair_gpu(qp, qd_t, wp, wd_t, 0.90, "raw", 10.0, True)
    sc_v1, s1, d1, i1 = match_pair_gpu(qp, qd_t, wp, wd_t, 0.90, "mutual", 10.0, True)
    sc_v3_w, s3w, d3w, i3w = match_pair_gpu(qp, qd_t, wp, wd_t, 0.90, "homography", 10.0, True)
    sc_v3_t, s3t, d3t, i3t = match_pair_gpu(qp, qd_t, tp, td_t, 0.90, "homography", 10.0, True)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=300)
    draw_match_panel(axes[0, 0], q_bgr, w_bgr, qp, wp, s0, d0, i0, 768,
                     f"V0 裸匹配（陌生人极端误判对：{q_item['id']} vs {w_item['id']}）\n无约束单向匹配产生 {sc_v0} 条乱飞假连线！",
                     line_color="#FF5252")
    draw_match_panel(axes[0, 1], q_bgr, w_bgr, qp, wp, s1, d1, i1, 768,
                     f"V1 + 双向交叉验证 Mutual Check（同一陌生人对）\n剔除单相思配对，假连线从 {sc_v0} 降至 {sc_v1} 条",
                     line_color="#FFA726")
    draw_match_panel(axes[1, 0], q_bgr, w_bgr, qp, wp, s3w, d3w, i3w, 768,
                     f"V3 + Mutual Check + RANSAC 单应（同一陌生人对）\n空间队形不一致假线全被踢，仅剩 {sc_v3_w} 条（压缩 {(1-sc_v3_w/max(sc_v0,1))*100:.0f}%！）",
                     line_color="#FF5252")
    draw_match_panel(axes[1, 1], q_bgr, t_bgr, qp, tp, s3t, d3t, i3t, 768,
                     f"V3 + Mutual Check + RANSAC 单应（同一查询的真同眼：{t_item['id']}）\n整齐平行真内点高达 {sc_v3_t} 条！（与陌生人 {sc_v3_w} 条彻底拉开）",
                     line_color="#00E676")

    fig.suptitle("两道安检门逐级提纯实证（Vistel 最强陌生人干扰对）：V0 裸匹配 → V1 双向验证 → V3 RANSAC 单应", fontsize=13.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.02, wspace=0.04, hspace=0.22)
    out = os.path.join(M5_FIG_DIR, "m5_fig2_v0_impostor_vs_v3_ransac.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig3_sp_vs_sr(vistel, fire_134, feats):
    v_sp, f_sp = feats["v_sp_gc"], feats["f_sp_gc"]
    v_sr, f_sr = feats["v_sr_off"], feats["f_sr_off"]

    vq = [x for x in vistel["queries"] if x["id"] == "vistel0_left_0"][0]
    vg = [x for x in vistel["gallery"] if x["id"] == "vistel0_left_1"][0]
    fq = [x for x in fire_134["queries"] if x["pair"] == "A02"][0]
    fg = [x for x in fire_134["gallery"] if x["pair"] == "A02"][0]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=300)
    for row, (tag, qa, gb, sp_map, sr_map) in enumerate([
        ("Vistel 大偏移样本 (vistel0_left_0 vs _1, 平移 48%)", vq, vg, v_sp, v_sr),
        ("FIRE A类严重病变样本 (A02_2 vs A02_1)", fq, fg, f_sp, f_sr),
    ]):
        im_a, im_b = imread_bgr(qa["path"]), imread_bgr(gb["path"])
        pa, da = sp_map[qa["id"]]
        pb, db = sp_map[gb["id"]]
        sc_sp, s_sp, d_sp, i_sp = match_pair_gpu(
            pa, torch.from_numpy(da).to(DEVICE), pb, torch.from_numpy(db).to(DEVICE),
            0.85, "homography", 10.0, True
        )
        draw_match_panel(axes[row, 0], im_a, im_b, pa, pb, s_sp, d_sp, i_sp, 768,
                         f"{tag}\n通用深度 SuperPoint（总点:{len(pa)}/{len(pb)}, RANSAC内点:{sc_sp}）")
        pa2, da2 = sr_map[qa["id"]]
        pb2, db2 = sr_map[gb["id"]]
        sc_sr, s_sr, d_sr, i_sr = match_pair_gpu(
            pa2, torch.from_numpy(da2).to(DEVICE), pb2, torch.from_numpy(db2).to(DEVICE),
            0.90, "homography", 10.0, True
        )
        draw_match_panel(axes[row, 1], im_a, im_b, pa2, pb2, s_sr, d_sr, i_sr, 768,
                         f"{tag}\n眼底专用 SuperRetina（总点:{len(pa2)}/{len(pb2)}, RANSAC内点:{sc_sr}）")

    fig.suptitle("通用自然图深度模型（SuperPoint） vs 眼底领域专用模型（SuperRetina）：同输入内点密度对比", fontsize=13.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.02, wspace=0.04, hspace=0.22)
    out = os.path.join(M5_FIG_DIR, "m5_fig3_superpoint_vs_superretina_keypoints.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig4_hardcase_sift_vs_sr(fire_134, feats):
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

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=300)
    for row, pid in enumerate(["A02", "P15"]):
        qa = [x for x in fire_134["queries"] if x["pair"] == pid][0]
        gb = [x for x in fire_134["gallery"] if x["pair"] == pid][0]
        im_a, im_b = imread_bgr(qa["path"]), imread_bgr(gb["path"])

        pa, pb, sc_s, sm_s, dm_s, inl_s = run_sift_clean(im_a, im_b)
        draw_match_panel(axes[row, 0], im_a, im_b, pa, pb, sm_s, dm_s, inl_s, 512,
                         f"传统改进 SIFT (绿CLAHE+Mask+RootSIFT+RANSAC)\n[{pid}] 关键点:{len(pa)}/{len(pb)}, 几何内点:{sc_s}")

        pa2, da2 = f_sr[qa["id"]]
        pb2, db2 = f_sr[gb["id"]]
        sc_sr, sm_sr, dm_sr, inl_sr = match_pair_gpu(
            pa2, torch.from_numpy(da2).to(DEVICE), pb2, torch.from_numpy(db2).to(DEVICE),
            0.90, "homography", 10.0, True
        )
        draw_match_panel(axes[row, 1], im_a, im_b, pa2, pb2, sm_sr, dm_sr, inl_sr, 768,
                         f"SuperRetina V3 (PKE+NMS+Mutual+RANSAC单应)\n[{pid}] 关键点:{len(pa2)}/{len(pb2)}, 几何内点:{sc_sr}")

    fig.suptitle("困难样本跨代 PK：传统改进 SIFT vs 眼底深度关键点 SuperRetina（严重病变 A02 & 61% 大平移 P15）", fontsize=13.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.02, wspace=0.04, hspace=0.22)
    out = os.path.join(M5_FIG_DIR, "m5_fig4_hardcase_sift_vs_superretina.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig5_sensitivity(exp2):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=300)

    # Panel 1: nms_thresh -> Kps & Match Time (while Top-1=100%, EER=0%!)
    ns = exp2["nms_sweep"]
    xs = [r["nms_thresh"] for r in ns]
    axes[0].plot(xs, [r["v_kps"] for r in ns], "o-", color="#1E88E5", lw=2.2, label="Vistel 均点数")
    axes[0].plot(xs, [r["f_kps"] for r in ns], "s-", color="#26A69A", lw=2.2, label="FIRE 均点数")
    axes[0].axvline(0.01, color="#E53935", ls=":", lw=1.6, label="官方默认 (0.01)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("关键点置信度门槛 nms_thresh (对数)", fontsize=10)
    axes[0].set_ylabel("平均关键点数 / 图", fontsize=10)
    axes[0].set_title("(a) nms_thresh 敏感性（全区间 Top-1=100%, EER=0%）", fontsize=10.5, fontweight="bold")
    ax0_r = axes[0].twinx()
    ax0_r.plot(xs, [r["v_sec"] for r in ns], "^--", color="#FF9800", lw=1.8, label="Vistel 匹配耗时 (s)")
    ax0_r.set_ylabel("Vistel 全库匹配耗时 (s)", color="#E65100", fontsize=9.5)
    ax0_r.grid(False)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0, framealpha=0.92)

    # Panel 2: knn_thresh -> imp_max & Match Time (HUGE 3.2x speedup discovery at knn=0.80!)
    ks = exp2["knn_sweep"]
    xk = [r["knn_thresh"] for r in ks]
    axes[1].plot(xk, [r["v_imp_max"] for r in ks], "o-", color="#E53935", lw=2.2, label="Vistel 陌生人最高误内点")
    axes[1].plot(xk, [r["f_imp_max"] for r in ks], "s-", color="#AB47BC", lw=2.2, label="FIRE 陌生人最高误内点")
    axes[1].axvline(0.80, color="#2E7D32", ls="--", lw=1.8, label="推荐调优值 (0.80: 提速3.2×!)")
    axes[1].axvline(0.90, color="#888888", ls=":", lw=1.4, label="官方默认 (0.90)")
    axes[1].set_xlabel("最近邻距离比阈值 knn_thresh", fontsize=10)
    axes[1].set_ylabel("陌生人最大误内点数 (越低越安全)", fontsize=10)
    axes[1].set_title("(b) knn_thresh 调优发现（全区间 100%，0.80 提速 3.2×）", fontsize=10.5, fontweight="bold")
    ax1_r = axes[1].twinx()
    ax1_r.plot(xk, [r["v_sec"] for r in ks], "d--", color="#1E88E5", lw=1.8, label="Vistel 匹配耗时 (s)")
    ax1_r.set_ylabel("Vistel 全库匹配耗时 (s)", color="#0D47A1", fontsize=9.5)
    ax1_r.grid(False)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, framealpha=0.92)

    # Panel 3: ransac_thr -> gen_mean & imp_max
    rs = exp2["ransac_sweep"]
    xr = [r["ransac_thr"] for r in rs]
    axes[2].plot(xr, [r["v_gen_mean"] for r in rs], "o-", color="#1E88E5", lw=2.2, label="Vistel 真同眼均内点")
    axes[2].plot(xr, [r["f_gen_mean"] for r in rs], "s-", color="#26A69A", lw=2.2, label="FIRE 真同眼均内点")
    axes[2].axvline(10.0, color="#E53935", ls=":", lw=1.6, label="推荐值 (10 px)")
    axes[2].set_xlabel("RANSAC 单应重投影阈值 (px @ 768)", fontsize=10)
    axes[2].set_ylabel("真同眼平均内点数", fontsize=10)
    axes[2].set_title("(c) ransac_thr 敏感性（3~20px 均 Top-1=100%）", fontsize=10.5, fontweight="bold")
    ax2_r = axes[2].twinx()
    ax2_r.plot(xr, [r["f_imp_max"] for r in rs], "x--", color="#E53935", lw=1.8, label="FIRE 陌生人最高误内点")
    ax2_r.set_ylabel("陌生人最高误内点 (imp_max)", color="#C62828", fontsize=9.5)
    ax2_r.grid(False)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.0, framealpha=0.92)

    plt.suptitle("SuperRetina V3 内部超参数敏感性分析与联合调优（发现 knn=0.80 兼顾零错判与 3.2× 加速！）", fontsize=13.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(M5_FIG_DIR, "m5_fig5_hyperparam_sensitivity.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig6_far_frr(exp2, vistel, fire_cs):
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.8), dpi=300)

    for row, (ds_key, ds_label, mat, ds_obj) in enumerate([
        ("Vistel", "Vistel (40 Query × 158 Gallery = 6,320 对)", sc["sr_v3_homo_vistel"], vistel),
        ("FIRE_Clean", "FIRE CleanSplit (41 Query × 81 Gallery = 3,321 对)", sc["sr_v3_homo_fire_cs"], fire_cs),
    ]):
        q_ids = [q["eye_id"] for q in ds_obj["queries"]]
        g_ids = [g["eye_id"] for g in ds_obj["gallery"]]
        gen, imp = [], []
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                (gen if q_ids[i] == g_ids[j] else imp).append(float(mat[i, j]))
        gen, imp = np.array(gen), np.array(imp)

        ax_l = axes[row, 0]
        bins = np.linspace(0, min(420, max(gen.max(), 80)), 48)
        ax_l.hist(imp, bins=bins, density=True, alpha=0.70, color="#EF5350", edgecolor="#C62828",
                  label=f"陌生人 Impostor (max={imp.max():.0f})")
        ax_l.hist(gen, bins=bins, density=True, alpha=0.65, color="#42A5F5", edgecolor="#1565C0",
                  label=f"真同眼 Genuine (min={gen.min():.0f}, med={np.median(gen):.0f})")
        ax_l.axvspan(imp.max() + 1, gen.min(), color="#66BB6A", alpha=0.22,
                     label=f"0% FAR & 0% FRR 完美安全带 [{int(imp.max()+1)}, {int(gen.min())}]")
        ax_l.set_xlabel("RANSAC 单应几何内点数 (#Inliers)", fontsize=10)
        ax_l.set_ylabel("概率密度", fontsize=10)
        ax_l.set_title(f"{ds_label} — 真/假样本分数分布", fontsize=10.8, fontweight="bold")
        ax_l.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

        ax_r = axes[row, 1]
        tg = np.arange(1, 91)
        fars = np.array([np.mean(imp >= t) * 100 for t in tg])
        frrs = np.array([np.mean(gen < t) * 100 for t in tg])
        ax_r.plot(tg, fars, "-", color="#E53935", lw=2.3, label="FAR 误通过率（安全风险）")
        ax_r.plot(tg, frrs, "--", color="#1E88E5", lw=2.3, label="FRR 误拒绝率（体验损失）")
        lo_b, hi_b = int(imp.max() + 1), int(gen.min())
        ax_r.axvspan(lo_b, hi_b, color="#66BB6A", alpha=0.22,
                     label=f"零错误安全带 T∈[{lo_b}, {hi_b}] (宽 {hi_b - lo_b} 点)")
        t_rec = 35
        ax_r.axvline(t_rec, color="#2E7D32", ls=":", lw=1.8, label=f"推荐高保密门禁阈值 T* = {t_rec}")
        ax_r.set_xlabel("门禁放行决策阈值 T（最小几何内点数）", fontsize=10)
        ax_r.set_ylabel("错误率 (%)", fontsize=10)
        ax_r.set_ylim(-2, 40)
        ax_r.set_title(f"{ds_label} — FAR / FRR 权衡曲线与高保密安全带", fontsize=10.8, fontweight="bold")
        ax_r.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    plt.suptitle("SuperRetina V3 门禁决策阈值标定：真假分布零重叠，具备超过 60 点宽度的完美安全带", fontsize=13.0, fontweight="bold", y=0.99)
    plt.tight_layout()
    out = os.path.join(M5_FIG_DIR, "m5_fig6_far_frr_security_threshold.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig7_cascade(exp3):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=300)
    for ax, (ds_key, title) in zip(axes, [
        ("Vistel", "(a) Vistel (40 Query vs 158 Gallery)：两阶段级联精度与提速"),
        ("FIRE_Clean", "(b) FIRE CleanSplit (41 Query vs 81 Gallery)：两阶段级联精度与提速"),
    ]):
        d = exp3[ds_key]
        curve = d["curve"]
        labels = ["全库" if r["is_full"] else f"Top-{r['K']}" for r in curve]
        x = np.arange(len(curve))
        rec = [r["stage1_recall_at_K"] * 100 for r in curve]
        casc = [r["cascade_top1"] * 100 for r in curve]
        spd = [r["match_speedup_x"] for r in curve]

        ax.plot(x, rec, "s--", color="#FFB300", lw=2.0, label="阶段1 全局粗排 Recall@K (%)")
        ax.plot(x, casc, "o-", color="#2E7D32", lw=2.5, label="两阶段级联最终 Top-1 (与粗排召回重合)")
        ax.axhline(d["coarse_only_top1"] * 100, color="#90A4AE", ls=":", lw=1.4,
                   label=f"纯全局粗排 Top-1 ({d['coarse_only_top1']*100:.1f}%)")
        for i, val in enumerate(casc):
            ax.text(i, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1B5E20")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(45, 112)
        ax.set_xlabel("阶段1 粗排保留候选数 K（仅对 Top-K 运行 SuperRetina+RANSAC）", fontsize=9.8)
        ax.set_ylabel("准确率 / 召回率 (%)", fontsize=10)
        ax.set_title(title, fontsize=11.0, fontweight="bold")

        ax_r = ax.twinx()
        ax_r.bar(x, spd, width=0.42, alpha=0.22, color="#1E88E5", label="精排阶段提速倍数 (×)")
        for i, sp in enumerate(spd):
            if i in (2, 3, 4, 5):
                ax_r.text(i, sp + max(spd) * 0.012, f"{sp:.1f}×", ha="center", va="bottom", fontsize=8.0, color="#0D47A1", fontweight="bold")
        ax_r.set_ylabel("精排阶段提速倍数 (×)", color="#0D47A1", fontsize=10)
        ax_r.grid(False)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.985, 0.44), fontsize=8.0, framealpha=0.94)

    plt.suptitle("工程落地升华：全局粗排（ResNet50+drop5 毫秒级） + 局部精排（SuperRetina+RANSAC）两阶段级联实测", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(M5_FIG_DIR, "m5_fig7_cascade_speed_accuracy.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def fig8_stress_and_gt_reg(exp4):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.4), dpi=300)

    # Left: FIRE 133 Ground-Truth Registration mAUC (S, P, A, mAUC)
    reg = exp4["gt_registration"]
    cats = ["S 类\n(高重叠)", "P 类\n(低重叠难点)", "A 类\n(病变变化)", "总体\nmAUC"]
    x = np.arange(len(cats))
    w = 0.25
    m_sp = [reg["sp_gclahe_homo"][c] for c in ("S", "P", "A", "mAUC")]
    m_af = [reg["sr_v2_affine"][c] for c in ("S", "P", "A", "mAUC")]
    m_hm = [reg["sr_v3_homo"][c] for c in ("S", "P", "A", "mAUC")]

    b1 = ax1.bar(x - w, m_sp, w, label="SuperPoint + RANSAC单应 (Acc@25px=97.7%)", color="#90CAF9", edgecolor="#1E88E5")
    b2 = ax1.bar(x, m_af, w, label="SuperRetina V2 + RANSAC仿射 (Acc@25px=99.2%)", color="#FFB74D", edgecolor="#F57C00")
    b3 = ax1.bar(x + w, m_hm, w, label="SuperRetina V3 + RANSAC单应 (Acc@25px=100.0%)", color="#66BB6A", edgecolor="#2E7D32")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("FIRE 官方配准精度 AUC（越高越好）", fontsize=10)
    ax1.set_title("(a) FIRE 133 对官方真值控制点配准精度：单应显著优于仿射与 SuperPoint", fontsize=10.6, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Right: Clinical Degradation Stress Test (Clean vs Blur vs Dark+Noise vs Rot 30 vs Rot 45)
    st = exp4["stress_test"]
    conds = ["无退化\n(Clean)", "严重失焦模糊\n(Blur σ=18)", "严重暗光+噪声\n(0.25×亮度)", "大角度歪斜\n(旋转 +30°)", "极端旋转\n(旋转 +45°)"]
    sp_t1 = [100.0] + [st[k]["SuperPoint"]["top1"] * 100 for k in ("blur_s6", "dark_noise", "rot_30", "rot_45")]
    sr_t1 = [100.0] + [st[k]["SuperRetina"]["top1"] * 100 for k in ("blur_s6", "dark_noise", "rot_30", "rot_45")]
    xs = np.arange(len(conds))
    ws = 0.34
    c1 = ax2.bar(xs - ws/2, sp_t1, ws, label="通用深度 SuperPoint (强旋转增强训练)", color="#42A5F5")
    c2 = ax2.bar(xs + ws/2, sr_t1, ws, label="眼底专用 SuperRetina (小角度临床增强训练)", color="#EF5350")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.axvline(2.5, color="#888888", ls="--", lw=1.2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(conds, fontsize=8.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("FIRE CleanSplit Top-1 准确率 (%)", fontsize=10)
    ax2.set_title("(b) 临床压力测试：SuperRetina 完胜模糊/暗光，但暴露大角度旋转软肋！", fontsize=10.6, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    plt.suptitle("深度剖析：FIRE 官方真值配准精度（左）与临床极端退化压力测试（右）", fontsize=13.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(M5_FIG_DIR, "m5_fig8_stress_and_gt_registration.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


def main():
    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    fire_134 = load_clean_fire_134()

    exp1 = json.load(open(os.path.join(M5_RES_DIR, "exp1_ablation.json"), encoding="utf-8"))
    exp2 = json.load(open(os.path.join(M5_RES_DIR, "exp2_sensitivity_threshold.json"), encoding="utf-8"))
    exp3 = json.load(open(os.path.join(M5_RES_DIR, "exp3_cascade.json"), encoding="utf-8"))
    exp4 = json.load(open(os.path.join(M5_RES_DIR, "exp4_stress_and_gt_reg.json"), encoding="utf-8"))
    feats = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)

    fig1_margin_and_evolution(exp1)
    fig2_v0_impostor_vs_v3(vistel, feats)
    fig3_sp_vs_sr(vistel, fire_134, feats)
    fig4_hardcase_sift_vs_sr(fire_134, feats)
    fig5_sensitivity(exp2)
    fig6_far_frr(exp2, vistel, fire_cs)
    fig7_cascade(exp3)
    fig8_stress_and_gt_reg(exp4)
    print("\nAll 8 Module 5 high-DPI figures generated successfully!")


if __name__ == "__main__":
    main()
