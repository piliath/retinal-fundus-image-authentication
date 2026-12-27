r"""
Generate additional high-DPI composite academic figures for the upgraded Course Project Report (v2).
Saves into C:\Users\lidi1\Desktop\计算机视觉\大作业\project\report_figures\
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
ASSETS_DIR  = PROJECT_DIR / "ppt_assets"
OUT_DIR     = PROJECT_DIR / "report_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_img(name: str):
    return np.array(Image.open(ASSETS_DIR / name).convert("RGB"))


def save_fig(fig, name: str):
    out = OUT_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out}")


def fig04_rim_shortcut():
    fig = plt.figure(figsize=(10.2, 3.3), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.14)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(load_img("p10_shortcut_before_after.png"))
    ax0.axis("off")
    ax0.set_title("(a) 零血管纯轮廓检索准确率（清洗前后）", fontsize=9.8, pad=6, color="#111111")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(load_img("p9_sift_rim_false_matches.png"))
    ax1.axis("off")
    ax1.set_title("(b) 清洗前陌生人原图 SIFT 连线吸附于黑边与凸起", fontsize=9.8, pad=6, color="#111111")
    save_fig(fig, "rep_fig04_rim_shortcut.png")


def fig06_qg_split():
    fig = plt.figure(figsize=(10.2, 4.55), dpi=300)
    gs = gridspec.GridSpec(2, 5, width_ratios=[1.0, 0.35, 1.0, 1.0, 1.0], hspace=0.48, wspace=0.08)

    rows = [
        ("Vistel（40 眼：40 Query / 158 Gallery）", "p6_v_0.png", ["p6_v_1.png", "p6_v_2.png", "p6_v_3.png"],
         ["待测 Query (*_0)", "入库 Gallery 1", "入库 Gallery 2", "入库 Gallery 3"]),
        ("FIRE（去重聚类 41 眼：41 Query / 81 Gallery）", "p6_f_q.png", ["p6_f_g1.png", "p6_f_g2.png", "p6_f_g3.png"],
         ["待测 Query", "入库 Gallery 1", "入库 Gallery 2", "入库 Gallery 3"]),
    ]

    for r_idx, (row_title, q_img, g_imgs, labels) in enumerate(rows):
        ax_q = fig.add_subplot(gs[r_idx, 0])
        ax_q.imshow(load_img(q_img))
        ax_q.axis("off")
        ax_q.text(0.5, -0.05, labels[0], transform=ax_q.transAxes,
                  ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111")
        ax_q.set_title(row_title, fontsize=9.5, fontweight="bold", loc="left", pad=5, color="#111111")

        ax_arr = fig.add_subplot(gs[r_idx, 1])
        ax_arr.axis("off")
        ax_arr.annotate("", xy=(0.88, 0.5), xytext=(0.12, 0.5),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
        ax_arr.text(0.5, 0.64, "1:N 检索", ha="center", va="bottom", fontsize=8.5, color="#222222")

        for g_idx, g_name in enumerate(g_imgs):
            ax_g = fig.add_subplot(gs[r_idx, 2 + g_idx])
            ax_g.imshow(load_img(g_name))
            ax_g.axis("off")
            ax_g.text(0.5, -0.05, labels[1 + g_idx], transform=ax_g.transAxes,
                      ha="center", va="top", fontsize=8.8, color="#333333")

    save_fig(fig, "rep_fig06_qg_split.png")


def fig07_route21_hog():
    fig = plt.figure(figsize=(10.4, 6.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, hspace=0.26, wspace=0.14)

    items = [
        (0, 0, "p11_feature_winrate.png", "(a) 6 种传统全局特征在 36 组条件下的胜出统计"),
        (0, 1, "p12_geo_shift_vs_rot.png", "(b) 全库实拍旋转 (<7°) 与中心平移 (最高 61.3%) 分布"),
        (1, 0, "p15_ablation_steps.png", "(c) 2.1 HOG 五步演进准确率（旋转无增益，平移与视盘提分）"),
        (1, 1, "p16_clue_final.png", "(d) 三线索自动定位视盘与 0.6R 居中裁剪示意"),
    ]
    for r, c, fname, title in items:
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=9.2, pad=5, color="#111111")

    save_fig(fig, "rep_fig07_route21_hog.png")


def fig08_route22_resnet():
    fig = plt.figure(figsize=(10.4, 6.4), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.85, 1.15], hspace=0.24)

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.12)
    top_items = [
        ("p21_v_cam_rgb.png", "(a) 原图 RGB 热力图（视盘仅占 5%–6%）"),
        ("p21_v_cam_odmask.png", "(b) 外围涂黑硬掩码（破坏血管上下文）"),
        ("p21_v_cam_roi.png", "(c) 绿通道 CLAHE + 30% OD ROI 放大"),
    ]
    for idx, (fname, title) in enumerate(top_items):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=9.0, pad=4, color="#111111")

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.14)
    bot_items = [
        ("p26_pos_neg_before_after.png", "(d) PCA drop5 去共性前后同眼 / 异眼余弦相似度分离"),
        ("p27_drop_k_clean.png", "(e) 丢弃前 k 个主成分对双库 Rank-1 与 mAP 的影响"),
    ]
    for idx, (fname, title) in enumerate(bot_items):
        ax = fig.add_subplot(gs_bot[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=9.0, pad=4, color="#111111")

    save_fig(fig, "rep_fig08_route22_resnet.png")


def fig09_route31_sift():
    fig = plt.figure(figsize=(10.4, 6.3), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.05], hspace=0.25)

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.10)
    top_items = [
        ("p35_gray_kpts.png", "(a) 灰度原图 SIFT（FIRE 均 143 点）"),
        ("p35_green_kpts.png", "(b) 绿通道 CLAHE（均 1957 点）"),
        ("p35_masked_clean.png", "(c) 内缩自适应圆形掩码去边缘点"),
    ]
    for idx, (fname, title) in enumerate(top_items):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=9.0, pad=4, color="#111111")

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.25, 1.0, 1.0], wspace=0.12)
    bot_items = [
        ("p36_sift_methods_bars.png", "(d) 四种匹配策略 FIRE Top-1 与 EER"),
        ("p37_ransac_step3_inliers.png", "(e) 四点单应 RANSAC 几何一致性筛选"),
        ("p38_sift_err_fa.png", "(f) FIRE 异眼误接受错例（22 假内点）"),
    ]
    for idx, (fname, title) in enumerate(bot_items):
        ax = fig.add_subplot(gs_bot[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=9.0, pad=4, color="#111111")

    save_fig(fig, "rep_fig09_route31_sift.png")


def fig10_route32_vessel():
    fig = plt.figure(figsize=(10.4, 6.1), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.9, 1.1], hspace=0.26)

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.08)
    top_items = [
        ("p34_step1_raw.png", "(a) 纯 RGB 原图"),
        ("p34_step2_prob.png", "(b) Frangi+Sato 血管增强"),
        ("p34_step3_skel.png", "(c) Otsu 0.7 与骨架细化"),
        ("p34_step4_kpts.png", "(d) 血管分叉 / 交叉点"),
    ]
    for idx, (fname, title) in enumerate(top_items):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=8.8, pad=4, color="#111111")

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.35, 0.85, 1.0], wspace=0.12)
    bot_items = [
        ("p35_stack_evolution.png", "(e) 纯 RGB 五步演进准确率曲线"),
        ("p36_polar_grid_real.png", "(f) 3 环×16 扇区极坐标网格"),
        ("p36_eye00_ransac.png", "(g) 两点相似 RANSAC 匹配实拍"),
    ]
    for idx, (fname, title) in enumerate(bot_items):
        ax = fig.add_subplot(gs_bot[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=8.8, pad=4, color="#111111")

    save_fig(fig, "rep_fig10_route32_vessel.png")


def fig11_sr_pipeline():
    fig = plt.figure(figsize=(10.4, 2.9), dpi=300)
    gs = gridspec.GridSpec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.45], wspace=0.10)
    items = [
        ("p41_s1_raw.png", "(a) 输入洁净眼底图"),
        ("p41_s2_heatmap.png", "(b) 检测分支概率热力图"),
        ("p41_s3_kpts.png", "(c) 端到端均匀特征点"),
        ("p41_s4_match_pair.png", "(d) 256 维描述子 + RANSAC 匹配"),
    ]
    for idx, (fname, title) in enumerate(items):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(load_img(fname))
        ax.axis("off")
        ax.set_title(title, fontsize=8.9, pad=5, color="#111111")
    save_fig(fig, "rep_fig11_sr_pipeline.png")


def fig13_sr_stress():
    scenarios = ["洁净原图", "严重失焦\n模糊", "暗光 +\n噪声", "大角度旋转\n+30°"]
    top1 = [100.0, 100.0, 100.0, 9.8]
    inliers = [249.3, 88.3, 94.9, 0.6]
    colors_l = ["#2B4C7E", "#2B4C7E", "#2B4C7E", "#C0392B"]
    colors_r = ["#4A6FA5", "#6B8EBF", "#6B8EBF", "#C0392B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.3), dpi=300)
    x = np.arange(len(scenarios))
    w = 0.52

    b1 = ax1.bar(x, top1, width=w, color=colors_l, edgecolor="none")
    for rect, v in zip(b1, top1):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 2.5, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold",
                 color="#C0392B" if v < 50 else "#111111")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("FIRE Top-1 准确率 (%)", fontsize=9.2)
    ax1.set_title("(a) 多场景 Top-1 准确率", fontsize=9.8, fontweight="bold", pad=6)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    b2 = ax2.bar(x, inliers, width=w, color=colors_r, edgecolor="none")
    for rect, v in zip(b2, inliers):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 6.5, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold",
                 color="#C0392B" if v < 5 else "#111111")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, fontsize=8.8)
    ax2.set_ylim(0, 290)
    ax2.set_ylabel("真同眼平均 RANSAC 内点数", fontsize=9.2)
    ax2.set_title("(b) 真同眼平均匹配内点数", fontsize=9.8, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "rep_fig13_sr_stress.png")


def fig20_stage1_and_flow():
    fig = plt.figure(figsize=(10.4, 3.8), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.05], wspace=0.14)

    ax_l = fig.add_subplot(gs[0, 0])
    ax_l.imshow(load_img("p51_stage1_recall.png"))
    ax_l.axis("off")
    ax_l.set_title("(a) 第一阶段粗排 Top-K 召回率对比（FIRE）", fontsize=9.4, pad=5, color="#111111")

    # Right: clean cascade visual schematic with real Query + Top candidates
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0, 1], hspace=0.22, wspace=0.08)
    ax_q = fig.add_subplot(gs_r[0, 0])
    ax_q.imshow(load_img("p51_cascade_q.png"))
    ax_q.axis("off")
    ax_q.set_title("待测 Query", fontsize=8.5, color="#111111", pad=3)

    ax_txt = fig.add_subplot(gs_r[0, 1:])
    ax_txt.axis("off")
    box = FancyBboxPatch((0.04, 0.14), 0.92, 0.72, boxstyle="round,pad=0.04",
                         facecolor="#F8F9FA", edgecolor="#333333", linewidth=1.0)
    ax_txt.add_patch(box)
    ax_txt.text(0.5, 0.63, "阶段一：2.1 HOG 粗排（0.35 ms）", ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#111111")
    ax_txt.text(0.5, 0.34, "81 张全库 → 筛出 Top-15 候选\n阶段二：SuperRetina (knn=0.80) 精排",
                ha="center", va="center", fontsize=8.0, color="#333333")
    ax_txt.set_title("(b) 两阶段级联筛选与精排实拍示意", fontsize=9.4, pad=5, color="#111111")

    cands = [
        ("p51_cascade_c1.png", "候选 1（精排命中）"),
        ("p51_cascade_c2.png", "候选 2（异眼淘汰）"),
        ("p51_cascade_c3.png", "候选 3（异眼淘汰）"),
    ]
    for i, (fn, lab) in enumerate(cands):
        ax_c = fig.add_subplot(gs_r[1, i])
        ax_c.imshow(load_img(fn))
        ax_c.axis("off")
        ax_c.text(0.5, -0.06, lab, transform=ax_c.transAxes,
                  ha="center", va="top", fontsize=8.2,
                  color="#111111" if i == 0 else "#555555",
                  fontweight="bold" if i == 0 else "normal")

    save_fig(fig, "rep_fig20_stage1_and_flow.png")


if __name__ == "__main__":
    fig04_rim_shortcut()
    fig06_qg_split()
    fig07_route21_hog()
    fig08_route22_resnet()
    fig09_route31_sift()
    fig10_route32_vessel()
    fig11_sr_pipeline()
    fig13_sr_stress()
    fig20_stage1_and_flow()
    print("All 9 new composite figures built successfully!")
