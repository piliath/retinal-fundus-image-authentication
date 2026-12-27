"""
Generate streamlined, ultra-intuitive pure-white 300 DPI diagrams for rebuilt Section 3.3 (SuperRetina ONLY, zero SuperPoint):
  1. p41_sr_arch_flow.png      — End-to-end SuperRetina architecture schematic with real fundus & heatmap thumbnails
  2. p41_pke_diagram.png       — Visual intuitive diagram of PKE (Progressive Keypoint Expansion) semi-supervised training
  3. p42_rot_decay_clean.png   — Clean 0..45 deg decay curve of official SuperRetina ONLY (marking <7 deg safe zone & 20 deg cliff)
  4. p43_rot_ft_diagram.png    — Intuitive Teacher-Student self-supervised rotation fine-tuning diagram (zero raw code!)
  5. p43_rot_rescue_clean.png  — Clean 0..45 deg comparison: Official vs Rot-FT single-pass (+90.2%) vs TTA-5 control
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_RES = PROJECT_DIR / "module5" / "results"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#1E4E8C"
C_BLUE_BG = "#EEF4FB"
C_BLUE_BD = "#B8D0EC"
C_VIOLET = "#6B4C9A"
C_VIOLET_BG = "#F3EFF9"
C_VIOLET_BD = "#CBBCE3"
C_GREEN = "#2B8A56"
C_GREEN_BG = "#EDF7F1"
C_GREEN_BD = "#B4DEC5"
C_ORANGE = "#D16A47"
C_ORANGE_BG = "#FDF3EF"
C_ORANGE_BD = "#ECC0B0"
C_RED = "#C62828"
C_GRAY_BG = "#F6F8FA"
C_GRAY_BD = "#D0D7E2"
C_INK = "#14171A"
C_BODY = "#3D444D"
C_MUTED = "#6B7480"


def box(ax, x, y, w, h, title, sub="", fc=C_GRAY_BG, ec=C_GRAY_BD, tc=C_INK, sc=C_BODY, ts=9.6, ss=8.2):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(x + w * 0.5, y + h * 0.65, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w * 0.5, y + h * 0.30, sub, ha="center", va="center",
                fontsize=ss, color=sc, zorder=4)
    else:
        ax.text(x + w * 0.5, y + h * 0.50, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=4)


def arrow(ax, x0, y0, x1, y1, col=C_MUTED, lw=1.6, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=13, lw=lw, color=col, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5,
    ))


def place_img(ax, img_path: Path, cx, cy, zoom=0.14):
    arr = np.asarray(Image.open(img_path).convert("RGBA"))
    oi = OffsetImage(arr, zoom=zoom)
    ab = AnnotationBbox(oi, (cx, cy), frameon=False, zorder=4)
    ax.add_artist(ab)


def make_p41_sr_arch_flow():
    """Clean horizontal architecture diagram of SuperRetina with real circular fundus & heatmap embedded."""
    fig, ax = plt.subplots(figsize=(11.6, 2.75), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.set_xlim(0.0, 11.6); ax.set_ylim(0.0, 2.75); ax.axis("off")

    # 1. Input real fundus circle
    place_img(ax, ASSETS_DIR / "p5_vistel_rgb.png", 0.78, 1.48, zoom=0.135)
    ax.text(0.78, 0.36, "输入眼底图\n绿通道增强", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK)

    arrow(ax, 1.48, 1.48, 1.98, 1.48, C_MUTED, lw=1.8)

    # 2. Shared U-Net / Backbone Encoder
    box(ax, 2.04, 0.88, 1.88, 1.20, "共享卷积编码器", "提取多尺度\n血管语义特征",
        fc=C_BLUE_BG, ec=C_BLUE_BD, tc=C_BLUE, ts=10.0, ss=8.4)

    # Split into 2 parallel branches
    arrow(ax, 3.96, 1.72, 4.58, 2.06, C_VIOLET, lw=1.8, rad=-0.08)
    arrow(ax, 3.96, 1.24, 4.58, 0.90, C_GREEN, lw=1.8, rad=0.08)

    # Top branch: Detector Head -> Real Heatmap -> Uniform Keypoints
    box(ax, 4.64, 1.66, 1.96, 0.84, "关键点检测分支", "输出全图概率热力图",
        fc=C_VIOLET_BG, ec=C_VIOLET_BD, tc=C_VIOLET, ts=9.6, ss=8.2)
    arrow(ax, 6.64, 2.08, 7.08, 2.08, C_VIOLET, lw=1.6)
    place_img(ax, ASSETS_DIR / "p40_sr_heatmap_circ.png", 7.62, 2.08, zoom=0.095)
    ax.text(7.62, 1.44, "热力图 + NMS", ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_VIOLET)
    arrow(ax, 8.14, 2.08, 8.60, 1.78, C_VIOLET, lw=1.6)

    # Bottom branch: Dense Descriptor Head -> 256-d Feature Grid
    box(ax, 4.64, 0.44, 1.96, 0.84, "局部描述子分支", "输出稠密特征图",
        fc=C_GREEN_BG, ec=C_GREEN_BD, tc=C_GREEN, ts=9.6, ss=8.2)
    arrow(ax, 6.64, 0.86, 7.06, 0.86, C_GREEN, lw=1.6)
    box(ax, 7.12, 0.48, 1.20, 0.76, "256 维向量", "按点坐标采样",
        fc=C_GRAY_BG, ec=C_GREEN_BD, tc=C_GREEN, ts=9.0, ss=8.0)
    arrow(ax, 8.36, 0.86, 8.64, 1.18, C_GREEN, lw=1.6)

    # Merge -> Uniform keypoints + RANSAC Homography Matching
    box(ax, 8.68, 0.88, 2.74, 1.20, "端到端关键点 + 描述子", "每图约 477 个均匀关键点\n双向校验 + RANSAC 单应匹配",
        fc=C_VIOLET_BG, ec=C_VIOLET, tc=C_VIOLET, sc=C_BODY, ts=9.8, ss=8.4)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / "p41_sr_arch_flow.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v2] p41_sr_arch_flow.png")


def make_p41_pke_diagram():
    """Intuitive diagram of PKE (Progressive Keypoint Expansion) iterative semi-supervised training."""
    fig, ax = plt.subplots(figsize=(6.35, 2.55), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.set_xlim(0.0, 6.35); ax.set_ylim(0.0, 2.55); ax.axis("off")

    box(ax, 0.10, 1.12, 1.56, 1.02, "1. 少量初始点", "仅标注少量\n清晰血管分叉",
        fc=C_GRAY_BG, ec=C_GRAY_BD, tc=C_INK, ts=9.4, ss=8.0)
    arrow(ax, 1.70, 1.63, 2.18, 1.63, C_VIOLET, lw=1.7)

    box(ax, 2.24, 1.12, 1.72, 1.02, "2. 跨图重复检出", "不同拍摄视角下\n同一位置反复命中",
        fc=C_VIOLET_BG, ec=C_VIOLET_BD, tc=C_VIOLET, ts=9.4, ss=8.0)
    arrow(ax, 4.00, 1.63, 4.48, 1.63, C_VIOLET, lw=1.7)

    box(ax, 4.54, 1.12, 1.70, 1.02, "3. 扩充伪标签", "将稳定新点并入\n下一轮训练标签",
        fc=C_GREEN_BG, ec=C_GREEN_BD, tc=C_GREEN, ts=9.4, ss=8.0)

    # Clean rectangular-path return arrow BELOW all 3 boxes (zero overlap with Box 2!)
    ax.plot([5.38, 5.38, 0.88], [1.08, 0.66, 0.66], color=C_VIOLET, lw=1.7, ls="--", zorder=5)
    arrow(ax, 0.88, 0.66, 0.88, 1.08, C_VIOLET, lw=1.7, ls="--")
    ax.text(3.15, 0.28, "逐轮迭代扩展（PKE）：无需人工穷举标注，自动学会全眼底均匀布点",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_VIOLET)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / "p41_pke_diagram.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v2] p41_pke_diagram.png")


def make_p42_rot_decay_clean(exp7):
    """Clean 0..45 deg decay curve for OFFICIAL SuperRetina ONLY (zero SuperPoint clutter)."""
    angles = exp7["angles"]
    y_off = [r["top1"] * 100 for r in exp7["SuperRetina_V3_single"]]

    fig, ax = plt.subplots(figsize=(6.0, 2.75), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.axvspan(0, 7, color="#EAF2FB", alpha=0.88, zorder=0)
    ax.text(3.5, 16.0, "台式相机\n< 7°", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_BLUE)

    ax.axvspan(15, 22, color="#FDEFEF", alpha=0.72, zorder=0)
    ax.text(18.5, 16.0, "临界区间", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_RED)

    ax.plot(angles, y_off, color=C_RED, lw=2.6, marker="o", ms=6.2, zorder=5)
    for a, v, dx, dy, ha, va in [
        (0, 100.0, 0.0, 5.0, "center", "bottom"),
        (15, 100.0, 0.0, 5.0, "center", "bottom"),
        (20, 87.8, -1.6, -5.5, "right", "top"),
        (25, 22.0, 1.4, 5.5, "left", "bottom"),
        (30, 9.8, 0.0, 6.5, "center", "bottom"),
        (45, 9.8, 0.0, 6.5, "center", "bottom"),
    ]:
        ax.text(a + dx, v + dy, f"{v:.1f}%", ha=ha, va=va,
                fontsize=8.8, fontweight="bold", color=C_INK if v == 100 else C_RED)

    ax.set_xticks(angles)
    ax.set_xticklabels([f"{a}°" for a in angles], fontsize=9.0, color=C_INK)
    ax.set_xlabel("外部未见 FIRE 查询图旋转角度", fontsize=9.4, color=C_BODY)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=9.4, color=C_BODY)
    ax.set_xlim(-1.5, 47.5)
    ax.set_ylim(-2, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p42_rot_decay_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v2] p42_rot_decay_clean.png")


def make_p43_rot_ft_diagram():
    """Intuitive Teacher-Student self-supervised rotation fine-tuning diagram (pure white, zero code)."""
    fig, ax = plt.subplots(figsize=(6.05, 3.65), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.set_xlim(0.0, 6.05); ax.set_ylim(0.0, 3.65); ax.axis("off")

    # Left source image
    place_img(ax, ASSETS_DIR / "p5_vistel_rgb.png", 0.70, 1.90, zoom=0.115)
    ax.text(0.70, 0.84, "Vistel 底库\n158 张原图\n（0 测试图）", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_INK)

    # Top path: Original -> Frozen Teacher -> Anchor Keypoints & Descriptors
    arrow(ax, 1.28, 2.25, 1.80, 2.76, C_BLUE, lw=1.7)
    ax.text(1.42, 2.68, "原图", fontsize=8.0, fontweight="bold", color=C_BLUE, ha="center")
    box(ax, 1.86, 2.34, 1.72, 0.94, "冻结官方教师模型", "输出可靠关键点\n与基准特征",
        fc=C_BLUE_BG, ec=C_BLUE_BD, tc=C_BLUE, ts=9.2, ss=7.8)

    # Bottom path: Random ±45° Rotate -> Student Model -> Rotated Features
    arrow(ax, 1.28, 1.55, 1.80, 1.04, C_GREEN, lw=1.7)
    ax.text(1.48, 0.92, "随机旋转 ±45°", fontsize=7.8, fontweight="bold", color=C_GREEN, ha="center")
    box(ax, 1.86, 0.52, 1.72, 0.94, "待微调学生模型", "学习旋转后的\n关键点与描述子",
        fc=C_GREEN_BG, ec=C_GREEN_BD, tc=C_GREEN, ts=9.2, ss=7.8)

    # Right convergence: Equivariance + Triplet loss
    arrow(ax, 3.62, 2.81, 4.18, 2.24, C_BLUE, lw=1.7)
    arrow(ax, 3.62, 0.99, 4.18, 1.56, C_GREEN, lw=1.7)
    box(ax, 4.22, 1.20, 1.74, 1.40, "自监督对齐训练", "强迫旋转前后\n同一位置特征一致\n18 轮 · 5.4 分钟",
        fc=C_VIOLET_BG, ec=C_VIOLET, tc=C_VIOLET, sc=C_BODY, ts=9.3, ss=8.0)

    # Bottom clean note banner
    ax.text(3.02, 0.14, "严格零泄漏：训练不碰 Vistel Query 与任何 FIRE 图像，全程跨库评测",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_MUTED)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / "p43_rot_ft_diagram.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v2] p43_rot_ft_diagram.png")


def make_p43_rot_rescue_clean(exp7, exp8):
    """Clean 3-line rotation comparison on external FIRE: Official vs Rot-FT (+90.2%) vs TTA-5 control."""
    angles = exp7["angles"]
    y_off = [r["top1"] * 100 for r in exp7["SuperRetina_V3_single"]]
    y_tta5 = [r["top1"] * 100 for r in exp7["SuperRetina_V3_TTA5"]]
    y_ft = [r["top1"] * 100 for r in exp8["fire_rotation_curve"]]

    fig, ax = plt.subplots(figsize=(5.75, 3.55), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.axvspan(0, 7, color="#EAF2FB", alpha=0.80, zorder=0)
    ax.plot(angles, y_tta5, color=C_BLUE, lw=2.0, ls="--", marker="D", ms=4.8, label="TTA-5 对照（5× 耗时）", zorder=4)
    ax.plot(angles, y_off, color=C_RED, lw=2.4, ls="--", marker="o", ms=5.8, label="官方原版单次", zorder=5)
    ax.plot(angles, y_ft, color=C_GREEN, lw=2.8, marker="s", ms=6.2, label="Rot-FT 微调单次（1×）", zorder=6)

    ax.text(30, 3.2, "9.8%", ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_RED)
    ax.text(30, 103.5, "100.0%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_GREEN)
    ax.text(45, 55.0, "61.0%", ha="right", va="top", fontsize=9.0, fontweight="bold", color=C_GREEN)

    ax.annotate(
        "", xy=(30, 96.0), xytext=(30, 14.5),
        arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=2.2, mutation_scale=15),
        zorder=7,
    )
    ax.text(31.2, 55.0, "单次推理\n+90.2%", ha="left", va="center", fontsize=9.4, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#EDF7F0", edgecolor="#B7DFC2", lw=0.9))

    ax.set_xticks(angles)
    ax.set_xticklabels([f"{a}°" for a in angles], fontsize=9.0, color=C_INK)
    ax.set_xlabel("外部未见 FIRE 查询图旋转角度", fontsize=9.6, color=C_BODY)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=9.6, color=C_BODY)
    ax.set_xlim(-1.5, 47.0)
    ax.set_ylim(-5, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="none",
              loc="lower left", bbox_to_anchor=(0.02, 0.14), fontsize=8.4)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "p43_rot_rescue_clean.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v2] p43_rot_rescue_clean.png")


if __name__ == "__main__":
    exp7 = json.load((M5_RES / "exp7_rotation_curve_and_tta.json").open(encoding="utf-8"))
    exp8 = json.load((M5_RES / "exp8_rotation_finetune.json").open(encoding="utf-8"))
    make_p41_sr_arch_flow()
    make_p41_pke_diagram()
    make_p42_rot_decay_clean(exp7)
    make_p43_rot_ft_diagram()
    make_p43_rot_rescue_clean(exp7, exp8)
    print("All streamlined Section 3.3 v2 diagrams generated!")
