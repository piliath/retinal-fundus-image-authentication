"""
Compose crisp, A4-proportioned multi-panel figures for the Word Course Project Report (李镝).
Saves all composed figures into project/report_figures/.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
ASSETS = PROJECT_DIR / "ppt_assets"
OUT_DIR = PROJECT_DIR / "report_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

C_INK   = "#181C24"
C_BODY  = "#3E4756"
C_BLUE  = "#1E4E8C"
C_GREEN = "#2B8A56"
C_RED   = "#C62828"


def load_rgb(name: str) -> np.ndarray:
    im = Image.open(ASSETS / name)
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        return np.array(bg.convert("RGB"))
    return np.array(im.convert("RGB"))


def make_fig01_datasets():
    """2x3 overview: Top row Vistel (RGB / Vessel / OD+Fovea), Bottom row FIRE (S / P / A)."""
    items = [
        ("p5_vistel_rgb.png",    "(a) Vistel 眼底彩照"),
        ("p5_vistel_vessel.png", "(b) Vistel 附带血管图"),
        ("p5_vistel_odf.png",    "(c) Vistel 视盘与黄斑标注"),
        ("p5_fire_S.png",        "(d) FIRE-S（高重叠，71 对）"),
        ("p5_fire_P.png",        "(e) FIRE-P（大位移，49 对）"),
        ("p5_fire_A.png",        "(f) FIRE-A（病变变化，14 对）"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.2), dpi=280)
    fig.patch.set_facecolor("white")
    for ax, (fn, cap) in zip(axes.flat, items):
        ax.imshow(load_rgb(fn))
        ax.axis("off")
        ax.set_title(cap, fontsize=10.5, color=C_INK, y=-0.12)
    plt.subplots_adjust(wspace=0.14, hspace=0.22)
    plt.savefig(OUT_DIR / "rep_fig01_datasets.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig01_datasets.png")


def make_fig02_dedup_mae():
    """2x3 pixel residual comparison: re-encoded duplicate (MAE=0.13) vs true consecutive capture (MAE=2.66)."""
    items = [
        ("p8_p06_2_circ.png",      "P06_2（MD5: 6c87…d355）", C_INK),
        ("p8_p33_1_circ.png",      "P33_1（MD5: 2585…b743）", C_INK),
        ("p8_diff_reencoded.png",  "差值 50× 放大（MAE = 0.13，判定复图）", C_RED),
        ("p8_s61_1_circ.png",      "S61_1（同眼第 1 次实拍）", C_INK),
        ("p8_s61_2_circ.png",      "S61_2（同眼第 2 次实拍）", C_INK),
        ("p8_diff_real_pair.png",  "差值 8× 放大（MAE = 2.66，保留两张）", C_GREEN),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4), dpi=280)
    fig.patch.set_facecolor("white")
    for ax, (fn, cap, col) in zip(axes.flat, items):
        ax.imshow(load_rgb(fn))
        ax.axis("off")
        ax.set_title(cap, fontsize=9.8, color=col, fontweight=("bold" if col != C_INK else "normal"), y=-0.13)
    plt.subplots_adjust(wspace=0.14, hspace=0.24)
    plt.savefig(OUT_DIR / "rep_fig02_dedup_mae.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig02_dedup_mae.png")


def make_fig03_rim_cleaning():
    """2x3 outer rim artifacts before/after circular cleaning + JPEG ringing vs lossless PNG."""
    items = [
        ("p9_fire_notch_zoom_before.png",  "(a) FIRE 1:30 镜头凸起（清洗前）", C_RED),
        ("p10_fire_notch_zoom_after.png",  "(b) 正圆裁剪后（凸起 234→0 px）", C_GREEN),
        ("p10_ring_jpeg98.png",            "(c) JPG 存盘圆外（3.8 万噪点）", C_RED),
        ("p9_vistel_var_zoom_before.png",  "(d) Vistel 顶部平切拐角（清洗前）", C_RED),
        ("p10_vistel_var_zoom_after.png",  "(e) 正圆裁剪后（轮廓方差 ≤1 px）", C_GREEN),
        ("p10_ring_png_lossless.png",      "(f) 无损 PNG 存盘圆外（0 噪点）", C_GREEN),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4), dpi=280)
    fig.patch.set_facecolor("white")
    for ax, (fn, cap, col) in zip(axes.flat, items):
        ax.imshow(load_rgb(fn))
        ax.axis("off")
        ax.set_title(cap, fontsize=9.6, color=col, y=-0.13)
    plt.subplots_adjust(wspace=0.14, hspace=0.24)
    plt.savefig(OUT_DIR / "rep_fig03_rim_cleaning.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig03_rim_cleaning.png")


def make_fig04_partner_routes():
    """2x2 clean visual overview of the 4 partner routes (2.1 HOG / 2.2 ResNet50 / 3.1 SIFT / 3.2 Vessel)."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), dpi=280)
    fig.patch.set_facecolor("white")

    # (a) 2.1 HOG: P15 shift pair side-by-side
    p15_1, p15_2 = load_rgb("p14_shift_p15_1.png"), load_rgb("p14_shift_p15_2.png")
    h_t = min(p15_1.shape[0], p15_2.shape[0])
    i1 = np.array(Image.fromarray(p15_1).resize((h_t, h_t)))
    i2 = np.array(Image.fromarray(p15_2).resize((h_t, h_t)))
    gap = np.full((h_t, 28, 3), 255, dtype=np.uint8)
    axes[0, 0].imshow(np.hstack([i1, gap, i2]))
    axes[0, 0].axis("off")
    axes[0, 0].set_title("(a) 2.1 HOG：FIRE-P 极端平移（61.3%）", fontsize=10.2, color=C_INK, y=-0.12)

    # (b) 2.2 ResNet50: CLAHE full box -> OD ROI Grad-CAM
    r1, r2 = load_rgb("p22_s2_full_box.png"), load_rgb("p22_s2_roi_cam.png")
    h_r = min(r1.shape[0], r2.shape[0])
    j1 = np.array(Image.fromarray(r1).resize((h_r, h_r)))
    j2 = np.array(Image.fromarray(r2).resize((h_r, h_r)))
    gap2 = np.full((h_r, 28, 3), 255, dtype=np.uint8)
    axes[0, 1].imshow(np.hstack([j1, gap2, j2]))
    axes[0, 1].axis("off")
    axes[0, 1].set_title("(b) 2.2 ResNet50：视盘 ROI 裁切与热力图", fontsize=10.2, color=C_INK, y=-0.12)

    # (c) 3.1 SIFT: Ratio + RANSAC match
    axes[1, 0].imshow(load_rgb("p36_m4_ransac.png"))
    axes[1, 0].axis("off")
    axes[1, 0].set_title("(c) 3.1 SIFT：绿通道 CLAHE + Ratio + 四点 RANSAC", fontsize=10.2, color=C_INK, y=-0.12)

    # (d) 3.2 Vessel: 2-pt similarity RANSAC on eye_16
    axes[1, 1].imshow(load_rgb("p36_eye16_ransac.png"))
    axes[1, 1].axis("off")
    axes[1, 1].set_title("(d) 3.2 血管结构：稀疏分叉点 + 两点 RANSAC", fontsize=10.2, color=C_INK, y=-0.12)

    plt.subplots_adjust(wspace=0.14, hspace=0.22)
    plt.savefig(OUT_DIR / "rep_fig04_partner_routes.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig04_partner_routes.png")


def make_fig05_sr_intro_and_pke():
    """2-row composite: Top = Hand-crafted 44 pts vs SuperRetina 474 pts; Bottom = PKE 3-step expansion."""
    fig = plt.figure(figsize=(10.0, 6.2), dpi=280)
    fig.patch.set_facecolor("white")

    # Top row: 2 larger eyes side-by-side
    ax1 = fig.add_axes([0.14, 0.54, 0.30, 0.42])
    ax2 = fig.add_axes([0.56, 0.54, 0.30, 0.42])
    ax1.imshow(load_rgb("p41_intro_vessel_kpts.png")); ax1.axis("off")
    ax1.set_title("(a) 手工血管分叉点（44 点）", fontsize=10.2, color=C_GREEN, fontweight="bold", y=-0.13)
    ax2.imshow(load_rgb("p41_intro_sr_kpts.png")); ax2.axis("off")
    ax2.set_title("(b) SuperRetina 均匀关键点（474 点）", fontsize=10.2, color="#6B4C9A", fontweight="bold", y=-0.13)

    # Bottom row: PKE 3-stage real expansion
    pke_items = [
        ("p41_pke1_init.png",   "(c) PKE 初始少量标注（31 红点）", C_RED),
        ("p41_pke2_expand.png", "(d) 跨视角重复命中（青点扩充）", C_BLUE),
        ("p41_pke3_full.png",   "(e) 扩充后全眼底均匀布点", C_GREEN),
    ]
    for i, (fn, cap, col) in enumerate(pke_items):
        ax = fig.add_axes([0.05 + i * 0.31, 0.06, 0.28, 0.38])
        ax.imshow(load_rgb(fn)); ax.axis("off")
        ax.set_title(cap, fontsize=9.6, color=col, y=-0.14)

    plt.savefig(OUT_DIR / "rep_fig05_sr_intro_pke.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig05_sr_intro_pke.png")


def make_fig08_sr_rot_result():
    """Left: FIRE eye_03 +30 deg BEFORE (0 inliers) vs AFTER (133 inliers); Right: 0-45 deg curve."""
    fig = plt.figure(figsize=(10.4, 4.7), dpi=280)
    fig.patch.set_facecolor("white")

    ax_top = fig.add_axes([0.01, 0.54, 0.45, 0.40])
    ax_bot = fig.add_axes([0.01, 0.06, 0.45, 0.40])
    ax_r   = fig.add_axes([0.49, 0.08, 0.50, 0.86])

    ax_top.imshow(load_rgb("p44_rot30_before.png")); ax_top.axis("off")
    ax_top.set_title("(a) 微调前（官方原版，+30°：0 内点）", fontsize=9.8, color=C_RED, fontweight="bold", y=-0.14)

    ax_bot.imshow(load_rgb("p44_rot30_after.png")); ax_bot.axis("off")
    ax_bot.set_title("(b) 微调后（Rot-FT 单次推理，+30°：133 内点）", fontsize=9.8, color=C_GREEN, fontweight="bold", y=-0.14)

    ax_r.imshow(load_rgb("p43_rot_rescue_clean.png")); ax_r.axis("off")
    ax_r.set_title("(c) FIRE 0°–45° 旋转准确率曲线", fontsize=10.0, color=C_INK, fontweight="bold", y=-0.06)

    plt.savefig(OUT_DIR / "rep_fig08_sr_rot_result.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig08_sr_rot_result.png")


def make_fig11_hard_cases():
    """Side-by-side FIRE eye_16 (OD out of frame) and eye_25 (extreme illumination contrast)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.0), dpi=280)
    fig.patch.set_facecolor("white")
    ax1.imshow(load_rgb("p43_rec_eye16.png")); ax1.axis("off")
    ax1.set_title("(a) FIRE eye_16：视盘完全出画（122 内点）", fontsize=10.0, color=C_INK, y=-0.14)
    ax2.imshow(load_rgb("p43_rec_eye25.png")); ax2.axis("off")
    ax2.set_title("(b) FIRE eye_25：明暗反差剧烈（165 内点）", fontsize=10.0, color=C_INK, y=-0.14)
    plt.subplots_adjust(wspace=0.10)
    plt.savefig(OUT_DIR / "rep_fig11_hard_cases.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [REP FIG] rep_fig11_hard_cases.png")


if __name__ == "__main__":
    make_fig01_datasets()
    make_fig02_dedup_mae()
    make_fig03_rim_cleaning()
    make_fig04_partner_routes()
    make_fig05_sr_intro_and_pke()
    make_fig08_sr_rot_result()
    make_fig11_hard_cases()
    print("All composite report figures generated successfully!")
