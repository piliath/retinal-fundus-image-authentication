"""
Generate 300 DPI presentation figure verifying camera rim artifact removal (R=0.455):
  project/figures/fig0_shortcut_edge_bump_audit.png
Compares BEFORE (raw) vs AFTER (data_clean/ strict inscribed circle R=0.455) on the exact same
unique image sets, including zoomed-in views of the FIRE 1:30 camera notch and Vistel rim variance.
"""
import os
import sys
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from dataset import load_vistel, load_fire, FIGURES_DIR
from ml_preprocess import imread_bgr

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLEAN_ROOT = os.path.join(PROJECT_DIR, "data_clean")


def outer_contour_std(paths, thr=8):
    sils = []
    for p in paths:
        bgr = imread_bgr(p)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        m = (g > thr).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        sils.append((cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32))
    stack = np.stack(sils, axis=0)
    std_map = np.std(stack, axis=0)
    return std_map, int(np.sum(std_map > 0))


def main():
    vistel = load_vistel()
    fire = load_fire()

    # Exact same unique sets before vs after
    v_raw_paths = [it["img_path"] for it in vistel["all_items"]]
    v_cln_paths = [os.path.join(CLEAN_ROOT, "vistel", "query" if i < 40 else "gallery", it["stem"] + ".png")
                   for i, it in enumerate(vistel["all_items"])]

    f_raw_paths, f_cln_paths = [], []
    with open(os.path.join(CLEAN_ROOT, "fire", "manifest_unique.csv"), "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            f_raw_paths.append(os.path.join(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\FIRE\Images", row["representative_orig_file"]))
            f_cln_paths.append(os.path.join(CLEAN_ROOT, "fire", row["rel_unique_path"].replace("/", os.sep)))

    f_std_0, f_var_0 = outer_contour_std(f_raw_paths)
    f_std_1, f_var_1 = outer_contour_std(f_cln_paths)
    v_std_0, v_var_0 = outer_contour_std(v_raw_paths)
    v_std_1, v_var_1 = outer_contour_std(v_cln_paths)

    print(f"FIRE   outer contour variance pixels (256x256): {f_var_0} -> {f_var_1} (-{(1-f_var_1/max(f_var_0,1))*100:.1f}%)")
    print(f"Vistel outer contour variance pixels (256x256): {v_var_0} -> {v_var_1} (-{(1-v_var_1/max(v_var_0,1))*100:.1f}%)")

    # Load sample pair for FIRE P06_2 (shows clear 1:30 notch) and Vistel vistel0_left_0
    p06_uid = None
    with open(os.path.join(CLEAN_ROOT, "fire", "dedup_mapping.csv"), "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["orig_file"] == "P06_2.jpg":
                p06_uid = row["unique_id"]
                break
    p06_raw = cv2.cvtColor(cv2.resize(imread_bgr(fire["queries"][19]["img_path"]), (512, 512)), cv2.COLOR_BGR2RGB)
    p06_cln = cv2.cvtColor(cv2.resize(imread_bgr(os.path.join(CLEAN_ROOT, "fire", "unique_images", f"{p06_uid}.png")), (512, 512)), cv2.COLOR_BGR2RGB)

    v0_raw = cv2.cvtColor(cv2.resize(imread_bgr(vistel["queries"][0]["img_path"]), (512, 512)), cv2.COLOR_BGR2RGB)
    v0_cln = cv2.cvtColor(cv2.resize(imread_bgr(os.path.join(CLEAN_ROOT, "vistel", "query", vistel["queries"][0]["stem"] + ".png")), (512, 512)), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), dpi=300)

    # Row 0: FIRE (highlight 1:30 camera notch + 4x zoom before/after!)
    axes[0, 0].imshow(p06_raw)
    axes[0, 0].add_patch(patches.Rectangle((355, 35), 125, 125, lw=2.2, edgecolor="#FF1744", facecolor="none", ls="--"))
    axes[0, 0].set_title("FIRE 原始图 (P06_2)\n红框处存在 1:30 方向镜头凸起", fontsize=10.5, fontweight="bold")

    # Zoom-in BEFORE on 1:30 notch
    axes[0, 1].imshow(p06_raw[35:160, 355:480])
    axes[0, 1].set_title("清洗前局部放大 (4×)\n明显半圆形相机光学缺口凸起", fontsize=10.5, fontweight="bold", color="#C62828")

    # Cleaned full image
    axes[0, 2].imshow(p06_cln)
    axes[0, 2].add_patch(patches.Rectangle((355, 35), 125, 125, lw=2.2, edgecolor="#00E676", facecolor="none", ls="--"))
    axes[0, 2].set_title("清洗后：无损正圆 PNG (R=0.462)\n圆内 0 损原图，削平 1:30 凸起", fontsize=10.5, fontweight="bold")

    # Zoom-in AFTER on 1:30 notch
    axes[0, 3].imshow(p06_cln[35:160, 355:480])
    axes[0, 3].set_title(f"清洗后局部放大 (4×)\n边缘完全平滑，轮廓差异 -{100*(1-f_var_1/max(f_var_0,1)):.0f}%", fontsize=10.5, fontweight="bold", color="#2E7D32")

    # Row 1: Vistel (raw + before variance + clean + after variance)
    axes[1, 0].imshow(v0_raw)
    for (rx, ry, rw, rh) in [(155, 0, 202, 26), (155, 486, 202, 26), (0, 195, 24, 122), (488, 195, 24, 122)]:
        axes[1, 0].add_patch(patches.Rectangle((rx, ry), rw, rh, lw=1.8, edgecolor="#FF1744", facecolor="none", ls="--"))
    axes[1, 0].set_title("Vistel 原始图 (vistel0_left_0)\n上下平切边与左右凸起各图不齐", fontsize=10.5, fontweight="bold")

    axes[1, 1].imshow(v_std_0, cmap="hot", vmin=0, vmax=0.35)
    axes[1, 1].set_title(f"清洗前：全库 198 图边缘方差\n上下平边+两侧差异显著 ({v_var_0} px)", fontsize=10.5, fontweight="bold", color="#C62828")

    axes[1, 2].imshow(v0_cln)
    axes[1, 2].set_title("清洗后：无损正圆 PNG (R=0.470)\n全库轮廓一致且完整保住视盘框", fontsize=10.5, fontweight="bold")

    axes[1, 3].imshow(v_std_1, cmap="hot", vmin=0, vmax=0.35)
    axes[1, 3].set_title(f"清洗后：全库 198 图边缘方差\n平边与侧凸完全消失 ({v_var_1} px, -{100*(1-v_var_1/max(v_var_0,1)):.0f}%)", fontsize=10.5, fontweight="bold", color="#2E7D32")

    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle("防捷径学习（Shortcut Learning）数据清洗：统一严格内接正圆去除相机边缘凸起伪影", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig0_shortcut_edge_bump_audit.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


if __name__ == "__main__":
    main()
