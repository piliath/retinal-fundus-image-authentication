"""
Generate v15 assets for Section 3.3:
  1. p41_intro_vessel_kpts.png & p41_intro_sr_kpts.png:
     Exact same unseen external FIRE eye showing:
       - Left: 3.2 hand-crafted pure-RGB vessel skeleton branch points (~44 pts)
       - Right: 3.3 SuperRetina learned keypoints (~450-500 uniform full-fundus pts)
  2. p46_aa_4routes.png:
     Updated AA leaderboard:
       - Left (Vistel): ONLY 3 non-overlapping routes (3.2, 2.1, 2.2) — excludes SuperRetina!
       - Right (FIRE): All 4 routes (3.3 SuperRetina 100.0% + 3.2 + 2.1 + 2.2)
       - Identical physical bar width across both panels via exact width_ratios!
"""
import sys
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
MOD4_DIR = PROJECT_DIR / "ref_repos" / "DeepGlobal" / "模块四"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

sys.path.insert(0, str(M5_DIR / "src"))
sys.path.insert(0, str(MOD4_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from clean_loader_m5 import load_clean_fire_split, imread_bgr
from make_ppt_assets_32 import to_circle_rgba
from make_ppt_assets_33 import draw_top_rounded_bar
import module4_structure_core as m4c
import module4_structural_improved as m4

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

C_INK    = "#181C24"
C_BODY   = "#3E4756"
C_MUTED  = "#6D7787"
C_BLUE   = "#1E4E8C"
C_ORANGE = "#D16A47"
C_GREEN  = "#2B8A56"
C_VIOLET = "#6B4C9A"


def save_circle_png(rgb_u8: np.ndarray, out_name: str, radius_frac: float = 0.466):
    rgba = to_circle_rgba(rgb_u8, radius_frac=radius_frac)
    Image.fromarray(rgba, mode="RGBA").save(ASSETS_DIR / out_name)
    print("  [ASSET 3.3 v4]", out_name)


def make_p41_intro_pair():
    """Pick a clean unseen FIRE eye with ~44 vessel branch points and ~450-520 SuperRetina points."""
    fire = load_clean_fire_split()
    feats = torch.load(M5_RES / "m5_extracted_feats.pt", map_location="cpu", weights_only=False)
    f_sr = feats["f_sr_off"]

    # Evaluate first 10 FIRE queries to pick the clearest visual example near typical counts
    best = None
    for q in fire["queries"][:10]:
        pts_sr, _ = f_sr[q["id"]]
        # Run exact 3.2 S5 pure-RGB frontend (combo Frangi+Sato, Otsu 0.7, prune=0)
        prob, fov = m4c.fire_probability(Path(q["path"]), 512, mode="combo", fov_radius=0.466)
        skel, _, _ = m4c.skeleton_from_probability(prob, fov, threshold_factor=0.70, min_object_size=60)
        graph = m4c.build_graph(skel)
        sel = m4.select_keypoints(graph, prob, limit=60, nms=12.0)
        nv, ns = len(sel), len(pts_sr)
        score = abs(nv - 44) + abs(ns - 460) * 0.1
        print(f"    cand {q['id']}: vessel_pts={nv}, sr_pts={ns}")
        if best is None or score < best[0]:
            best = (score, q, skel, sel, pts_sr)

    _, q, skel, sel, pts_sr = best
    print(f"  [SELECTED] {q['id']}: vessel={len(sel)} pts, SuperRetina={len(pts_sr)} pts")

    bgr = imread_bgr(q["path"])
    rgb = cv2.cvtColor(cv2.resize(bgr, (512, 512)), cv2.COLOR_BGR2RGB)

    # 1. Left: 3.2 hand-crafted vessel branch points (subtle soft vessel skeleton + crisp green branch markers)
    vis_v = (rgb.astype(np.float32) * 0.86).astype(np.uint8)
    # Soft green tint along skeleton pixels for visual intuition
    skel_dil = cv2.dilate((skel > 0).astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1) > 0
    vis_v[skel_dil] = np.clip(
        vis_v[skel_dil].astype(np.float32) * 0.45 + np.array([105, 225, 145], dtype=np.float32) * 0.55,
        0, 255
    ).astype(np.uint8)
    for _sc, _n, cy, cx, _deg, _tp in sel:
        ix, iy = int(round(cx)), int(round(cy))
        cv2.circle(vis_v, (ix, iy), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis_v, (ix, iy), 4, (35, 165, 90), -1, cv2.LINE_AA)
    save_circle_png(vis_v, "p41_intro_vessel_kpts.png", radius_frac=0.466)

    # 2. Right: 3.3 SuperRetina learned keypoints on the EXACT same eye
    sc_px = 512.0 / 768.0
    vis_sr = (rgb.astype(np.float32) * 0.86).astype(np.uint8)
    for px, py in pts_sr:
        ix, iy = int(round(px * sc_px)), int(round(py * sc_px))
        cv2.circle(vis_sr, (ix, iy), 3, (115, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(vis_sr, (ix, iy), 4, (92, 60, 145), 1, cv2.LINE_AA)
    save_circle_png(vis_sr, "p41_intro_sr_kpts.png", radius_frac=0.466)

    return q["id"], len(sel), len(pts_sr)


def make_p46_aa_honest():
    """
    Honest AA leaderboard:
      - Vistel (3 bars): 3.2 血管结构 (100.0), 2.1 HOG (100.0), 2.2 ResNet50 (95.0)
        (Excludes 3.3 SuperRetina because official pretrained weights include Vistel-source images!)
      - FIRE (4 bars):   3.3 SuperRetina (100.0), 3.2 血管结构 (97.6), 2.1 HOG (87.8), 2.2 ResNet50 (65.9)
    Exact width_ratios = [x_span_v, x_span_f] keeps bar pixel width and corner radius 100% identical!
    """
    v_entries = [
        {"rid": "3.2", "label": "3.2 血管结构", "val": 100.0, "col": C_GREEN},
        {"rid": "2.1", "label": "2.1 HOG",      "val": 100.0, "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50", "val": 95.0,  "col": C_ORANGE},
    ]
    f_entries = [
        {"rid": "3.3", "label": "3.3 SuperRetina", "val": 100.0, "col": C_VIOLET},
        {"rid": "3.2", "label": "3.2 血管结构",    "val": 97.6,  "col": C_GREEN},
        {"rid": "2.1", "label": "2.1 HOG",         "val": 87.8,  "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50",    "val": 65.9,  "col": C_ORANGE},
    ]

    bw = 0.56
    xlim_pad = 0.64
    span_v = (len(v_entries) - 1) + 2 * xlim_pad  # 3.28
    span_f = (len(f_entries) - 1) + 2 * xlim_pad  # 4.28
    y_max_lim = 118.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.25), dpi=300, sharey=True,
        gridspec_kw={"width_ratios": [span_v, span_f]},
    )
    fig.patch.set_facecolor("white")

    # Compute consistent rounded corner radii in data coordinates (using FIRE panel width as reference)
    rx = 0.068
    ry = rx * (y_max_lim / span_f) * (5.8 / 3.4)

    for ax, ds_title, entries, span in [
        (ax1, "Vistel（40 眼 · 纯 RGB 输入）", v_entries, span_v),
        (ax2, "FIRE（41 眼 · 外部未见）",       f_entries, span_f),
    ]:
        ax.set_facecolor("white")
        ax.set_title(ds_title, fontsize=12.4, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DCE2EA")
        ax.spines["bottom"].set_color("#C5CDD8")
        ax.spines["bottom"].set_linewidth(1.1)

        xs = np.arange(len(entries), dtype=float)
        for i, e in enumerate(entries):
            h = e["val"]
            draw_top_rounded_bar(ax, xs[i], h, bw, e["col"], rx=rx, ry=ry, zorder=3)
            ax.text(xs[i], h * 0.50, f"{h:.1f}", ha="center", va="center",
                    fontsize=11.8, fontweight="bold", color="white", zorder=4)
            if e["rid"] == "3.3":
                ax.text(xs[i], h + 2.6, "★ 外部未见 100%", ha="center", va="bottom",
                        fontsize=9.6, fontweight="bold", color=C_VIOLET, zorder=5)

        ax.set_xticks(xs)
        ax.set_xticklabels([e["label"] for e in entries], fontsize=10.0, fontweight="bold", color=C_INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-xlim_pad, (len(entries) - 1) + xlim_pad)
        ax.set_ylim(0, y_max_lim)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.8, colors=C_MUTED)

    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.8, color=C_BODY)

    legend_handles = [
        Patch(facecolor=C_VIOLET, edgecolor="none", label="3.3 深度关键点 (SuperRetina)"),
        Patch(facecolor=C_GREEN,  edgecolor="none", label="3.2 血管结构关键点"),
        Patch(facecolor=C_BLUE,   edgecolor="none", label="2.1 传统全局 (HOG)"),
        Patch(facecolor=C_ORANGE, edgecolor="none", label="2.2 深度全局 (ResNet50)"),
    ]
    fig.legend(handles=legend_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=4, fontsize=9.6, handlelength=1.15, handleheight=0.9, columnspacing=1.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.4)
    plt.savefig(ASSETS_DIR / "p46_aa_4routes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.3 v4] p46_aa_4routes.png (Vistel excludes SuperRetina!)")


if __name__ == "__main__":
    qid, nv, ns = make_p41_intro_pair()
    make_p46_aa_honest()
    print(f"DONE v4 assets! Selected {qid}: vessel={nv}, sr={ns}")
