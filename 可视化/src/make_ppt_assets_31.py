"""
Generate all Section 3.1 (SIFT) real-fundus visuals + updated 5-route AA leaderboards (3.1, 3.2, 3.3)
and updated 5-route Chapter 4 Pareto chart!
Route color palette (consistent across entire 62-slide deck):
  - 2.1 HOG:           #1E4E8C (Deep Blue)
  - 2.2 ResNet50:      #D16A47 (Terracotta)
  - 3.1 SIFT:          #C98A2E (Warm Amber / Ochre)
  - 3.2 血管结构:      #2B8A56 (Forest Green)
  - 3.3 SuperRetina:   #6B4C9A (Deep Violet)
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
M5_SRC = PROJECT_DIR / "module5" / "src"
ASSETS_DIR = PROJECT_DIR / "ppt_assets"

sys.path.insert(0, str(M5_SRC))
sys.path.insert(0, str(PROJECT_DIR / "src"))

from clean_loader_m5 import load_clean_vistel, load_clean_fire_split, imread_bgr
from make_ppt_assets_32 import to_circle_rgba
from make_ppt_assets_33 import draw_top_rounded_bar

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

C_INK    = "#181C24"
C_BODY   = "#3E4756"
C_MUTED  = "#6D7787"
C_BLUE   = "#1E4E8C"
C_ORANGE = "#D16A47"
C_AMBER  = "#C98A2E"
C_AMBER_LT = "#E9C893"
C_GREEN  = "#2B8A56"
C_GREEN_LT = "#A9D8BD"
C_VIOLET = "#6B4C9A"
C_RED    = "#C62828"


def save_circle_png(rgb_u8: np.ndarray, out_name: str, radius_frac: float = 0.466):
    rgba = to_circle_rgba(rgb_u8, radius_frac=radius_frac)
    Image.fromarray(rgba, mode="RGBA").save(ASSETS_DIR / out_name)
    print("  [ASSET 3.1]", out_name)


def paste_circle_pair(rgb_a: np.ndarray, rgb_b: np.ndarray, gap: int = 52, radius_frac: float = 0.464):
    H, W = 512, 512 * 2 + gap
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    for rgba, ox in [(to_circle_rgba(rgb_a, radius_frac), 0), (to_circle_rgba(rgb_b, radius_frac), 512 + gap)]:
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        canvas[:, ox:ox + 512] = (rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return canvas


def extract_sift_ver9(bgr_768: np.ndarray, mode: str = "green", use_mask: bool = True, erode_px: int = 4):
    """Exact ver9.py SIFT pipeline (768x768, contrastThreshold=0.025, nfeatures=2500)."""
    if mode == "green":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(bgr_768[:, :, 1])
    else:
        img = cv2.cvtColor(bgr_768, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    mask = None
    if use_mask:
        mask = np.zeros((h, w), np.uint8)
        r = int(min(h, w) * 0.495) - erode_px
        cv2.circle(mask, (w // 2, h // 2), r, 255, -1)
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.025, edgeThreshold=10, sigma=1.6)
    kps, desc = sift.detectAndCompute(img, mask)
    return img, kps, desc


def draw_match_pair(rgb_a, rgb_b, pts_a, pts_b, line_colors, out_name, scale=512.0/768.0,
                    lw=1.05, dot_col="#C98A2E", sample4_idx=None, figsize=(6.8, 3.25)):
    gap = 52
    canvas = paste_circle_pair(rgb_a, rgb_b, gap=gap, radius_frac=0.464)
    fig, ax = plt.subplots(figsize=figsize, dpi=280)
    fig.patch.set_facecolor("white")
    ax.imshow(canvas); ax.axis("off")

    for k in range(len(pts_a)):
        x1, y1 = pts_a[k][0] * scale, pts_a[k][1] * scale
        x2, y2 = pts_b[k][0] * scale + 512 + gap, pts_b[k][1] * scale
        lc = line_colors[k]
        is_s4 = (sample4_idx is not None and k in sample4_idx)
        ax.plot([x1, x2], [y1, y2], color="#FFB300" if is_s4 else lc,
                lw=2.6 if is_s4 else lw, alpha=0.98 if is_s4 else 0.78, zorder=6 if is_s4 else 4)
        ax.scatter([x1, x2], [y1, y2], s=48 if is_s4 else 14,
                   color="#FF8F00" if is_s4 else dot_col, edgecolor="white",
                   lw=1.2 if is_s4 else 0.45, zorder=7 if is_s4 else 5)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(ASSETS_DIR / out_name, dpi=280, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close()
    print(f"  [ASSET 3.1] {out_name} (n_lines={len(pts_a)})")


def make_all_sift_visuals():
    fire = load_clean_fire_split()
    vistel = load_clean_vistel()

    # Pick a clean FIRE pair (fire_eye_03) for SIFT principle, 4 strategies, and RANSAC 3-step demo
    q_rec = next(q for q in fire["queries"] if q["eye_id"] == "fire_eye_03")
    g_rec = next(g for g in fire["gallery"] if g["eye_id"] == "fire_eye_03")
    bq = cv2.resize(imread_bgr(q_rec["path"]), (768, 768))
    bg = cv2.resize(imread_bgr(g_rec["path"]), (768, 768))
    rgb_q = cv2.cvtColor(cv2.resize(bq, (512, 512)), cv2.COLOR_BGR2RGB)
    rgb_g = cv2.cvtColor(cv2.resize(bg, (512, 512)), cv2.COLOR_BGR2RGB)
    sc = 512.0 / 768.0

    # 1. P34 Top: SIFT 4-step intuitive real fundus images (Raw -> DoG scale-space -> Keypoints+orientation -> Match)
    save_circle_png(rgb_q, "p34_s1_raw.png")
    g_f = bq[:, :, 1].astype(np.float32)
    dog = np.abs(cv2.GaussianBlur(g_f, (0, 0), 1.6) - cv2.GaussianBlur(g_f, (0, 0), 3.2))
    dog_vis = np.clip(dog / (np.percentile(dog, 99.0) + 1e-6), 0, 1) ** 0.78
    dog_512 = cv2.resize(dog_vis, (512, 512))
    dog_rgb = (plt.cm.cividis(dog_512)[..., :3] * 255).astype(np.uint8)
    save_circle_png(dog_rgb, "p34_s2_dog.png")

    _, kq_gr, dq_gr = extract_sift_ver9(bq, "green", True, 3)
    _, kg_gr, dg_gr = extract_sift_ver9(bg, "green", True, 3)
    _, kq_gy, dq_gy = extract_sift_ver9(bq, "gray", False, 3)

    # SIFT keypoints with scale circle + orientation arrow (top 120 strongest for super clear teaching visual!)
    kps_sorted = sorted(kq_gr, key=lambda k: -k.response)[:140]
    vis_orient = (rgb_q.astype(np.float32) * 0.85).astype(np.uint8)
    for kp in kps_sorted:
        cx, cy = int(round(kp.pt[0] * sc)), int(round(kp.pt[1] * sc))
        rad = max(4, min(14, int(round(kp.size * sc * 0.45))))
        ang = np.deg2rad(kp.angle)
        ex, ey = int(round(cx + rad * np.cos(ang))), int(round(cy + rad * np.sin(ang)))
        cv2.circle(vis_orient, (cx, cy), rad, (255, 200, 70), 1, cv2.LINE_AA)
        cv2.line(vis_orient, (cx, cy), (ex, ey), (255, 130, 30), 1, cv2.LINE_AA)
    save_circle_png(vis_orient, "p34_s3_kpts_orient.png")
    save_circle_png(vis_orient, "p33_sift_kpts_preview.png")

    # 2. P35 Left: Gray sparse keypoints vs Green CLAHE dense keypoints on exact same FIRE eye!
    vis_gray_kp = cv2.cvtColor(cv2.resize(cv2.cvtColor(bq, cv2.COLOR_BGR2GRAY), (512, 512)), cv2.COLOR_GRAY2RGB)
    for kp in kq_gy:
        cx, cy = int(round(kp.pt[0] * sc)), int(round(kp.pt[1] * sc))
        cv2.circle(vis_gray_kp, (cx, cy), 4, (220, 65, 55), -1, cv2.LINE_AA)
        cv2.circle(vis_gray_kp, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)
    save_circle_png(vis_gray_kp, "p35_gray_kpts.png")

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g_enh = clahe.apply(bq[:, :, 1])
    vis_gr_kp = cv2.cvtColor(cv2.resize(g_enh, (512, 512)), cv2.COLOR_GRAY2RGB)
    # Draw subsampled 450 of ~2000 green keypoints cleanly so vessels remain clearly visible underneath!
    step_g = max(1, len(kq_gr) // 450)
    for kp in kq_gr[::step_g]:
        cx, cy = int(round(kp.pt[0] * sc)), int(round(kp.pt[1] * sc))
        cv2.circle(vis_gr_kp, (cx, cy), 2, (40, 210, 120), -1, cv2.LINE_AA)
    save_circle_png(vis_gr_kp, "p35_green_kpts.png")
    print(f"  [P35 COUNTS] {q_rec['id']}: gray={len(kq_gy)} pts, green_masked={len(kq_gr)} pts")

    # 3. P35 Right: Rim border keypoints before vs after adaptive circle mask (real Vistel eye!)
    vq_rec = vistel["queries"][0]
    bv = cv2.resize(imread_bgr(vq_rec["path"]), (768, 768))
    rgb_v = cv2.cvtColor(cv2.resize(bv, (512, 512)), cv2.COLOR_BGR2RGB)
    _, kv_nomask, _ = extract_sift_ver9(bv, "gray", False, 5)
    _, kv_masked, _ = extract_sift_ver9(bv, "gray", True, 12)
    vis_nomask = (rgb_v.astype(np.float32) * 0.85).astype(np.uint8)
    for kp in kv_nomask:
        cx, cy = kp.pt[0] * sc, kp.pt[1] * sc
        dist = np.hypot(cx - 256, cy - 256)
        col = (245, 55, 55) if dist > 224 else (80, 200, 120)
        cv2.circle(vis_nomask, (int(round(cx)), int(round(cy))), 4 if dist > 224 else 2, col, -1, cv2.LINE_AA)
    save_circle_png(vis_nomask, "p35_nomask_rim.png", radius_frac=0.478)

    vis_masked = (rgb_v.astype(np.float32) * 0.85).astype(np.uint8)
    cv2.circle(vis_masked, (256, 256), 224, (75, 195, 255), 2, cv2.LINE_AA)
    for kp in kv_masked:
        cx, cy = kp.pt[0] * sc, kp.pt[1] * sc
        if np.hypot(cx - 256, cy - 256) <= 224:
            cv2.circle(vis_masked, (int(round(cx)), int(round(cy))), 2, (80, 200, 120), -1, cv2.LINE_AA)
    save_circle_png(vis_masked, "p35_masked_clean.png", radius_frac=0.478)

    # 4. P36 & P37: 4 Matching Strategies + 3-Step RANSAC on real FIRE pair!
    bf = cv2.BFMatcher(cv2.NORM_L2)
    # Compute ground-truth homography first so we can color each line honestly (green=consistent, red=outlier)!
    knn_all = bf.knnMatch(dq_gr, dg_gr, k=2)
    ratio_m = [m for m, n in knn_all if m.distance < 0.75 * n.distance]
    src_r = np.float32([kq_gr[m.queryIdx].pt for m in ratio_m]).reshape(-1, 1, 2)
    dst_r = np.float32([kg_gr[m.trainIdx].pt for m in ratio_m]).reshape(-1, 1, 2)
    H_gt, inl_mask = cv2.findHomography(src_r, dst_r, cv2.RANSAC, 5.0, maxIters=2000, confidence=0.995)
    inl_mask = inl_mask.ravel().astype(bool)

    def classify_matches(ms, max_show=75):
        pa = np.array([kq_gr[m.queryIdx].pt for m in ms], dtype=np.float32)
        pb = np.array([kg_gr[m.trainIdx].pt for m in ms], dtype=np.float32)
        pa_h = cv2.perspectiveTransform(pa.reshape(-1, 1, 2), H_gt).reshape(-1, 2)
        errs = np.linalg.norm(pa_h - pb, axis=1)
        is_in = errs < 8.0
        # Subsample evenly preserving real inlier/outlier ratio
        if len(ms) > max_show:
            idx = np.linspace(0, len(ms) - 1, max_show, dtype=int)
            pa, pb, is_in = pa[idx], pb[idx], is_in[idx]
        cols = ["#00B87C" if ok else "#E53935" for ok in is_in]
        return pa, pb, cols, is_in

    # Baseline (< 300 distance)
    base_m = [m for m in bf.match(dq_gr, dg_gr) if m.distance < 300.0]
    pa_b, pb_b, col_b, _ = classify_matches(base_m, 75)
    draw_match_pair(rgb_q, rgb_g, pa_b, pb_b, col_b, "p36_m1_baseline.png")

    # CrossCheck
    bf_cc = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    cc_m = bf_cc.match(dq_gr, dg_gr)
    pa_c, pb_c, col_c, _ = classify_matches(cc_m, 75)
    draw_match_pair(rgb_q, rgb_g, pa_c, pb_c, col_c, "p36_m2_crosscheck.png")

    # Lowe Ratio (show BOTH true inliers & remaining red outliers so RANSAC's job is crystal clear!)
    in_idx_r = np.where(inl_mask)[0]
    out_idx_r = np.where(~inl_mask)[0]
    pick_in = in_idx_r[np.linspace(0, len(in_idx_r) - 1, min(42, len(in_idx_r)), dtype=int)]
    pick_out = out_idx_r[np.linspace(0, len(out_idx_r) - 1, min(18, len(out_idx_r)), dtype=int)]
    comb = np.concatenate([pick_out, pick_in])
    pa_rat = np.array([kq_gr[ratio_m[i].queryIdx].pt for i in comb], dtype=np.float32)
    pb_rat = np.array([kg_gr[ratio_m[i].trainIdx].pt for i in comb], dtype=np.float32)
    col_rat = ["#E53935"] * len(pick_out) + ["#00B87C"] * len(pick_in)
    draw_match_pair(rgb_q, rgb_g, pa_rat, pb_rat, col_rat, "p36_m3_ratio.png")
    draw_match_pair(rgb_q, rgb_g, pa_rat, pb_rat, col_rat, "p37_ransac_step1_ratio.png")

    # P37 Step 2: Same Ratio matches, spotlight 4 well-spread inlier pairs as the sampled 4-pt minimal hypothesis!
    s4_local = [len(pick_out) + 2, len(pick_out) + 14, len(pick_out) + 26, len(pick_out) + 38]
    s4_local = [idx for idx in s4_local if idx < len(pa_rat)]
    col_step2 = ["#E0A0A0"] * len(pick_out) + ["#8ED8BE"] * len(pick_in)
    draw_match_pair(rgb_q, rgb_g, pa_rat, pb_rat, col_step2, "p37_ransac_step2_sample4.png", sample4_idx=set(s4_local))

    # P36 Step 4 & P37 Step 3 & P33 preview: Pure RANSAC inliers (all green, zero red!)
    pa_in = np.array([kq_gr[ratio_m[i].queryIdx].pt for i in pick_in], dtype=np.float32)
    pb_in = np.array([kg_gr[ratio_m[i].trainIdx].pt for i in pick_in], dtype=np.float32)
    col_in = ["#00B87C"] * len(pick_in)
    draw_match_pair(rgb_q, rgb_g, pa_in, pb_in, col_in, "p36_m4_ransac.png")
    draw_match_pair(rgb_q, rgb_g, pa_in, pb_in, col_in, "p37_ransac_step3_inliers.png")
    draw_match_pair(rgb_q, rgb_g, pa_in, pb_in, col_in, "p33_sift_match_preview.png")

    # 5. P38: Exact REAL SIFT False Accept (eye_20 vs eye_01_img2: 22 false inliers) & False Reject (eye_01_img0 vs eye_01_img2: 11 true inliers)
    fa_q = next(q for q in fire["queries"] if q["id"] == "fire_eye_20_img0")
    fa_g = next(g for g in fire["gallery"] if g["id"] == "fire_eye_01_img2")
    fr_q = next(q for q in fire["queries"] if q["id"] == "fire_eye_01_img0")
    fr_g = fa_g

    for q_r, g_r, out_fn, lcol in [
        (fa_q, fa_g, "p38_sift_err_fa.png", "#E53935"),
        (fr_q, fr_g, "p38_sift_err_fr.png", "#1E4E8C"),
    ]:
        b1 = cv2.resize(imread_bgr(q_r["path"]), (768, 768))
        b2 = cv2.resize(imread_bgr(g_r["path"]), (768, 768))
        r1 = cv2.cvtColor(cv2.resize(b1, (512, 512)), cv2.COLOR_BGR2RGB)
        r2 = cv2.cvtColor(cv2.resize(b2, (512, 512)), cv2.COLOR_BGR2RGB)
        _, k1, d1 = extract_sift_ver9(b1, "green", True, 3)
        _, k2, d2 = extract_sift_ver9(b2, "green", True, 3)
        rm = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
        s1 = np.float32([k1[m.queryIdx].pt for m in rm]).reshape(-1, 1, 2)
        s2 = np.float32([k2[m.trainIdx].pt for m in rm]).reshape(-1, 1, 2)
        _, mh = cv2.findHomography(s1, s2, cv2.RANSAC, 5.0, maxIters=2000, confidence=0.995)
        inl = np.where(mh.ravel().astype(bool))[0] if mh is not None else []
        pa = np.array([k1[rm[i].queryIdx].pt for i in inl], dtype=np.float32)
        pb = np.array([k2[rm[i].trainIdx].pt for i in inl], dtype=np.float32)
        draw_match_pair(r1, r2, pa, pb, [lcol] * len(pa), out_fn, lw=1.45, dot_col=lcol)
        print(f"  [P38 REAL ERR] {q_r['id']} vs {g_r['id']}: ransac_inliers={len(inl)}")


def make_p36_strategy_bars():
    """Clean 2-panel comparison of the 4 SIFT matching strategies on FIRE (Green + Circle Mask): Left Top-1 %, Right EER %."""
    labels = ["Baseline\n最近邻", "Cross\n双向互选", "Ratio\n比率检验", "Ratio+\nRANSAC"]
    top1 = [80.5, 82.9, 100.0, 100.0]
    eer  = [46.9, 22.4, 3.81, 1.48]
    cols = ["#C8CED8", "#9FB0C4", "#E2A64F", C_AMBER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.30, 3.65), dpi=300)
    fig.patch.set_facecolor("white")
    xs = np.arange(4, dtype=float)
    bw = 0.56

    ax1.set_facecolor("white")
    ax1.set_title("FIRE Top-1 准确率（%）", fontsize=10.6, fontweight="bold", color=C_INK, pad=8)
    for i, (v, c) in enumerate(zip(top1, cols)):
        draw_top_rounded_bar(ax1, xs[i], v, bw, c, rx=0.075, ry=2.4, zorder=3)
        ax1.text(xs[i], v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color=C_AMBER if i >= 2 else C_BODY)
    ax1.set_xticks(xs); ax1.set_xticklabels(labels, fontsize=8.0, fontweight="bold", color=C_INK)
    ax1.tick_params(axis="x", length=0, pad=5)
    ax1.set_xlim(-0.56, 3.56); ax1.set_ylim(60, 109); ax1.set_yticks([60, 70, 80, 90, 100])
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CFD6DF"); ax1.spines["bottom"].set_color("#CFD6DF")
    ax1.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    ax2.set_facecolor("white")
    ax2.set_title("FIRE 等错率 EER（% ↓ 越低越好）", fontsize=10.6, fontweight="bold", color=C_INK, pad=8)
    for i, (v, c) in enumerate(zip(eer, ["#D97B7B", "#E2A64F", "#6CA8AC", C_GREEN])):
        draw_top_rounded_bar(ax2, xs[i], v, bw, c, rx=0.075, ry=1.4, zorder=3)
        ax2.text(xs[i], v + 1.2, f"{v:.2f}%" if v < 10 else f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color=C_GREEN if i == 3 else C_BODY)
    ax2.set_xticks(xs); ax2.set_xticklabels(labels, fontsize=8.0, fontweight="bold", color=C_INK)
    ax2.tick_params(axis="x", length=0, pad=5)
    ax2.set_xlim(-0.56, 3.56); ax2.set_ylim(0, 56); ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CFD6DF"); ax2.spines["bottom"].set_color("#CFD6DF")
    ax2.grid(axis="y", ls="--", alpha=0.32, zorder=0)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(ASSETS_DIR / "p36_sift_methods_bars.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 3.1] p36_sift_methods_bars.png")


def draw_bezier_arc(ax, x0, y0, x1, y1, ctrl_y, col, label_txt):
    """Exact quadratic Bezier leapfrog arc with analytical peak label (zero overlap)."""
    ts = np.linspace(0, 1, 80)
    cx = 0.5 * (x0 + x1)
    bx = (1 - ts)**2 * x0 + 2 * (1 - ts) * ts * cx + ts**2 * x1
    by = (1 - ts)**2 * y0 + 2 * (1 - ts) * ts * ctrl_y + ts**2 * y1
    ax.plot(bx[:-3], by[:-3], color=col, lw=2.0, zorder=6)
    ax.annotate("", xy=(bx[-1], by[-1]), xytext=(bx[-4], by[-4]),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=13), zorder=6)
    pk = int(np.argmax(by))
    ax.text(bx[pk], by[pk] + 1.8, label_txt, ha="center", va="bottom",
            fontsize=9.4, fontweight="bold", color=col, zorder=7)


def make_aa_charts_5routes():
    """
    1. p39_aa_31_sift.png:       3.1 AA leaderboard (2.1 HOG, 2.2 ResNet50, 3.1 SIFT base->final arc)
    2. p39_aa_leapfrog_3routes.png: Updated 3.2 AA leaderboard (2.1, 2.2, 3.1 final + 3.2 Vessel base->final arc)
    3. p46_aa_4routes.png:       Updated 3.3 AA leaderboard (Vistel 4 bars excl. SR; FIRE 5 bars incl. SR)
    """
    # ---- 1. 3.1 SIFT AA Leaderboard ----
    def plot_leapfrog(entries_v, entries_f, active_base_id, active_fin_id, arc_col, legend_items, out_name):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.30), dpi=300, sharey=True)
        fig.patch.set_facecolor("white")
        n = len(entries_v)
        bw = 0.54
        xlim_pad = 0.62
        y_max = 124.0
        rx = 0.068
        ry = rx * (y_max / ((n - 1) + 2 * xlim_pad)) * (5.2 / 3.4)

        for ax, ttl, ents in [(ax1, "Vistel（40 眼 · 纯 RGB 输入）", entries_v), (ax2, "FIRE（41 眼 · 纯 RGB 输入）", entries_f)]:
            ax.set_facecolor("white")
            ax.set_title(ttl, fontsize=12.0, fontweight="bold", color=C_INK, pad=10)
            ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#DCE2EA"); ax.spines["bottom"].set_color("#C5CDD8"); ax.spines["bottom"].set_linewidth(1.1)

            xs = np.arange(len(ents), dtype=float)
            pos = {}
            for i, e in enumerate(ents):
                pos[e["id"]] = (xs[i], e["val"])
                draw_top_rounded_bar(ax, xs[i], e["val"], bw, e["col"], rx=rx, ry=ry, zorder=3)
                txt_col = C_INK if e.get("light") else "white"
                ax.text(xs[i], e["val"] * 0.50, f"{e['val']:.1f}", ha="center", va="center",
                        fontsize=10.8, fontweight="bold", color=txt_col, zorder=4)

            xb, yb = pos[active_base_id]
            xf, yf = pos[active_fin_id]
            diff = yf - yb
            draw_bezier_arc(ax, xb, yb + 2.0, xf, yf + 2.0, max(yb, yf) + 17.0, arc_col, f"+{diff:.1f}%")

            ax.set_xticks(xs)
            ax.set_xticklabels([e["label"] for e in ents], fontsize=9.0, fontweight="bold", color=C_INK)
            ax.tick_params(axis="x", length=0, pad=7)
            ax.set_xlim(-xlim_pad, (len(ents) - 1) + xlim_pad)
            ax.set_ylim(0, y_max); ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.tick_params(axis="y", labelsize=9.6, colors=C_MUTED)

        ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.6, color=C_BODY)
        handles = [Patch(facecolor=c, label=l) for c, l in legend_items]
        fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
                   ncol=len(legend_items), fontsize=9.2, handlelength=1.15, columnspacing=1.35)
        plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.2)
        plt.savefig(ASSETS_DIR / out_name, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print("  [ASSET AA]", out_name)

    # 3.1 AA Leaderboard (4 bars per side: 3.1 final, 2.1 final, 2.2 final, 3.1 base)
    e31_v = sorted([
        {"id": "31f", "label": "3.1 SIFT\n(终版)", "val": 100.0, "col": C_AMBER},
        {"id": "21f", "label": "2.1 HOG\n(终版)",  "val": 100.0, "col": C_BLUE},
        {"id": "22f", "label": "2.2 ResNet\n(终版)","val": 95.0,  "col": C_ORANGE},
        {"id": "31b", "label": "3.1 SIFT\n(灰度基线)","val": 92.5, "col": C_AMBER_LT, "light": True},
    ], key=lambda x: -x["val"])
    e31_f = sorted([
        {"id": "31f", "label": "3.1 SIFT\n(终版)", "val": 100.0, "col": C_AMBER},
        {"id": "21f", "label": "2.1 HOG\n(终版)",  "val": 87.8,  "col": C_BLUE},
        {"id": "22f", "label": "2.2 ResNet\n(终版)","val": 65.9,  "col": C_ORANGE},
        {"id": "31b", "label": "3.1 SIFT\n(灰度基线)","val": 65.9, "col": C_AMBER_LT, "light": True},
    ], key=lambda x: (-x["val"], 0 if x["id"]=="22f" else 1))
    plot_leapfrog(
        e31_v, e31_f, "31b", "31f", C_AMBER,
        [(C_AMBER, "3.1 通用关键点 (SIFT)"), (C_BLUE, "2.1 传统全局 (HOG)"), (C_ORANGE, "2.2 深度全局 (ResNet50)")],
        "p39_aa_31_sift.png"
    )

    # 3.2 AA Leaderboard (5 bars per side: 3.2 final, 3.1 final, 2.1 final, 2.2 final, 3.2 base)
    e32_v = sorted([
        {"id": "32f", "label": "3.2 血管\n(终版)",  "val": 100.0, "col": C_GREEN},
        {"id": "31f", "label": "3.1 SIFT\n(终版)",  "val": 100.0, "col": C_AMBER},
        {"id": "21f", "label": "2.1 HOG\n(终版)",   "val": 100.0, "col": C_BLUE},
        {"id": "22f", "label": "2.2 ResNet\n(终版)","val": 95.0,  "col": C_ORANGE},
        {"id": "32b", "label": "3.2 血管\n(基线)",  "val": 90.0,  "col": C_GREEN_LT, "light": True},
    ], key=lambda x: (-x["val"], ["32f", "31f", "21f", "22f", "32b"].index(x["id"])))
    e32_f = sorted([
        {"id": "31f", "label": "3.1 SIFT\n(终版)",  "val": 100.0, "col": C_AMBER},
        {"id": "32f", "label": "3.2 血管\n(终版)",  "val": 97.6,  "col": C_GREEN},
        {"id": "21f", "label": "2.1 HOG\n(终版)",   "val": 87.8,  "col": C_BLUE},
        {"id": "22f", "label": "2.2 ResNet\n(终版)","val": 65.9,  "col": C_ORANGE},
        {"id": "32b", "label": "3.2 血管\n(基线)",  "val": 53.7,  "col": C_GREEN_LT, "light": True},
    ], key=lambda x: -x["val"])
    plot_leapfrog(
        e32_v, e32_f, "32b", "32f", C_GREEN,
        [(C_GREEN, "3.2 血管结构关键点"), (C_AMBER, "3.1 通用关键点 (SIFT)"), (C_BLUE, "2.1 传统全局 (HOG)"), (C_ORANGE, "2.2 深度全局 (ResNet50)")],
        "p39_aa_leapfrog_3routes.png"
    )

    # 3.3 AA Leaderboard (Vistel 4 bars excl. SR; FIRE 5 bars incl. SR)
    v_ents = [
        {"rid": "3.2", "label": "3.2 血管结构", "val": 100.0, "col": C_GREEN},
        {"rid": "3.1", "label": "3.1 SIFT",     "val": 100.0, "col": C_AMBER},
        {"rid": "2.1", "label": "2.1 HOG",      "val": 100.0, "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50", "val": 95.0,  "col": C_ORANGE},
    ]
    f_ents = [
        {"rid": "3.3", "label": "3.3 SuperRetina", "val": 100.0, "col": C_VIOLET},
        {"rid": "3.1", "label": "3.1 SIFT",        "val": 100.0, "col": C_AMBER},
        {"rid": "3.2", "label": "3.2 血管结构",    "val": 97.6,  "col": C_GREEN},
        {"rid": "2.1", "label": "2.1 HOG",         "val": 87.8,  "col": C_BLUE},
        {"rid": "2.2", "label": "2.2 ResNet50",    "val": 65.9,  "col": C_ORANGE},
    ]
    bw, xlim_pad, y_max = 0.56, 0.62, 118.0
    span_v = (len(v_ents) - 1) + 2 * xlim_pad
    span_f = (len(f_ents) - 1) + 2 * xlim_pad
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.25), dpi=300, sharey=True,
                                   gridspec_kw={"width_ratios": [span_v, span_f]})
    fig.patch.set_facecolor("white")
    rx = 0.068
    ry = rx * (y_max / span_f) * (5.9 / 3.4)
    for ax, ttl, ents in [(ax1, "Vistel（40 眼 · 纯 RGB 输入）", v_ents), (ax2, "FIRE（41 眼 · 纯 RGB 输入）", f_ents)]:
        ax.set_facecolor("white")
        ax.set_title(ttl, fontsize=12.0, fontweight="bold", color=C_INK, pad=10)
        ax.grid(axis="y", ls="--", alpha=0.32, color="#B8C2CE", zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#DCE2EA"); ax.spines["bottom"].set_color("#C5CDD8"); ax.spines["bottom"].set_linewidth(1.1)
        xs = np.arange(len(ents), dtype=float)
        for i, e in enumerate(ents):
            draw_top_rounded_bar(ax, xs[i], e["val"], bw, e["col"], rx=rx, ry=ry, zorder=3)
            ax.text(xs[i], e["val"] * 0.50, f"{e['val']:.1f}", ha="center", va="center",
                    fontsize=11.0, fontweight="bold", color="white", zorder=4)
            if e["rid"] == "3.3":
                ax.text(xs[i], e["val"] + 2.6, "★ EER 0%", ha="center", va="bottom",
                        fontsize=9.2, fontweight="bold", color=C_VIOLET, zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels([e["label"] for e in ents], fontsize=9.1, fontweight="bold", color=C_INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-xlim_pad, (len(ents) - 1) + xlim_pad)
        ax.set_ylim(0, y_max); ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.tick_params(axis="y", labelsize=9.6, colors=C_MUTED)
    ax1.set_ylabel("Top-1 准确率 (%)", fontsize=10.6, color=C_BODY)
    legend_handles = [
        Patch(facecolor=C_VIOLET, label="3.3 SuperRetina"),
        Patch(facecolor=C_AMBER,  label="3.1 SIFT"),
        Patch(facecolor=C_GREEN,  label="3.2 血管结构"),
        Patch(facecolor=C_BLUE,   label="2.1 HOG"),
        Patch(facecolor=C_ORANGE, label="2.2 ResNet50"),
    ]
    fig.legend(handles=legend_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=5, fontsize=9.2, handlelength=1.15, columnspacing=1.35)
    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.2)
    plt.savefig(ASSETS_DIR / "p46_aa_4routes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET AA] p46_aa_4routes.png (5 routes!)")


def make_ch4_pareto_5routes():
    """Updated Ch.4 Pareto scatter plot with ALL 5 standalone routes (including 3.1 SIFT @ 3578 ms, 100.0%)."""
    fig, ax = plt.subplots(figsize=(10.6, 4.15), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    ax.add_patch(Rectangle((0.15, 85.0), 59.85, 22.0, facecolor="#EFF8F2", edgecolor="none", alpha=0.80, zorder=0))
    ax.text(0.19, 104.0, "高准确率、低耗时区域", fontsize=9.0, fontweight="bold", color=C_GREEN, va="top", zorder=1)

    pts = [
        (0.35,   87.8, "2.1 HOG\n(0.35 ms · 87.8%)",                      C_BLUE,    1.22, -4.4, "left"),
        (0.42,   65.9, "2.2 ResNet50\n(0.42 ms · 65.9%)",                 C_ORANGE,  1.25,  0.0, "left"),
        (45.2,  100.0, "3.3 SuperRetina (knn=0.80)\n(45.2 ms · 100.0%)",  C_VIOLET,  0.76, -8.2, "right"),
        (91.3,   97.6, "3.2 血管结构\n(91.3 ms · 97.6%)",                  C_GREEN,   1.12, -8.8, "center"),
        (143.2, 100.0, "3.3 原版 0.90\n(143 ms)",                         "#9678C4", 1.25,  3.2, "left"),
        (3578.0,100.0, "3.1 SIFT\n(3578 ms · 100.0%)",                    C_AMBER,   0.85, -8.2, "right"),
    ]

    ax.plot([0.35, 45.2, 3578.0], [87.8, 100.0, 100.0], ls=":", lw=1.8, color="#4A5568", zorder=2)

    for lat, acc, lbl, col, xm, dy, ha in pts:
        ax.scatter([lat], [acc], s=95, color=col, edgecolor="white", lw=1.6, zorder=5)
        ax.text(lat * xm, acc + dy, lbl, ha=ha, va="center", fontsize=8.7, fontweight="bold", color=col, linespacing=1.25, zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.15, 7200.0); ax.set_ylim(58, 108)
    ax.set_xticks([0.2, 1, 5, 20, 100, 500, 3000])
    ax.set_xticklabels(["0.2 ms", "1 ms", "5 ms", "20 ms", "100 ms", "500 ms", "3000 ms"], fontsize=9.2, color=C_INK)
    ax.set_yticks([60, 70, 80, 90, 100]); ax.tick_params(axis="y", labelsize=9.6, colors=C_MUTED)
    ax.set_xlabel("FIRE 1:81 匹配耗时（对数刻度）", fontsize=10.0, color=C_BODY, labelpad=6)
    ax.set_ylabel("FIRE Top-1 准确率 (%)", fontsize=10.2, color=C_BODY)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(True, which="major", axis="y", ls="--", alpha=0.35, color="#B8C2CE", zorder=0)
    ax.grid(True, which="major", axis="x", ls=":", alpha=0.25, color="#CFD6DF", zorder=0)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE,   ms=8, label="2.1 HOG"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, ms=8, label="2.2 ResNet50"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_AMBER,  ms=8, label="3.1 SIFT"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN,  ms=8, label="3.2 血管结构"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VIOLET, ms=8, label="3.3 SuperRetina"),
        Line2D([0], [0], ls=":", color="#4A5568", lw=1.8, label="Pareto 前沿"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=6, fontsize=8.8, handletextpad=0.40, columnspacing=1.15)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(ASSETS_DIR / "p49_aa_pareto.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET Ch4] p49_aa_pareto.png (all 5 routes!)")


if __name__ == "__main__":
    make_all_sift_visuals()
    make_p36_strategy_bars()
    make_aa_charts_5routes()
    make_ch4_pareto_5routes()
    print("ALL Section 3.1 + 5-route charts generated successfully!")
