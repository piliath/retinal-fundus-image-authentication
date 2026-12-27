"""
Generate clean, high-contrast, white-canvas-ready visual assets for the unified white 10-slide PPTX deck.
Zero matplotlib suptitles or redundant legends — unified Microsoft YaHei labels live natively in PPTX.
"""
import os
import sys
import csv
import json
import math
import hashlib
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from ml_preprocess import imread_bgr, imread_gray, apply_strict_inscribed_circle

RAW_FIRE_IMG = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\FIRE\Images"
RAW_VISTEL_IMG = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\vistel_staff_fundus\ImageData_mask"
CLEAN_ROOT = os.path.join(PROJECT_DIR, "data_clean")
ASSETS_DIR = os.path.join(PROJECT_DIR, "ppt_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def save_png(name: str, arr: np.ndarray):
    path = os.path.join(ASSETS_DIR, name)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(path)
    print("  [ASSET]", name, arr.shape)


def boost_fundus(bgr: np.ndarray, size: int = 900) -> np.ndarray:
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    out[cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) <= 5] = 0
    return out


def to_circle_bgra(bgr: np.ndarray, size: int = 420, r_frac: float = 0.466, pad_frac: float = 0.028) -> np.ndarray:
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:size, :size]
    dist = np.hypot(xx - (size - 1) * 0.5, yy - (size - 1) * 0.5)
    # Soft 1.2px anti-aliased circular alpha edge for razor-smooth appearance on pure white!
    r_px = r_frac * size
    alpha = np.clip((r_px - dist + 0.6) / 1.2, 0.0, 1.0)
    alpha_u8 = (alpha * 255).astype(np.uint8)
    pad = int(pad_frac * size)
    return np.dstack([im, alpha_u8])[pad:size - pad, pad:size - pad]


def make_assets():
    print("Generating white-canvas PPT assets in:", ASSETS_DIR)
    v_meta = json.load(open(os.path.join(CLEAN_ROOT, "vistel", "metadata.json"), encoding="utf-8"))

    # ------------------------------------------------------------
    # 1. Cover & P4 Anatomy Hero (anti-aliased transparent circular eye on white!)
    # ------------------------------------------------------------
    v14_path = os.path.join(CLEAN_ROOT, "vistel", "query", "vistel14_left_0.png")
    v14_boost = boost_fundus(imread_bgr(v14_path), 900)
    pad_frac = 0.028
    v14_circ = to_circle_bgra(v14_boost, size=900, r_frac=0.466, pad_frac=pad_frac)
    save_png("cover_eye.png", v14_circ)
    save_png("p4_anatomy_eye_white.png", v14_circ)

    # Exact landmark coordinates remapped after symmetric pad_frac crop!
    odf = v_meta["vistel14_left_0.png"]
    def remap(v):
        return (v - pad_frac) / (1.0 - 2.0 * pad_frac)

    o, fv = odf["optic"], odf["fovea"]
    crop_lm = {
        "optic": {"x0": remap(o["x0"]), "y0": remap(o["y0"]), "x1": remap(o["x1"]), "y1": remap(o["y1"])},
        "fovea": {"x": remap(fv["x"]), "y": remap(fv["y"])},
        "vessel": {"x": remap(0.48), "y": remap(0.24)},
    }
    with open(os.path.join(ASSETS_DIR, "p4_landmarks_crop.json"), "w", encoding="utf-8") as f:
        json.dump(crop_lm, f, indent=2)

    # ------------------------------------------------------------
    # 2. P5 Dataset samples (all 6 as crisp anti-aliased circles floating on white!)
    # ------------------------------------------------------------
    for tag, orig_fn in [("S", "S01_1.jpg"), ("P", "P04_2.jpg"), ("A", "A01_1.jpg")]:
        im = apply_strict_inscribed_circle(imread_bgr(os.path.join(RAW_FIRE_IMG, orig_fn)), 0.462)
        save_png(f"p5_fire_{tag}.png", to_circle_bgra(im, size=420, r_frac=0.460))

    save_png("p5_vistel_rgb.png", to_circle_bgra(imread_bgr(v14_path), size=420, r_frac=0.466))

    v14_ves = cv2.resize(imread_gray(os.path.join(CLEAN_ROOT, "vistel", "vessels", "vistel14_left_0.png")),
                         (420, 420), interpolation=cv2.INTER_AREA)
    ves_vis = np.zeros((420, 420, 3), dtype=np.uint8)
    ves_vis[:, :] = [24, 20, 18]  # Deep charcoal interior so white/teal vessels glow cleanly inside circle
    v_norm = np.clip((v14_ves.astype(np.float32) / 255.0) ** 0.72, 0, 1)
    ves_vis[:, :, 0] = np.clip(24 + v_norm * 225, 0, 255).astype(np.uint8)
    ves_vis[:, :, 1] = np.clip(20 + v_norm * 235, 0, 255).astype(np.uint8)
    ves_vis[:, :, 2] = np.clip(18 + v_norm * 175, 0, 255).astype(np.uint8)
    save_png("p5_vistel_vessel.png", to_circle_bgra(ves_vis, size=420, r_frac=0.466))

    v14_od = cv2.resize(imread_bgr(v14_path), (420, 420), interpolation=cv2.INTER_AREA)
    cv2.rectangle(v14_od, (int(o["x0"]*420), int(o["y0"]*420)), (int(o["x1"]*420), int(o["y1"]*420)), (0, 215, 255), 3)
    ox, oy = int((o["x0"]+o["x1"])*0.5*420), int((o["y0"]+o["y1"])*0.5*420)
    fx, fy = int(fv["x"]*420), int(fv["y"]*420)
    cv2.line(v14_od, (ox, oy), (fx, fy), (255, 230, 0), 2, cv2.LINE_AA)
    cv2.circle(v14_od, (ox, oy), 5, (0, 215, 255), -1)
    cv2.circle(v14_od, (fx, fy), 6, (255, 230, 0), -1)
    save_png("p5_vistel_odf.png", to_circle_bgra(v14_od, size=420, r_frac=0.466))

    # ------------------------------------------------------------
    # 3. P6 Split Visual Thumbnails (pick a Vistel eye with >=4 photos + a FIRE eye with >=4 photos)
    # ------------------------------------------------------------
    v_gal_files = sorted(os.listdir(os.path.join(CLEAN_ROOT, "vistel", "gallery")))
    v_by_eye = {}
    for fn in v_gal_files:
        eid = "_".join(fn.split("_")[:2])
        v_by_eye.setdefault(eid, []).append(fn)
    chosen_ve = next(eid for eid, fns in sorted(v_by_eye.items()) if len(fns) >= 3 and os.path.exists(os.path.join(CLEAN_ROOT, "vistel", "query", f"{eid}_0.png")))
    save_png("p6_v_0.png", to_circle_bgra(imread_bgr(os.path.join(CLEAN_ROOT, "vistel", "query", f"{chosen_ve}_0.png")), 220))
    for k, fn in enumerate(v_by_eye[chosen_ve][:3], start=1):
        save_png(f"p6_v_{k}.png", to_circle_bgra(imread_bgr(os.path.join(CLEAN_ROOT, "vistel", "gallery", fn)), 220))

    # Find a FIRE eye with >= 3 unique clean images for P6 visual
    f_rows = list(csv.DictReader(open(os.path.join(CLEAN_ROOT, "fire", "manifest_unique.csv"), encoding="utf-8-sig")))
    f_by_eye = {}
    for r in f_rows:
        f_by_eye.setdefault(r["eye_id"], []).append(r)
    chosen_eye = next(rs for eid, rs in sorted(f_by_eye.items()) if len(rs) >= 4)
    q_row = [r for r in chosen_eye if r["clean_split"] == "query"][0]
    g_rows = [r for r in chosen_eye if r["clean_split"] == "gallery"][:3]
    for tag, row in [("q", q_row), ("g1", g_rows[0]), ("g2", g_rows[1]), ("g3", g_rows[2])]:
        p = os.path.join(CLEAN_ROOT, "fire", row["rel_split_path"].replace("/", os.sep))
        save_png(f"p6_f_{tag}.png", to_circle_bgra(imread_bgr(p), 220, r_frac=0.460))

    # ------------------------------------------------------------
    # 4. P7 Vistel 6 Resolutions x Staff Clustering Chart (pure white, clean!)
    # ------------------------------------------------------------
    res_staff = {}
    for fn in sorted(os.listdir(RAW_VISTEL_IMG)):
        if not fn.lower().endswith(".jpg"):
            continue
        staff = fn.split("_")[0]
        im = imread_gray(os.path.join(RAW_VISTEL_IMG, fn))
        key = f"{im.shape[1]}×{im.shape[0]}"
        res_staff.setdefault(key, []).append(staff)

    items = sorted(res_staff.items(), key=lambda x: len(x[1]))  # ascending so largest sits at top
    labels = [k for k, _ in items]
    counts = [len(v) for _, v in items]
    n_staff = [len(set(v)) for _, v in items]
    bar_cols = ["#C62828" if ns == 1 else "#1E4E8C" for ns in n_staff]

    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, counts, height=0.56, color=bar_cols, alpha=0.90)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11, color="#14171A")
    ax.set_xlabel("图像数量（张）", fontsize=11, color="#3D444D", labelpad=8)
    ax.set_xlim(0, 195)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.tick_params(axis="x", labelsize=10, colors="#5A6473")

    for i, (cnt, ns) in enumerate(zip(counts, n_staff)):
        tag = f"  {cnt} 张（仅 {ns} 人专属）" if ns == 1 else f"  {cnt} 张（{ns} 人）"
        col = "#C62828" if ns == 1 else "#3D444D"
        ax.text(cnt + 2, i, tag, va="center", ha="left", fontsize=10.5,
                fontweight="bold" if ns == 1 else "normal", color=col)

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p7_vistel_res_dist.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET] p7_vistel_res_dist.png")

    # ------------------------------------------------------------
    # 5. P8 Dedup Side-by-Side Intuitive Contrast:
    #    Row 1: Re-encoded duplicate (P06_2 vs P33_1, MAE=0.13) -> uniform noise, NO vessels!
    #    Row 2: Closest real same-eye pair (S61_1 vs S61_2, MAE=2.66) -> sharp vessel ghosting!
    # ------------------------------------------------------------
    p06_2_path = os.path.join(RAW_FIRE_IMG, "P06_2.jpg")
    p33_1_path = os.path.join(RAW_FIRE_IMG, "P33_1.jpg")
    s61_1_path = os.path.join(RAW_FIRE_IMG, "S61_1.jpg")
    s61_2_path = os.path.join(RAW_FIRE_IMG, "S61_2.jpg")

    md5_info = {
        "P06_2.jpg": hashlib.md5(open(p06_2_path, "rb").read()).hexdigest(),
        "P33_1.jpg": hashlib.md5(open(p33_1_path, "rb").read()).hexdigest(),
        "S61_1.jpg": hashlib.md5(open(s61_1_path, "rb").read()).hexdigest(),
        "S61_2.jpg": hashlib.md5(open(s61_2_path, "rb").read()).hexdigest(),
    }
    with open(os.path.join(ASSETS_DIR, "p8_md5.json"), "w", encoding="utf-8") as f:
        json.dump(md5_info, f, indent=2)

    p06_2 = imread_bgr(p06_2_path)
    p33_1 = imread_bgr(p33_1_path)
    s61_1 = imread_bgr(s61_1_path)
    s61_2 = imread_bgr(s61_2_path)

    save_png("p8_p06_2_circ.png", to_circle_bgra(p06_2, 360, r_frac=0.460))
    save_png("p8_p33_1_circ.png", to_circle_bgra(p33_1, 360, r_frac=0.460))
    save_png("p8_s61_1_circ.png", to_circle_bgra(s61_1, 360, r_frac=0.460))
    save_png("p8_s61_2_circ.png", to_circle_bgra(s61_2, 360, r_frac=0.460))

    def make_diff_circle(im1, im2, gain=50.0, use_block_max=True):
        diff = np.abs(im1.astype(np.int16) - im2.astype(np.int16)).astype(np.uint8)
        dmax = np.max(diff, axis=2)
        damp = np.clip(dmax.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if use_block_max:
            h_d, w_d = damp.shape
            blk = 6
            hc, wc = (h_d // blk) * blk, (w_d // blk) * blk
            dblk = damp[:hc, :wc].reshape(hc // blk, blk, wc // blk, blk).max(axis=(1, 3))
            ds = cv2.resize(dblk, (360, 360), interpolation=cv2.INTER_AREA)
        else:
            ds = cv2.resize(damp, (360, 360), interpolation=cv2.INTER_AREA)
        vis = cv2.applyColorMap(ds, cv2.COLORMAP_INFERNO)
        vis[ds < 8] = [18, 16, 22]
        return to_circle_bgra(vis, 360, r_frac=0.460)

    # Same-scale or clear-scale visual:
    # Row 1: 50x amplified -> only uniform compression speckle, zero vessel structure!
    save_png("p8_diff_reencoded.png", make_diff_circle(p06_2, p33_1, gain=50.0, use_block_max=True))
    # Row 2: 8x amplified (so vascular ghosting isn't saturated white—vessels stand out razor sharp!)
    save_png("p8_diff_real_pair.png", make_diff_circle(s61_1, s61_2, gain=8.0, use_block_max=False))

    # ------------------------------------------------------------
    # 6. P9 & P10 Edge Artifacts & Cleaning Verification
    # ------------------------------------------------------------
    p06_raw_640 = cv2.resize(p06_2, (640, 640), interpolation=cv2.INTER_AREA)
    save_png("p9_fire_raw.png", p06_raw_640)
    save_png("p9_fire_notch_zoom_before.png", cv2.resize(p06_raw_640[45:200, 450:605], (420, 420), interpolation=cv2.INTER_CUBIC))

    # Clean P06_2
    p06_cln_path = None
    with open(os.path.join(CLEAN_ROOT, "fire", "dedup_mapping.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["orig_file"] == "P06_2.jpg":
                uid = row["unique_id"]
                break
    with open(os.path.join(CLEAN_ROOT, "fire", "manifest_unique.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["unique_id"] == uid:
                p06_cln_path = os.path.join(CLEAN_ROOT, "fire", row["rel_split_path"].replace("/", os.sep))
                break
    p06_cln_full = imread_bgr(p06_cln_path)
    p06_cln_640 = cv2.resize(p06_cln_full, (640, 640), interpolation=cv2.INTER_AREA)
    save_png("p10_fire_notch_zoom_after.png", cv2.resize(p06_cln_640[45:200, 450:605], (420, 420), interpolation=cv2.INTER_CUBIC))

    # 35x exterior brightness boost: JPG q=98 ringing vs Lossless PNG pure zero!
    ok, jpg_buf = cv2.imencode(".jpg", p06_cln_full, [cv2.IMWRITE_JPEG_QUALITY, 98])
    p06_jpg = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    H, W = p06_cln_full.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    outside = np.hypot(xx - (W - 1) * 0.5, yy - (H - 1) * 0.5) > (0.462 * W)
    y0, y1, x0, x1 = 380, 680, 2280, 2580
    out_crop = outside[y0:y1, x0:x1]

    def make_ring_vis(im_full):
        crop = im_full[y0:y1, x0:x1].copy()
        vis = (crop.astype(np.float32) * 0.45).astype(np.uint8)
        ext_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ext_amp = np.clip(ext_gray.astype(np.float32) * 35.0, 0, 255).astype(np.uint8)
        ext_col = cv2.applyColorMap(ext_amp, cv2.COLORMAP_HOT)
        ext_col[ext_amp == 0] = 0
        vis[out_crop] = ext_col[out_crop]
        return cv2.resize(vis, (360, 360), interpolation=cv2.INTER_NEAREST)

    save_png("p10_ring_jpeg98.png", make_ring_vis(p06_jpg))
    save_png("p10_ring_png_lossless.png", make_ring_vis(p06_cln_full))

    # Vistel before/after outer contour variance heatmaps at 840x840 (100% honest continuous mask, ZERO MORPH_OPEN!)
    def build_vistel_var_map(paths, thr, sz=840):
        sils = []
        for p in paths:
            g = imread_gray(p)
            m = (g > thr).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(m)
            if cnts:
                cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
            # Continuous float mask avoids hard >127 binary aliasing while keeping 100% of real rim jitter intact!
            sils.append(cv2.resize(filled.astype(np.float32) / 255.0, (sz, sz), interpolation=cv2.INTER_AREA))
        v_std = np.std(np.stack(sils, axis=0), axis=0)
        v_mean = np.mean(np.stack(sils, axis=0), axis=0)
        # Honest identical mapping for both before & after (no MORPH_OPEN erasing real rim noise!)
        std_u8 = np.clip((v_std - 0.03) / 0.24 * 255.0, 0, 255).astype(np.uint8)
        std_vis = cv2.dilate(std_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        hm = cv2.applyColorMap(std_vis, cv2.COLORMAP_HOT)
        hm[std_vis < 12] = 0
        hm[(std_vis < 12) & (v_mean > 0.95)] = [42, 44, 50]
        return hm

    v_raw_paths = [os.path.join(RAW_VISTEL_IMG, f) for f in sorted(os.listdir(RAW_VISTEL_IMG)) if f.lower().endswith(".jpg")]
    v_cln_paths = [os.path.join(CLEAN_ROOT, "vistel", sub, fn)
                   for sub in ("query", "gallery")
                   for fn in sorted(os.listdir(os.path.join(CLEAN_ROOT, "vistel", sub)))]
    hm_v_raw = build_vistel_var_map(v_raw_paths, thr=8, sz=840)
    hm_v_cln = build_vistel_var_map(v_cln_paths, thr=1, sz=840)
    save_png("p9_vistel_var_before.png", cv2.resize(hm_v_raw, (480, 480), interpolation=cv2.INTER_AREA))
    save_png("p10_vistel_var_after.png", cv2.resize(hm_v_cln, (480, 480), interpolation=cv2.INTER_AREA))
    # Corner zoom at 12:30-1:30 (square 280x280: y=0..280, x=390..670) -> shows BOTH flat top bar AND curved rim corner!
    y0_z, y1_z, x0_z, x1_z = 0, 280, 390, 670
    save_png("p9_vistel_var_zoom_before.png", cv2.resize(hm_v_raw[y0_z:y1_z, x0_z:x1_z], (420, 420), interpolation=cv2.INTER_CUBIC))
    save_png("p10_vistel_var_zoom_after.png", cv2.resize(hm_v_cln[y0_z:y1_z, x0_z:x1_z], (420, 420), interpolation=cv2.INTER_CUBIC))

    # P9 Harm 2: SIFT rim-contamination on A01_1 vs P06_2 (clean, crisp on white slide!)
    img_a = cv2.resize(imread_bgr(os.path.join(RAW_FIRE_IMG, "A01_1.jpg")), (512, 512), interpolation=cv2.INTER_AREA)
    img_b = cv2.resize(p06_2, (512, 512), interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=800)
    kpa, desa = sift.detectAndCompute(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), None)
    kpb, desb = sift.detectAndCompute(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), None)
    matches = sorted(cv2.BFMatcher(cv2.NORM_L2).match(desa, desb), key=lambda m: m.distance)[:80]
    def is_rim(kp):
        return math.hypot(kp.pt[0] - 255.5, kp.pt[1] - 255.5) > 0.425 * 512
    rim_m = [m for m in matches if is_rim(kpa[m.queryIdx]) or is_rim(kpb[m.trainIdx])]
    canvas = (np.hstack([img_a, img_b]).astype(np.float32) * 0.78).astype(np.uint8)
    for m in rim_m:
        p1 = (int(kpa[m.queryIdx].pt[0]), int(kpa[m.queryIdx].pt[1]))
        p2 = (int(kpb[m.trainIdx].pt[0]) + 512, int(kpb[m.trainIdx].pt[1]))
        cv2.line(canvas, p1, p2, (255, 235, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, 4, (0, 215, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 4, (0, 215, 255), -1, cv2.LINE_AA)
    save_png("p9_sift_rim_false_matches.png", canvas)

    # P10 Row 3: Pure Silhouette Shortcut Accuracy Before vs After (clean minimalist horizontal chart!)
    fig, ax = plt.subplots(figsize=(5.4, 1.90), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y = np.arange(2)
    h = 0.30
    before_vals = [17.5, 23.1]
    after_vals = [2.5, 2.4]
    ax.barh(y + h/2, before_vals, height=h, color="#C62828", alpha=0.88, label="清洗前")
    ax.barh(y - h/2, after_vals, height=h, color="#1E7A3E", alpha=0.88, label="清洗后")
    ax.axvline(2.5, color="#7A828E", linestyle="--", linewidth=1.1)
    ax.text(3.0, 1.48, "随机基线 ~2.5%", fontsize=8.5, color="#7A828E", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(["Vistel", "FIRE"], fontsize=10.5, color="#14171A", fontweight="bold")
    ax.set_ylim(-0.52, 1.68)
    ax.set_xlim(0, 29.5)
    ax.set_xlabel("零血管纯外圈检索 Top-1 (%)", fontsize=9.5, color="#3D444D")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CFD6DF")
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.tick_params(axis="x", labelsize=9, colors="#5A6473")
    for i, (bv, av) in enumerate(zip(before_vals, after_vals)):
        ax.text(bv + 0.6, i + h/2, f"{bv:.1f}%", va="center", fontsize=9.5, fontweight="bold", color="#C62828")
        ax.text(av + 0.6, i - h/2, f"{av:.1f}%", va="center", fontsize=9.5, fontweight="bold", color="#1E7A3E")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.12), fontsize=9, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p10_shortcut_before_after.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET] p10_shortcut_before_after.png")

    print("All white-canvas PPT assets generated successfully!")


if __name__ == "__main__":
    make_assets()
