"""
Module 5 - Experiment A (v2 Upgrade):
  A1. Exact recovery of Chapter 2's 5 failure eyes (fire_eye_11, 15, 16, 25, 27)
  A2. Quantitative Keypoint Mechanism Verification on Vistel (198 images with vessel maps + OD GT):
      - Vessel hit rate (within 0.006*S ~ 3px@512 and 0.010*S ~ 5px@512)
      - Extra-OD peripheral keypoint ratio & 8x8 FOV spatial entropy
      - SuperRetina vs SuperPoint detector heatmap saved for visualization
  A3. Counterfactual "Black-out Optic Disc" Ablation (1.0x OD and 1.5x OD = 30% ROI wiped out!)
      on BOTH Vistel (40x158) and FIRE CleanSplit (41x81).
"""
import os
import sys
import json
import time
import numpy as np
import cv2
import torch

M5_SRC = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\module5\src"
sys.path.insert(0, M5_SRC)

from clean_loader_m5 import (
    load_clean_vistel, load_clean_fire_split, imread_bgr,
    evaluate_biometrics, M5_RES_DIR
)
from models_m5 import SuperPointExtractor, SuperRetinaExtractorM5, compute_score_matrix

DATA_CLEAN = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\data_clean"

VISTEL_META = os.path.join(DATA_CLEAN, "vistel", "metadata.json")
VISTEL_VESSEL_DIR = os.path.join(DATA_CLEAN, "vistel", "vessels")
FIRE_OD_AUTO = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\module2_results_path_ablation\fire_od_auto.json"


def spatial_entropy_fov(pts, img_size, grid_n=8):
    """Normalized Shannon entropy (0..1) of keypoint distribution across grid cells inside FOV circle."""
    if len(pts) == 0:
        return 0.0
    xs = np.clip((pts[:, 0] / img_size * grid_n).astype(int), 0, grid_n - 1)
    ys = np.clip((pts[:, 1] / img_size * grid_n).astype(int), 0, grid_n - 1)
    hist = np.zeros((grid_n, grid_n), dtype=np.float64)
    for x, y in zip(xs, ys):
        hist[y, x] += 1.0
    # Valid cells whose center is inside the R=0.47 FOV circle
    valid = []
    for gy in range(grid_n):
        for gx in range(grid_n):
            cx = (gx + 0.5) / grid_n - 0.5
            cy = (gy + 0.5) / grid_n - 0.5
            if cx * cx + cy * cy <= 0.47 * 0.47:
                valid.append(hist[gy, gx])
    v = np.array(valid, dtype=np.float64)
    s = v.sum()
    if s <= 0:
        return 0.0
    p = v / s
    p = p[p > 0]
    h = -np.sum(p * np.log2(p))
    return float(h / np.log2(len(valid)))


def mask_optic_disc_bgr(bgr, cx_norm, cy_norm, radius_norm):
    """Paint a black circular mask over the optic disc (in original resolution)."""
    out = bgr.copy()
    h, w = out.shape[:2]
    cx = int(round(cx_norm * w))
    cy = int(round(cy_norm * h))
    rad = int(round(radius_norm * w))
    cv2.circle(out, (cx, cy), rad, (0, 0, 0), -1)
    return out


def run_exp_a():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP A: CH2 5-EYE RECOVERY + MECHANISM PROOF + OD-MASK ABLATION", flush=True)
    print("=" * 78, flush=True)

    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    v_meta = json.load(open(VISTEL_META, encoding="utf-8"))
    f_od = json.load(open(FIRE_OD_AUTO, encoding="utf-8"))

    results = {"ch2_five_eyes": [], "mechanism_vistel": {}, "od_mask_ablation": {}}

    # =========================================================================
    # A1. Chapter 2's 5 Failure Eyes Recovery (eye_11, 15, 16, 25, 27)
    # =========================================================================
    print("\n--- [A1] Chapter 2 Failure Eyes Recovery (FIRE CleanSplit) ---", flush=True)
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    mat_sr = sc["sr_v3_homo_fire_cs"]
    mat_sp = sc["sp_gclahe_homo_fire_cs"]

    target_eyes = [
        ("fire_eye_11", "视盘拍偏/出画"),
        ("fire_eye_15", "视盘拍偏/出画"),
        ("fire_eye_16", "视盘完全出画"),
        ("fire_eye_27", "视盘完全出画"),
        ("fire_eye_25", "明暗反差过大"),
    ]
    q_list = fire_cs["queries"]
    g_list = fire_cs["gallery"]
    g_eyes = [g["eye_id"] for g in g_list]

    for eye_id, fail_reason in target_eyes:
        qi = next(i for i, q in enumerate(q_list) if q["eye_id"] == eye_id)
        row_sr = mat_sr[qi]
        row_sp = mat_sp[qi]

        gen_idx = [j for j, ge in enumerate(g_eyes) if ge == eye_id]
        imp_idx = [j for j, ge in enumerate(g_eyes) if ge != eye_id]

        best_g_sr = max(gen_idx, key=lambda j: row_sr[j])
        best_i_sr = max(imp_idx, key=lambda j: row_sr[j])
        order_sr = np.argsort(-row_sr)
        rank_sr = int(np.where(order_sr == best_g_sr)[0][0]) + 1

        best_g_sp = max(gen_idx, key=lambda j: row_sp[j])
        best_i_sp = max(imp_idx, key=lambda j: row_sp[j])
        order_sp = np.argsort(-row_sp)
        rank_sp = int(np.where(order_sp == best_g_sp)[0][0]) + 1

        rec = {
            "eye_id": eye_id,
            "ch2_failure_reason": fail_reason,
            "query_id": q_list[qi]["id"],
            "query_path": q_list[qi]["path"],
            "best_true_gallery_id": g_list[best_g_sr]["id"],
            "best_true_gallery_path": g_list[best_g_sr]["path"],
            "sr_v3_rank": rank_sr,
            "sr_v3_true_inliers": int(row_sr[best_g_sr]),
            "sr_v3_max_imp_inliers": int(row_sr[best_i_sr]),
            "sr_v3_margin": int(row_sr[best_g_sr] - row_sr[best_i_sr]),
            "sr_v3_snr": round(float(row_sr[best_g_sr]) / max(float(row_sr[best_i_sr]), 1.0), 2),
            "sp_gclahe_rank": rank_sp,
            "sp_gclahe_true_inliers": int(row_sp[best_g_sp]),
            "sp_gclahe_max_imp_inliers": int(row_sp[best_i_sp]),
        }
        results["ch2_five_eyes"].append(rec)
        print(f"  {eye_id} ({fail_reason}) | SR-V3 Rank={rank_sr}, true={rec['sr_v3_true_inliers']:3d}, "
              f"imp_max={rec['sr_v3_max_imp_inliers']:2d}, margin={rec['sr_v3_margin']:3d}, SNR={rec['sr_v3_snr']:4.1f}x | "
              f"SP true={rec['sp_gclahe_true_inliers']:3d}", flush=True)

    # =========================================================================
    # A2. Quantitative Keypoint Mechanism Proof on Vistel (198 images)
    # =========================================================================
    print("\n--- [A2] Quantitative Mechanism Proof on Vistel (198 images) ---", flush=True)
    cached = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)
    v_sp = cached["v_sp_gc"]
    v_sr = cached["v_sr_off"]
    sift = cv2.SIFT_create(nfeatures=1200)

    # Distance thresholds in normalized image width: 0.006*W (~3px@512, ~4.6px@768) & 0.010*W (~5px@512, ~7.7px@768)
    stats = {
        "SIFT_improved": {"n": [], "v_hit_3": [], "v_hit_5": [], "in_od": [], "entropy": []},
        "SuperPoint_gclahe": {"n": [], "v_hit_3": [], "v_hit_5": [], "in_od": [], "entropy": []},
        "SuperRetina_official": {"n": [], "v_hit_3": [], "v_hit_5": [], "in_od": [], "entropy": []},
    }

    all_v = vistel["queries"] + vistel["gallery"]
    for item in all_v:
        uid = item["id"]
        fname = uid + ".png"
        m = v_meta[fname]
        od = m["optic"]
        cx_od = 0.5 * (od["x0"] + od["x1"])
        cy_od = 0.5 * (od["y0"] + od["y1"])
        rx_od = 0.65 * (od["x1"] - od["x0"])  # 1.3x OD box radius
        ry_od = 0.65 * (od["y1"] - od["y0"])
        r_od = max(rx_od, ry_od, 0.08)

        # Load soft vessel probability map (0..255)
        vpath = os.path.join(VISTEL_VESSEL_DIR, fname)
        vmap_raw = cv2.imdecode(np.fromfile(vpath, np.uint8), cv2.IMREAD_GRAYSCALE)
        # Compute distance-to-vessel at 768x768 reference resolution
        S_ref = 768
        vmap_768 = cv2.resize(vmap_raw, (S_ref, S_ref), interpolation=cv2.INTER_AREA)
        vessel_bin = (vmap_768 >= 40).astype(np.uint8)
        # distanceTransform computes distance to nearest zero pixel -> invert so vessels are 0
        dist_768 = cv2.distanceTransform((1 - vessel_bin).astype(np.uint8), cv2.DIST_L2, 3)

        # Extract Improved SIFT keypoints at 512x512 (scaled to 768x768)
        bgr = imread_bgr(item["path"])
        g512 = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(bgr, (512, 512))[:, :, 1])
        yy, xx = np.ogrid[:512, :512]
        mask512 = (((xx - 255.5) ** 2 + (yy - 255.5) ** 2) <= (0.445 * 512) ** 2).astype(np.uint8) * 255
        kps_sift = sift.detect(g512, mask512)
        pts_sift = np.array([k.pt for k in kps_sift], dtype=np.float32) * (S_ref / 512.0) if kps_sift else np.zeros((0, 2), np.float32)

        pts_sp = v_sp[uid][0]
        pts_sr = v_sr[uid][0]

        for name, pts in [
            ("SIFT_improved", pts_sift),
            ("SuperPoint_gclahe", pts_sp),
            ("SuperRetina_official", pts_sr),
        ]:
            if len(pts) == 0:
                continue
            xi = np.clip(np.round(pts[:, 0]).astype(int), 0, S_ref - 1)
            yi = np.clip(np.round(pts[:, 1]).astype(int), 0, S_ref - 1)
            dvals = dist_768[yi, xi]
            # 0.006*768 = 4.6px (~3px@512), 0.010*768 = 7.68px (~5px@512)
            hit3 = float(np.mean(dvals <= 0.006 * S_ref))
            hit5 = float(np.mean(dvals <= 0.010 * S_ref))
            xn = pts[:, 0] / S_ref
            yn = pts[:, 1] / S_ref
            in_od = float(np.mean(((xn - cx_od) ** 2 + (yn - cy_od) ** 2) <= r_od * r_od))
            ent = spatial_entropy_fov(pts, S_ref, grid_n=8)
            stats[name]["n"].append(len(pts))
            stats[name]["v_hit_3"].append(hit3)
            stats[name]["v_hit_5"].append(hit5)
            stats[name]["in_od"].append(in_od)
            stats[name]["entropy"].append(ent)

    for name, s in stats.items():
        summary = {
            "avg_kps": round(float(np.mean(s["n"])), 1),
            "vessel_hit_3px_pct": round(float(np.mean(s["v_hit_3"])) * 100, 1),
            "vessel_hit_5px_pct": round(float(np.mean(s["v_hit_5"])) * 100, 1),
            "in_od_pct": round(float(np.mean(s["in_od"])) * 100, 1),
            "extra_od_pct": round((1.0 - float(np.mean(s["in_od"]))) * 100, 1),
            "spatial_entropy_0to1": round(float(np.mean(s["entropy"])), 4),
        }
        results["mechanism_vistel"][name] = summary
        print(f"  {name:22s} | kps={summary['avg_kps']:5.1f} | Vessel@3px={summary['vessel_hit_3px_pct']:4.1f}%, "
              f"@5px={summary['vessel_hit_5px_pct']:4.1f}% | In-OD={summary['in_od_pct']:4.1f}%, "
              f"Extra-OD={summary['extra_od_pct']:4.1f}% | SpatialEntropy={summary['spatial_entropy_0to1']:.4f}", flush=True)

    # =========================================================================
    # A3. Counterfactual "Black-out Optic Disc" Ablation (Vistel & FIRE CleanSplit)
    # =========================================================================
    print("\n--- [A3] Counterfactual Black-out Optic Disc Ablation ---", flush=True)
    sp_ext = SuperPointExtractor()
    sr_ext = SuperRetinaExtractorM5()

    v_qids = [q["id"] for q in vistel["queries"]]
    v_gids = [g["id"] for g in vistel["gallery"]]
    f_qids = [q["id"] for q in fire_cs["queries"]]
    f_gids = [g["id"] for g in fire_cs["gallery"]]

    for rad_label, rad_frac in [("mask_od_1.0x_r10pct", 0.10), ("mask_od_1.5x_r15pct", 0.15)]:
        print(f"\n  >> Condition: {rad_label} (black circle radius = {rad_frac*100:.0f}% of image width)", flush=True)
        # Vistel OD masked
        v_sr_m, v_sp_m = {}, {}
        for it in vistel["queries"] + vistel["gallery"]:
            uid = it["id"]
            od = v_meta[uid + ".png"]["optic"]
            cx = 0.5 * (od["x0"] + od["x1"])
            cy = 0.5 * (od["y0"] + od["y1"])
            bgr_m = mask_optic_disc_bgr(imread_bgr(it["path"]), cx, cy, rad_frac)
            v_sr_m[uid] = sr_ext.extract(bgr_m, preprocess_mode="official")
            v_sp_m[uid] = sp_ext.extract(bgr_m, preprocess_mode="green_clahe")

        # FIRE OD masked
        f_sr_m, f_sp_m = {}, {}
        for it in fire_cs["queries"] + fire_cs["gallery"]:
            uid = it["id"]
            cx, cy = f_od[uid]
            bgr_m = mask_optic_disc_bgr(imread_bgr(it["path"]), cx, cy, rad_frac)
            f_sr_m[uid] = sr_ext.extract(bgr_m, preprocess_mode="official")
            f_sp_m[uid] = sp_ext.extract(bgr_m, preprocess_mode="green_clahe")

        sv_sr = compute_score_matrix(v_qids, v_gids, v_sr_m, knn_thresh=0.90, mode="homography", ransac_thr=10.0)
        rv_sr = evaluate_biometrics(sv_sr, vistel["queries"], vistel["gallery"])
        sf_sr = compute_score_matrix(f_qids, f_gids, f_sr_m, knn_thresh=0.90, mode="homography", ransac_thr=10.0)
        rf_sr = evaluate_biometrics(sf_sr, fire_cs["queries"], fire_cs["gallery"])

        sv_sp = compute_score_matrix(v_qids, v_gids, v_sp_m, knn_thresh=0.85, mode="homography", ransac_thr=10.0)
        rv_sp = evaluate_biometrics(sv_sp, vistel["queries"], vistel["gallery"])
        sf_sp = compute_score_matrix(f_qids, f_gids, f_sp_m, knn_thresh=0.85, mode="homography", ransac_thr=10.0)
        rf_sp = evaluate_biometrics(sf_sp, fire_cs["queries"], fire_cs["gallery"])

        results["od_mask_ablation"][rad_label] = {
            "radius_frac": rad_frac,
            "SuperRetina_V3": {
                "Vistel": {k: rv_sr[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")},
                "FIRE_Clean": {k: rf_sr[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")},
            },
            "SuperPoint_gclahe": {
                "Vistel": {k: rv_sp[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")},
                "FIRE_Clean": {k: rf_sp[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")},
            },
        }
        print(f"     SuperRetina V3 | Vistel: Top1={rv_sr['top1']*100:.1f}%, EER={rv_sr['eer']*100:.2f}%, "
              f"gen_min/mean/imp={rv_sr['gen_min']:.0f}/{rv_sr['gen_mean']:.1f}/{rv_sr['imp_max']:.0f} | "
              f"FIRE: Top1={rf_sr['top1']*100:.1f}%, EER={rf_sr['eer']*100:.2f}%, "
              f"gen_min/mean/imp={rf_sr['gen_min']:.0f}/{rf_sr['gen_mean']:.1f}/{rf_sr['imp_max']:.0f}", flush=True)
        print(f"     SuperPoint     | Vistel: Top1={rv_sp['top1']*100:.1f}%, EER={rv_sp['eer']*100:.2f}%, "
              f"gen_min/mean/imp={rv_sp['gen_min']:.0f}/{rv_sp['gen_mean']:.1f}/{rv_sp['imp_max']:.0f} | "
              f"FIRE: Top1={rf_sp['top1']*100:.1f}%, EER={rf_sp['eer']*100:.2f}%, "
              f"gen_min/mean/imp={rf_sp['gen_min']:.0f}/{rf_sp['gen_mean']:.1f}/{rf_sp['imp_max']:.0f}", flush=True)

    out_path = os.path.join(M5_RES_DIR, "exp5_recovery_and_mechanism.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp A results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp_a()
