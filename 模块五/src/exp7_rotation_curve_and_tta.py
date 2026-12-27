"""
Module 5 - Experiment B1 (v2 Upgrade):
  1. Fine-grained continuous rotation decay curve on FIRE CleanSplit (41x81):
     angles = [0, 5, 10, 15, 20, 25, 30, 45] degrees
     comparing:
       - Improved SIFT (rotation-canonicalized baseline)
       - SuperPoint (Green+CLAHE + Mutual + RANSAC-H)
       - SuperRetina V3 (Official single-pass, trained with hardcoded degrees=[-3, 3]!)
  2. Training-free Engineering Patch: Symmetric Multi-Angle Query TTA (gallery stays precomputed!)
       - SuperRetina V3 + TTA-3 (0, +30, -30 deg, knn=0.80)
       - SuperRetina V3 + TTA-5 (0, +20, -20, +40, -40 deg, knn=0.80)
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

from clean_loader_m5 import load_clean_fire_split, imread_bgr, evaluate_biometrics, M5_RES_DIR
from models_m5 import SuperPointExtractor, SuperRetinaExtractorM5, compute_score_matrix, match_pair_gpu, DEVICE


def rotate_bgr_clean(bgr, angle_deg):
    if abs(angle_deg) < 1e-6:
        return bgr
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def extract_sift_512(bgr, sift):
    S = 512
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(bgr, (S, S))[:, :, 1])
    yy, xx = np.ogrid[:S, :S]
    mask = (((xx - (S - 1) * 0.5) ** 2 + (yy - (S - 1) * 0.5) ** 2) <= (0.445 * S) ** 2).astype(np.uint8) * 255
    kps, desc = sift.detectAndCompute(g, mask)
    if not kps or desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    pts = np.array([k.pt for k in kps], dtype=np.float32)
    # RootSIFT
    desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(desc).astype(np.float32)
    # L2 normalize for cosine/L2 matching in match_pair_gpu
    desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-7)
    return pts, desc


def run_exp_b1():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP B1: CONTINUOUS ROTATION CURVE (0..45 DEG) + MULTI-ANGLE TTA", flush=True)
    print("=" * 78, flush=True)

    fire_cs = load_clean_fire_split()
    f_qids = [q["id"] for q in fire_cs["queries"]]
    f_gids = [g["id"] for g in fire_cs["gallery"]]

    cached = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)
    g_sp = {gid: cached["f_sp_gc"][gid] for gid in f_gids}
    g_sr = {gid: cached["f_sr_off"][gid] for gid in f_gids}

    # Pre-load query BGRs resized to 768x768 (model native resolution -> 14x faster rotation & CLAHE!)
    q_bgrs = {q["id"]: cv2.resize(imread_bgr(q["path"]), (768, 768), interpolation=cv2.INTER_AREA)
              for q in fire_cs["queries"]}
    sift = cv2.SIFT_create(nfeatures=1200)
    g_sift = {g["id"]: extract_sift_512(imread_bgr(g["path"]), sift) for g in fire_cs["gallery"]}

    sp_ext = SuperPointExtractor()
    sr_ext = SuperRetinaExtractorM5()

    angles = [0, 5, 10, 15, 20, 25, 30, 45]
    tta3_offsets = [0, -30, 30]
    tta5_offsets = [0, -20, 20, -40, 40]

    results = {
        "angles": angles,
        "SIFT_improved": [],
        "SuperPoint_gclahe": [],
        "SuperRetina_V3_single": [],
        "SuperRetina_V3_TTA3": [],
        "SuperRetina_V3_TTA5": [],
    }

    for ang in angles:
        print(f"\n--- Testing Query Rotation = +{ang} deg ---", flush=True)
        rot_q_bgr = {qid: rotate_bgr_clean(q_bgrs[qid], ang) for qid in f_qids}

        # 1. Improved SIFT
        feats_sift = dict(g_sift)
        for qid in f_qids:
            feats_sift[qid] = extract_sift_512(rot_q_bgr[qid], sift)
        s_sift = compute_score_matrix(f_qids, f_gids, feats_sift, knn_thresh=0.75, mode="affine", ransac_thr=8.0)
        r_sift = evaluate_biometrics(s_sift, fire_cs["queries"], fire_cs["gallery"])
        results["SIFT_improved"].append({
            "angle": ang, **{k: r_sift[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        })

        # 2. SuperPoint (Green+CLAHE)
        feats_sp = dict(g_sp)
        for qid in f_qids:
            feats_sp[qid] = sp_ext.extract(rot_q_bgr[qid], preprocess_mode="green_clahe")
        s_sp = compute_score_matrix(f_qids, f_gids, feats_sp, knn_thresh=0.85, mode="homography", ransac_thr=10.0)
        r_sp = evaluate_biometrics(s_sp, fire_cs["queries"], fire_cs["gallery"])
        results["SuperPoint_gclahe"].append({
            "angle": ang, **{k: r_sp[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        })

        # 3. SuperRetina V3 Single-Pass (0 deg)
        t0 = time.time()
        feats_sr = dict(g_sr)
        for qid in f_qids:
            feats_sr[qid] = sr_ext.extract(rot_q_bgr[qid], preprocess_mode="official")
        s_sr0 = compute_score_matrix(f_qids, f_gids, feats_sr, knn_thresh=0.80, mode="homography", ransac_thr=10.0)
        t_single = time.time() - t0
        r_sr0 = evaluate_biometrics(s_sr0, fire_cs["queries"], fire_cs["gallery"])
        results["SuperRetina_V3_single"].append({
            "angle": ang, "sec": round(t_single, 2),
            **{k: r_sr0[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        })

        # 4. SuperRetina V3 + TTA-3 (0, -30, +30) using knn=0.80
        t0 = time.time()
        mats_tta3 = [s_sr0]
        for off in [-30, 30]:
            f_off = dict(g_sr)
            for qid in f_qids:
                f_off[qid] = sr_ext.extract(rotate_bgr_clean(rot_q_bgr[qid], off), preprocess_mode="official")
            mats_tta3.append(compute_score_matrix(f_qids, f_gids, f_off, knn_thresh=0.80, mode="homography", ransac_thr=10.0))
        s_tta3 = np.maximum.reduce(mats_tta3)
        t_tta3 = t_single + (time.time() - t0)
        r_tta3 = evaluate_biometrics(s_tta3, fire_cs["queries"], fire_cs["gallery"])
        results["SuperRetina_V3_TTA3"].append({
            "angle": ang, "sec": round(t_tta3, 2),
            **{k: r_tta3[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        })

        # 5. SuperRetina V3 + TTA-5 (0, -20, +20, -40, +40) using knn=0.80
        t0 = time.time()
        mats_tta5 = [s_sr0]
        for off in [-20, 20, -40, 40]:
            f_off = dict(g_sr)
            for qid in f_qids:
                f_off[qid] = sr_ext.extract(rotate_bgr_clean(rot_q_bgr[qid], off), preprocess_mode="official")
            mats_tta5.append(compute_score_matrix(f_qids, f_gids, f_off, knn_thresh=0.80, mode="homography", ransac_thr=10.0))
        s_tta5 = np.maximum.reduce(mats_tta5)
        t_tta5 = t_single + (time.time() - t0)
        r_tta5 = evaluate_biometrics(s_tta5, fire_cs["queries"], fire_cs["gallery"])
        results["SuperRetina_V3_TTA5"].append({
            "angle": ang, "sec": round(t_tta5, 2),
            **{k: r_tta5[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        })

        print(f"  SIFT      : Top1={r_sift['top1']*100:5.1f}%, EER={r_sift['eer']*100:5.2f}%, gen_mean={r_sift['gen_mean']:5.1f}", flush=True)
        print(f"  SuperPoint: Top1={r_sp['top1']*100:5.1f}%, EER={r_sp['eer']*100:5.2f}%, gen_mean={r_sp['gen_mean']:5.1f}", flush=True)
        print(f"  SR Single : Top1={r_sr0['top1']*100:5.1f}%, EER={r_sr0['eer']*100:5.2f}%, gen_mean={r_sr0['gen_mean']:5.1f} ({t_single:.1f}s)", flush=True)
        print(f"  SR TTA-3  : Top1={r_tta3['top1']*100:5.1f}%, EER={r_tta3['eer']*100:5.2f}%, gen_mean={r_tta3['gen_mean']:5.1f} ({t_tta3:.1f}s)", flush=True)
        print(f"  SR TTA-5  : Top1={r_tta5['top1']*100:5.1f}%, EER={r_tta5['eer']*100:5.2f}%, gen_mean={r_tta5['gen_mean']:5.1f} ({t_tta5:.1f}s)", flush=True)

    out_path = os.path.join(M5_RES_DIR, "exp7_rotation_curve_and_tta.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp B1 results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp_b1()
