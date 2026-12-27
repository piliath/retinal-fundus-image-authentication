"""
Module 5 - Experiment 1: Generic Deep Keypoints (SuperPoint) vs Retinal Deep Keypoints (SuperRetina)
& Full Step-by-Step Ablation on `data_clean/` (Vistel 40/158, FIRE CleanSplit 41/81, FIRE 134 Strict).

Evaluates:
  1. SuperPoint (Raw Gray)          + Mutual + RANSAC Homography
  2. SuperPoint (Green+CLAHE)       + Mutual + RANSAC Homography (fair domain preprocessing!)
  3. SuperRetina (Raw Gray input)   + Mutual + RANSAC Homography (preprocessing ablation!)
  4. SuperRetina V0 (Raw Matching)  : knn=0.90, NO Mutual, NO RANSAC
  5. SuperRetina V1 (+ Mutual Check): knn=0.90, Mutual Check, NO RANSAC
  6. SuperRetina V2 (+ RANSAC Aff)  : knn=0.90, Mutual Check + RANSAC AffinePartial2D
  7. SuperRetina V3 (+ RANSAC Homo) : knn=0.90, Mutual Check + RANSAC Homography (Final)
"""
import os
import json
import time
import numpy as np
import torch

from clean_loader_m5 import (
    load_clean_vistel, load_clean_fire_split, load_clean_fire_134,
    imread_bgr, evaluate_biometrics, M5_RES_DIR
)
from models_m5 import SuperPointExtractor, SuperRetinaExtractorM5, compute_score_matrix


def extract_dataset_features(unique_paths: dict, extractor_fn, tag: str):
    t0 = time.time()
    feats = {}
    for uid, path in unique_paths.items():
        bgr = imread_bgr(path)
        feats[uid] = extractor_fn(bgr)
    dt = time.time() - t0
    avg_kps = float(np.mean([len(p) for p, _ in feats.values()]))
    ms_per_img = dt / len(unique_paths) * 1000.0
    print(f"  [{tag}] {len(unique_paths)} imgs in {dt:.1f}s ({ms_per_img:.1f} ms/img, avg {avg_kps:.1f} kps)", flush=True)
    return feats, avg_kps, ms_per_img


def run_exp1():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP 1: SUPERPOINT vs SUPERRETINA & FULL ABLATION ON data_clean/", flush=True)
    print("=" * 78, flush=True)

    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    fire_134 = load_clean_fire_134()

    v_paths = {it["id"]: it["path"] for it in vistel["queries"] + vistel["gallery"]}
    f_paths = {it["id"]: it["path"] for it in fire_cs["queries"] + fire_cs["gallery"]}

    v_qids = [q["id"] for q in vistel["queries"]]
    v_gids = [g["id"] for g in vistel["gallery"]]
    fcs_qids = [q["id"] for q in fire_cs["queries"]]
    fcs_gids = [g["id"] for g in fire_cs["gallery"]]
    f134_qids = [q["id"] for q in fire_134["queries"]]
    f134_gids = [g["id"] for g in fire_134["gallery"]]

    sp = SuperPointExtractor()
    sr = SuperRetinaExtractorM5()

    print("\n--- Extracting Features (RTX 5070) ---", flush=True)
    v_sp_raw, v_sp_raw_kps, v_sp_raw_ms = extract_dataset_features(v_paths, lambda b: sp.extract(b, "raw_gray", 0.455), "Vistel SP-Raw")
    f_sp_raw, f_sp_raw_kps, f_sp_raw_ms = extract_dataset_features(f_paths, lambda b: sp.extract(b, "raw_gray", 0.448), "FIRE   SP-Raw")

    v_sp_gc, v_sp_gc_kps, v_sp_gc_ms = extract_dataset_features(v_paths, lambda b: sp.extract(b, "green_clahe", 0.455), "Vistel SP-GCLAHE")
    f_sp_gc, f_sp_gc_kps, f_sp_gc_ms = extract_dataset_features(f_paths, lambda b: sp.extract(b, "green_clahe", 0.448), "FIRE   SP-GCLAHE")

    v_sr_gray, v_sr_gray_kps, v_sr_gray_ms = extract_dataset_features(v_paths, lambda b: sr.extract(b, 0.01, "raw_gray"), "Vistel SR-RawGray")
    f_sr_gray, f_sr_gray_kps, f_sr_gray_ms = extract_dataset_features(f_paths, lambda b: sr.extract(b, 0.01, "raw_gray"), "FIRE   SR-RawGray")

    v_sr_off, v_sr_off_kps, v_sr_off_ms = extract_dataset_features(v_paths, lambda b: sr.extract(b, 0.01, "official"), "Vistel SR-Official")
    f_sr_off, f_sr_off_kps, f_sr_off_ms = extract_dataset_features(f_paths, lambda b: sr.extract(b, 0.01, "official"), "FIRE   SR-Official")

    # Save extracted features so Exp 2 / Exp 3 / Figure scripts run in seconds!
    torch.save({
        "v_sp_gc": v_sp_gc, "f_sp_gc": f_sp_gc,
        "v_sr_off": v_sr_off, "f_sr_off": f_sr_off,
    }, os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"))

    configs = [
        ("sp_raw_homo",     "SuperPoint (Raw Gray) + Mutual + RANSAC-H",    v_sp_raw,  f_sp_raw,  0.85, "homography", 10.0, v_sp_raw_kps, f_sp_raw_kps, v_sp_raw_ms, f_sp_raw_ms),
        ("sp_gclahe_homo",  "SuperPoint (Green+CLAHE) + Mutual + RANSAC-H", v_sp_gc,   f_sp_gc,   0.85, "homography", 10.0, v_sp_gc_kps,  f_sp_gc_kps,  v_sp_gc_ms,  f_sp_gc_ms),
        ("sr_rawgray_homo", "SuperRetina (Raw Gray) + Mutual + RANSAC-H",   v_sr_gray, f_sr_gray, 0.90, "homography", 10.0, v_sr_gray_kps,f_sr_gray_kps,v_sr_gray_ms,f_sr_gray_ms),
        ("sr_v0_raw",       "SuperRetina V0: Raw Ratio=0.90 (No Mutual/RANSAC)", v_sr_off, f_sr_off, 0.90, "raw", 10.0, v_sr_off_kps, f_sr_off_kps, v_sr_off_ms, f_sr_off_ms),
        ("sr_v1_mutual",    "SuperRetina V1: + Mutual Check (No RANSAC)",   v_sr_off,  f_sr_off,  0.90, "mutual",     10.0, v_sr_off_kps, f_sr_off_kps, v_sr_off_ms, f_sr_off_ms),
        ("sr_v2_affine",    "SuperRetina V2: + Mutual + RANSAC-Affine",     v_sr_off,  f_sr_off,  0.90, "affine",     10.0, v_sr_off_kps, f_sr_off_kps, v_sr_off_ms, f_sr_off_ms),
        ("sr_v3_homo",      "SuperRetina V3: + Mutual + RANSAC-Homography", v_sr_off,  f_sr_off,  0.90, "homography", 10.0, v_sr_off_kps, f_sr_off_kps, v_sr_off_ms, f_sr_off_ms),
    ]

    all_res = {}
    saved_scores = {}

    print("\n--- Matching & Biometric Evaluation ---", flush=True)
    for key, label, vf, ff, knn_t, mode, r_thr, vkps, fkps, vms, fms in configs:
        t0 = time.time()
        sv = compute_score_matrix(v_qids, v_gids, vf, knn_thresh=knn_t, mode=mode, ransac_thr=r_thr)
        tv = time.time() - t0
        rv = evaluate_biometrics(sv, vistel["queries"], vistel["gallery"])

        t0 = time.time()
        sfcs = compute_score_matrix(fcs_qids, fcs_gids, ff, knn_thresh=knn_t, mode=mode, ransac_thr=r_thr)
        tfcs = time.time() - t0
        rfcs = evaluate_biometrics(sfcs, fire_cs["queries"], fire_cs["gallery"])

        t0 = time.time()
        sf134 = compute_score_matrix(f134_qids, f134_gids, ff, knn_thresh=knn_t, mode=mode, ransac_thr=r_thr)
        tf134 = time.time() - t0
        rf134 = evaluate_biometrics(sf134, fire_134["queries"], fire_134["gallery"], exclude_mask=fire_134["exclude_mask"])

        c = rf134["by_cat"]
        print(f"\n[{label}]", flush=True)
        print(f"  Vistel (40/158)   : Top1={rv['top1']*100:5.1f}% ({rv['top1_correct']:2d}/40) | mAP={rv['mAP']*100:5.1f}% | AUC={rv['auc']:.4f} | EER={rv['eer']*100:5.2f}% | FAR=0%@T={rv['t_zero_far']:.0f} (FRR={rv['frr_at_zero_far']*100:4.1f}%) | match={tv:.1f}s", flush=True)
        print(f"  FIRE Clean (41/81): Top1={rfcs['top1']*100:5.1f}% ({rfcs['top1_correct']:2d}/41) | mAP={rfcs['mAP']*100:5.1f}% | AUC={rfcs['auc']:.4f} | EER={rfcs['eer']*100:5.2f}% | FAR=0%@T={rfcs['t_zero_far']:.0f} (FRR={rfcs['frr_at_zero_far']*100:4.1f}%) | match={tfcs:.1f}s", flush=True)
        print(f"  FIRE 134 Strict   : Top1={rf134['top1']*100:5.1f}% ({rf134['top1_correct']:3d}/134) [S:{c['S']*100:5.1f} P:{c['P']*100:5.1f} A:{c['A']*100:5.1f}] | AUC={rf134['auc']:.4f} | EER={rf134['eer']*100:5.2f}%", flush=True)

        all_res[key] = {
            "label": label,
            "avg_kps": {"Vistel": round(vkps, 1), "FIRE": round(fkps, 1)},
            "extract_ms_per_img": {"Vistel": round(vms, 1), "FIRE": round(fms, 1)},
            "match_sec": {"Vistel": round(tv, 2), "FIRE_Clean": round(tfcs, 2), "FIRE_134": round(tf134, 2)},
            "Vistel": rv,
            "FIRE_Clean": rfcs,
            "FIRE_134_Strict": rf134,
        }
        if key in ("sp_gclahe_homo", "sr_v0_raw", "sr_v1_mutual", "sr_v2_affine", "sr_v3_homo"):
            saved_scores[f"{key}_vistel"] = sv
            saved_scores[f"{key}_fire_cs"] = sfcs
            saved_scores[f"{key}_fire_134"] = sf134

    np.savez(os.path.join(M5_RES_DIR, "exp1_scores.npz"), **saved_scores)
    out_json = os.path.join(M5_RES_DIR, "exp1_ablation.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp 1 results to: {out_json}", flush=True)


if __name__ == "__main__":
    run_exp1()
