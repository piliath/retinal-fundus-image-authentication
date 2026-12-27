"""
Module 5 - Experiment 2: Systematic Hyperparameter Sensitivity Analysis & Decision Threshold Calibration
Strictly on `data_clean/` (Vistel 40/158 & FIRE CleanSplit 41/81):
  1. nms_thresh sensitivity: [0.005, 0.01, 0.02, 0.05, 0.10] (0.5x ~ 10x around official 0.01)
  2. knn_thresh sensitivity: [0.70, 0.75, 0.80, 0.85, 0.90, 0.92]
  3. ransac_thr sensitivity: [3.0, 5.0, 8.0, 10.0, 15.0, 20.0] px
  4. Decision threshold T (min inliers 1..50): full FAR / FRR curves & High-Security FAR=0% band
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
from models_m5 import SuperRetinaExtractorM5, compute_score_matrix


def run_exp2():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP 2: HYPERPARAMETER SENSITIVITY & THRESHOLD CALIBRATION", flush=True)
    print("=" * 78, flush=True)

    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    fire_134 = load_clean_fire_134()

    v_qids = [q["id"] for q in vistel["queries"]]
    v_gids = [g["id"] for g in vistel["gallery"]]
    fcs_qids = [q["id"] for q in fire_cs["queries"]]
    fcs_gids = [g["id"] for g in fire_cs["gallery"]]

    results = {"nms_sweep": [], "knn_sweep": [], "ransac_sweep": [], "decision_threshold": {}}

    # --------------------------------------------------------
    # 1. nms_thresh sensitivity (single CNN pass per image -> decode all 5 thresholds!)
    # --------------------------------------------------------
    nms_grid = [0.005, 0.01, 0.02, 0.05, 0.10]
    print("\n--- [1/3] Sweeping nms_thresh:", nms_grid, "---", flush=True)
    sr = SuperRetinaExtractorM5()

    v_paths = {it["id"]: it["path"] for it in vistel["queries"] + vistel["gallery"]}
    f_paths = {it["id"]: it["path"] for it in fire_cs["queries"] + fire_cs["gallery"]}

    v_by_nms = {t: {} for t in nms_grid}
    for uid, path in v_paths.items():
        nms_m, desc_m = sr.forward_maps(imread_bgr(path), preprocess_mode="official")
        for t in nms_grid:
            v_by_nms[t][uid] = sr.decode_from_maps(nms_m, desc_m, nms_thresh=t)

    f_by_nms = {t: {} for t in nms_grid}
    for uid, path in f_paths.items():
        nms_m, desc_m = sr.forward_maps(imread_bgr(path), preprocess_mode="official")
        for t in nms_grid:
            f_by_nms[t][uid] = sr.decode_from_maps(nms_m, desc_m, nms_thresh=t)

    for t in nms_grid:
        t0 = time.time()
        sv = compute_score_matrix(v_qids, v_gids, v_by_nms[t], knn_thresh=0.90, mode="homography", ransac_thr=10.0)
        tv = time.time() - t0
        rv = evaluate_biometrics(sv, vistel["queries"], vistel["gallery"])

        t0 = time.time()
        sf = compute_score_matrix(fcs_qids, fcs_gids, f_by_nms[t], knn_thresh=0.90, mode="homography", ransac_thr=10.0)
        tf = time.time() - t0
        rf = evaluate_biometrics(sf, fire_cs["queries"], fire_cs["gallery"])

        vkps = float(np.mean([len(p) for p, _ in v_by_nms[t].values()]))
        fkps = float(np.mean([len(p) for p, _ in f_by_nms[t].values()]))
        row = {
            "nms_thresh": t,
            "v_kps": round(vkps, 1), "v_top1": rv["top1"], "v_mAP": rv["mAP"], "v_eer": rv["eer"], "v_sec": round(tv, 2),
            "f_kps": round(fkps, 1), "f_top1": rf["top1"], "f_mAP": rf["mAP"], "f_eer": rf["eer"], "f_sec": round(tf, 2),
        }
        results["nms_sweep"].append(row)
        print(f"  nms={t:5.3f} | Vistel: kps={vkps:5.1f}, Top1={rv['top1']*100:5.1f}%, EER={rv['eer']*100:4.2f}%, {tv:4.1f}s | "
              f"FIRE: kps={fkps:5.1f}, Top1={rf['top1']*100:5.1f}%, EER={rf['eer']*100:4.2f}%, {tf:4.1f}s", flush=True)

    # Load cached default (nms=0.01) features for fast knn & ransac sweeps
    cached = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)
    v_sr, f_sr = cached["v_sr_off"], cached["f_sr_off"]

    # --------------------------------------------------------
    # 2. knn_thresh sensitivity
    # --------------------------------------------------------
    knn_grid = [0.70, 0.75, 0.80, 0.85, 0.90, 0.92]
    print("\n--- [2/3] Sweeping knn_thresh:", knn_grid, "---", flush=True)
    for kt in knn_grid:
        t0 = time.time()
        sv = compute_score_matrix(v_qids, v_gids, v_sr, knn_thresh=kt, mode="homography", ransac_thr=10.0)
        tv = time.time() - t0
        rv = evaluate_biometrics(sv, vistel["queries"], vistel["gallery"])

        t0 = time.time()
        sf = compute_score_matrix(fcs_qids, fcs_gids, f_sr, knn_thresh=kt, mode="homography", ransac_thr=10.0)
        tf = time.time() - t0
        rf = evaluate_biometrics(sf, fire_cs["queries"], fire_cs["gallery"])

        row = {
            "knn_thresh": kt,
            "v_top1": rv["top1"], "v_mAP": rv["mAP"], "v_eer": rv["eer"], "v_gen_mean": rv["gen_mean"], "v_imp_max": rv["imp_max"], "v_sec": round(tv, 2),
            "f_top1": rf["top1"], "f_mAP": rf["mAP"], "f_eer": rf["eer"], "f_gen_mean": rf["gen_mean"], "f_imp_max": rf["imp_max"], "f_sec": round(tf, 2),
        }
        results["knn_sweep"].append(row)
        print(f"  knn={kt:.2f} | Vistel: Top1={rv['top1']*100:5.1f}%, EER={rv['eer']*100:4.2f}%, imp_max={rv['imp_max']:4.0f}, {tv:4.1f}s | "
              f"FIRE: Top1={rf['top1']*100:5.1f}%, EER={rf['eer']*100:4.2f}%, imp_max={rf['imp_max']:4.0f}, {tf:4.1f}s", flush=True)

    # --------------------------------------------------------
    # 3. ransac_thr sensitivity (pixels in 768x768)
    # --------------------------------------------------------
    ransac_grid = [3.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    print("\n--- [3/3] Sweeping ransac_thr (px):", ransac_grid, "---", flush=True)
    for rt in ransac_grid:
        sv = compute_score_matrix(v_qids, v_gids, v_sr, knn_thresh=0.90, mode="homography", ransac_thr=rt)
        rv = evaluate_biometrics(sv, vistel["queries"], vistel["gallery"])
        sf = compute_score_matrix(fcs_qids, fcs_gids, f_sr, knn_thresh=0.90, mode="homography", ransac_thr=rt)
        rf = evaluate_biometrics(sf, fire_cs["queries"], fire_cs["gallery"])
        row = {
            "ransac_thr": rt,
            "v_top1": rv["top1"], "v_mAP": rv["mAP"], "v_eer": rv["eer"], "v_gen_mean": rv["gen_mean"], "v_imp_max": rv["imp_max"],
            "f_top1": rf["top1"], "f_mAP": rf["mAP"], "f_eer": rf["eer"], "f_gen_mean": rf["gen_mean"], "f_imp_max": rf["imp_max"],
        }
        results["ransac_sweep"].append(row)
        print(f"  ransac={rt:4.1f}px | Vistel: Top1={rv['top1']*100:5.1f}%, EER={rv['eer']*100:4.2f}%, imp_max={rv['imp_max']:4.0f} | "
              f"FIRE: Top1={rf['top1']*100:5.1f}%, EER={rf['eer']*100:4.2f}%, imp_max={rf['imp_max']:4.0f}", flush=True)

    # --------------------------------------------------------
    # 4. Decision Threshold T (1..50) FAR/FRR curves on V3 Homography
    # --------------------------------------------------------
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    t_grid = list(range(1, 51))
    for ds_key, mat, ds_obj in [
        ("Vistel", sc["sr_v3_homo_vistel"], vistel),
        ("FIRE_Clean", sc["sr_v3_homo_fire_cs"], fire_cs),
        ("FIRE_134_Strict", sc["sr_v3_homo_fire_134"], fire_134),
    ]:
        q_ids = [q["eye_id"] for q in ds_obj["queries"]]
        g_ids = [g["eye_id"] for g in ds_obj["gallery"]]
        excl = ds_obj["exclude_mask"]
        gen, imp = [], []
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if excl is not None and excl[i, j]:
                    continue
                (gen if q_ids[i] == g_ids[j] else imp).append(float(mat[i, j]))
        gen, imp = np.array(gen), np.array(imp)
        fars = [float(np.mean(imp >= t)) for t in t_grid]
        frrs = [float(np.mean(gen < t)) for t in t_grid]
        zero_both = [t for t, fa, fr in zip(t_grid, fars, frrs) if fa == 0.0 and fr == 0.0]
        results["decision_threshold"][ds_key] = {
            "t_grid": t_grid, "fars": fars, "frrs": frrs,
            "gen_min": float(gen.min()), "gen_median": float(np.median(gen)), "gen_max": float(gen.max()),
            "imp_max": float(imp.max()), "imp_p99": float(np.percentile(imp, 99)),
            "perfect_zero_error_band": [min(zero_both), max(zero_both)] if zero_both else [],
        }
        print(f"\n[Decision Threshold T on {ds_key}] imp_max={imp.max():.0f}, gen_min={gen.min():.0f}, "
              f"gen_median={np.median(gen):.0f}, perfect 0%-FAR/0%-FRR band={results['decision_threshold'][ds_key]['perfect_zero_error_band']}", flush=True)

    out_path = os.path.join(M5_RES_DIR, "exp2_sensitivity_threshold.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp 2 results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp2()
