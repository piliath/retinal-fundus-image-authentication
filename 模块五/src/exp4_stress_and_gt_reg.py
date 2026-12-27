"""
Module 5 - Experiment 4:
  4A. FIRE Official Ground-Truth Registration Benchmark (133 valid pairs, excl. P37 corrupted GT)
      Computes Mean Landmark Error (MLE in original 2912x2912 px) and FIRE mAUC across S/P/A
      comparing SuperPoint vs SuperRetina (Affine vs Homography) — breaking the 100% Top-1 tie!
  4B. Clinical Robustness Stress Test on FIRE CleanSplit (41 degraded queries vs 81 clean gallery):
      - Blur (Gaussian sigma=4.0, simulating out-of-focus fundus camera)
      - Low-Light + Noise (0.25x brightness + Gaussian noise, simulating poor pupil dilation)
      - Severe Rotation (+30 deg tilted head)
      Comparing SuperPoint (Green+CLAHE) vs SuperRetina (Official) + Mutual + RANSAC-H!
"""
import os
import json
import time
import numpy as np
import cv2
import torch

from clean_loader_m5 import (
    load_clean_fire_split, load_clean_fire_134, imread_bgr, evaluate_biometrics, M5_RES_DIR, CLEAN_DIR
)
from models_m5 import (
    SuperPointExtractor, SuperRetinaExtractorM5, match_pair_gpu, compute_score_matrix, DEVICE
)


def compute_fire_mauc(errors_px: list, max_thr: int = 25) -> float:
    """Official FIRE AUC metric: average success rate across error thresholds 1..25 px (at 2912x2912)."""
    errs = np.array(errors_px, dtype=np.float64)
    rates = [float(np.mean(errs <= t)) for t in range(1, max_thr + 1)]
    return float(np.mean(rates))


def eval_fire_gt_registration(fire_134, feat_map, knn_thresh, mode, label):
    gt_dir = os.path.join(CLEAN_DIR, "fire", "ground_truth")
    gpu_des = {k: (torch.from_numpy(d).to(DEVICE) if d is not None else None) for k, (_, d) in feat_map.items()}
    scale_to_2912 = 2912.0 / 768.0

    cat_errs = {"S": [], "P": [], "A": []}
    failed_cnt = 0
    for q, g in zip(fire_134["queries"], fire_134["gallery"]):
        pid = q["pair"]
        if pid == "P37":
            continue  # known corrupted GT
        gt = np.loadtxt(os.path.join(gt_dir, f"control_points_{pid}_1_2.txt"))
        ref_pts = gt[:, :2].astype(np.float64)   # gallery (_1) in 2912x2912
        tst_pts = gt[:, 2:].astype(np.float64)   # query (_2) in 2912x2912

        qp, qd = feat_map[q["id"]][0], gpu_des[q["id"]]
        gp, gd = feat_map[g["id"]][0], gpu_des[g["id"]]
        sc, src, dst, inl = match_pair_gpu(qp, qd, gp, gd, knn_thresh=knn_thresh, mode=mode, ransac_thr=10.0, return_details=True)

        mle = 1e6
        if sc >= 4:
            s_in = (src[inl] * scale_to_2912).astype(np.float32)
            d_in = (dst[inl] * scale_to_2912).astype(np.float32)
            if mode == "affine":
                M, _ = cv2.estimateAffinePartial2D(s_in, d_in, method=cv2.LMEDS)
                if M is not None:
                    pred = (np.hstack([tst_pts, np.ones((len(tst_pts), 1))]) @ M.T)
                    mle = float(np.mean(np.linalg.norm(pred - ref_pts, axis=1)))
            else:
                H, _ = cv2.findHomography(s_in, d_in, 0)
                if H is not None:
                    pts_h = np.hstack([tst_pts, np.ones((len(tst_pts), 1))])
                    proj = pts_h @ H.T
                    pred = proj[:, :2] / (proj[:, 2:3] + 1e-8)
                    mle = float(np.mean(np.linalg.norm(pred - ref_pts, axis=1)))
        if mle > 1e5:
            failed_cnt += 1
        cat_errs[q["cat"]].append(mle)

    auc_s = compute_fire_mauc(cat_errs["S"])
    auc_p = compute_fire_mauc(cat_errs["P"])
    auc_a = compute_fire_mauc(cat_errs["A"])
    mauc = (auc_s + auc_p + auc_a) / 3.0
    all_e = cat_errs["S"] + cat_errs["P"] + cat_errs["A"]
    med_err = float(np.median(all_e))
    acc_25 = float(np.mean(np.array(all_e) <= 25.0))
    print(f"  {label:38s} | S={auc_s:.3f}  P={auc_p:.3f}  A={auc_a:.3f} | mAUC={mauc:.3f} | Acc@25px={acc_25*100:5.1f}% | MedErr={med_err:4.2f}px | Fail={failed_cnt}", flush=True)
    return {
        "label": label, "S": round(auc_s, 4), "P": round(auc_p, 4), "A": round(auc_a, 4),
        "mAUC": round(mauc, 4), "acc_25px": round(acc_25, 4), "median_err_px": round(med_err, 2), "failed": failed_cnt
    }


def degrade_image(bgr: np.ndarray, kind: str) -> np.ndarray:
    h, w = bgr.shape[:2]
    if kind == "blur_s6":
        # Strong defocus blur (scaled for 2912x2912 -> sigma=18 ~ sigma=4.7 at 768)
        return cv2.GaussianBlur(bgr, (0, 0), sigmaX=18.0)
    elif kind == "dark_noise":
        rng = np.random.default_rng(42)
        f = bgr.astype(np.float32) * 0.25 + rng.normal(0, 12.0, bgr.shape).astype(np.float32)
        out = np.clip(f, 0, 255).astype(np.uint8)
        # Keep outside circle black
        mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) > 0)
        out[~mask] = 0
        return out
    elif kind == "rot_30":
        M = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), 30.0, 1.0)
        return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    elif kind == "rot_45":
        M = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), 45.0, 1.0)
        return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    raise ValueError(kind)


def run_exp4():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP 4A: FIRE 133 GROUND-TRUTH REGISTRATION ACCURACY (mAUC)", flush=True)
    print("=" * 78, flush=True)
    fire_134 = load_clean_fire_134()
    fire_cs = load_clean_fire_split()
    cached = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)
    f_sp = cached["f_sp_gc"]
    f_sr = cached["f_sr_off"]

    reg_res = {
        "sp_gclahe_homo": eval_fire_gt_registration(fire_134, f_sp, 0.85, "homography", "SuperPoint (Green+CLAHE) + RANSAC-H"),
        "sr_v2_affine":   eval_fire_gt_registration(fire_134, f_sr, 0.90, "affine",     "SuperRetina V2 + RANSAC-Affine"),
        "sr_v3_homo":     eval_fire_gt_registration(fire_134, f_sr, 0.90, "homography", "SuperRetina V3 + RANSAC-Homography"),
    }

    print("\n" + "=" * 78, flush=True)
    print("MODULE 5 EXP 4B: CLINICAL DEGRADATION STRESS TEST (FIRE CleanSplit 41 vs 81)", flush=True)
    print("=" * 78, flush=True)
    sp = SuperPointExtractor()
    sr = SuperRetinaExtractorM5()

    g_ids = [g["id"] for g in fire_cs["gallery"]]
    q_ids = [q["id"] for q in fire_cs["queries"]]
    stress_res = {}

    for kind, klabel in [
        ("blur_s6",    "严重失焦模糊 (Blur σ=18@2912)"),
        ("dark_noise", "严重暗光+噪声 (0.25×亮度+噪声)"),
        ("rot_30",     "大角度歪斜 (旋转 +30°)"),
        ("rot_45",     "极端旋转 (旋转 +45°)"),
    ]:
        sp_map = dict(f_sp)
        sr_map = dict(f_sr)
        dq_ids = []
        for q in fire_cs["queries"]:
            dq_id = f"{q['id']}_{kind}"
            dq_ids.append(dq_id)
            deg_bgr = degrade_image(imread_bgr(q["path"]), kind)
            sp_map[dq_id] = sp.extract(deg_bgr, "green_clahe", 0.448)
            sr_map[dq_id] = sr.extract(deg_bgr, 0.01, "official")

        s_sp = compute_score_matrix(dq_ids, g_ids, sp_map, knn_thresh=0.85, mode="homography", ransac_thr=10.0)
        r_sp = evaluate_biometrics(s_sp, fire_cs["queries"], fire_cs["gallery"])
        s_sr = compute_score_matrix(dq_ids, g_ids, sr_map, knn_thresh=0.90, mode="homography", ransac_thr=10.0)
        r_sr = evaluate_biometrics(s_sr, fire_cs["queries"], fire_cs["gallery"])

        print(f"  [{klabel}]", flush=True)
        print(f"    SuperPoint : Top1={r_sp['top1']*100:5.1f}% ({r_sp['top1_correct']:2d}/41) | mAP={r_sp['mAP']*100:5.1f}% | EER={r_sp['eer']*100:5.2f}% | gen_mean={r_sp['gen_mean']:5.1f}", flush=True)
        print(f"    SuperRetina: Top1={r_sr['top1']*100:5.1f}% ({r_sr['top1_correct']:2d}/41) | mAP={r_sr['mAP']*100:5.1f}% | EER={r_sr['eer']*100:5.2f}% | gen_mean={r_sr['gen_mean']:5.1f}", flush=True)
        stress_res[kind] = {
            "label": klabel,
            "SuperPoint": {"top1": r_sp["top1"], "mAP": r_sp["mAP"], "eer": r_sp["eer"], "gen_mean": r_sp["gen_mean"], "gen_min": r_sp["gen_min"]},
            "SuperRetina": {"top1": r_sr["top1"], "mAP": r_sr["mAP"], "eer": r_sr["eer"], "gen_mean": r_sr["gen_mean"], "gen_min": r_sr["gen_min"]},
        }

    out = {"gt_registration": reg_res, "stress_test": stress_res}
    out_path = os.path.join(M5_RES_DIR, "exp4_stress_and_gt_reg.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp 4 results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp4()
