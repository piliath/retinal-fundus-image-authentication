"""
Clean data loader & comprehensive biometric evaluation suite for Module 5.
Reads strictly from `project/data_clean/` (lossless PNG, zero-leakage, de-bumped).
Supports 3 standardized protocols:
  1. Vistel Clean:    40 query vs 158 gallery (40 eyes)
  2. FIRE CleanSplit: 41 query vs  81 gallery (41 eyes, 0 duplicates, matches Module 2!)
  3. FIRE 134 Strict: 134 query vs 134 gallery + exclude_same_photo_mask.npy (S/P/A breakdown)
"""
import os
import csv
import numpy as np
import cv2

BASE_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业"
PROJECT_DIR = os.path.join(BASE_DIR, "project")
CLEAN_DIR = os.path.join(PROJECT_DIR, "data_clean")
M5_DIR = os.path.join(PROJECT_DIR, "module5")
M5_RES_DIR = os.path.join(M5_DIR, "results")
M5_FIG_DIR = os.path.join(M5_DIR, "figures")
M5_WGT_DIR = os.path.join(M5_DIR, "weights")


def imread_bgr(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def load_clean_vistel():
    v_dir = os.path.join(CLEAN_DIR, "vistel")
    queries, gallery = [], []
    with open(os.path.join(v_dir, "manifest.csv"), "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            item = {
                "id": r["image_id"],
                "name": r["clean_name"],
                "eye_id": r["eye_id"],
                "path": os.path.join(v_dir, r["rel_img_path"].replace("/", os.sep)),
            }
            if r["split"] == "query":
                queries.append(item)
            else:
                gallery.append(item)
    return {"name": "Vistel", "queries": queries, "gallery": gallery, "exclude_mask": None}


def load_clean_fire_split():
    f_dir = os.path.join(CLEAN_DIR, "fire")
    queries, gallery = [], []
    with open(os.path.join(f_dir, "manifest_unique.csv"), "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            item = {
                "id": r["unique_id"],
                "name": r["unique_id"] + ".png",
                "eye_id": r["eye_id"],
                "cats": r["categories_involved"],
                "orig": r["representative_orig_file"],
                "path": os.path.join(f_dir, r["rel_split_path"].replace("/", os.sep)),
            }
            if r["clean_split"] == "query":
                queries.append(item)
            else:
                gallery.append(item)
    return {"name": "FIRE_CleanSplit", "queries": queries, "gallery": gallery, "exclude_mask": None}


def load_clean_fire_134():
    f_dir = os.path.join(CLEAN_DIR, "fire")
    queries, gallery = [], []
    with open(os.path.join(f_dir, "manifest_pairs_134.csv"), "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            queries.append({
                "id": r["query_unique_id"],
                "pair": r["pair_id"],
                "cat": r["category"],
                "name": r["query_orig"],
                "eye_id": r["eye_id"],
                "path": os.path.join(f_dir, r["query_clean_path"].replace("/", os.sep)),
            })
            gallery.append({
                "id": r["gallery_unique_id"],
                "pair": r["pair_id"],
                "cat": r["category"],
                "name": r["gallery_orig"],
                "eye_id": r["eye_id"],
                "path": os.path.join(f_dir, r["gallery_clean_path"].replace("/", os.sep)),
            })
    excl = np.load(os.path.join(f_dir, "exclude_same_photo_mask.npy"))
    return {"name": "FIRE_134_Strict", "queries": queries, "gallery": gallery, "exclude_mask": excl}


def evaluate_biometrics(scores: np.ndarray, queries: list, gallery: list,
                        exclude_mask: np.ndarray = None) -> dict:
    """
    Comprehensive 1:N Retrieval (Top-1, Top-5, mAP) + 1:1 Verification (AUC, EER, FAR=0% security point).
    """
    Q, G = scores.shape
    s = scores.astype(np.float64).copy()
    if exclude_mask is not None:
        s = np.where(exclude_mask, -1e18, s)

    q_ids = [q["eye_id"] for q in queries]
    g_ids = [g["eye_id"] for g in gallery]

    # 1:N Retrieval: Top-1, Top-5, mAP
    order = np.argsort(-s, axis=1)
    top1_hits, top5_hits, aps = [], [], []
    failures = []
    for i in range(Q):
        ranked_g = order[i]
        # Filter out excluded gallery entries for mAP
        if exclude_mask is not None:
            valid_ranked = [j for j in ranked_g if not exclude_mask[i, j]]
        else:
            valid_ranked = ranked_g.tolist()
        rel = np.array([1 if g_ids[j] == q_ids[i] else 0 for j in valid_ranked], dtype=np.int32)
        top1_ok = bool(rel[0] == 1)
        top5_ok = bool(np.any(rel[:5] == 1))
        top1_hits.append(top1_ok)
        top5_hits.append(top5_ok)
        # Average Precision
        n_pos = int(np.sum(rel))
        if n_pos > 0:
            cum_rel = np.cumsum(rel)
            prec_at_k = cum_rel / (np.arange(len(rel)) + 1.0)
            ap = float(np.sum(prec_at_k * rel) / n_pos)
        else:
            ap = 0.0
        aps.append(ap)

        if not top1_ok:
            pred_j = valid_ranked[0]
            true_js = [j for j in valid_ranked if g_ids[j] == q_ids[i]]
            best_true_j = true_js[0] if true_js else -1
            failures.append({
                "q_idx": i,
                "q_name": queries[i]["name"],
                "q_id": queries[i]["id"],
                "q_eye": q_ids[i],
                "q_cat": queries[i].get("cat", ""),
                "pred_name": gallery[pred_j]["name"],
                "pred_id": gallery[pred_j]["id"],
                "pred_eye": g_ids[pred_j],
                "pred_score": float(s[i, pred_j]),
                "true_name": gallery[best_true_j]["name"] if best_true_j >= 0 else "",
                "true_id": gallery[best_true_j]["id"] if best_true_j >= 0 else "",
                "true_score": float(s[i, best_true_j]) if best_true_j >= 0 else 0.0,
            })

    top1_hits = np.array(top1_hits, dtype=bool)
    by_cat = {}
    if "cat" in queries[0]:
        for c in ("S", "P", "A"):
            idxs = [i for i, q in enumerate(queries) if q["cat"] == c]
            by_cat[c] = float(np.mean(top1_hits[idxs])) if idxs else 0.0

    # 1:1 Verification: Genuine vs Impostor pairs
    gen_scores, imp_scores = [], []
    for i in range(Q):
        for j in range(G):
            if exclude_mask is not None and exclude_mask[i, j]:
                continue
            if q_ids[i] == g_ids[j]:
                gen_scores.append(scores[i, j])
            else:
                imp_scores.append(scores[i, j])
    gen = np.array(gen_scores, dtype=np.float64)
    imp = np.array(imp_scores, dtype=np.float64)

    lo = float(min(gen.min(), imp.min()))
    hi = float(max(gen.max(), imp.max()))
    thrs = np.linspace(lo, hi, 500) if hi > lo else np.array([lo])
    fars = np.array([np.mean(imp >= t) for t in thrs])
    frrs = np.array([np.mean(gen < t) for t in thrs])
    eer_i = int(np.argmin(np.abs(fars - frrs)))
    eer = float(0.5 * (fars[eer_i] + frrs[eer_i]))
    eer_thr = float(thrs[eer_i])

    # ROC AUC
    ord_f = np.argsort(fars)
    auc = float(np.trapezoid(1.0 - frrs[ord_f], fars[ord_f])) if hasattr(np, "trapezoid") else float(np.trapz(1.0 - frrs[ord_f], fars[ord_f]))

    # High-security operating point: smallest threshold with FAR == 0.0 (zero impostor acceptance)
    max_imp = float(imp.max())
    t_zero_far = max_imp + 1.0 if max_imp == int(max_imp) else max_imp + 1e-4
    frr_at_zero_far = float(np.mean(gen < t_zero_far))
    # Also TAR @ FAR <= 0.1%
    far_01_mask = fars <= 0.001
    tar_at_far01 = float(np.max(1.0 - frrs[far_01_mask])) if np.any(far_01_mask) else 0.0

    return {
        "top1": float(np.mean(top1_hits)),
        "top1_correct": int(np.sum(top1_hits)),
        "total": Q,
        "top5": float(np.mean(top5_hits)),
        "mAP": float(np.mean(aps)),
        "by_cat": by_cat,
        "auc": auc,
        "eer": eer,
        "eer_thr": eer_thr,
        "t_zero_far": t_zero_far,
        "frr_at_zero_far": frr_at_zero_far,
        "tar_at_far01": tar_at_far01,
        "gen_mean": float(np.mean(gen)),
        "gen_min": float(np.min(gen)),
        "gen_p05": float(np.percentile(gen, 5)),
        "imp_mean": float(np.mean(imp)),
        "imp_max": max_imp,
        "imp_p99": float(np.percentile(imp, 99)),
        "failures": failures,
    }
