"""
Unified dataset loader and dual-protocol evaluator for:
  1. Vistel Staff Fundus Dataset (20 staff, 40 eyes, 198 images -> 40 queries vs 158 gallery)
  2. FIRE Fundus Image Registration Dataset (134 pairs, 268 files, 124 unique images, 42 eyes)
"""
import os
import json
import hashlib
from collections import defaultdict
import numpy as np
import cv2

BASE_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业"
FIRE_DIR = os.path.join(BASE_DIR, "FIRE")
VISTEL_DIR = os.path.join(BASE_DIR, "vistel_staff_fundus")
PROJECT_DIR = os.path.join(BASE_DIR, "project")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def imread_unicode(path: str, flag: int = cv2.IMREAD_COLOR):
    """Read image safely from Windows paths containing non-ASCII characters."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flag)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: str, img: np.ndarray):
    """Save image safely to Windows paths containing non-ASCII characters."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(path)


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vistel():
    """
    Load Vistel dataset following PPT Slide 11:
      - Query set: smallest index image per eye (*_0.jpg) -> 40 images
      - Gallery set: remaining images per eye -> 158 images
    """
    img_dir = os.path.join(VISTEL_DIR, "ImageData_mask")
    vessel_dir = os.path.join(VISTEL_DIR, "ImageData_mask_vesselseg")
    od_json = os.path.join(VISTEL_DIR, "odfovea.json")

    with open(od_json, "r", encoding="utf-8") as f:
        odf = json.load(f)

    by_eye = defaultdict(list)
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(".jpg"):
            continue
        stem = os.path.splitext(fn)[0]
        parts = stem.split("_")
        staff, side, idx = parts[0], parts[1], int(parts[2])
        eye_id = f"{staff}_{side}"
        by_eye[eye_id].append({
            "idx": idx,
            "name": fn,
            "stem": stem,
            "eye_id": eye_id,
            "staff": staff,
            "side": side,
            "is_left": side == "left",
            "img_path": os.path.join(img_dir, fn),
            "vessel_path": os.path.join(vessel_dir, f"{stem}.png"),
            "odf": odf[fn],
        })

    queries, gallery = [], []
    for eye_id in sorted(by_eye.keys()):
        items = sorted(by_eye[eye_id], key=lambda x: x["idx"])
        queries.append(items[0])
        gallery.extend(items[1:])

    return {
        "name": "Vistel",
        "queries": queries,
        "gallery": gallery,
        "all_items": queries + gallery,
    }


def load_fire():
    """
    Load FIRE dataset following PPT Slide 10:
      - Query set: *_2.jpg (134 images)
      - Gallery set: *_1.jpg (134 images)
    Also computes MD5 hashes and 42 connected-component eye identities so we can evaluate:
      - Raw protocol (134 queries vs 134 gallery, exact same-eye match)
      - Strict protocol (exclude gallery images byte-identical to query, match any image of same eye)
    """
    img_dir = os.path.join(FIRE_DIR, "Images")
    mask_dir = os.path.join(FIRE_DIR, "Masks")
    gt_dir = os.path.join(FIRE_DIR, "Ground Truth")

    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))
    pairs = sorted(set(f.rsplit("_", 1)[0] for f in files))

    md5_map = {fn: md5_file(os.path.join(img_dir, fn)) for fn in files}

    # Union-Find over MD5 hashes connected by ground-truth pairs -> distinct eyes
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        a, b = find(md5_map[f"{p}_1.jpg"]), find(md5_map[f"{p}_2.jpg"])
        if a != b:
            parent[a] = b

    # Map canonical root hash -> readable eye_id (e.g., eye_00)
    roots = sorted(set(find(h) for h in md5_map.values()))
    root_to_eye = {r: f"fire_eye_{i:02d}" for i, r in enumerate(roots)}

    queries, gallery = [], []
    for p in pairs:
        q_fn, g_fn = f"{p}_2.jpg", f"{p}_1.jpg"
        q_h, g_h = md5_map[q_fn], md5_map[g_fn]
        eye_id = root_to_eye[find(q_h)]
        cat = p[0]
        gt_path = os.path.join(gt_dir, f"control_points_{p}_1_2.txt")
        queries.append({
            "pair": p,
            "cat": cat,
            "name": q_fn,
            "eye_id": eye_id,
            "md5": q_h,
            "img_path": os.path.join(img_dir, q_fn),
            "gt_path": gt_path,
        })
        gallery.append({
            "pair": p,
            "cat": cat,
            "name": g_fn,
            "eye_id": eye_id,
            "md5": g_h,
            "img_path": os.path.join(img_dir, g_fn),
            "gt_path": gt_path,
        })

    # Boolean matrix [Q, G]: True where query and gallery are byte-for-byte identical
    same_md5_mask = np.zeros((len(queries), len(gallery)), dtype=bool)
    for i, q in enumerate(queries):
        for j, g in enumerate(gallery):
            if q["md5"] == g["md5"]:
                same_md5_mask[i, j] = True

    # Unique images keyed by MD5 for fast feature extraction caching
    unique_images = {}
    for item in queries + gallery:
        if item["md5"] not in unique_images:
            unique_images[item["md5"]] = item["img_path"]

    return {
        "name": "FIRE",
        "queries": queries,
        "gallery": gallery,
        "unique_images": unique_images,
        "same_md5_mask": same_md5_mask,
        "fov_mask_path": os.path.join(mask_dir, "mask.png"),
        "feature_mask_path": os.path.join(mask_dir, "feature_mask.png"),
        "num_eyes": len(roots),
    }


def evaluate_score_matrix(scores: np.ndarray, queries: list, gallery: list,
                          exclude_mask: np.ndarray = None):
    """
    Evaluate 1:N identification (Top-1 accuracy) and 1:1 verification (EER / ROC / threshold metrics)
    given a [Q, G] similarity score matrix (higher = more similar).
    """
    Q, G = scores.shape
    s = scores.astype(np.float64).copy()
    if exclude_mask is not None:
        s = np.where(exclude_mask, -1e18, s)

    q_ids = [q["eye_id"] for q in queries]
    g_ids = [g["eye_id"] for g in gallery]

    # Top-1 retrieval
    top1_idx = np.argmax(s, axis=1)
    top1_scores = s[np.arange(Q), top1_idx]
    correct = np.array([q_ids[i] == g_ids[top1_idx[i]] for i in range(Q)], dtype=bool)
    top1_acc = float(np.mean(correct))

    # Breakdown by FIRE category if present
    by_cat = {}
    if "cat" in queries[0]:
        for c in ["S", "P", "A"]:
            idxs = [i for i, q in enumerate(queries) if q["cat"] == c]
            by_cat[c] = float(np.mean(correct[idxs])) if idxs else 0.0

    # Verification (genuine vs impostor scores across all valid (q, g) pairs)
    gen_scores, imp_scores = [], []
    for i in range(Q):
        for j in range(G):
            if exclude_mask is not None and exclude_mask[i, j]:
                continue
            if q_ids[i] == g_ids[j]:
                gen_scores.append(scores[i, j])
            else:
                imp_scores.append(scores[i, j])
    gen_scores = np.array(gen_scores, dtype=np.float64)
    imp_scores = np.array(imp_scores, dtype=np.float64)

    # Sweep thresholds for FAR / FRR / EER
    all_vals = np.concatenate([gen_scores, imp_scores])
    lo, hi = float(np.min(all_vals)), float(np.max(all_vals))
    if hi > lo:
        thresholds = np.linspace(lo, hi, 400)
    else:
        thresholds = np.array([lo])
    fars = np.array([np.mean(imp_scores >= t) for t in thresholds])
    frrs = np.array([np.mean(gen_scores < t) for t in thresholds])
    eer_idx = int(np.argmin(np.abs(fars - frrs)))
    eer = float(0.5 * (fars[eer_idx] + frrs[eer_idx]))
    eer_thr = float(thresholds[eer_idx])

    # Open-set / authentication accuracy at best Top-1 threshold (optional metric)
    # Using Top-1 score: if top1_score >= t and correct -> accept correctly
    # Also compute AUC via trapezoidal rule on ROC (TPR = 1 - FRR vs FPR = FAR)
    order = np.argsort(fars)
    auc = float(np.trapezoid(1.0 - frrs[order], fars[order])) if hasattr(np, "trapezoid") else float(np.trapz(1.0 - frrs[order], fars[order]))

    # Collect failure cases
    failures = []
    for i in range(Q):
        if not correct[i]:
            # Best true gallery match
            true_js = [j for j in range(G) if g_ids[j] == q_ids[i] and (exclude_mask is None or not exclude_mask[i, j])]
            best_true_j = max(true_js, key=lambda j: s[i, j]) if true_js else -1
            failures.append({
                "q_idx": i,
                "q_name": queries[i]["name"],
                "q_eye": q_ids[i],
                "q_cat": queries[i].get("cat", ""),
                "pred_name": gallery[int(top1_idx[i])]["name"],
                "pred_eye": g_ids[int(top1_idx[i])],
                "pred_score": float(top1_scores[i]),
                "true_name": gallery[best_true_j]["name"] if best_true_j >= 0 else "",
                "true_score": float(s[i, best_true_j]) if best_true_j >= 0 else 0.0,
            })

    return {
        "top1_acc": top1_acc,
        "correct_count": int(np.sum(correct)),
        "total": Q,
        "by_cat": by_cat,
        "eer": eer,
        "eer_thr": eer_thr,
        "auc": auc,
        "gen_mean": float(np.mean(gen_scores)),
        "imp_mean": float(np.mean(imp_scores)),
        "failures": failures,
        "top1_idx": top1_idx.tolist(),
        "top1_scores": top1_scores.tolist(),
    }


if __name__ == "__main__":
    v = load_vistel()
    f = load_fire()
    print(f"Vistel: {len(v['queries'])} queries, {len(v['gallery'])} gallery")
    print(f"FIRE:   {len(f['queries'])} queries, {len(f['gallery'])} gallery, {len(f['unique_images'])} unique imgs, {f['num_eyes']} eyes, {int(f['same_md5_mask'].sum())} exact-md5 pairs")
