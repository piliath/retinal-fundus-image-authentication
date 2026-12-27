"""Generic automatic-keypoint proxy baseline (SIFT) for the Module 4 contrast.

The real Module 3 implementation is not present in this workspace.  This
script supplies a transparent stand-in: standard SIFT on the plain grey image
(no CLAHE), RootSIFT descriptors, ratio-test + mutual matching, and the same
two-point similarity RANSAC used by the structural route.  It is deliberately
not vessel-aware, so the difference to Module 4 is the keypoint definition
(automatic saliency vs. anatomical branch points), not the matcher.

A deterministic cap keeps matching tractable.  The cap is applied uniformly
along the scan-order list (not by taking the first rows), and the report also
runs the same cap (80 points) as the structural route to test whether the
comparison depends on the detector's point budget.

Run from the workspace root:
    .venv/Scripts/python.exe 模块四/module4_generic_keypoint_baseline.py
"""
from __future__ import annotations

import argparse
import csv
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.exposure import equalize_adapthist
from skimage.feature import SIFT
from skimage.transform import resize

from module4_structural_improved import (
    Config,
    FIRE_ROOT,
    VISTEL_ROOT,
    _average_precision,
    _manifest,
    _record_path,
)

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
SIZE = 512
FOV_RADIUS = {"fire": 0.462, "vistel": 0.470}
MAX_KEYPOINTS = 400


def fov_mask(dataset: str):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    radius = FOV_RADIUS[dataset] * SIZE - 6.0
    return ((xx - (SIZE - 1) / 2.0) ** 2 + (yy - (SIZE - 1) / 2.0) ** 2) <= radius**2


def generic_features(dataset: str, record: dict, max_keypoints: int | None = None):
    cap = MAX_KEYPOINTS if max_keypoints is None else int(max_keypoints)
    image = Image.open(_record_path(dataset, record)).convert("RGB").resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR
    )
    gray = rgb2gray(np.asarray(image, dtype=np.float32) / 255.0)
    fov = fov_mask(dataset)
    # A generic detector runs on the plain gray image.  Deliberately no CLAHE:
    # a strong local-contrast boost makes SIFT fire thousands of times on
    # sensor noise and would make the comparison depend on an arbitrary cap.
    sift = SIFT(n_octaves=5, n_scales=3, sigma_min=1.6, c_dog=0.008)
    sift.detect_and_extract(gray)
    points = sift.keypoints
    descriptors = sift.descriptors
    inside = fov[points[:, 0].clip(0, SIZE - 1), points[:, 1].clip(0, SIZE - 1)]
    points = points[inside]
    descriptors = descriptors[inside]
    if len(points) > cap:
        ordered = np.argsort(points[:, 0] * SIZE + points[:, 1])
        pick = np.linspace(0, len(ordered) - 1, cap).round().astype(int)
        keep = ordered[pick]
        points, descriptors = points[keep], descriptors[keep]
    descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-9))
    descriptors = descriptors / (np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-9)
    return {"points": points.astype(np.float32), "descriptors": descriptors.astype(np.float32)}


def ratio_matches(query, gallery, max_correspondences=80):
    q, g = query["descriptors"], gallery["descriptors"]
    if q.shape[0] < 3 or g.shape[0] < 3:
        return []
    similarity = q @ g.T
    top_q = np.argpartition(-similarity, kth=min(2, g.shape[0] - 1), axis=1)[:, :2]
    top_g = np.argpartition(-similarity, kth=min(2, q.shape[0] - 1), axis=0)[:2, :]
    candidates = []
    for qi in range(q.shape[0]):
        gi = int(top_q[qi, 0])
        s1, s2 = similarity[qi, gi], similarity[qi, int(top_q[qi, 1])]
        if s1 < 0.50 or s1 - s2 < 0.05:
            continue
        qi_reverse = int(top_g[0, gi])
        if qi_reverse != qi:
            continue
        candidates.append(((qi, gi), float(s1)))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[:max_correspondences]


def ransac_score(query, gallery):
    correspondences = ratio_matches(query, gallery)
    if len(correspondences) < 3:
        return 0.0, 0, 0
    q_index = np.asarray([item[0][0] for item in correspondences], dtype=np.int32)
    g_index = np.asarray([item[0][1] for item in correspondences], dtype=np.int32)
    weights = np.asarray([item[1] for item in correspondences], dtype=np.float64)
    qp, gp = query["points"], gallery["points"]
    qc = qp[q_index, 1] + 1j * qp[q_index, 0]
    gc = gp[g_index, 1] + 1j * gp[g_index, 0]
    pair_i, pair_j = np.triu_indices(len(correspondences), k=1)
    valid = (q_index[pair_i] != q_index[pair_j]) & (g_index[pair_i] != g_index[pair_j])
    pair_i, pair_j = pair_i[valid], pair_j[valid]
    vq, vg = qc[pair_j] - qc[pair_i], gc[pair_j] - gc[pair_i]
    usable = (np.abs(vq) >= 6.0)
    pair_i, pair_j, vq, vg = pair_i[usable], pair_j[usable], vq[usable], vg[usable]
    ratio = vg / vq
    usable = (np.abs(ratio) >= 0.55) & (np.abs(ratio) <= 1.70)
    ratio, pair_i = ratio[usable], pair_i[usable]
    if len(ratio) == 0:
        return 0.0, 0, len(correspondences)
    translation = gc[pair_i] - ratio * qc[pair_i]
    residual = np.abs(ratio[:, None] * qc[None, :] + translation[:, None] - gc[None, :])
    mask = residual < 8.0
    counts = mask.sum(axis=1)
    weights_in = (mask * weights[None, :]).sum(axis=1)
    best = int(np.lexsort((weights_in, counts))[-1])
    inliers = mask[best]
    count = int(counts[best])
    if count < 2:
        return 0.0, count, len(correspondences)
    # Refine on inliers exactly like the structural matcher.
    q_in = qp[q_index[inliers]][:, :2]
    g_in = gp[g_index[inliers]][:, :2]
    x, y, u, v = q_in[:, 1], q_in[:, 0], g_in[:, 1], g_in[:, 0]
    design = np.zeros((2 * count, 4))
    target = np.zeros(2 * count)
    design[0::2, 0], design[0::2, 1], design[0::2, 2] = x, -y, 1.0
    design[1::2, 0], design[1::2, 1], design[1::2, 3] = y, x, 1.0
    target[0::2], target[1::2] = u, v
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    a = complex(solution[0], solution[1])
    b = complex(solution[2], solution[3])
    refined = np.abs(a * qc + b - gc) < 8.0
    count = int(refined.sum())
    if count < 2:
        return 0.0, count, len(correspondences)
    score = float(count + 0.25 * weights[refined].mean())
    return score, count, len(correspondences)


def evaluate(dataset: str, max_keypoints: int):
    records = _manifest(dataset)
    queries = [r for r in records if (r.get("clean_split") or r.get("split")) == "query"]
    galleries = [r for r in records if (r.get("clean_split") or r.get("split")) == "gallery"]
    start = time.time()
    feature_start = time.time()
    q_features = [generic_features(dataset, r, max_keypoints) for r in queries]
    g_features = [generic_features(dataset, r, max_keypoints) for r in galleries]
    feature_seconds = time.time() - feature_start
    q_eyes = [r["eye_id"] for r in queries]
    g_eyes = [r["eye_id"] for r in galleries]
    gallery_by_eye = defaultdict(list)
    for gi, eye in enumerate(g_eyes):
        gallery_by_eye[eye].append(gi)

    per_query = []
    for qi, (qid, q_eye) in enumerate(zip([r.get("unique_id") or r.get("image_id") for r in queries], q_eyes)):
        scores = np.zeros(len(galleries), dtype=np.float64)
        inliers = np.zeros(len(galleries), dtype=np.int32)
        candidates = np.zeros(len(galleries), dtype=np.int32)
        for gi, gallery in enumerate(g_features):
            score, count, cand = ransac_score(q_features[qi], gallery)
            scores[gi] = score
            inliers[gi] = count
            candidates[gi] = cand
        eye_scores = {eye: 0.0 for eye in gallery_by_eye}
        for eye, indices in gallery_by_eye.items():
            eye_scores[eye] = float(np.max(scores[indices]))
        ordered = sorted(eye_scores.items(), key=lambda item: item[1], reverse=True)
        true_rank = next(k + 1 for k, (eye, _s) in enumerate(ordered) if eye == q_eye)
        relevant = np.asarray([g_eyes[gi] == q_eye for gi in range(len(galleries))])
        ap = _average_precision(relevant, scores)
        per_query.append({
            "dataset": dataset,
            "query_id": qid,
            "true_eye": q_eye,
            "predicted_eye": ordered[0][0],
            "true_rank": true_rank,
            "ap": ap,
            "rank1": int(true_rank == 1),
            "rank5": int(true_rank <= 5),
            "query_keypoints": len(q_features[qi]["points"]),
            "mean_candidates": float(candidates.mean()),
            "max_inliers": int(inliers.max()),
        })
    elapsed = time.time() - start
    rank1 = float(np.mean([row["rank1"] for row in per_query]))
    rank5 = float(np.mean([row["rank5"] for row in per_query]))
    m_ap = float(np.mean([row["ap"] for row in per_query]))
    print(f"[{dataset}] queries={len(queries)} galleries={len(galleries)} "
          f"R@1={rank1:.3f} R@5={rank5:.3f} mAP={m_ap:.3f} "
          f"meanKP={np.mean([r['query_keypoints'] for r in per_query]):.1f} "
          f"feature={feature_seconds:.1f}s total={elapsed:.1f}s")
    return per_query, {
        "dataset": dataset,
        "method": "generic_sift",
        "keypoint_cap": int(max_keypoints),
        "query_count": len(queries),
        "gallery_count": len(galleries),
        "rank1": rank1,
        "rank5": rank5,
        "map": m_ap,
        "mean_query_keypoints": float(np.mean([r["query_keypoints"] for r in per_query])),
        "feature_seconds": feature_seconds,
        "total_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-keypoints", type=int, default=MAX_KEYPOINTS)
    parser.add_argument("--output-dir", default=str(HERE / "module4_results_generic"))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = [], []
    for dataset in ("fire", "vistel"):
        rows, summary = evaluate(dataset, args.max_keypoints)
        all_rows.extend(rows)
        summaries.append(summary)
    with (out / "per_query_generic.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (out / "summary_generic.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print("wrote", out)


if __name__ == "__main__":
    main()
