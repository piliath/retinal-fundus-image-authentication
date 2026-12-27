"""Module 4 - anatomical / vascular-structure keypoint route (improved).

Run from the workspace root:

    .venv/Scripts/python.exe 模块四/module4_structural_improved.py
    .venv/Scripts/python.exe 模块四/module4_structural_improved.py --dataset fire --variant final
    .venv/Scripts/python.exe 模块四/module4_structural_improved.py --dataset fire --ablation

The script intentionally has no learned component.  Vessel probability maps
(VISTEL: provided; FIRE: green-channel Frangi+Sato) are skeletonised, converted
to a branch graph, and sampled at branch points.  The final configuration uses
an orientation-sensitive local polar histogram followed by two-point similarity
RANSAC; the ablation options additionally provide a rotation-invariant
shape-context descriptor, Hungarian assignment, stronger spur pruning, and a
Frangi-only extraction.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import linear_sum_assignment

from module4_structure_core import (
    build_graph,
    fire_probability,
    prune_spurs,
    skeleton_from_probability,
    vistel_probability,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
FIRE_ROOT = ROOT / "fire"
VISTEL_ROOT = ROOT / "vistel"


@dataclass(frozen=True)
class Config:
    size: int = 512
    fire_mode: str = "combo"
    fire_threshold_factor: float = 0.7
    vistel_threshold_factor: float = 1.0
    vistel_mode: str = "provided"
    # Final configuration deliberately keeps short terminal branches: many
    # genuine bifurcations live on a short leaf, and pruning them removed true
    # matchable structure (see the ablation table in the report).
    prune_length: float = 0.0
    prune_iterations: int = 12
    min_object_size: int = 60
    keypoint_limit: int = 80
    keypoint_nms: float = 14.0
    descriptor: str = "polar"
    matcher: str = "ransac"
    ransac_tolerance: float = 8.0
    ransac_scale_min: float = 0.55
    ransac_scale_max: float = 1.70
    max_correspondences: int = 80
    workers: int = 8


# ---------------------------------------------------------------------------
# Keypoint detection and descriptors


def select_keypoints(graph, probability: np.ndarray, limit: int, nms: float):
    """Return branch points sorted by incident skeleton length, NMS-filtered."""
    incident: dict[int, list[float]] = {node: [] for node in graph.nodes}
    for u, v, _path, length in graph.edges:
        incident[u].append(length)
        incident[v].append(length)

    candidates = []
    for node, (cy, cx) in graph.nodes.items():
        degree = len(graph.adjacency.get(node, ()))
        if degree < 3:
            continue
        lengths = sorted(incident.get(node, []), reverse=True)
        total = float(sum(lengths))
        salience = total + 0.5 * min(lengths[0] if lengths else 0.0, 80.0)
        candidates.append((salience, node, cy, cx, degree, total))
    candidates.sort(reverse=True)

    selected = []
    for salience, node, cy, cx, degree, total in candidates:
        if all((cy - y) ** 2 + (cx - x) ** 2 >= nms**2
               for _, _, y, x, _, _ in selected):
            selected.append((salience, node, cy, cx, degree, total))
        if len(selected) >= limit:
            break
    return selected


def polar_shape_context(
    skeleton: np.ndarray,
    probability: np.ndarray,
    center_x: float,
    center_y: float,
    rings=(8, 16, 32, 64),
    n_bins: int = 16,
    harmonics: int = 5,
) -> np.ndarray:
    """Rotation-invariant local shape context of the skeleton around a point.

    For every radial ring we build an angular histogram of skeleton pixels and
    keep the magnitude of its low-frequency Fourier coefficients.  A rotation
    only multiplies the Fourier coefficients by a phase; their magnitude is
    therefore unchanged.  The descriptor is L2-normalised.
    """
    radius = int(max(rings))
    y0 = max(0, int(center_y) - radius)
    y1 = min(skeleton.shape[0], int(center_y) + radius + 1)
    x0 = max(0, int(center_x) - radius)
    x1 = min(skeleton.shape[1], int(center_x) + radius + 1)
    ys, xs = np.nonzero(skeleton[y0:y1, x0:x1])
    ys = ys + y0
    xs = xs + x0
    if len(ys) == 0:
        return np.zeros(len(rings) * (harmonics + 1), dtype=np.float32)

    distance = np.hypot(ys - center_y, xs - center_x)
    angle = (np.arctan2(ys - center_y, xs - center_x) + 2.0 * np.pi) % (2.0 * np.pi)
    features = []
    inner = 0.0
    for outer in rings:
        radius_mask = (distance >= inner) & (distance < outer)
        histogram = np.zeros(n_bins, dtype=np.float64)
        indices = ((angle[radius_mask] / (2.0 * np.pi)) * n_bins).astype(int) % n_bins
        np.add.at(histogram, indices, 1.0)
        coefficients = np.abs(np.fft.rfft(histogram))[: harmonics + 1]
        features.extend(coefficients.tolist())
        inner = outer
    feature = np.asarray(features, dtype=np.float32)
    feature /= np.linalg.norm(feature) + 1e-9
    return feature


def polar_histogram_descriptor(
    skeleton: np.ndarray,
    probability: np.ndarray,
    center_x: float,
    center_y: float,
    rings=(6, 18, 36),
    n_bins: int = 16,
) -> np.ndarray:
    """Rotation-sensitive local polar histogram (the original baseline style)."""
    radius = int(max(rings))
    y0 = max(0, int(center_y) - radius)
    y1 = min(skeleton.shape[0], int(center_y) + radius + 1)
    x0 = max(0, int(center_x) - radius)
    x1 = min(skeleton.shape[1], int(center_x) + radius + 1)
    ys, xs = np.nonzero(skeleton[y0:y1, x0:x1])
    ys = ys + y0
    xs = xs + x0
    distance = np.hypot(ys - center_y, xs - center_x)
    angle = (np.arctan2(ys - center_y, xs - center_x) + 2.0 * np.pi) % (2.0 * np.pi)
    features = []
    inner = 0.0
    for outer in rings:
        radius_mask = (distance >= inner) & (distance < outer)
        histogram = np.zeros(n_bins, dtype=np.float64)
        indices = ((angle[radius_mask] / (2.0 * np.pi)) * n_bins).astype(int) % n_bins
        np.add.at(histogram, indices, 1.0)
        features.extend(histogram.tolist())
        inner = outer
    feature = np.asarray(features, dtype=np.float32)
    feature /= np.linalg.norm(feature) + 1e-9
    # Retain a weak degree signal just like the original baseline descriptor.
    return np.concatenate([feature, np.array([0.0], dtype=np.float32)])


def descriptor_for(cfg: Config, skeleton, probability, x, y):
    if cfg.descriptor == "polar":
        return polar_histogram_descriptor(skeleton, probability, x, y)
    return polar_shape_context(skeleton, probability, x, y)


# ---------------------------------------------------------------------------
# Feature extraction (store coordinates but not the full skeleton for IPC)


def _manifest(dataset: str):
    if dataset == "fire":
        path = FIRE_ROOT / "manifest_unique.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    path = VISTEL_ROOT / "manifest.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _record_path(dataset: str, record: dict) -> Path:
    if dataset == "fire":
        return FIRE_ROOT / record["rel_split_path"]
    return VISTEL_ROOT / record["rel_img_path"]


def _vessel_path(dataset: str, record: dict) -> Path:
    return VISTEL_ROOT / record["rel_vessel_path"]


def encode_record(task):
    """Worker function: probability map -> pruned skeleton -> keypoints/descriptors."""
    dataset, record, cfg = task
    warnings.filterwarnings("ignore")
    image_path = _record_path(dataset, record)
    if dataset == "fire":
        probability, fov = fire_probability(image_path, cfg.size, cfg.fire_mode)
        factor = cfg.fire_threshold_factor
    elif cfg.vistel_mode == "selfextract":
        # Control: apply the FIRE green-channel/ridge pipeline to VISTEL RGB.
        # The VISTEL circle is slightly wider than FIRE's.
        probability, fov = fire_probability(
            image_path, cfg.size, cfg.fire_mode, fov_radius=0.470
        )
        factor = cfg.fire_threshold_factor
    else:
        probability, fov = vistel_probability(_vessel_path(dataset, record), cfg.size)
        factor = cfg.vistel_threshold_factor

    skeleton, binary, threshold = skeleton_from_probability(
        probability, fov, threshold_factor=factor, min_object_size=cfg.min_object_size
    )
    skeleton_raw = skeleton
    skeleton = prune_spurs(
        skeleton, minimum_length=cfg.prune_length, max_iterations=cfg.prune_iterations
    )
    graph = build_graph(skeleton)
    selected = select_keypoints(
        graph, probability, cfg.keypoint_limit, cfg.keypoint_nms
    )
    points = np.asarray(
        [[y, x, degree] for _salience, _node, y, x, degree, _total in selected],
        dtype=np.float32,
    ).reshape(-1, 3)
    descriptor_dimension = (
        3 * 16 + 1 if cfg.descriptor == "polar" else 4 * (5 + 1)
    )
    descriptors = np.stack(
        [
            descriptor_for(cfg, skeleton, probability, x, y)
            for _salience, _node, y, x, _degree, _total in selected
        ]
    ).astype(np.float32) if selected else np.zeros(
        (0, descriptor_dimension), dtype=np.float32
    )
    incident_lengths = []
    for node, (cy, cx) in graph.nodes.items():
        if any(node == item[1] for item in selected):
            incident_lengths.append(float(sum(
                length for u, v, _path, length in graph.edges if u == node or v == node
            )))

    stats = {
        "record_id": record.get("unique_id") or record.get("image_id"),
        "eye_id": record["eye_id"],
        "split": record.get("clean_split") or record.get("split"),
        "threshold": float(threshold),
        "binary_pixels": int(binary.sum()),
        "skeleton_pixels": int(skeleton.sum()),
        "skeleton_pixels_raw": int(skeleton_raw.sum()),
        "junction_candidates": int(sum(
            1 for node in graph.nodes if len(graph.adjacency.get(node, ())) >= 3
        )),
        "keypoints": int(len(points)),
        "incident_length_mean": float(np.mean(incident_lengths)) if incident_lengths else 0.0,
    }
    return {
        "record_id": stats["record_id"],
        "eye_id": record["eye_id"],
        "split": stats["split"],
        "points": points,
        "descriptors": descriptors,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Pair matching


def _candidate_correspondences(similarity: np.ndarray, threshold: float = 0.35,
                               max_correspondences: int = 80):
    candidates: dict[tuple[int, int], float] = {}

    def add(qi: int, gi: int):
        value = float(similarity[qi, gi])
        if value >= threshold:
            candidates[(qi, gi)] = value

    if similarity.size == 0:
        return []
    top_q = min(2, similarity.shape[1])
    for qi in range(similarity.shape[0]):
        for gi in np.argsort(similarity[qi])[-top_q:][::-1]:
            add(qi, int(gi))
    top_g = min(2, similarity.shape[0])
    for gi in range(similarity.shape[1]):
        for qi in np.argsort(similarity[:, gi])[-top_g:][::-1]:
            add(int(qi), gi)
    ordered = sorted(candidates.items(), key=lambda item: item[1], reverse=True)
    return ordered[:max_correspondences]


def _hungarian_score(query: np.ndarray, gallery: np.ndarray,
                     threshold: float = 0.35) -> tuple[float, int]:
    if query.shape[0] == 0 or gallery.shape[0] == 0:
        return 0.0, 0
    similarity = query @ gallery.T
    rows, columns = linear_sum_assignment(1.0 - similarity)
    valid = similarity[rows, columns] >= threshold
    if not np.any(valid):
        return 0.0, 0
    values = similarity[rows, columns][valid]
    return float(values.mean()), int(valid.sum())


def _ransac_score(
    query_points: np.ndarray,
    query_descriptors: np.ndarray,
    gallery_points: np.ndarray,
    gallery_descriptors: np.ndarray,
    cfg: Config,
) -> tuple[float, int]:
    """Two-point similarity RANSAC with exhaustive pair hypotheses.

    Coordinates are treated as complex numbers, so a similarity is simply
    ``z -> a*z + b``.  Every pair of putative correspondences defines one
    hypothesis; the pair with the most inliers is kept and refined on its
    inliers by least squares.  The score is the inlier count plus a small
    descriptor-similarity tie-breaker.
    """
    if query_points.shape[0] < 3 or gallery_points.shape[0] < 3:
        return 0.0, 0
    similarity = query_descriptors @ gallery_descriptors.T
    correspondences = _candidate_correspondences(
        similarity, threshold=0.35, max_correspondences=cfg.max_correspondences
    )
    if len(correspondences) < 3:
        return 0.0, 0

    q_index = np.asarray([item[0][0] for item in correspondences], dtype=np.int32)
    g_index = np.asarray([item[0][1] for item in correspondences], dtype=np.int32)
    weights = np.asarray([item[1] for item in correspondences], dtype=np.float64)
    # Complex coordinates use real=x, imag=y throughout this function.
    qc = query_points[q_index, 1] + 1j * query_points[q_index, 0]
    gc = gallery_points[g_index, 1] + 1j * gallery_points[g_index, 0]

    pair_i, pair_j = np.triu_indices(len(correspondences), k=1)
    valid = (q_index[pair_i] != q_index[pair_j]) & (
        g_index[pair_i] != g_index[pair_j]
    )
    pair_i = pair_i[valid]
    pair_j = pair_j[valid]
    if len(pair_i) == 0:
        return 0.0, 0

    vq = qc[pair_j] - qc[pair_i]
    vg = gc[pair_j] - gc[pair_i]
    usable = np.abs(vq) >= 6.0
    pair_i = pair_i[usable]
    pair_j = pair_j[usable]
    vq = vq[usable]
    vg = vg[usable]
    scale_rotation = vg / vq
    usable = (
        (np.abs(scale_rotation) >= cfg.ransac_scale_min)
        & (np.abs(scale_rotation) <= cfg.ransac_scale_max)
    )
    pair_i = pair_i[usable]
    pair_j = pair_j[usable]
    scale_rotation = scale_rotation[usable]
    if len(scale_rotation) == 0:
        return 0.0, 0

    translation = gc[pair_i] - scale_rotation * qc[pair_i]
    residual = np.abs(
        scale_rotation[:, None] * qc[None, :]
        + translation[:, None]
        - gc[None, :]
    )
    inlier_mask = residual < cfg.ransac_tolerance
    inlier_count = inlier_mask.sum(axis=1)
    # tie-break hypotheses with the same inlier count by descriptor weight
    inlier_weight = (inlier_mask * weights[None, :]).sum(axis=1)
    best = int(np.lexsort((inlier_weight, inlier_count))[-1])
    inliers = inlier_mask[best]
    count = int(inlier_count[best])
    if count < 2:
        return 0.0, count

    # Least-squares refinement of a and b on the winning inlier set.
    q_inlier = query_points[q_index[inliers]][:, :2]
    g_inlier = gallery_points[g_index[inliers]][:, :2]
    x = q_inlier[:, 1]
    y = q_inlier[:, 0]
    u = g_inlier[:, 1]
    v = g_inlier[:, 0]
    design = np.zeros((2 * count, 4), dtype=np.float64)
    target = np.zeros(2 * count, dtype=np.float64)
    design[0::2, 0] = x
    design[0::2, 1] = -y
    design[0::2, 2] = 1.0
    design[1::2, 0] = y
    design[1::2, 1] = x
    design[1::2, 3] = 1.0
    target[0::2] = u
    target[1::2] = v
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    a = complex(solution[0], solution[1])
    b = complex(solution[2], solution[3])
    residual = np.abs(a * qc + b - gc)
    refined = residual < cfg.ransac_tolerance
    count = int(refined.sum())
    if count < 2:
        return 0.0, count
    score = float(
        count
        + 0.25 * weights[refined].mean()
        + 0.05 * weights[refined].sum() / max(len(query_points), 1)
    )
    return score, count


def pair_score(query: dict, gallery: dict, cfg: Config) -> tuple[float, int]:
    if cfg.matcher == "hungarian":
        return _hungarian_score(query["descriptors"], gallery["descriptors"])
    return _ransac_score(
        query["points"], query["descriptors"],
        gallery["points"], gallery["descriptors"],
        cfg,
    )


# ---------------------------------------------------------------------------
# Evaluation


def _average_precision(relevant: np.ndarray, scores: np.ndarray) -> float:
    if not np.any(relevant):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    hits = relevant[order]
    positions = np.nonzero(hits)[0] + 1
    return float(np.mean(np.arange(1, len(positions) + 1) / positions))


def _encode_all(records, dataset, cfg):
    tasks = [(dataset, record, cfg) for record in records]
    if cfg.workers <= 1:
        return [encode_record(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=cfg.workers) as executor:
        return list(executor.map(encode_record, tasks))


def evaluate(dataset: str, cfg: Config, output_dir: Path, label: str,
             encode: bool = True):
    records = _manifest(dataset)
    queries = [record for record in records if (
        record.get("clean_split") == "query" or record.get("split") == "query"
    )]
    galleries = [record for record in records if not (
        record.get("clean_split") == "query" or record.get("split") == "query"
    )]
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    query_features = _encode_all(queries, dataset, cfg)
    gallery_features = _encode_all(galleries, dataset, cfg)
    elapsed_encode = time.time() - start
    print(f"[{label}/{dataset}] encoded {len(queries)} queries + "
          f"{len(galleries)} galleries in {elapsed_encode:.1f}s", flush=True)

    query_eyes = np.asarray([item["eye_id"] for item in queries])
    gallery_eyes = np.asarray([item["eye_id"] for item in galleries])
    score_matrix = np.zeros((len(queries), len(galleries)), dtype=np.float32)
    inlier_matrix = np.zeros_like(score_matrix, dtype=np.int16)

    match_start = time.time()
    for qi, query in enumerate(query_features):
        for gi, gallery in enumerate(gallery_features):
            score, inliers = pair_score(query, gallery, cfg)
            score_matrix[qi, gi] = score
            inlier_matrix[qi, gi] = inliers
        if (qi + 1) % 10 == 0:
            print(f"[{label}/{dataset}] matched {qi + 1}/{len(queries)}", flush=True)
    elapsed_match = time.time() - match_start

    per_query_rows = []
    top_gallery_rows = []
    aps = []
    rank1_hits = []
    rank5_hits = []
    for qi, query in enumerate(query_features):
        scores = score_matrix[qi]
        relevant = gallery_eyes == query["eye_id"]
        order = np.argsort(-scores, kind="stable")
        ranks = np.nonzero(relevant[order])[0] + 1
        rank = int(ranks[0]) if len(ranks) else len(galleries) + 1
        ap = _average_precision(relevant, scores)
        aps.append(ap)
        rank1_hits.append(rank == 1)
        rank5_hits.append(rank <= 5)
        predicted_eye = str(gallery_eyes[order[0]])
        best_score = float(scores[order[0]])
        second_eye_score = -1.0
        for index in order[1:]:
            if gallery_eyes[index] != predicted_eye:
                second_eye_score = float(scores[index])
                break
        per_query_rows.append({
            "dataset": dataset,
            "label": label,
            "query_id": queries[qi].get("unique_id") or queries[qi].get("image_id"),
            "eye_id": query["eye_id"],
            "predicted_eye": predicted_eye,
            "rank1": int(rank == 1),
            "rank5": int(rank <= 5),
            "true_rank": rank,
            "ap": ap,
            "best_score": best_score,
            "best_other_eye_score": second_eye_score,
            "score_margin": best_score - second_eye_score,
            "query_keypoints": int(len(query["points"])),
            "query_skeleton_pixels": int(query["stats"]["skeleton_pixels"]),
            "query_threshold": float(query["stats"]["threshold"]),
        })
        for rank_index, gi in enumerate(order[:5], start=1):
            top_gallery_rows.append({
                "dataset": dataset,
                "label": label,
                "query_id": per_query_rows[-1]["query_id"],
                "rank": rank_index,
                "gallery_id": galleries[gi].get("unique_id") or galleries[gi].get("image_id"),
                "gallery_eye": str(gallery_eyes[gi]),
                "correct": int(gallery_eyes[gi] == query["eye_id"]),
                "score": float(scores[gi]),
                "inliers": int(inlier_matrix[qi, gi]),
            })

    feature_rows = [
        stats for item in query_features + gallery_features for stats in [item["stats"]]
    ]
    summary = {
        "dataset": dataset,
        "label": label,
        "query_count": len(queries),
        "gallery_count": len(galleries),
        "rank1": float(np.mean(rank1_hits)) if queries else 0.0,
        "rank5": float(np.mean(rank5_hits)) if queries else 0.0,
        "map": float(np.mean(aps)) if queries else 0.0,
        "mean_query_keypoints": float(np.mean([
            len(item["points"]) for item in query_features
        ])) if queries else 0.0,
        "mean_gallery_keypoints": float(np.mean([
            len(item["points"]) for item in gallery_features
        ])) if galleries else 0.0,
        "median_query_keypoints": float(np.median([
            len(item["points"]) for item in query_features
        ])) if queries else 0.0,
        "query_zero_keypoint_fraction": float(np.mean([
            len(item["points"]) == 0 for item in query_features
        ])) if queries else 0.0,
        "encode_seconds": elapsed_encode,
        "match_seconds": elapsed_match,
        "config": json.dumps(asdict(cfg), ensure_ascii=False),
    }

    with (output_dir / f"per_query_{label}_{dataset}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_query_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_query_rows)
    with (output_dir / f"top5_{label}_{dataset}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(top_gallery_rows[0].keys()))
        writer.writeheader()
        writer.writerows(top_gallery_rows)
    with (output_dir / f"features_{label}_{dataset}.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(feature_rows[0].keys()))
        writer.writeheader()
        writer.writerows(feature_rows)
    np.savez_compressed(
        output_dir / f"scores_{label}_{dataset}.npz",
        query_ids=np.asarray([row["query_id"] for row in per_query_rows]),
        gallery_ids=np.asarray([
            record.get("unique_id") or record.get("image_id") for record in galleries
        ]),
        query_eyes=query_eyes,
        gallery_eyes=gallery_eyes,
        scores=score_matrix,
        inliers=inlier_matrix,
    )
    print(
        f"[{label}/{dataset}] R1={summary['rank1']:.3f} "
        f"R5={summary['rank5']:.3f} mAP={summary['map']:.3f} "
        f"meanKP(query)={summary['mean_query_keypoints']:.1f} "
        f"matching={elapsed_match:.1f}s",
        flush=True,
    )
    return summary


def _write_summary(summaries, output_dir: Path, prefix: str):
    """Merge rows into an existing sweep summary keyed by (dataset, label).

    This keeps earlier ablation rows when a later command runs only one extra
    variant, so the comparison table never silently shrinks.
    """
    path = output_dir / f"{prefix}.csv"
    fields = list(summaries[0].keys())
    merged: dict[tuple[str, str], dict] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                merged[(row["dataset"], row["label"])] = row
    for row in summaries:
        merged[(row["dataset"], row["label"])] = row
    rows = sorted(merged.values(), key=lambda row: (row["dataset"], row["label"]))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _variant_config(base: Config, variant: str) -> tuple[Config, str]:
    """Resolve a named ablation.  ``base`` is the final configuration."""
    aliases = {
        "polar_ransac": "final",
        "polar_ransac_noprune": "final",
        "polar_ransac_t07_noprune": "final",
        "no_prune": "final",
    }
    variant = aliases.get(variant, variant)
    if variant == "final":
        return base, "final"
    if variant == "polar_hungarian":
        return replace(base, matcher="hungarian"), "polar_hungarian"
    if variant == "shape_ransac":
        return replace(base, descriptor="shape_context"), "shape_ransac"
    if variant == "shape_hungarian":
        return replace(base, descriptor="shape_context", matcher="hungarian"), "shape_hungarian"
    if variant == "no_sato":
        return replace(base, fire_mode="frangi"), "no_sato"
    if variant == "prune12":
        return replace(base, prune_length=12.0), "prune12"
    if variant == "t08":
        return replace(base, fire_threshold_factor=0.8), "t08"
    # Positive cumulative stack used by the final report.  S1 is a bundle: it
    # switches the shared front end to Otsu/ridge/skeleton branch points; the
    # later stages each add one further switch.  The report states this
    # explicitly and pairs S4/S5 with a 2x2 factorial check below.
    if variant == "s1_frontend":
        return replace(
            base,
            fire_mode="frangi",
            fire_threshold_factor=0.8,
            prune_length=12.0,
            matcher="hungarian",
        ), "s1_frontend"
    if variant == "s2_sato":
        return replace(
            base,
            fire_mode="combo",
            fire_threshold_factor=0.8,
            prune_length=12.0,
            matcher="hungarian",
        ), "s2_sato"
    if variant == "s3_threshold":
        return replace(
            base,
            fire_mode="combo",
            fire_threshold_factor=0.7,
            prune_length=12.0,
            matcher="hungarian",
        ), "s3_threshold"
    if variant == "s4_ransac":
        return replace(
            base,
            fire_mode="combo",
            fire_threshold_factor=0.7,
            prune_length=12.0,
            matcher="ransac",
        ), "s4_ransac"
    if variant == "s5_unpruned":
        return replace(
            base,
            fire_mode="combo",
            fire_threshold_factor=0.7,
            prune_length=0.0,
            matcher="ransac",
        ), "s5_unpruned"
    if variant == "vistel_selfextract":
        return replace(base, vistel_mode="selfextract"), "vistel_selfextract"
    # 2x2 factorial check on the S3 front end: matcher x pruning.
    if variant in {"fact_h_p12", "fact_r_p12", "fact_h_p0", "fact_r_p0"}:
        matcher = "ransac" if "_r_" in variant else "hungarian"
        prune = 0.0 if variant.endswith("p0") else 12.0
        return replace(
            base,
            fire_mode="combo",
            fire_threshold_factor=0.7,
            prune_length=prune,
            matcher=matcher,
        ), variant
    raise ValueError(f"unknown variant: {variant}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["fire", "vistel", "both"], default="both")
    parser.add_argument("--variant", default="final")
    parser.add_argument("--ablation", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", default=str(ROOT / "模块四" / "module4_results_final"))
    parser.add_argument("--workers-encoding", type=int, default=None,
                        help="deprecated alias for --workers")
    args = parser.parse_args()

    base = Config(workers=args.workers if args.workers_encoding is None else args.workers_encoding)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = ["fire", "vistel"] if args.dataset == "both" else [args.dataset]
    if args.ablation is not None:
        variants = args.ablation or [
            "final", "polar_hungarian", "shape_ransac", "shape_hungarian",
            "no_sato", "prune12", "t08",
        ]
    else:
        variants = [args.variant]

    summaries = []
    for variant in variants:
        cfg, label = _variant_config(base, variant)
        for dataset in datasets:
            summary = evaluate(dataset, cfg, output_dir, label)
            summaries.append(summary)
    _write_summary(summaries, output_dir, "summary_sweep")
    print("wrote", output_dir, flush=True)


if __name__ == "__main__":
    main()
