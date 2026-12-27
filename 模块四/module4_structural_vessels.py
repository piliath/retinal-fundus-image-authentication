from __future__ import annotations

import argparse
import csv
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from skimage import morphology
from skimage.exposure import equalize_adapthist
from skimage.filters import frangi, threshold_otsu
from skimage.morphology import closing, opening, disk
from skimage.transform import resize
from skimage.util import img_as_ubyte

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    eye_id: str
    split: str
    image_path: Path
    vessel_path: Path | None = None


def load_records(data_root: Path, dataset: str) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    if dataset == "vistel":
        root = data_root / "vistel"
        with (root / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["split"] not in {"query", "gallery"}:
                    continue
                records.append(ImageRecord(
                    row["image_id"], row["eye_id"], row["split"],
                    root / row["rel_img_path"], root / row["rel_vessel_path"],
                ))
    else:
        root = data_root / "fire"
        with (root / "manifest_unique.csv").open("r", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["clean_split"] not in {"query", "gallery"}:
                    continue
                records.append(ImageRecord(
                    row["unique_id"], row["eye_id"], row["clean_split"],
                    root / row["rel_split_path"], None,
                ))
    missing = [str(record.image_path) for record in records if not record.image_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image: {missing[0]}")
    return records


def vistel_probability(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as source:
        image = np.asarray(source.convert("L"), dtype=np.float32)
    image /= max(float(image.max()), 1.0)
    return resize(image, (size, size), order=1, preserve_range=True, anti_aliasing=True)


def fire_vessel_probability(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32)
    green = rgb[..., 1] / 255.0
    green = resize(green, (size, size), order=1, preserve_range=True, anti_aliasing=True)
    enhanced = equalize_adapthist(green, clip_limit=0.01)
    vessel = frangi(enhanced, sigmas=range(1, 7), black_ridges=True)
    vessel = np.nan_to_num(vessel, nan=0.0, posinf=0.0, neginf=0.0)
    vessel -= float(vessel.min())
    if float(vessel.max()) > 0:
        vessel /= float(vessel.max())
    return vessel


def binary_skeleton(probability: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    binary = probability >= threshold
    binary = opening(binary, footprint=disk(1))
    binary = closing(binary, footprint=disk(2))
    binary = morphology.remove_small_objects(binary, max_size=249)
    skeleton = morphology.skeletonize(binary)
    return skeleton, binary


def prune_end_branches(skeleton: np.ndarray, max_steps: int) -> np.ndarray:
    result = skeleton.copy()
    if max_steps <= 0:
        return result
    for _ in range(max_steps):
        changed = False
        neighbors = np.zeros_like(result, dtype=np.uint8)
        ys, xs = np.nonzero(result)
        for y, x in zip(ys, xs):
            y0, y1 = max(0, y - 1), min(result.shape[0], y + 2)
            x0, x1 = max(0, x - 1), min(result.shape[1], x + 2)
            neighbors[y, x] = np.count_nonzero(result[y0:y1, x0:x1]) - 1
        endpoints = np.argwhere((neighbors == 1) & result)
        for y, x in endpoints:
            length = 0
            previous = (-1, -1)
            current = (int(y), int(x))
            while length < max_steps:
                y, x = current
                candidates = []
                for yy in range(max(0, y - 1), min(result.shape[0], y + 2)):
                    for xx in range(max(0, x - 1), min(result.shape[1], x + 2)):
                        if (yy, xx) == previous or not result[yy, xx]:
                            continue
                        candidates.append((yy, xx))
                if not candidates:
                    break
                if len(candidates) > 1:
                    break
                next_point = candidates[0]
                if length > 0:
                    result[current] = False
                    changed = True
                previous, current = current, next_point
                length += 1
        if not changed:
            break
    return result


def neighbor_degrees(skeleton: np.ndarray) -> np.ndarray:
    padded = np.pad(skeleton, 1, mode="constant")
    degrees = np.zeros(skeleton.shape, dtype=np.uint8)
    ys, xs = np.nonzero(skeleton)
    for y, x in zip(ys, xs):
        py, px = y + 1, x + 1
        degrees[y, x] = np.count_nonzero(padded[py - 1:py + 2, px - 1:px + 2]) - 1
    return degrees


def keypoints(skeleton: np.ndarray, keypoint_limit: int) -> list[tuple[int, int, int]]:
    degrees = neighbor_degrees(skeleton)
    branch_points = np.argwhere(degrees >= 3)
    candidate_points = [(int(y), int(x), int(degrees[y, x])) for y, x in branch_points]
    candidate_points.sort(key=lambda point: -point[2])

    selected: list[tuple[int, int, int]] = []
    for point in candidate_points:
        y, x, degree = point
        if all(abs(y - sy) + abs(x - sx) >= 18 for sy, sx, _ in selected):
            selected.append(point)
        if len(selected) >= keypoint_limit:
            break
    return selected


def local_descriptor(skeleton: np.ndarray, point: tuple[int, int, int]) -> np.ndarray:
    y, x, degree = point
    size = 72
    patch = np.zeros((size, size), dtype=np.float32)
    y0, y1 = max(0, y - size // 2), min(skeleton.shape[0], y + size // 2)
    x0, x1 = max(0, x - size // 2), min(skeleton.shape[1], x + size // 2)
    py0, py1 = y0 - (y - size // 2), y1 - (y - size // 2)
    px0, px1 = x0 - (x - size // 2), x1 - (x - size // 2)
    patch[py0:py1, px0:px1] = skeleton[y0:y1, x0:x1].astype(np.float32)

    descriptor = np.zeros(48, dtype=np.float32)
    yy, xx = np.nonzero(patch)
    if yy.size:
        dy = yy - size // 2
        dx = xx - size // 2
        distance = np.sqrt(dx * dx + dy * dy)
        angle = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        for ring in range(3):
            ring_mask = (distance >= ring * 12) & (distance < (ring + 1) * 12)
            for sector in range(16):
                sector_mask = (angle >= sector * np.pi / 8) & (angle < (sector + 1) * np.pi / 8)
                descriptor[ring * 16 + sector] = np.count_nonzero(ring_mask & sector_mask)
    descriptor /= max(float(np.linalg.norm(descriptor)), 1e-6)
    return np.append(descriptor, [degree / 8.0]).astype(np.float32)


def match_score(query_skeleton: np.ndarray, gallery_skeleton: np.ndarray,
                query_points: list[tuple[int, int, int]],
                gallery_points: list[tuple[int, int, int]]) -> float:
    if not query_points or not gallery_points:
        return 0.0
    query_descriptors = np.stack([local_descriptor(query_skeleton, point) for point in query_points])
    gallery_descriptors = np.stack([local_descriptor(gallery_skeleton, point) for point in gallery_points])
    cost = np.maximum(0.0, query_descriptors @ gallery_descriptors.T)
    # Hungarian assignment rewards mutually similar local skeleton neighborhoods.
    n = min(cost.shape)
    row_ind, col_ind = linear_sum_assignment(-cost)
    valid = cost[row_ind, col_ind] > 0.35
    if not valid.any():
        return 0.0
    return float(cost[row_ind[valid], col_ind[valid]].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 4: vessel-anatomy structural keypoint retrieval")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "module4_results")
    parser.add_argument("--datasets", nargs="+", choices=("fire", "vistel"), default=["fire", "vistel"])
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--vistel-threshold", type=float, default=0.45)
    parser.add_argument("--fire-threshold", type=float, default=0.45)
    parser.add_argument("--prune-length", type=int, default=24)
    parser.add_argument("--keypoint-limit", type=int, default=80)
    parser.add_argument("--query-limit", type=int, default=0, help="Only process the first N queries; 0 processes all")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    per_query: list[dict[str, object]] = []

    for dataset in args.datasets:
        records = load_records(args.data_root.resolve(), dataset)
        queries = [record for record in records if record.split == "query"]
        if args.query_limit > 0:
            queries = queries[:args.query_limit]
        galleries = [record for record in records if record.split == "gallery"]
        cache: dict[str, tuple[np.ndarray, list[tuple[int, int, int]]]] = {}
        match_cache: dict[tuple[str, str], float] = {}

        def structural_features(record: ImageRecord) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
            if record.image_id in cache:
                return cache[record.image_id]
            if dataset == "vistel":
                if record.vessel_path is None:
                    raise ValueError("VISTEL vessel path is missing")
                probability = vistel_probability(record.vessel_path, args.size)
                threshold = args.vistel_threshold
            else:
                probability = fire_vessel_probability(record.image_path, args.size)
                threshold = args.fire_threshold
            skeleton, binary = binary_skeleton(probability, threshold)
            skeleton = prune_end_branches(skeleton, args.prune_length)
            points = keypoints(skeleton, args.keypoint_limit)
            cache[record.image_id] = (skeleton, points)
            return skeleton, points

        gallery_by_eye: dict[str, list[ImageRecord]] = defaultdict(list)
        for record in galleries:
            gallery_by_eye[record.eye_id].append(record)

        for query in queries:
            query_skeleton, query_points = structural_features(query)
            identity_scores: dict[str, float] = {}
            identity_matches: dict[str, list[float]] = {}
            for eye_id, eye_gallery in gallery_by_eye.items():
                scores = []
                for gallery in eye_gallery:
                    gallery_skeleton, gallery_points = structural_features(gallery)
                    pair_key = (query.image_id, gallery.image_id)
                    if pair_key not in match_cache:
                        match_cache[pair_key] = match_score(query_skeleton, gallery_skeleton, query_points, gallery_points)
                    scores.append(match_cache[pair_key])
                identity_matches[eye_id] = scores
                identity_scores[eye_id] = max(scores)

            ranked = sorted(identity_scores, key=lambda eye_id: identity_scores[eye_id], reverse=True)
            top1_correct = ranked[0] == query.eye_id
            top5_correct = query.eye_id in ranked[:5]
            positive_scores = sorted(identity_matches[query.eye_id], reverse=True)
            ranking_scores = sorted(identity_scores.values(), reverse=True)

            # AP: rank of each gallery image for the query identity.
            relevant_ranks: list[int] = []
            all_gallery_ranked: list[tuple[str, float]] = []
            for gallery in galleries:
                pair_key = (query.image_id, gallery.image_id)
                all_gallery_ranked.append((gallery.eye_id, match_cache[pair_key]))
            all_gallery_ranked.sort(key=lambda item: item[1], reverse=True)
            relevant_ranks = [rank + 1 for rank, (eye_id, _) in enumerate(all_gallery_ranked) if eye_id == query.eye_id]
            precisions = [float(index) / rank for index, rank in enumerate(relevant_ranks, start=1)]
            average_precision = float(np.mean(precisions)) if precisions else 0.0

            per_query.append({
                "dataset": dataset,
                "query_id": query.image_id,
                "true_eye_id": query.eye_id,
                "predicted_eye_id": ranked[0],
                "top1_correct": int(top1_correct),
                "top5_correct": int(top5_correct),
                "average_precision": average_precision,
                "best_similarity": identity_scores[ranked[0]],
                "query_keypoints": len(query_points),
                "ranking_gap": identity_scores[ranked[0]] - (identity_scores[ranked[1]] if len(ranked) > 1 else 0.0),
            })

            print(f"{dataset} | {query.image_id}: Rank-1={'OK' if top1_correct else 'MISS'}, best={ranked[0]}")

        rows = per_query[-len(queries):]
        rank1 = float(np.mean([row["top1_correct"] for row in rows]))
        rank5 = float(np.mean([row["top5_correct"] for row in rows]))
        map_score = float(np.mean([row["average_precision"] for row in rows]))
        summaries.append({
            "dataset": dataset,
            "query_count": len(queries),
            "gallery_count": len(galleries),
            "rank1": rank1,
            "rank5": rank5,
            "map": map_score,
            "size": args.size,
            "prune_length": args.prune_length,
            "keypoint_limit": args.keypoint_limit,
        })

    summary_path = args.output_dir / "summary.csv"
    per_query_path = args.output_dir / "per_query.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with per_query_path.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(per_query[0]))
        writer.writeheader()
        writer.writerows(per_query)

    print(f"Summary written to {summary_path.resolve()}")
    print(f"Per-query written to {per_query_path.resolve()}")


if __name__ == "__main__":
    main()
