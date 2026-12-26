from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def threshold_table(rows: list[dict[str, str]]) -> tuple[list[dict[str, float]], dict[str, float]]:
    scores = np.asarray([float(row["best_similarity"]) for row in rows], dtype=np.float64)
    genuine = np.asarray([int(row["top1_correct"]) for row in rows], dtype=np.int8) == 1

    candidate_thresholds = np.unique(scores)
    candidate_thresholds = np.sort(np.r_[np.nextafter(scores.min(), -np.inf), candidate_thresholds, np.nextafter(scores.max(), np.inf)])

    table: list[dict[str, float]] = []
    best = {"threshold": float(candidate_thresholds[0]), "far": 1.0, "frr": 0.0, "youden": -1.0}

    for threshold in candidate_thresholds:
        accepted = scores >= threshold
        far = float(np.mean(accepted[~genuine])) if np.any(~genuine) else 0.0
        frr = float(np.mean(~accepted[genuine])) if np.any(genuine) else 0.0
        tar = 1.0 - frr
        tnr = 1.0 - far
        youden = tar + tnr - 1.0
        table.append({"threshold": float(threshold), "far": far, "frr": frr, "tar": tar, "tnr": tnr, "youden": youden})
        if youden > best["youden"]:
            best = table[-1].copy()

    return table, best


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Module 2 threshold behavior and typical Rank-1 failures.")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    results_dir = args.results_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else results_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_query_rows = read_csv(results_dir / "per_query.csv")

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in per_query_rows:
        key = f"{row['dataset']}|{row['model']}|{row['input']}"
        grouped.setdefault(key, []).append(row)

    threshold_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []

    for key, rows in sorted(grouped.items()):
        dataset, model, input_mode = key.split("|")
        table, best = threshold_table(rows)

        threshold_path = output_dir / f"threshold_{dataset}_{model}_{input_mode}.csv"
        with threshold_path.open("w", encoding="utf-8-sig", newline="") as source:
            writer = csv.DictWriter(source, fieldnames=["threshold", "far", "frr", "tar", "tnr", "youden"])
            writer.writeheader()
            writer.writerows(table)

        threshold_rows.append({
            "dataset": dataset,
            "model": model,
            "input": input_mode,
            "query_count": len(rows),
            "best_threshold": best["threshold"],
            "far_at_best": best["far"],
            "frr_at_best": best["frr"],
            "tar_at_best": best["tar"],
            "tnr_at_best": best["tnr"],
            "youden": best["youden"],
        })

        failed = [row for row in rows if int(row["top1_correct"]) == 0]
        failed.sort(key=lambda row: float(row["average_precision"]))
        for rank, row in enumerate(failed[:20], start=1):
            failure_rows.append({
                "rank_in_report": rank,
                "dataset": dataset,
                "model": model,
                "input": input_mode,
                "query_id": row["query_id"],
                "true_eye_id": row["true_eye_id"],
                "predicted_gallery_id": row["best_gallery_id"],
                "predicted_eye_id": row["best_gallery_eye_id"],
                "best_similarity": row["best_similarity"],
                "average_precision": row["average_precision"],
                "positive_gallery_count": row["positive_gallery_count"],
            })

    threshold_summary = output_dir / "threshold_summary.csv"
    with threshold_summary.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)

    failures_path = output_dir / "typical_failures.csv"
    if failure_rows:
        with failures_path.open("w", encoding="utf-8-sig", newline="") as source:
            writer = csv.DictWriter(source, fieldnames=list(failure_rows[0]))
            writer.writeheader()
            writer.writerows(failure_rows)

    print(f"Threshold summary written to {threshold_summary.resolve()}")
    print(f"Typical failures written to {failures_path.resolve()}")


if __name__ == "__main__":
    main()
