"""Merge the old baseline with the positive cumulative FIRE ablation.

The positive stack starts at the original vessel route (S0) and adds one
component at a time.  S0 lives in module4_results_baseline; S1-S5 come from
module4_results_stack.  The merged CSV is what the report table and figures
read, so there is a single source of truth for the ablation.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "模块四"
BASELINE = HERE / "module4_results_baseline"
STACK = HERE / "module4_results_stack"

STAGES = [
    ("s0_baseline", "旧基线：固定阈值 0.45 + 度排序关键点 + 24 px 剪枝 + 极坐标 + 匈牙利"),
    ("s1_frontend", "+ 新骨架图前端：FOV mask + 自适应 Otsu(0.8) + Frangi + 分叉图关键点"),
    ("s2_sato", "+ Sato 细分支融合"),
    ("s3_threshold", "+ 自适应阈值 0.8 → 0.7"),
    ("s4_ransac", "+ 两点相似变换 RANSAC"),
    ("s5_unpruned", "+ 保留短叶枝（剪枝 12 px → 0）"),
]


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def mean_keypoints(per_query_path: Path, dataset: str = "fire") -> float:
    rows = [row for row in read_rows(per_query_path) if row["dataset"] == dataset]
    return sum(float(row["query_keypoints"]) for row in rows) / max(len(rows), 1)


def main() -> None:
    baseline = {row["dataset"]: row for row in read_rows(BASELINE / "summary.csv")}
    stack = {row["label"]: row for row in read_rows(STACK / "summary_sweep.csv")}

    base = baseline["fire"]
    rows = [{
        "stage": "s0_baseline",
        "dataset": "fire",
        "added_component": STAGES[0][1],
        "rank1": base["rank1"],
        "rank5": base["rank5"],
        "map": base["map"],
        "mean_query_keypoints": mean_keypoints(BASELINE / "per_query.csv"),
    }]
    for stage, component in STAGES[1:]:
        row = stack[stage]
        rows.append({
            "stage": stage,
            "dataset": "fire",
            "added_component": component,
            "rank1": row["rank1"],
            "rank5": row["rank5"],
            "map": row["map"],
            "mean_query_keypoints": row["mean_query_keypoints"],
        })

    fields = list(rows[0])
    out = STACK / "summary_stack.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
