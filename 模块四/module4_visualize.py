from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = (("rank1", "Rank-1"), ("rank5", "Rank-5"), ("map", "mAP"))
METRIC_COLORS = ("#8FB996", "#5C6BC0", "#E09F3E")
STRUCTURAL_COLOR = "#2F5597"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def set_chart_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#D9DEE7",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
    })


def percent(value: str | float) -> float:
    return float(value) * 100.0


def annotate_bars(ax: plt.Axes, bars: Iterable[plt.Rectangle], fmt: str = "{:.1f}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def metric_comparison(summary_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in summary_rows})
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(datasets))
    width = 0.24

    for offset, (metric_key, metric_name) in enumerate(METRICS):
        values = [percent(next(row for row in summary_rows if row["dataset"] == dataset)[metric_key]) for dataset in datasets]
        bars = ax.bar(
            [position + (offset - 1) * width for position in x],
            values,
            width,
            label=metric_name,
            color=METRIC_COLORS[offset],
        )
        annotate_bars(ax, bars)

    ax.set_xticks(list(x), [dataset.upper() for dataset in datasets])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("Vessel Structural Method: Rank-1 / Rank-5 / mAP")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    path = output_dir / "module4_metric_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def ap_sorted_bar(per_query_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in per_query_rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 5), squeeze=False)

    for ax, dataset in zip(axes[0], datasets):
        values = sorted(
            (percent(row["average_precision"]) for row in per_query_rows if row["dataset"] == dataset),
            reverse=True,
        )
        bars = ax.bar(range(len(values)), values, width=0.72, color=STRUCTURAL_COLOR, alpha=0.85)
        ax.set_title(dataset.upper())
        ax.set_xlim(-0.8, max(1, len(values)) - 0.2)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Query rank, sorted by AP")
        ax.set_ylabel("Average Precision (%)")

        if len(values) <= 20:
            annotate_bars(ax, bars)

    fig.suptitle("Per-Query AP: Sorted Bar View", fontsize=16)
    fig.tight_layout()
    path = output_dir / "module4_ap_sorted.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def ap_histogram(per_query_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in per_query_rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 5), squeeze=False)
    bins = [0, 20, 40, 60, 80, 100]

    for ax, dataset in zip(axes[0], datasets):
        values = [percent(row["average_precision"]) for row in per_query_rows if row["dataset"] == dataset]
        counts = []
        for lower, upper in zip(bins[:-1], bins[1:]):
            counts.append(sum(lower <= value < upper if upper < 100 else lower <= value <= upper for value in values))
        bars = ax.bar([10, 30, 50, 70, 90], counts, width=12, color=STRUCTURAL_COLOR, alpha=0.85)
        annotate_bars(ax, bars, fmt="{:.0f}")
        ax.set_xticks([10, 30, 50, 70, 90], ["0-20", "20-40", "40-60", "60-80", "80-100"])
        ax.set_ylim(0, max(counts, default=1) + 2)
        ax.set_xlabel("Average Precision (%)")
        ax.set_ylabel("Number of queries")
        ax.set_title(dataset.upper())

    fig.suptitle("Per-Query AP Distribution", fontsize=16)
    fig.tight_layout()
    path = output_dir / "module4_ap_distribution.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def dashboard(summary_rows: list[dict[str, str]], per_query_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in summary_rows})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    x = range(len(datasets))
    width = 0.24
    for offset, (metric_key, metric_name) in enumerate(METRICS):
        values = [percent(next(row for row in summary_rows if row["dataset"] == dataset)[metric_key]) for dataset in datasets]
        bars = ax.bar([position + (offset - 1) * width for position in x], values, width, label=metric_name, color=METRIC_COLORS[offset])
        annotate_bars(ax, bars)
    ax.set_xticks(list(x), [dataset.upper() for dataset in datasets])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("Structural Vessel Baseline")
    ax.legend(frameon=False, ncol=3)

    ax = axes[0, 1]
    bins = [0, 20, 40, 60, 80, 100]
    for dataset_index, dataset in enumerate(datasets):
        values = [percent(row["average_precision"]) for row in per_query_rows if row["dataset"] == dataset]
        counts = [sum(lower <= value < upper if upper < 100 else lower <= value <= upper for value in values) for lower, upper in zip(bins[:-1], bins[1:])]
        ax.bar([10 + dataset_index * 0.7, 30 + dataset_index * 0.7, 50 + dataset_index * 0.7, 70 + dataset_index * 0.7, 90 + dataset_index * 0.7], counts, width=0.6, alpha=0.8, label=dataset.upper())
    ax.set_xticks([10, 30, 50, 70, 90], ["0-20", "20-40", "40-60", "60-80", "80-100"])
    ax.set_xlabel("Average Precision (%)")
    ax.set_ylabel("Number of queries")
    ax.set_title("Per-Query AP Distribution")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    table_rows = [[row["dataset"].upper(), f"{percent(row['rank1']):.1f}", f"{percent(row['rank5']):.1f}", f"{percent(row['map']):.1f}", row["keypoint_limit"]] for row in summary_rows]
    table = ax.table(
        cellText=table_rows,
        colLabels=["Dataset", "Rank-1", "Rank-5", "mAP", "Keypoints"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    ax.axis("off")
    ax.set_title("Complete Numeric Summary")

    ax = axes[1, 1]
    similarities = [float(row["best_similarity"]) for row in per_query_rows]
    ax.hist(similarities, bins=10, range=(0, 1), color=STRUCTURAL_COLOR, alpha=0.85, edgecolor="white")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Best Structural Similarity")
    ax.set_ylabel("Number of queries")
    ax.set_title("Best-Match Similarity Distribution")

    fig.suptitle("Module 4 Vessel Structural Results Dashboard", fontsize=18, y=0.98)
    fig.tight_layout()
    path = output_dir / "module4_results_dashboard.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create comparison charts for Module 4 structural vessel results.")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "module4_results")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    set_chart_style()
    results_dir = args.results_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else results_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = read_csv(results_dir / "summary.csv")
    per_query_rows = read_csv(results_dir / "per_query.csv")

    generated = [
        metric_comparison(summary_rows, output_dir),
        ap_sorted_bar(per_query_rows, output_dir),
        ap_histogram(per_query_rows, output_dir),
        dashboard(summary_rows, per_query_rows, output_dir),
    ]

    print("Generated charts:")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
