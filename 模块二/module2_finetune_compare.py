from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = (("rank1", "Rank-1"), ("rank5", "Rank-5"), ("map", "mAP"))
METRIC_COLORS = ("#8FB996", "#5C6BC0", "#E09F3E")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def percent(value: str | float) -> float:
    return float(value) * 100.0


def annotate(ax: plt.Axes, bars: list[plt.Rectangle], fmt: str = "{:.1f}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(fmt.format(height), xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare frozen DINOv2 and fine-tuned DINOv2 results.")
    parser.add_argument("--frozen-results", type=Path, default=Path(__file__).resolve().parent / "module2_results" / "summary.csv")
    parser.add_argument("--finetuned-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    frozen_path = args.frozen_results.resolve()
    finetuned_path = args.finetuned_results.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else finetuned_path.parent / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    frozen_rows = read_csv(frozen_path)
    finetuned_rows = read_csv(finetuned_path)

    frozen_dinov2 = [row for row in frozen_rows if row["model"] == "dinov2" and row["input"] == "rgb"]
    finetuned_dinov2 = [row for row in finetuned_rows if row["model"] == "dinov2_finetuned" and row["input"] == "rgb"]

    datasets = sorted({row["dataset"] for row in frozen_dinov2} & {row["dataset"] for row in finetuned_dinov2})
    if not datasets:
        raise ValueError("No matching FIRE/VISTEL RGB rows in frozen and fine-tuned summaries")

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
    })

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = range(len(datasets))
    width = 0.16

    for dataset_index, dataset in enumerate(datasets):
        frozen = next(row for row in frozen_dinov2 if row["dataset"] == dataset)
        finetuned = next(row for row in finetuned_dinov2 if row["dataset"] == dataset)
        for metric_offset, (metric_key, metric_name) in enumerate(METRICS):
            position = dataset_index + (metric_offset - 1) * width
            frozen_bar = ax.bar(position - width / 2, percent(frozen[metric_key]), width,
                                color=METRIC_COLORS[metric_offset], alpha=0.55,
                                label=f"Frozen | {metric_name}" if dataset_index == 0 else None)
            finetuned_bar = ax.bar(position + width / 2, percent(finetuned[metric_key]), width,
                                   color=METRIC_COLORS[metric_offset], alpha=1.0,
                                   label=f"Fine-tuned | {metric_name}" if dataset_index == 0 else None)
            annotate(ax, frozen_bar)
            annotate(ax, finetuned_bar)

    ax.set_xticks(list(x), [dataset.upper() for dataset in datasets])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("DINOv2-RGB: Frozen Baseline vs Fine-tuned")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    metric_path = output_dir / "dinov2_frozen_vs_finetuned_metrics.png"
    fig.savefig(metric_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 5), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        frozen_row = next(row for row in frozen_dinov2 if row["dataset"] == dataset)
        finetuned_row = next(row for row in finetuned_dinov2 if row["dataset"] == dataset)
        values = [percent(frozen_row["rank1"]), percent(frozen_row["rank5"]), percent(frozen_row["map"]),
                  percent(finetuned_row["rank1"]), percent(finetuned_row["rank5"]), percent(finetuned_row["map"])]
        labels = ["Frozen\nRank-1", "Frozen\nRank-5", "Frozen\nmAP",
                  "Fine-tuned\nRank-1", "Fine-tuned\nRank-5", "Fine-tuned\nmAP"]
        bars = ax.bar(range(6), values, color=("#AAB7C4", "#9FAAD6", "#D6C69A", "#4C78A8", "#5C6BC0", "#E09F3E"))
        annotate(ax, bars)
        ax.set_xticks(range(6), labels)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Score (%)")
        ax.set_title(dataset.upper())

    fig.suptitle("DINOv2 Frozen vs Fine-tuned Detailed Metrics", fontsize=16)
    fig.tight_layout()
    detail_path = output_dir / "dinov2_frozen_vs_finetuned_detail.png"
    fig.savefig(detail_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(metric_path)
    print(detail_path)


if __name__ == "__main__":
    main()
