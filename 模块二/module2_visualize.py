from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = (("rank1", "Rank-1"), ("rank5", "Rank-5"), ("map", "mAP"))
COLORS = {"rgb": "#2F5597", "green_only": "#D97706"}
MODEL_COLORS = {"resnet50": "#4C78A8", "dinov2": "#E45756"}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def set_chart_style() -> None:
    plt.rcParams.update(
        {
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
        }
    )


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


def scenarios_chart(summary_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in summary_rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 5), squeeze=False)

    for ax, dataset in zip(axes[0], datasets):
        selected = [row for row in summary_rows if row["dataset"] == dataset]
        scenarios = [f"{row['model']}\n{row['input']}" for row in selected]
        x = range(len(scenarios))
        width = 0.24

        for offset, (metric_key, metric_name) in enumerate(METRICS):
            values = [percent(row[metric_key]) for row in selected]
            bars = ax.bar(
                [position + (offset - 1) * width for position in x],
                values,
                width,
                label=metric_name,
                color=("#8FB996", "#5C6BC0", "#E09F3E")[offset],
            )
            annotate_bars(ax, bars)

        ax.set_title(dataset.upper())
        ax.set_xticks(list(x), scenarios)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Score (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Model and Input Ablation Comparison", fontsize=16, y=1.06)
    fig.tight_layout()
    path = output_dir / "module2_model_input_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def rgb_comparison_chart(summary_rows: list[dict[str, str]], output_dir: Path) -> Path:
    rgb_rows = [row for row in summary_rows if row["input"] == "rgb"]
    datasets = sorted({row["dataset"] for row in rgb_rows})
    models = [model for model in ("resnet50", "dinov2") if any(row["model"] == model for row in rgb_rows)]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.24
    x = range(len(datasets))

    for model_offset, model in enumerate(models):
        for metric_offset, (metric_key, metric_name) in enumerate(METRICS):
            values = []
            for dataset in datasets:
                row = next(row for row in rgb_rows if row["dataset"] == dataset and row["model"] == model)
                values.append(percent(row[metric_key]))
            position = [position + (model_offset - 0.5) * width * 0.55 + (metric_offset - 1) * width for position in x]
            ax.bar(position, values, width, color=MODEL_COLORS[model], alpha=0.55 + metric_offset * 0.2, label=f"{model} {metric_name}")

    ax.set_xticks(list(x), [dataset.upper() for dataset in datasets])
    ax.set_ylim(0, 105)
    ax.set_ylabel("RGB Score (%)")
    ax.set_title("RGB Comparison: ResNet-50 vs DINOv2")
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.tight_layout()
    path = output_dir / "module2_rgb_model_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def green_ablation_chart(summary_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in summary_rows})
    models = [model for model in ("resnet50", "dinov2") if any(row["model"] == model for row in summary_rows)]
    x = range(len(datasets) * len(models))
    labels = [f"{dataset.upper()}\n{model}" for dataset in datasets for model in models]

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.24
    metric_colors = ("#8FB996", "#5C6BC0", "#E09F3E")

    for offset, (metric_key, metric_name) in enumerate(METRICS):
        deltas = []
        for dataset in datasets:
            for model in models:
                rgb = next(row for row in summary_rows if row["dataset"] == dataset and row["model"] == model and row["input"] == "rgb")
                green = next(row for row in summary_rows if row["dataset"] == dataset and row["model"] == model and row["input"] == "green_only")
                deltas.append(percent(green[metric_key]) - percent(rgb[metric_key]))
        bars = ax.bar(
            [position + (offset - 1) * width for position in x],
            deltas,
            width,
            label=metric_name,
            color=metric_colors[offset],
        )
        annotate_bars(ax, bars, fmt="{:+.1f}")

    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Green-only change (percentage points)")
    ax.set_title("Green-Channel Ablation: Change from RGB")
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    path = output_dir / "module2_green_ablation.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def ap_distribution_chart(per_query_rows: list[dict[str, str]], output_dir: Path) -> Path:
    datasets = sorted({row["dataset"] for row in per_query_rows})
    scenarios = sorted({(row["model"], row["input"]) for row in per_query_rows})

    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 5), squeeze=False)
    bar_width = 0.19
    for ax, dataset in zip(axes[0], datasets):
        scenario_index = 0
        query_count = 0
        for model, input_mode in scenarios:
            values = sorted(
                (
                    percent(row["average_precision"])
                    for row in per_query_rows
                    if row["dataset"] == dataset
                    and row["model"] == model
                    and row["input"] == input_mode
                ),
                reverse=True,
            )
            if not values:
                continue
            query_count = len(values)
            query_positions = [
                position + (scenario_index - 1.5) * bar_width
                for position in range(query_count)
            ]
            ax.bar(
                query_positions,
                values,
                width=bar_width,
                label=f"{model} | {input_mode}",
                color=COLORS[input_mode],
                alpha=0.82,
                edgecolor="none",
            )
            scenario_index += 1

        ax.set_title(dataset.upper())
        ax.set_xlim(-0.8, query_count - 0.2)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Query rank, sorted by AP within each scenario")
        ax.set_ylabel("Average Precision (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Per-Query AP: Sorted Bar View", fontsize=16, y=1.08)
    fig.tight_layout()
    path = output_dir / "module2_ap_distribution.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def dashboard(summary_rows: list[dict[str, str]], per_query_rows: list[dict[str, str]], output_dir: Path) -> Path:
    rgb_rows = [row for row in summary_rows if row["input"] == "rgb"]
    datasets = sorted({row["dataset"] for row in summary_rows})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Top-left: RGB model bars
    ax = axes[0, 0]
    x = range(len(datasets))
    width = 0.32
    for model_index, model in enumerate(("resnet50", "dinov2")):
        rank1 = [percent(next(row for row in rgb_rows if row["dataset"] == dataset and row["model"] == model)["rank1"]) for dataset in datasets]
        bars = ax.bar([position + (model_index - 0.5) * width for position in x], rank1, width, label=model, color=MODEL_COLORS[model])
        annotate_bars(ax, bars)
    ax.set_xticks(list(x), [dataset.upper() for dataset in datasets])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Rank-1 (%)")
    ax.set_title("RGB Model Comparison")
    ax.legend(frameon=False)

    # Top-right: green delta heatmap
    ax = axes[0, 1]
    models = ("resnet50", "dinov2")
    matrix = []
    labels = []
    for dataset in datasets:
        for model in models:
            rgb = next(row for row in summary_rows if row["dataset"] == dataset and row["model"] == model and row["input"] == "rgb")
            green = next(row for row in summary_rows if row["dataset"] == dataset and row["model"] == model and row["input"] == "green_only")
            matrix.append([percent(green[key]) - percent(rgb[key]) for key, _ in METRICS])
            labels.append(f"{dataset.upper()} / {model}")
    image = ax.imshow(matrix, cmap="RdYlGn", vmin=-20, vmax=20, aspect="auto")
    ax.set_xticks(range(3), [name for _, name in METRICS])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Green-only Delta (percentage points)")
    for y in range(len(matrix)):
        for x_index, value in enumerate(matrix[y]):
            ax.text(x_index, y, f"{value:+.1f}", ha="center", va="center", fontsize=9, color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    # Bottom-left: AP distributions
    ax = axes[1, 0]
    scenarios = sorted({(row["model"], row["input"]) for row in per_query_rows})
    ap_bins = range(0, 101, 20)
    scenario_positions = range(len(scenarios))
    for scenario_index, (model, input_mode) in enumerate(scenarios):
        values = [percent(row["average_precision"]) for row in per_query_rows if row["model"] == model and row["input"] == input_mode]
        counts = []
        for lower in ap_bins:
            upper = lower + 20
            counts.append(sum(lower <= value < upper if upper < 100 else lower <= value <= 100 for value in values))
        bin_positions = [lower + 10 for lower in ap_bins]
        ax.bar(
            [position + (scenario_index - 1.5) * 3.2 for position in bin_positions],
            counts,
            width=3.0,
            color=COLORS[input_mode],
            alpha=0.45 + scenario_index * 0.12,
            label=f"{model} | {input_mode}",
        )
    ax.set_xticks([10, 30, 50, 70, 90], ["0-20", "20-40", "40-60", "60-80", "80-100"])
    ax.set_ylabel("Number of queries")
    ax.set_xlabel("Average Precision (%)")
    ax.set_title("Per-Query AP Distribution")
    ax.legend(frameon=False, loc="upper right", fontsize=7)

    # Bottom-right: concise result table
    ax = axes[1, 1]
    ax.axis("off")
    table_rows = []
    for row in summary_rows:
        table_rows.append([row["dataset"].upper(), row["model"], row["input"], f"{percent(row['rank1']):.1f}", f"{percent(row['rank5']):.1f}", f"{percent(row['map']):.1f}"])
    table = ax.table(
        cellText=table_rows,
        colLabels=["Dataset", "Model", "Input", "Rank-1", "Rank-5", "mAP"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    ax.set_title("Complete Numeric Summary")

    fig.suptitle("Module 2 Retrieval Results Dashboard", fontsize=18, y=0.98)
    fig.tight_layout()
    path = output_dir / "module2_results_dashboard.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create comparison charts for Module 2 retrieval results.")
    parser.add_argument("--results-dir", type=Path, default=Path("module2_results"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    set_chart_style()
    results_dir = args.results_dir.resolve()
    output_dir = (args.output_dir.resolve() if args.output_dir else results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = read_csv(results_dir / "summary.csv")
    per_query_rows = read_csv(results_dir / "per_query.csv")

    generated = [
        scenarios_chart(summary_rows, output_dir),
        rgb_comparison_chart(summary_rows, output_dir),
        green_ablation_chart(summary_rows, output_dir),
        ap_distribution_chart(per_query_rows, output_dir),
        dashboard(summary_rows, per_query_rows, output_dir),
    ]

    print("Generated charts:")
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
