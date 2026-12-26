from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULT_ROOT = Path(__file__).resolve().parent / "module2_results_finetune_cuda_rgb_15ep"
OUTPUT_DIR = RESULT_ROOT / "comparison"


def read_history(path: Path) -> tuple[list[int], list[float], list[float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    return (
        [int(row["epoch"]) for row in rows],
        [float(row["train_loss"]) for row in rows],
        [float(row["train_accuracy"]) * 100.0 for row in rows],
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fire_epochs, fire_loss, fire_accuracy = read_history(RESULT_ROOT / "training_history_fire.csv")
    vistel_epochs, vistel_loss, vistel_accuracy = read_history(RESULT_ROOT / "training_history_vistel.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#D9DEE7",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(fire_epochs, fire_loss, marker="o", linewidth=2, color="#4C78A8", label="FIRE")
    axes[0, 0].plot(vistel_epochs, vistel_loss, marker="o", linewidth=2, color="#E45756", label="VISTEL")
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross-entropy loss")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(fire_epochs, fire_accuracy, marker="o", linewidth=2, color="#4C78A8", label="FIRE")
    axes[0, 1].plot(vistel_epochs, vistel_accuracy, marker="o", linewidth=2, color="#E45756", label="VISTEL")
    axes[0, 1].set_title("Training Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Training accuracy (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].legend(frameon=False)

    datasets = ("FIRE", "VISTEL")
    frozen_rank1 = (58.53658536585366, 82.5)
    finetuned_rank1 = (53.65853658536586, 92.5)
    x = range(len(datasets))
    width = 0.32
    frozen_bars = axes[1, 0].bar([position - width / 2 for position in x], frozen_rank1, width,
                                 color="#AAB7C4", alpha=0.85, label="Frozen")
    finetuned_bars = axes[1, 0].bar([position + width / 2 for position in x], finetuned_rank1, width,
                                   color="#E09F3E", label="Fine-tuned")
    axes[1, 0].set_xticks(list(x), datasets)
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].set_ylabel("Rank-1 (%)")
    axes[1, 0].set_title("Rank-1 Before and After 15 Epochs")
    axes[1, 0].legend(frameon=False)

    for bars in (frozen_bars, finetuned_bars):
        for bar in bars:
            axes[1, 0].annotate(f"{bar.get_height():.1f}",
                                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                                xytext=(0, 4), textcoords="offset points",
                                ha="center", va="bottom", fontsize=9)

    axes[1, 1].axis("off")
    axes[1, 1].text(0.02, 0.82, "FIRE evidence", fontsize=13, fontweight="bold")
    axes[1, 1].text(0.02, 0.68, "Training loss: 5.18 -> 0.0026", fontsize=11)
    axes[1, 1].text(0.02, 0.56, "Training accuracy: 1.72% -> 100%", fontsize=11)
    axes[1, 1].text(0.02, 0.44, "Frozen Rank-1: 58.54%", fontsize=11)
    axes[1, 1].text(0.02, 0.32, "Fine-tuned Rank-1: 53.66%", fontsize=11)
    axes[1, 1].text(0.02, 0.16,
                    "This pattern indicates overfitting risk: training fit\nimproved while unseen-query retrieval did not.",
                    fontsize=10, color="#A23B72")

    fig.suptitle("DINOv2 15-Epoch Fine-tuning: Training Fit and Retrieval", fontsize=16)
    fig.tight_layout()

    output_path = OUTPUT_DIR / "dinov2_training_fit_and_rank1.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    main()
