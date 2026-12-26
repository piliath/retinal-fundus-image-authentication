from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot DINOv2 fine-tuning loss and accuracy curves")
    parser.add_argument("--history-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    history_dir = args.history_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else history_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    history_files = sorted(history_dir.glob("*_history.csv"))
    if not history_files:
        raise FileNotFoundError(f"No epoch history CSV found in {history_dir}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#D9DEE7",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False)

    for column, dataset in enumerate(("fire", "vistel")):
        matching = [path for path in history_files if f"_{dataset}_" in path.name]
        if not matching:
            continue
        rows = read_csv(matching[0])
        epochs = [int(row["epoch"]) for row in rows]
        train_loss = [float(row["train_loss"]) for row in rows]
        val_loss = [float(row["val_loss"]) for row in rows]
        train_accuracy = [float(row["train_accuracy"]) * 100.0 for row in rows]
        val_accuracy = [float(row["val_accuracy"]) * 100.0 for row in rows]

        ax_loss = axes[0, 0]
        ax_loss.plot(epochs, train_loss, marker="o", linewidth=2, label=f"{dataset.upper()} Train")
        ax_loss.plot(epochs, val_loss, marker="o", linewidth=2, linestyle="--", label=f"{dataset.upper()} Val")

        ax_acc = axes[0, 1]
        ax_acc.plot(epochs, train_accuracy, marker="o", linewidth=2, label=f"{dataset.upper()} Train")
        ax_acc.plot(epochs, val_accuracy, marker="o", linewidth=2, linestyle="--", label=f"{dataset.upper()} Val")

    axes[0, 0].set_title("Training and Validation Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross-entropy loss")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].set_title("Training and Validation Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].legend(frameon=False)

    fig.suptitle("DINOv2 Fine-tuning Fitting Curves", fontsize=16)
    fig.tight_layout()
    combined_path = output_dir / "dinov2_finetuning_curves.png"
    fig.savefig(combined_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(combined_path)


if __name__ == "__main__":
    main()
