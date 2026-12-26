"""Cumulative path ablation and PC-score tuning for module 2.

Path:
    RGB baseline
    -> green-channel CLAHE
    -> OD ROI crop (applied on the CLAHE image)
    -> drop top-k PCA components

Also sweeps k for drop-k on RGB and CLAHE+ROI inputs, on FIRE and VISTEL,
with frozen ResNet50 and DINOv2.

Usage:
    python module2_path_ablation.py --phase all --output-dir module2_results_path_ablation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from module2_mask_preprocess import (
    ImageBank,
    create_model,
    embed_records,
    evaluate,
    l2_normalize,
    load_records,
    postprocess,
    write_csv,
)

PATH_INPUTS = ["rgb", "green_clahe", "od_roi", "clahe_od_roi"]
INPUT_LABEL = {
    "rgb": "RGB",
    "green_clahe": "Green CLAHE",
    "od_roi": "OD ROI (RGB)",
    "clahe_od_roi": "Green CLAHE + OD ROI",
}


def postprocess_drop_k(query: np.ndarray, gallery: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Center on gallery mean, remove top-k gallery PCs, then L2-normalize."""
    mu = gallery.mean(axis=0)
    _, _, vt = np.linalg.svd(gallery - mu, full_matrices=False)
    basis = vt[k:].T if k < vt.shape[0] else np.zeros((vt.shape[1], 0))
    return l2_normalize((query - mu) @ basis), l2_normalize((gallery - mu) @ basis)


def load_embeddings(cache_dir: Path, dataset: str, model: str, input_mode: str) -> dict[str, Any] | None:
    path = cache_dir / f"{dataset}_{model}_{input_mode}.npz"
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def ensure_embeddings(args, data_root: Path, output_dir: Path, device: Any) -> None:
    import torch

    cache_dir = output_dir / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        records = load_records(data_root, dataset, output_dir / "fire_od_auto.json")
        queries = [r for r in records if r.split == "query"]
        gallery = [r for r in records if r.split == "gallery"]
        all_records = queries + gallery
        query_ids = np.asarray([r.image_id for r in queries])
        gallery_ids = np.asarray([r.image_id for r in gallery])
        query_eyes = np.asarray([r.eye_id for r in queries])
        gallery_eyes = np.asarray([r.eye_id for r in gallery])
        bank = ImageBank(data_root, dataset, args.cache_size)
        for model_key in args.models:
            model = create_model(model_key, device)
            for input_mode in PATH_INPUTS:
                path = cache_dir / f"{dataset}_{model_key}_{input_mode}.npz"
                if path.is_file() and not args.force_embeddings:
                    print(f"[embed] skip existing {path.name}", flush=True)
                    continue
                embeddings = embed_records(
                    model, bank, all_records, input_mode, "none",
                    args.image_size, args.batch_size, device,
                )
                q = embeddings[:len(queries)]
                g = embeddings[len(queries):]
                np.savez_compressed(
                    path, query=q, gallery=g, query_ids=query_ids,
                    gallery_ids=gallery_ids, query_eyes=query_eyes,
                    gallery_eyes=gallery_eyes,
                )
                print(f"[embed] saved {path.name} q={q.shape} g={g.shape}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def run_metrics(args, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for model in args.models:
            emb = {inp: load_embeddings(output_dir / "embeddings", dataset, model, inp) for inp in PATH_INPUTS}
            if any(v is None for v in emb.values()):
                raise FileNotFoundError(f"missing embeddings for {dataset}/{model}")
            # Stages: (stage, input_mode, postproc)
            stages = [
                ("S0_RGB", "rgb", "none"),
                ("S1_RGB_drop5", "rgb", "drop5"),
                ("S2_RGB_ROI", "od_roi", "none"),
                ("S3_RGB_ROI_drop5", "od_roi", "drop5"),
                ("S4_CLAHE", "green_clahe", "none"),
                ("S5_CLAHE_drop5", "green_clahe", "drop5"),
                ("S6_CLAHE_ROI", "clahe_od_roi", "none"),
                ("S7_CLAHE_ROI_drop5", "clahe_od_roi", "drop5"),
            ]
            for stage, input_mode, postproc in stages:
                data = emb[input_mode]
                if postproc == "none":
                    qp, gp = postprocess(data["query"], data["gallery"], "none")
                elif postproc == "drop5":
                    qp, gp = postprocess(data["query"], data["gallery"], "drop5")
                else:
                    raise ValueError(postproc)
                metrics, _ = evaluate(qp, data["query_eyes"], gp, data["gallery_eyes"])
                rows.append({
                    "dataset": dataset, "model": model, "stage": stage,
                    "input": input_mode, "postproc": postproc, **metrics,
                })
    write_csv(output_dir / "path_summary.csv", rows)
    print(f"[path] wrote {output_dir / 'path_summary.csv'}", flush=True)


def run_k_sweep(args, output_dir: Path) -> None:
    k_values = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 120]
    rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for model in args.models:
            for input_mode in ["rgb", "clahe_od_roi"]:
                data = load_embeddings(output_dir / "embeddings", dataset, model, input_mode)
                if data is None:
                    raise FileNotFoundError(f"missing embeddings for {dataset}/{model}/{input_mode}")
                n_components = int(data["gallery"].shape[0])
                for k in k_values:
                    if k >= n_components:
                        continue
                    qp, gp = postprocess_drop_k(data["query"], data["gallery"], k)
                    metrics, _ = evaluate(qp, data["query_eyes"], gp, data["gallery_eyes"])
                    rows.append({
                        "dataset": dataset, "model": model, "input": input_mode,
                        "k": k, **metrics,
                    })
                print(f"[k-sweep] {dataset} {model} {input_mode} done", flush=True)
    write_csv(output_dir / "drop_k_sweep.csv", rows)
    print(f"[k-sweep] wrote {output_dir / 'drop_k_sweep.csv'}", flush=True)


def run_k_plot(args, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(output_dir / "drop_k_sweep.csv")
    datasets = args.datasets
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    for row_idx, model in enumerate(args.models):
        for col_idx, dataset in enumerate(datasets):
            ax = axes[row_idx, col_idx]
            for input_mode, color, label in [
                ("rgb", "#4c78a8", "RGB"),
                ("clahe_od_roi", "#f58518", "CLAHE + OD ROI"),
            ]:
                subset = [r for r in rows if r["dataset"] == dataset and r["model"] == model and r["input"] == input_mode]
                subset = [r for r in subset if float(r["k"]) <= 60]
                subset.sort(key=lambda r: float(r["k"]))
                ks = [int(float(r["k"])) for r in subset]
                ax.plot(ks, [float(r["rank1"]) for r in subset], marker="o", ms=3, color=color, label=f"{label} (rank1)")
                ax.plot(ks, [float(r["map"]) for r in subset], marker="s", ms=3, ls="--", color=color, alpha=0.6, label=f"{label} (mAP)")
            ax.axvline(5, color="gray", ls=":", lw=1.2)
            ax.set_title(f"{dataset.upper()} / {model}")
            ax.set_xlabel("k = number of top PCA components dropped")
            ax.set_ylabel("score")
            ax.set_xlim(-1, 60)
            ax.set_xticks([0, 2, 5, 10, 15, 20, 30, 40, 50, 60])
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Drop-k PCA component sweep (dotted line = k=5)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "drop_k_sweep.png", dpi=170, bbox_inches="tight")
    print(f"[k-plot] wrote {output_dir / 'drop_k_sweep.png'}", flush=True)


def run_path_plot(args, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(output_dir / "path_summary.csv")
    stages = [("S0_RGB", "RGB"), ("S4_CLAHE", "+CLAHE"), ("S6_CLAHE_ROI", "+ROI"), ("S7_CLAHE_ROI_drop5", "+drop5")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row_idx, model in enumerate(args.models):
        for col_idx, dataset in enumerate(args.datasets):
            ax = axes[row_idx, col_idx]
            for metric, color, marker, ls, label in [
                ("rank1", "#4c78a8", "o", "-", "rank1"),
                ("map", "#f58518", "s", "--", "mAP"),
            ]:
                values = []
                for stage_id, _ in stages:
                    match = [r for r in rows if r["dataset"] == dataset and r["model"] == model and r["stage"] == stage_id]
                    values.append(float(match[0][metric]))
                ax.plot(range(4), values, marker=marker, ls=ls, color=color, label=label)
                for x, y in enumerate(values):
                    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 5 if metric == "rank1" else -12), ha="center", fontsize=7)
            ax.set_xticks(range(4))
            ax.set_xticklabels([label for _, label in stages])
            ax.set_ylabel("score")
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{dataset.upper()} / {model}")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    fig.suptitle("Cumulative path: RGB -> green CLAHE -> OD ROI -> drop5", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "path_progression.png", dpi=170, bbox_inches="tight")
    print(f"[path-plot] wrote {output_dir / 'path_progression.png'}", flush=True)


def read_csv(path: Path) -> list[dict[str, Any]]:
    import csv
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_path_ablation")
    parser.add_argument("--phase", choices=["embeddings", "metrics", "k_sweep", "k_plot", "path_plot", "all"], default="all")
    parser.add_argument("--datasets", nargs="+", default=["fire", "vistel"])
    parser.add_argument("--models", nargs="+", default=["resnet50", "dinov2"])
    parser.add_argument("--cache-size", type=int, default=1024)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force-embeddings", action="store_true")
    args = parser.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("embeddings", "all"):
        ensure_embeddings(args, args.data_root, args.output_dir, device)
    if args.phase in ("metrics", "all"):
        run_metrics(args, args.output_dir)
    if args.phase in ("k_sweep", "all"):
        run_k_sweep(args, args.output_dir)
    if args.phase in ("k_plot", "all"):
        run_k_plot(args, args.output_dir)
    if args.phase in ("path_plot", "all"):
        run_path_plot(args, args.output_dir)


if __name__ == "__main__":
    main()
