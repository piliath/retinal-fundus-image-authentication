from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    eye_id: str
    path: Path
    split: str
    clean_md5: str


@dataclass(frozen=True)
class DatasetRecords:
    name: str
    query: list[ImageRecord]
    gallery: list[ImageRecord]


MODEL_SPECS = {
    "resnet50": "resnet50.a1_in1k",
    "dinov2": "vit_base_patch14_dinov2.lvd142m",
}


def _load_rows(dataset_root: Path, dataset_name: str) -> list[ImageRecord]:
    manifest_path = dataset_root / "manifest.csv" if dataset_name == "vistel" else dataset_root / "manifest_unique.csv"
    path_column = "rel_img_path" if dataset_name == "vistel" else "rel_split_path"
    records: list[ImageRecord] = []

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest_file:
        for row in csv.DictReader(manifest_file):
            split = row["split"] if dataset_name == "vistel" else row["clean_split"]
            if split not in {"query", "gallery"}:
                continue
            records.append(
                ImageRecord(
                    image_id=row["image_id"] if dataset_name == "vistel" else row["unique_id"],
                    eye_id=row["eye_id"],
                    path=dataset_root / row[path_column],
                    split=split,
                    clean_md5=row["clean_md5"],
                )
            )
    return records


def load_datasets(data_root: Path) -> list[DatasetRecords]:
    datasets: list[DatasetRecords] = []
    for name, relative_root in (("fire", "fire"), ("vistel", "vistel")):
        dataset_root = data_root / relative_root
        records = _load_rows(dataset_root, name)
        query = sorted((record for record in records if record.split == "query"), key=lambda item: item.image_id)
        gallery = sorted((record for record in records if record.split == "gallery"), key=lambda item: item.image_id)
        if not query or not gallery:
            raise ValueError(f"{name}: query or gallery is empty in {dataset_root}")

        missing = [record.path for record in records if not record.path.is_file()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} manifest image(s) are missing; first: {missing[0]}")

        query_hashes = {record.clean_md5 for record in query}
        gallery_hashes = {record.clean_md5 for record in gallery}
        if query_hashes & gallery_hashes:
            raise ValueError(f"{name}: query/gallery contain duplicate clean_md5 values")

        gallery_eye_ids = {record.eye_id for record in gallery}
        missing_matches = [record.image_id for record in query if record.eye_id not in gallery_eye_ids]
        if missing_matches:
            raise ValueError(f"{name}: {len(missing_matches)} query identity/identities have no gallery match")
        datasets.append(DatasetRecords(name, query, gallery))
    return datasets


def extract_embeddings(
    model: Any,
    records: list[ImageRecord],
    batch_size: int,
    image_size: int,
    input_mode: str,
    device: Any,
) -> Any:
    import numpy as np
    import torch
    from PIL import Image

    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    batches: list[Any] = []

    for offset in range(0, len(records), batch_size):
        tensors = []
        for record in records[offset : offset + batch_size]:
            with Image.open(record.path) as source:
                image = source.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
            if input_mode == "green_only":
                green = image.getchannel("G")
                image = Image.merge("RGB", (green, green, green))
            pixels = np.asarray(image, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))))

        batch = torch.stack(tensors).to(device)
        batch = (batch - mean) / std
        with torch.inference_mode():
            features = model(batch)
            if isinstance(features, (tuple, list)):
                features = features[0]
            if features.ndim > 2:
                features = features.flatten(start_dim=1)
            batches.append(torch.nn.functional.normalize(features.float(), p=2, dim=1).cpu())
    return torch.cat(batches, dim=0).numpy()


def score_dataset(
    dataset: DatasetRecords,
    query_embeddings: Any,
    gallery_embeddings: Any,
    model_name: str,
    input_mode: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np

    similarities = query_embeddings @ gallery_embeddings.T
    gallery_eye_ids = np.asarray([record.eye_id for record in dataset.gallery])
    average_precisions = []
    rank1_hits = []
    rank5_hits = []
    query_rows = []

    for index, query in enumerate(dataset.query):
        relevant = gallery_eye_ids == query.eye_id
        order = np.argsort(-similarities[index], kind="stable")
        ranked_relevant = relevant[order]
        relevant_ranks = np.flatnonzero(ranked_relevant) + 1
        if relevant_ranks.size == 0:
            raise ValueError(f"{dataset.name}: no gallery match for {query.image_id}")

        precision_at_relevant = np.arange(1, relevant_ranks.size + 1) / relevant_ranks
        average_precision = float(precision_at_relevant.mean())
        top1_correct = bool(ranked_relevant[0])
        top5_correct = bool(ranked_relevant[:5].any())
        average_precisions.append(average_precision)
        rank1_hits.append(top1_correct)
        rank5_hits.append(top5_correct)
        best_match = dataset.gallery[int(order[0])]
        query_rows.append(
            {
                "dataset": dataset.name,
                "model": model_name,
                "input": input_mode,
                "query_id": query.image_id,
                "true_eye_id": query.eye_id,
                "best_gallery_id": best_match.image_id,
                "best_gallery_eye_id": best_match.eye_id,
                "best_similarity": float(similarities[index, order[0]]),
                "top1_correct": int(top1_correct),
                "average_precision": average_precision,
                "positive_gallery_count": int(relevant.sum()),
            }
        )

    summary = {
        "dataset": dataset.name,
        "model": model_name,
        "input": input_mode,
        "query_count": len(dataset.query),
        "gallery_count": len(dataset.gallery),
        "rank1": float(np.mean(rank1_hits)),
        "rank5": float(np.mean(rank5_hits)),
        "map": float(np.mean(average_precisions)),
    }
    return summary, query_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen pretrained global embeddings for FIRE and VISTEL.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("module2_results"))
    parser.add_argument("--models", nargs="+", choices=MODEL_SPECS, default=list(MODEL_SPECS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--hf-endpoint", help="Hugging Face endpoint, e.g. https://hf-mirror.com")
    parser.add_argument("--no-green", action="store_true", help="Skip the green-channel input ablation.")
    parser.add_argument("--check-data-only", action="store_true", help="Validate manifest paths and leakage without loading ML packages.")
    args = parser.parse_args()

    if args.batch_size < 1 or args.image_size < 1:
        parser.error("--batch-size and --image-size must be positive")
    datasets = load_datasets(args.data_root.resolve())
    for dataset in datasets:
        print(f"{dataset.name}: {len(dataset.query)} queries, {len(dataset.gallery)} gallery images; paths and identity matches OK")
    if args.check_data_only:
        return

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint.rstrip("/")

    import timm
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    input_modes = ["rgb"] if args.no_green else ["rgb", "green_only"]
    summaries = []
    per_query_rows = []

    for model_key in args.models:
        model_options = {"pretrained": True, "num_classes": 0}
        if model_key == "dinov2":
            model_options["dynamic_img_size"] = True
        else:
            model_options["global_pool"] = "avg"
        model = timm.create_model(MODEL_SPECS[model_key], **model_options)
        model = model.to(device).eval()
        for input_mode in input_modes:
            for dataset in datasets:
                query_embeddings = extract_embeddings(model, dataset.query, args.batch_size, args.image_size, input_mode, device)
                gallery_embeddings = extract_embeddings(model, dataset.gallery, args.batch_size, args.image_size, input_mode, device)
                summary, query_rows = score_dataset(dataset, query_embeddings, gallery_embeddings, model_key, input_mode)
                summary["image_size"] = args.image_size
                summary["distance"] = "cosine"
                summaries.append(summary)
                per_query_rows.extend(query_rows)
                print(
                    f"{dataset.name} | {model_key} | {input_mode}: "
                    f"Rank-1={summary['rank1']:.4f}, Rank-5={summary['rank5']:.4f}, mAP={summary['map']:.4f}"
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("summary.csv", summaries), ("per_query.csv", per_query_rows)):
        if not rows:
            continue
        with (args.output_dir / filename).open("w", encoding="utf-8-sig", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()