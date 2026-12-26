from __future__ import annotations

import argparse
import copy
import csv
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class Record:
    image_id: str
    eye_id: str
    split: str
    path: Path


@dataclass(frozen=True)
class DatasetRecords:
    name: str
    query: list[Record]
    gallery: list[Record]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_records(data_root: Path, dataset_name: str) -> DatasetRecords:
    root = data_root / dataset_name
    records: list[Record] = []
    if dataset_name == "vistel":
        with (root / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["split"] in {"query", "gallery"}:
                    records.append(Record(row["image_id"], row["eye_id"], row["split"], root / row["rel_img_path"]))
    else:
        with (root / "manifest_unique.csv").open("r", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["clean_split"] in {"query", "gallery"}:
                    records.append(Record(row["unique_id"], row["eye_id"], row["clean_split"], root / row["rel_split_path"]))

    missing = [record.path for record in records if not record.path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image: {missing[0]}")

    query = sorted((record for record in records if record.split == "query"), key=lambda item: item.image_id)
    gallery = sorted((record for record in records if record.split == "gallery"), key=lambda item: item.image_id)
    if not query or not gallery:
        raise ValueError(f"{dataset_name}: empty query or gallery")
    return DatasetRecords(dataset_name, query, gallery)


def split_gallery_gallery(records: list[Record], seed: int) -> tuple[list[Record], list[Record]]:
    rng = random.Random(seed)
    by_eye: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_eye[record.eye_id].append(record)

    train: list[Record] = []
    val: list[Record] = []
    for eye_id in sorted(by_eye):
        group = sorted(by_eye[eye_id], key=lambda item: item.image_id)
        rng.shuffle(group)
        if len(group) == 1:
            train.extend(group)
        else:
            val_count = max(1, round(len(group) * 0.2))
            val_count = min(val_count, len(group) - 1)
            val.extend(group[:val_count])
            train.extend(group[val_count:])
    return train, val


def split_identity_disjoint(records: list[Record], seed: int, val_fraction: float) -> tuple[list[Record], list[Record]]:
    rng = random.Random(seed)
    by_eye: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_eye[record.eye_id].append(record)

    eye_ids = sorted(by_eye)
    rng.shuffle(eye_ids)
    val_count = max(1, round(len(eye_ids) * val_fraction))
    val_count = min(val_count, len(eye_ids) - 1)
    val_eye_ids = set(eye_ids[:val_count])

    train = [record for eye_id, records_for_eye in by_eye.items() if eye_id not in val_eye_ids for record in records_for_eye]
    val = [record for eye_id, records_for_eye in by_eye.items() if eye_id in val_eye_ids for record in records_for_eye]
    return train, val


class EyeDataset(Dataset):
    def __init__(
        self,
        records: list[Record],
        eye_to_label: dict[str, int],
        size: int,
        input_mode: str,
        fire_mask: np.ndarray | None,
        augment: bool,
    ) -> None:
        self.records = records
        self.eye_to_label = eye_to_label
        self.size = size
        self.input_mode = input_mode
        self.fire_mask = fire_mask
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.path) as source:
            image = source.convert("RGB")

        if self.fire_mask is not None:
            mask = Image.fromarray(self.fire_mask.astype(np.uint8) * 255, mode="L")
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
            mask_array = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
            image_array = np.asarray(image, dtype=np.float32) * mask_array
            image = Image.fromarray(image_array.astype(np.uint8), mode="RGB")

        if self.input_mode == "green_only":
            green = image.getchannel("G")
            image = Image.merge("RGB", (green, green, green))

        if self.augment:
            rng = np.random.default_rng()
            if rng.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            angle = int(rng.integers(-8, 9))
            if angle:
                image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))

        image = image.resize((self.size, self.size), Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
        mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor, self.eye_to_label[record.eye_id]


def batch_hard_triplet_loss(features: torch.Tensor, labels: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    normalized = torch.nn.functional.normalize(features.float(), p=2, dim=1)
    distance = 1.0 - normalized @ normalized.T
    losses: list[torch.Tensor] = []

    for index in range(normalized.shape[0]):
        positive_mask = labels == labels[index]
        positive_mask[index] = False
        negative_mask = labels != labels[index]
        if not positive_mask.any() or not negative_mask.any():
            continue
        hardest_positive = distance[index][positive_mask].max()
        hardest_negative = distance[index][negative_mask].min()
        losses.append(torch.relu(hardest_positive - hardest_negative + margin))

    if not losses:
        return features.sum() * 0.0
    return torch.stack(losses).mean()


def evaluate_retrieval(model: nn.Module, records: list[Record], dataset_name: str,
                       input_mode: str, fire_mask: np.ndarray | None, size: int,
                       batch_size: int, device: torch.device) -> tuple[float, float, float]:
    if len(records) < 2:
        return float("nan"), float("nan"), float("nan")
    features = extract_features(model, records, dataset_name, input_mode, fire_mask, size, batch_size, device)
    eye_ids = np.asarray([record.eye_id for record in records])
    similarities = features @ features.T
    rank1_hits: list[bool] = []
    rank5_hits: list[bool] = []
    average_precisions: list[float] = []

    for index in range(len(records)):
        relevant = eye_ids == eye_ids[index]
        relevant[index] = False
        order = np.argsort(-similarities[index], kind="stable")
        ranked_relevant = relevant[order]
        ranked_relevant = ranked_relevant[order != index]
        relevant_ranks = np.flatnonzero(ranked_relevant) + 1
        if relevant_ranks.size == 0:
            continue
        rank1_hits.append(bool(ranked_relevant[0]))
        rank5_hits.append(bool(ranked_relevant[:5].any()))
        precision_at_relevant = np.arange(1, relevant_ranks.size + 1) / relevant_ranks
        average_precisions.append(float(precision_at_relevant.mean()))

    rank1 = float(np.mean(rank1_hits)) if rank1_hits else 0.0
    rank5 = float(np.mean(rank5_hits)) if rank5_hits else 0.0
    mean_ap = float(np.mean(average_precisions)) if average_precisions else 0.0
    return rank1, rank5, mean_ap


def resolve_devices(request: str) -> list[torch.device]:
    cuda_available = torch.cuda.is_available()
    if request == "cpu":
        return [torch.device("cpu")]
    if request == "cuda":
        if not cuda_available:
            raise RuntimeError("CUDA was requested but is unavailable")
        return [torch.device("cuda")]
    if request == "both":
        devices = [torch.device("cpu")]
        if cuda_available:
            devices.append(torch.device("cuda"))
        else:
            print("CUDA unavailable: CPU will run; CUDA run will be skipped")
        return devices
    if request == "auto":
        return [torch.device("cuda" if cuda_available else "cpu")]
    raise ValueError(request)


def build_model(num_classes: int, train_blocks: int, dropout: float, drop_path: float, device: torch.device):
    import timm

    model = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    feature_dim = int(model.num_features)
    head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(feature_dim, num_classes),
    )

    for block in model.blocks:
        if hasattr(block, "drop_path"):
            drop_path_module = block.drop_path
            if hasattr(drop_path_module, "drop_prob"):
                drop_path_module.drop_prob = drop_path
            elif hasattr(drop_path_module, "p"):
                drop_path_module.p = drop_path

    if train_blocks > 0:
        blocks = list(model.blocks)
        for block in blocks[-train_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)

    model = model.to(device)
    head = head.to(device)
    return model, head, feature_dim


def extract_features(model: nn.Module, records: list[Record], dataset_name: str, input_mode: str,
                     fire_mask: np.ndarray | None, size: int, batch_size: int,
                     device: torch.device) -> np.ndarray:
    eye_dataset = EyeDataset(records, {}, size, input_mode, fire_mask, augment=False)
    feature_rows: list[np.ndarray] = []

    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            tensors: list[torch.Tensor] = []
            for record in records[offset:offset + batch_size]:
                with Image.open(record.path) as source:
                    image = source.convert("RGB")
                if fire_mask is not None:
                    mask = Image.fromarray(fire_mask.astype(np.uint8) * 255, mode="L")
                    mask = mask.resize(image.size, Image.Resampling.NEAREST)
                    mask_array = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
                    image_array = np.asarray(image, dtype=np.float32) * mask_array
                    image = Image.fromarray(image_array.astype(np.uint8), mode="RGB")
                if input_mode == "green_only":
                    green = image.getchannel("G")
                    image = Image.merge("RGB", (green, green, green))
                image = image.resize((size, size), Image.Resampling.BICUBIC)
                pixels = np.asarray(image, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
                mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
                std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
                tensors.append((tensor - mean) / std)

            batch = torch.stack(tensors).to(device)
            features = model(batch)
            if isinstance(features, (tuple, list)):
                features = features[0]
            if features.ndim > 2:
                features = features.flatten(start_dim=1)
            feature_rows.append(torch.nn.functional.normalize(features.float(), p=2, dim=1).cpu().numpy())
    return np.concatenate(feature_rows, axis=0)


def train_one_device(dataset: DatasetRecords, device: torch.device, args: argparse.Namespace) -> dict[str, object]:
    seed_everything(args.seed)
    split_seed = args.seed if args.split_seed is None else args.split_seed

    eye_ids = sorted({record.eye_id for record in dataset.gallery})
    eye_to_label = {eye_id: index for index, eye_id in enumerate(eye_ids)}
    if args.identity_disjoint:
        train_records, val_records = split_identity_disjoint(dataset.gallery, split_seed, args.val_fraction)
    else:
        train_records, val_records = split_gallery_gallery(dataset.gallery, split_seed)

    train_eye_ids = {record.eye_id for record in train_records}
    val_eye_ids = {record.eye_id for record in val_records}
    if args.identity_disjoint and train_eye_ids & val_eye_ids:
        raise RuntimeError("Identity-disjoint split contains overlapping identities")
    eye_to_label = {eye_id: index for index, eye_id in enumerate(sorted(train_eye_ids))}

    fire_mask = None
    if args.mask_fire and dataset.name == "fire":
        with Image.open(args.data_root / "fire" / "masks" / "mask.png") as source:
            fire_mask = (np.asarray(source.convert("L"), dtype=np.float32) >= args.mask_threshold).astype(np.uint8)

    train_dataset = EyeDataset(train_records, eye_to_label, args.image_size, args.input_mode, fire_mask, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model, head, feature_dim = build_model(
        len(train_eye_ids),
        args.train_blocks,
        args.dropout,
        args.drop_path,
        device,
    )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable += list(head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    best_rank1 = -1.0
    best_map = -1.0
    best_model_state = copy.deepcopy(model.state_dict())
    best_head_state = copy.deepcopy(head.state_dict())
    history: list[dict[str, object]] = []

    for epoch in range(args.epochs):
        model.train() if args.train_blocks > 0 else model.eval()
        head.train()
        losses: list[float] = []
        correct = 0
        total = 0

        for tensors, labels in train_loader:
            tensors = tensors.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            features = model(tensors)
            logits = head(features)
            loss = criterion(logits, labels)
            if args.loss_mode == "triplet":
                triplet_loss = batch_hard_triplet_loss(features, labels)
                loss = loss + args.retrieval_weight * triplet_loss
            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().cpu()))
            correct += int((logits.argmax(dim=1) == labels).sum().cpu())
            total += len(labels)

        mean_loss = float(np.mean(losses))
        train_accuracy = correct / max(total, 1)
        val_loss = float("nan")
        val_accuracy = float("nan")
        val_rank1 = float("nan")
        val_rank5 = float("nan")
        val_map = float("nan")
        print(f"{dataset.name} | {device.type} | epoch {epoch + 1}/{args.epochs} | loss={mean_loss:.6f} | train_acc={train_accuracy:.4f}")

        if val_records:
            model.eval()
            head.eval()
            val_rank1, val_rank5, val_map = evaluate_retrieval(
                model, val_records, dataset.name, args.input_mode, fire_mask,
                args.image_size, args.batch_size, device,
            )
            if args.identity_disjoint:
                print(f"{dataset.name} | {device.type} | epoch {epoch + 1}/{args.epochs} | val_rank1={val_rank1:.4f} | val_map={val_map:.4f}")
            else:
                val_dataset = EyeDataset(val_records, eye_to_label, args.image_size, args.input_mode, fire_mask, augment=False)
                val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
                val_correct = 0
                val_total = 0
                val_loss = 0.0
                with torch.inference_mode():
                    for tensors, labels in val_loader:
                        tensors = tensors.to(device)
                        labels = labels.to(device)
                        features = model(tensors)
                        logits = head(features)
                        val_loss += float(criterion(logits, labels).cpu()) * len(labels)
                        val_correct += int((logits.argmax(dim=1) == labels).sum().cpu())
                        val_total += len(labels)
                val_loss /= max(val_total, 1)
                val_accuracy = val_correct / max(val_total, 1)
                val_rank1, val_rank5, val_map = evaluate_retrieval(
                    model, val_records, dataset.name, args.input_mode, fire_mask,
                    args.image_size, args.batch_size, device,
                )
                print(f"{dataset.name} | {device.type} | epoch {epoch + 1}/{args.epochs} | val_loss={val_loss:.6f} | val_acc={val_accuracy:.4f} | val_rank1={val_rank1:.4f} | val_map={val_map:.4f}")
            is_best = False
            if args.checkpoint_metric == "val_loss" and val_loss < best_loss:
                best_loss = val_loss
                is_best = True
            elif args.checkpoint_metric == "val_rank1" and val_rank1 > best_rank1:
                best_rank1 = val_rank1
                is_best = True
            elif args.checkpoint_metric == "val_map" and val_map > best_map:
                best_map = val_map
                is_best = True
            if is_best:
                best_model_state = copy.deepcopy(model.state_dict())
                best_head_state = copy.deepcopy(head.state_dict())

        history.append({
            "dataset": dataset.name,
            "device": device.type,
            "epoch": epoch + 1,
            "train_loss": mean_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_rank1": val_rank1,
            "val_rank5": val_rank5,
            "val_map": val_map,
        })

    history_dir = args.output_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    history_path = history_dir / f"dinov2_{dataset.name}_{args.input_mode}_{device.type}_history.csv"
    with history_path.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    model.load_state_dict(best_model_state)
    head.load_state_dict(best_head_state)
    model.eval()

    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"dinov2_{dataset.name}_{args.input_mode}_{device.type}.pt"
    torch.save({"model": model.state_dict(), "head": head.state_dict(), "eye_ids": sorted(train_eye_ids),
                "feature_dim": feature_dim, "input_mode": args.input_mode,
                "image_size": args.image_size, "mask_fire": args.mask_fire}, checkpoint_path)

    query_features = extract_features(model, dataset.query, dataset.name, args.input_mode, fire_mask, args.image_size, args.batch_size, device)
    gallery_features = extract_features(model, dataset.gallery, dataset.name, args.input_mode, fire_mask, args.image_size, args.batch_size, device)

    gallery_eye_ids = np.asarray([record.eye_id for record in dataset.gallery])
    similarities = query_features @ gallery_features.T
    rank1_hits: list[bool] = []
    rank5_hits: list[bool] = []
    average_precisions: list[float] = []
    per_query_rows: list[dict[str, object]] = []

    for index, query in enumerate(dataset.query):
        relevant = gallery_eye_ids == query.eye_id
        order = np.argsort(-similarities[index], kind="stable")
        ranked_relevant = relevant[order]
        relevant_ranks = np.flatnonzero(ranked_relevant) + 1
        if relevant_ranks.size == 0:
            continue

        precision_at_relevant = np.arange(1, relevant_ranks.size + 1) / relevant_ranks
        average_precision = float(precision_at_relevant.mean())
        top1_correct = bool(ranked_relevant[0])
        top5_correct = bool(ranked_relevant[:5].any())
        rank1_hits.append(top1_correct)
        rank5_hits.append(top5_correct)
        average_precisions.append(average_precision)

        best_gallery = dataset.gallery[int(order[0])]
        per_query_rows.append({
            "dataset": dataset.name,
            "device": device.type,
            "model": "dinov2_finetuned",
            "input": args.input_mode,
            "query_id": query.image_id,
            "true_eye_id": query.eye_id,
            "predicted_gallery_id": best_gallery.image_id,
            "predicted_eye_id": best_gallery.eye_id,
            "best_similarity": float(similarities[index, order[0]]),
            "top1_correct": int(top1_correct),
            "average_precision": average_precision,
            "positive_gallery_count": int(relevant.sum()),
        })

    summary = {
        "dataset": dataset.name,
        "device": device.type,
        "model": "dinov2_finetuned",
        "input": args.input_mode,
        "query_count": len(dataset.query),
        "gallery_count": len(dataset.gallery),
        "rank1": float(np.mean(rank1_hits)) if rank1_hits else 0.0,
        "rank5": float(np.mean(rank5_hits)) if rank5_hits else 0.0,
        "map": float(np.mean(average_precisions)) if average_precisions else 0.0,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "split_seed": split_seed,
        "image_size": args.image_size,
        "distance": "cosine",
        "train_blocks": args.train_blocks,
        "dropout": args.dropout,
        "drop_path": args.drop_path,
        "loss_mode": args.loss_mode,
        "retrieval_weight": args.retrieval_weight,
        "identity_disjoint": int(args.identity_disjoint),
        "checkpoint_metric": args.checkpoint_metric,
        "mask_fire": int(args.mask_fire),
    }
    return {"summary": summary, "per_query": per_query_rows, "checkpoint": str(checkpoint_path)}


def append_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DINOv2 embeddings for FIRE and VISTEL identity retrieval.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_finetune")
    parser.add_argument("--datasets", nargs="+", choices=("fire", "vistel"), default=["fire", "vistel"])
    parser.add_argument("--devices", choices=("cpu", "cuda", "both", "auto"), default="auto")
    parser.add_argument("--input-mode", choices=("rgb", "green_only"), default="rgb")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-blocks", type=int, default=1)
    parser.add_argument("--identity-disjoint", action="store_true", help="Split gallery identities into non-overlapping train and validation identities")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of gallery identities reserved for validation")
    parser.add_argument("--loss-mode", choices=("cross_entropy", "triplet"), default="triplet")
    parser.add_argument("--retrieval-weight", type=float, default=1.0, help="Weight of batch-hard triplet loss relative to cross entropy")
    parser.add_argument("--checkpoint-metric", choices=("val_loss", "val_rank1", "val_map"), default="val_map")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout probability for the identity classification head")
    parser.add_argument("--drop-path", type=float, default=0.0, help="Drop-path probability for the DINOv2 attention block")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, help="Seed for the train/validation split; defaults to --seed")
    parser.add_argument("--mask-fire", action="store_true")
    parser.add_argument("--mask-threshold", type=float, default=128.0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices(args.devices)
    all_summaries: list[dict[str, object]] = []
    all_per_query: list[dict[str, object]] = []

    for dataset_name in args.datasets:
        dataset = load_records(args.data_root.resolve(), dataset_name)
        for device in devices:
            print(f"Fine-tuning DINOv2 | dataset={dataset_name} | device={device.type}")
            result = train_one_device(dataset, device, args)
            all_summaries.append(result["summary"])
            all_per_query.extend(result["per_query"])

    append_csv(args.output_dir / "summary.csv", all_summaries)
    append_csv(args.output_dir / "per_query.csv", all_per_query)
    print(f"Fine-tuned results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
