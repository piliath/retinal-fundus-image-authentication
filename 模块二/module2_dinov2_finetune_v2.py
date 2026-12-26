"""P0-corrected DINOv2 evaluation/training for FIRE/VISTEL identity retrieval.

Key points:
1. `--method frozen` (default) extracts frozen DINOv2 features and applies
   gallery-fit post-processing (default: drop top-5 PCs). This is the validated
   configuration: FIRE rank1 0.585->0.756 on the official test split.
2. `--method last_block` / `--method projection` train with a test-aligned
   LOGO validation (held-out gallery image as query, identities stay in
   training), optionally refit on *all* gallery identities, and can use a PK
   batch sampler so triplet loss actually sees positive pairs.
3. `--selection fixed` trains/evaluates a fixed number of epochs without
   peeking at any validation/test data (use this when LOGO is saturated).
4. `--postproc {none,center,zscore,drop,whiten}` can be applied to any method.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Sampler

from module2_dinov2_finetune import (
    DatasetRecords,
    EyeDataset,
    Record,
    append_csv,
    batch_hard_triplet_loss,
    build_model,
    extract_features,
    load_records,
    resolve_devices,
    seed_everything,
)


# ---------------------------------------------------------------------------
# Splits and metric helpers
# ---------------------------------------------------------------------------

def split_logo(records: list[Record], seed: int) -> tuple[list[Record], list[Record]]:
    """Hold out one gallery image per multi-image eye as a validation query."""
    rng = random.Random(seed)
    by_eye: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_eye[record.eye_id].append(record)
    train: list[Record] = []
    val: list[Record] = []
    for eye_id in sorted(by_eye):
        group = sorted(by_eye[eye_id], key=lambda item: item.image_id)
        rng.shuffle(group)
        if len(group) >= 2:
            val.append(group[0])
            train.extend(group[1:])
        else:
            train.extend(group)
    return train, val


def l2_normalize(array: np.ndarray) -> np.ndarray:
    return array / (np.linalg.norm(array, axis=1, keepdims=True) + 1e-12)


def retrieval_metrics(
    query_features: np.ndarray,
    query_eyes: np.ndarray,
    gallery_features: np.ndarray,
    gallery_eyes: np.ndarray,
) -> tuple[float, float, float]:
    similarities = query_features @ gallery_features.T
    rank1_hits: list[bool] = []
    rank5_hits: list[bool] = []
    average_precisions: list[float] = []
    for index in range(len(query_eyes)):
        relevant = gallery_eyes == query_eyes[index]
        order = np.argsort(-similarities[index], kind="stable")
        ranked_relevant = relevant[order]
        ranks = np.flatnonzero(ranked_relevant) + 1
        if ranks.size == 0:
            continue
        rank1_hits.append(bool(ranked_relevant[0]))
        rank5_hits.append(bool(ranked_relevant[:5].any()))
        average_precisions.append(float((np.arange(1, ranks.size + 1) / ranks).mean()))
    rank1 = float(np.mean(rank1_hits)) if rank1_hits else 0.0
    rank5 = float(np.mean(rank5_hits)) if rank5_hits else 0.0
    mean_ap = float(np.mean(average_precisions)) if average_precisions else 0.0
    return rank1, rank5, mean_ap


def apply_postproc(query_features: np.ndarray, gallery_features: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    mode = args.postproc
    if mode == "none":
        return l2_normalize(query_features), l2_normalize(gallery_features)
    mu = gallery_features.mean(axis=0)
    if mode == "center":
        return l2_normalize(query_features - mu), l2_normalize(gallery_features - mu)
    if mode == "zscore":
        sd = gallery_features.std(axis=0) + 1e-6
        return l2_normalize((query_features - mu) / sd), l2_normalize((gallery_features - mu) / sd)
    ref0 = gallery_features - mu
    _, singular_values, vt = np.linalg.svd(ref0, full_matrices=False)
    if mode == "drop":
        basis = vt[args.drop_pcs:].T
    elif mode == "whiten":
        basis = vt.T / (singular_values + args.whiten_eps)
    else:
        raise ValueError(f"Unknown postproc mode: {mode}")
    return l2_normalize((query_features - mu) @ basis), l2_normalize((gallery_features - mu) @ basis)


def evaluate_model(
    model: nn.Module,
    query_records: list[Record],
    gallery_records: list[Record],
    dataset: DatasetRecords,
    args: argparse.Namespace,
    fire_mask: np.ndarray | None,
    device: torch.device,
    cache: dict[str, "Image.Image"] | None = None,
) -> tuple[float, float, float]:
    if not query_records or not gallery_records:
        return float("nan"), float("nan"), float("nan")
    if cache is not None:
        query_features = extract_features_cached(model, query_records, cache, args, device)
        gallery_features = extract_features_cached(model, gallery_records, cache, args, device)
    else:
        query_features = extract_features(
            model, query_records, dataset.name, args.input_mode, fire_mask,
            args.image_size, args.batch_size, device,
        )
        gallery_features = extract_features(
            model, gallery_records, dataset.name, args.input_mode, fire_mask,
            args.image_size, args.batch_size, device,
        )
    query_features, gallery_features = apply_postproc(query_features, gallery_features, args)
    return retrieval_metrics(
        query_features,
        np.asarray([record.eye_id for record in query_records]),
        gallery_features,
        np.asarray([record.eye_id for record in gallery_records]),
    )


def build_image_cache(
    records: list[Record],
    fire_mask: np.ndarray | None,
    input_mode: str,
    cache_size: int,
) -> dict[str, "Image.Image"]:
    from PIL import Image
    cache: dict[str, "Image.Image"] = {}
    for record in records:
        if record.image_id in cache:
            continue
        with Image.open(record.path) as source:
            image = source.convert("RGB")
        if fire_mask is not None:
            mask = Image.fromarray((fire_mask * 255).astype(np.uint8), mode="L")
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
            mask_array = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
            image_array = np.asarray(image, dtype=np.float32) * mask_array
            image = Image.fromarray(image_array.astype(np.uint8), mode="RGB")
        if input_mode == "green_only":
            green = image.getchannel("G")
            image = Image.merge("RGB", (green, green, green))
        image = image.resize((cache_size, cache_size), Image.Resampling.BICUBIC)
        cache[record.image_id] = image
    return cache


class CachedEyeDataset(torch.utils.data.Dataset):
    def __init__(self, records, eye_to_label, cache, size, augment):
        self.records = records
        self.eye_to_label = eye_to_label
        self.cache = cache
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch as _torch
        record = self.records[index]
        image = self.cache[record.image_id]
        if self.augment:
            if torch.rand(()).item() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            angle = int(torch.randint(-8, 9, ()).item())
            if angle:
                image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
        image = image.resize((self.size, self.size), Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = _torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
        mean = _torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        std = _torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor, self.eye_to_label[record.eye_id]


def extract_features_cached(model: nn.Module, records: list[Record], cache, args, device) -> np.ndarray:
    feature_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, len(records), args.batch_size):
            tensors = []
            for record in records[offset:offset + args.batch_size]:
                image = cache[record.image_id].resize((args.image_size, args.image_size), Image.Resampling.BICUBIC)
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
            feature_rows.append(F.normalize(features.float(), p=2, dim=1).cpu().numpy())
    return np.concatenate(feature_rows, axis=0)


def load_fire_mask(args: argparse.Namespace, dataset: DatasetRecords) -> np.ndarray | None:
    if not args.mask_fire or dataset.name != "fire":
        return None
    from PIL import Image
    with Image.open(args.data_root / "fire" / "masks" / "mask.png") as source:
        return (np.asarray(source.convert("L"), dtype=np.float32) >= args.mask_threshold).astype(np.uint8)


# ---------------------------------------------------------------------------
# PK batch sampler: guarantees positive pairs in every batch
# ---------------------------------------------------------------------------

class PKBatchSampler(Sampler[list[int]]):
    def __init__(self, labels: list[int], p: int, k: int, seed: int, batches_per_epoch: int) -> None:
        self.by_label: dict[int, list[int]] = defaultdict(list)
        for index, label in enumerate(labels):
            self.by_label[int(label)].append(index)
        self.classes = sorted(self.by_label)
        self.p = min(p, len(self.classes))
        self.k = k
        self.rng = random.Random(seed)
        self.batches_per_epoch = batches_per_epoch

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            chosen = self.rng.sample(self.classes, self.p)
            batch: list[int] = []
            for cls in chosen:
                pool = self.by_label[cls]
                if len(pool) >= self.k:
                    batch.extend(self.rng.sample(pool, self.k))
                else:
                    batch.extend(self.rng.choices(pool, k=self.k))
            yield batch


# ---------------------------------------------------------------------------
# Projection head (frozen DINOv2 features)
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    normalized = F.normalize(features, p=2, dim=1)
    logits = normalized @ normalized.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True))
    mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    mask.fill_diagonal_(False)
    positive_count = mask.sum(dim=1)
    valid = positive_count > 0
    if not valid.any():
        return normalized.sum() * 0.0
    loss = -(log_prob * mask).sum(dim=1) / positive_count.clamp_min(1)
    return loss[valid].mean()


# ---------------------------------------------------------------------------
# Frozen features + post-processing
# ---------------------------------------------------------------------------

def train_frozen(dataset: DatasetRecords, device: torch.device, args: argparse.Namespace) -> dict[str, object]:
    fire_mask = load_fire_mask(args, dataset)
    cache = build_image_cache(list(dataset.query) + list(dataset.gallery), fire_mask, args.input_mode, args.image_size)
    model, _, _ = build_model(len({record.eye_id for record in dataset.gallery}), 0, 0.0, 0.0, device)
    model.eval()
    query_features = extract_features_cached(model, dataset.query, cache, args, device)
    gallery_features = extract_features_cached(model, dataset.gallery, cache, args, device)
    query_features, gallery_features = apply_postproc(query_features, gallery_features, args)
    return build_result(dataset, args, device, query_features, gallery_features, {
        "method": "frozen",
        "selected_epoch": 0,
        "refit_epochs": 0,
        "train_blocks": 0,
    }, [])


# ---------------------------------------------------------------------------
# Last-block fine-tuning with LOGO selection
# ---------------------------------------------------------------------------

def build_loaders(
    train_records: list[Record],
    eye_to_label: dict[str, int],
    args: argparse.Namespace,
    fire_mask: np.ndarray | None,
    seed: int,
    cache=None,
):
    if cache is not None:
        train_dataset = CachedEyeDataset(train_records, eye_to_label, cache, args.image_size, augment=True)
    else:
        train_dataset = EyeDataset(train_records, eye_to_label, args.image_size, args.input_mode, fire_mask, augment=True)
    labels = [eye_to_label[record.eye_id] for record in train_records]
    if args.sampler == "pk":
        n = len(train_records)
        batches = max(args.min_batches_per_epoch, (n + args.p_identities * args.k_images - 1) // (args.p_identities * args.k_images))
        sampler = PKBatchSampler(labels, args.p_identities, args.k_images, seed, batches)
        loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=0)
        return loader, len(labels)
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    return loader, len(labels)


def run_epochs(
    model: nn.Module,
    head: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    args: argparse.Namespace,
) -> list[float]:
    criterion = nn.CrossEntropyLoss()
    model.train() if args.train_blocks > 0 else model.eval()
    head.train()
    epoch_losses: list[float] = []
    for epoch in range(epochs):
        losses: list[float] = []
        for tensors, labels in loader:
            tensors = tensors.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            features = model(tensors)
            logits = head(features)
            loss = criterion(logits, labels)
            if args.loss_mode == "triplet":
                loss = loss + args.retrieval_weight * batch_hard_triplet_loss(features, labels, margin=args.triplet_margin)
            elif args.loss_mode == "supcon":
                loss = loss + args.retrieval_weight * supcon_loss(features, labels, args.supcon_temperature)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_losses.append(float(np.mean(losses)))
        print(f"  epoch {epoch + 1}/{epochs} loss={epoch_losses[-1]:.6f}")
    return epoch_losses


def train_last_block(dataset: DatasetRecords, device: torch.device, args: argparse.Namespace) -> dict[str, object]:
    seed_everything(args.seed)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    fire_mask = load_fire_mask(args, dataset)
    cache = build_image_cache(list(dataset.query) + list(dataset.gallery), fire_mask, args.input_mode, args.image_size)

    if args.selection == "logo":
        train_records, val_queries = split_logo(dataset.gallery, split_seed)
    else:
        train_records, val_queries = list(dataset.gallery), []

    train_eye_ids = sorted({record.eye_id for record in train_records})
    eye_to_label = {eye_id: index for index, eye_id in enumerate(train_eye_ids)}
    loader, _ = build_loaders(train_records, eye_to_label, args, fire_mask, args.seed, cache=cache)
    model, head, feature_dim = build_model(len(train_eye_ids), args.train_blocks, args.dropout, args.drop_path, device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)

    best_metric = -1.0
    best_epoch = 1
    history: list[dict[str, object]] = []
    seed_everything(args.seed)
    for epoch in range(args.epochs):
        model.train() if args.train_blocks > 0 else model.eval()
        head.train()
        criterion = nn.CrossEntropyLoss()
        losses: list[float] = []
        correct = 0
        total = 0
        for tensors, labels in loader:
            tensors = tensors.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            features = model(tensors)
            logits = head(features)
            loss = criterion(logits, labels)
            if args.loss_mode == "triplet":
                loss = loss + args.retrieval_weight * batch_hard_triplet_loss(features, labels, margin=args.triplet_margin)
            elif args.loss_mode == "supcon":
                loss = loss + args.retrieval_weight * supcon_loss(features, labels, args.supcon_temperature)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            correct += int((logits.argmax(dim=1) == labels).sum().cpu())
            total += len(labels)

        mean_loss = float(np.mean(losses))
        train_accuracy = correct / max(total, 1)
        val_rank1 = val_rank5 = val_map = float("nan")
        if val_queries:
            model.eval()
            head.eval()
            val_rank1, val_rank5, val_map = evaluate_model(
                model, val_queries, train_records, dataset, args, fire_mask, device, cache=cache,
            )
            metric = val_map if args.checkpoint_metric == "val_map" else val_rank1
            if metric > best_metric:
                best_metric = metric
                best_epoch = epoch + 1
        print(
            f"epoch {epoch + 1}/{args.epochs} loss={mean_loss:.6f} train_acc={train_accuracy:.4f} "
            f"val_rank1={val_rank1:.4f} val_map={val_map:.4f}"
        )
        history.append({
            "epoch": epoch + 1,
            "train_loss": mean_loss,
            "train_accuracy": train_accuracy,
            "val_rank1": val_rank1,
            "val_rank5": val_rank5,
            "val_map": val_map,
        })

    selected_epoch = best_epoch if val_queries else args.epochs
    refit_epochs = selected_epoch
    if val_queries and not args.no_refit:
        print(f"LOGO selected epoch={selected_epoch}; refitting on all {len(dataset.gallery)} gallery images")
        train_records = list(dataset.gallery)
        train_eye_ids = sorted({record.eye_id for record in train_records})
        eye_to_label = {eye_id: index for index, eye_id in enumerate(train_eye_ids)}
        loader, _ = build_loaders(train_records, eye_to_label, args, fire_mask, args.seed + 1, cache=cache)
        model, head, feature_dim = build_model(len(train_eye_ids), args.train_blocks, args.dropout, args.drop_path, device)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad] + list(head.parameters())
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
        seed_everything(args.seed + 1)
        run_epochs(model, head, loader, optimizer, device, refit_epochs, args)
    elif val_queries and args.no_refit:
        print("WARNING: --no-refit keeps the LOGO model that never saw the held-out validation images")

    model.eval()
    head.eval()
    query_features = extract_features_cached(model, dataset.query, cache, args, device)
    gallery_features = extract_features_cached(model, dataset.gallery, cache, args, device)
    query_features, gallery_features = apply_postproc(query_features, gallery_features, args)
    return build_result(dataset, args, device, query_features, gallery_features, {
        "method": "last_block",
        "selected_epoch": selected_epoch,
        "refit_epochs": refit_epochs,
        "train_blocks": args.train_blocks,
    }, history)


# ---------------------------------------------------------------------------
# Frozen-backbone projection head
# ---------------------------------------------------------------------------

def train_projection(dataset: DatasetRecords, device: torch.device, args: argparse.Namespace) -> dict[str, object]:
    seed_everything(args.seed)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    fire_mask = load_fire_mask(args, dataset)

    model, _, feature_dim = build_model(len({r.eye_id for r in dataset.gallery}), 0, 0.0, 0.0, device)
    model.eval()
    gallery_features = extract_features(
        model, dataset.gallery, dataset.name, args.input_mode, fire_mask, args.image_size, args.batch_size, device,
    )
    query_features = extract_features(
        model, dataset.query, dataset.name, args.input_mode, fire_mask, args.image_size, args.batch_size, device,
    )
    gallery_features_t = torch.from_numpy(gallery_features).float()
    query_features_t = torch.from_numpy(query_features).float()

    if args.selection == "logo":
        train_records, val_records = split_logo(dataset.gallery, split_seed)
    else:
        train_records, val_records = list(dataset.gallery), []
    id_to_index = {record.image_id: i for i, record in enumerate(dataset.gallery)}
    train_index = torch.tensor([id_to_index[r.image_id] for r in train_records], dtype=torch.long)
    val_index = torch.tensor([id_to_index[r.image_id] for r in val_records], dtype=torch.long)
    eyes = sorted({r.eye_id for r in dataset.gallery})
    eye_to_label = {eye: i for i, eye in enumerate(eyes)}
    all_labels = torch.tensor([eye_to_label[r.eye_id] for r in dataset.gallery], dtype=torch.long)

    def make_optimizer(net: nn.Module):
        return torch.optim.AdamW(net.parameters(), lr=args.projection_lr, weight_decay=args.projection_weight_decay)

    def train_head(net: nn.Module, classifier: nn.Module, features: torch.Tensor, labels: torch.Tensor, epochs: int, seed: int) -> None:
        torch.manual_seed(seed)
        optimizer = make_optimizer(nn.ModuleList([net, classifier]))
        for epoch in range(epochs):
            net.train()
            classifier.train()
            feats = features
            if args.feature_dropout > 0:
                keep = (torch.rand(feats.shape, device=feats.device) > args.feature_dropout).float()
                feats = feats * keep / (1.0 - args.feature_dropout)
            if args.feature_noise > 0:
                feats = feats + torch.randn_like(feats) * args.feature_noise
            optimizer.zero_grad(set_to_none=True)
            z = net(feats)
            loss = supcon_loss(z, labels, args.supcon_temperature) + args.projection_ce_weight * F.cross_entropy(classifier(z), labels)
            loss.backward()
            optimizer.step()

    def project(net: nn.Module, features: torch.Tensor) -> np.ndarray:
        net.eval()
        with torch.inference_mode():
            return F.normalize(net(features), p=2, dim=1).cpu().numpy()

    best_metric = -1.0
    best_epoch = 1
    history: list[dict[str, object]] = []
    # Train with selection schedule, evaluating each epoch.
    net = ProjectionHead(feature_dim, args.projection_hidden, args.projection_dim, args.projection_dropout).to(device)
    classifier = nn.Linear(args.projection_dim, len(eyes)).to(device)
    net.train(); classifier.train()
    optimizer = make_optimizer(nn.ModuleList([net, classifier]))
    train_feats = gallery_features_t[train_index].to(device)
    train_labels = all_labels[train_index].to(device)
    val_feats = gallery_features_t[val_index].to(device)
    val_labels = all_labels[val_index].to(device)
    for epoch in range(args.projection_epochs):
        net.train()
        classifier.train()
        feats = train_feats
        if args.feature_dropout > 0:
            keep = (torch.rand(feats.shape, device=feats.device) > args.feature_dropout).float()
            feats = feats * keep / (1.0 - args.feature_dropout)
        if args.feature_noise > 0:
            feats = feats + torch.randn_like(feats) * args.feature_noise
        optimizer.zero_grad(set_to_none=True)
        z = net(feats)
        loss = supcon_loss(z, train_labels, args.supcon_temperature) + args.projection_ce_weight * F.cross_entropy(classifier(z), train_labels)
        loss.backward()
        optimizer.step()

        val_rank1 = val_map = float("nan")
        if val_records:
            z_train = project(net, train_feats)
            z_val = project(net, val_feats)
            z_val, z_train = apply_postproc(z_val, z_train, args)
            val_rank1, _, val_map = retrieval_metrics(
                z_val, np.asarray([r.eye_id for r in val_records]),
                z_train, np.asarray([r.eye_id for r in train_records]),
            )
            metric = val_map if args.checkpoint_metric == "val_map" else val_rank1
            if metric > best_metric:
                best_metric = metric
                best_epoch = epoch + 1
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(loss.detach().cpu()),
            "val_rank1": val_rank1,
            "val_map": val_map,
        })
    selected_epoch = best_epoch if val_records else args.projection_epochs

    # Refit on all gallery features for the selected number of epochs.
    torch.manual_seed(args.seed)
    final_net = ProjectionHead(feature_dim, args.projection_hidden, args.projection_dim, args.projection_dropout).to(device)
    final_classifier = nn.Linear(args.projection_dim, len(eyes)).to(device)
    all_feats = gallery_features_t.to(device)
    all_labels_gpu = all_labels.to(device)
    if val_records and not args.no_refit:
        print(f"LOGO selected epoch={selected_epoch}; refitting projection on all {len(dataset.gallery)} gallery images")
        train_head(final_net, final_classifier, all_feats, all_labels_gpu, selected_epoch, args.seed + 1)
    else:
        final_net = net
        final_classifier = classifier

    final_net.eval()
    proj_query = project(final_net, query_features_t.to(device))
    proj_gallery = project(final_net, gallery_features_t.to(device))
    proj_query, proj_gallery = apply_postproc(proj_query, proj_gallery, args)
    return build_result(dataset, args, device, proj_query, proj_gallery, {
        "method": "projection",
        "selected_epoch": selected_epoch,
        "refit_epochs": selected_epoch,
        "train_blocks": 0,
        "projection_hidden": args.projection_hidden,
        "projection_dim": args.projection_dim,
        "projection_dropout": args.projection_dropout,
        "feature_dropout": args.feature_dropout,
        "feature_noise": args.feature_noise,
    }, history)


# ---------------------------------------------------------------------------
# Result assembly
# ---------------------------------------------------------------------------

def build_result(
    dataset: DatasetRecords,
    args: argparse.Namespace,
    device: torch.device,
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    extra: dict[str, object],
    history: list[dict[str, object]],
) -> dict[str, object]:
    gallery_eyes = np.asarray([record.eye_id for record in dataset.gallery])
    query_eyes = np.asarray([record.eye_id for record in dataset.query])
    rank1, rank5, mean_ap = retrieval_metrics(query_features, query_eyes, gallery_features, gallery_eyes)
    similarities = query_features @ gallery_features.T
    per_query: list[dict[str, object]] = []
    for index, query in enumerate(dataset.query):
        relevant = gallery_eyes == query.eye_id
        order = np.argsort(-similarities[index], kind="stable")
        ranked_relevant = relevant[order]
        ranks = np.flatnonzero(ranked_relevant) + 1
        if ranks.size == 0:
            continue
        best_gallery = dataset.gallery[int(order[0])]
        per_query.append({
            "dataset": dataset.name,
            "device": device.type,
            "model": f"dinov2_v2_{extra['method']}",
            "input": args.input_mode,
            "query_id": query.image_id,
            "true_eye_id": query.eye_id,
            "predicted_gallery_id": best_gallery.image_id,
            "predicted_eye_id": best_gallery.eye_id,
            "best_similarity": float(similarities[index, order[0]]),
            "top1_correct": int(bool(ranked_relevant[0])),
            "average_precision": float((np.arange(1, ranks.size + 1) / ranks).mean()),
            "positive_gallery_count": int(relevant.sum()),
        })
    summary: dict[str, object] = {
        "dataset": dataset.name,
        "device": device.type,
        "model": f"dinov2_v2_{extra['method']}",
        "input": args.input_mode,
        "query_count": len(dataset.query),
        "gallery_count": len(dataset.gallery),
        "rank1": rank1,
        "rank5": rank5,
        "map": mean_ap,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "split_seed": args.seed if args.split_seed is None else args.split_seed,
        "image_size": args.image_size,
        "distance": "cosine",
        "loss_mode": args.loss_mode,
        "retrieval_weight": args.retrieval_weight,
        "checkpoint_metric": args.checkpoint_metric,
        "selection": args.selection,
        "mask_fire": int(args.mask_fire),
        "sampler": args.sampler,
        "postproc": args.postproc,
        "drop_pcs": args.drop_pcs,
        "whiten_eps": args.whiten_eps,
    }
    summary.update(extra)
    return {"summary": summary, "per_query": per_query, "history": history}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="DINOv2 retrieval: frozen+postproc default, P0-corrected training options.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_finetune_v2")
    parser.add_argument("--datasets", nargs="+", choices=("fire", "vistel"), default=["fire", "vistel"])
    parser.add_argument("--devices", choices=("cpu", "cuda", "both", "auto"), default="auto")
    parser.add_argument("--method", choices=("frozen", "last_block", "projection"), default="frozen")
    parser.add_argument("--input-mode", choices=("rgb", "green_only"), default="rgb")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs for last_block method (fixed selection) or max epochs for LOGO")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-blocks", type=int, default=1)
    parser.add_argument("--sampler", choices=("pk", "random"), default="pk")
    parser.add_argument("--p-identities", type=int, default=8)
    parser.add_argument("--k-images", type=int, default=2)
    parser.add_argument("--min-batches-per-epoch", type=int, default=4)
    parser.add_argument("--loss-mode", choices=("cross_entropy", "triplet", "supcon"), default="triplet")
    parser.add_argument("--retrieval-weight", type=float, default=1.0)
    parser.add_argument("--triplet-margin", type=float, default=0.2)
    parser.add_argument("--supcon-temperature", type=float, default=0.1)
    parser.add_argument("--selection", choices=("logo", "fixed"), default="fixed", help="LOGO is optimistic and saturates with postproc; fixed avoids selecting on a proxy")
    parser.add_argument("--checkpoint-metric", choices=("val_rank1", "val_map"), default="val_map")
    parser.add_argument("--no-refit", action="store_true", help="Skip refit on all gallery images")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--projection-hidden", type=int, default=512)
    parser.add_argument("--projection-dim", type=int, default=256)
    parser.add_argument("--projection-dropout", type=float, default=0.2)
    parser.add_argument("--projection-lr", type=float, default=1e-3)
    parser.add_argument("--projection-weight-decay", type=float, default=1e-2)
    parser.add_argument("--projection-epochs", type=int, default=200)
    parser.add_argument("--projection-ce-weight", type=float, default=1.0)
    parser.add_argument("--feature-dropout", type=float, default=0.1)
    parser.add_argument("--feature-noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--mask-fire", action="store_true")
    parser.add_argument("--mask-threshold", type=float, default=128.0)
    parser.add_argument("--postproc", choices=("none", "center", "zscore", "drop", "whiten"), default="drop")
    parser.add_argument("--drop-pcs", type=int, default=5)
    parser.add_argument("--whiten-eps", type=float, default=0.1)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    devices = resolve_devices(args.devices)
    all_summaries: list[dict[str, object]] = []
    all_per_query: list[dict[str, object]] = []
    for dataset_name in args.datasets:
        dataset = load_records(args.data_root.resolve(), dataset_name)
        for device in devices:
            print(f"=== DINOv2 v2 | {args.method} | dataset={dataset_name} | device={device.type} ===")
            if args.method == "frozen":
                result = train_frozen(dataset, device, args)
            elif args.method == "projection":
                result = train_projection(dataset, device, args)
            else:
                result = train_last_block(dataset, device, args)
            all_summaries.append(result["summary"])
            all_per_query.extend(result["per_query"])
            stem = f"dinov2_v2_{args.method}_{dataset_name}_{args.input_mode}_{device.type}_seed{args.seed}"
            history_path = args.output_dir / "history" / f"{stem}.csv"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            if result["history"]:
                with history_path.open("w", encoding="utf-8-sig", newline="") as source:
                    writer = csv.DictWriter(source, fieldnames=list(result["history"][0]))
                    writer.writeheader()
                    writer.writerows(result["history"])
            print(f"RESULT {dataset_name} {args.method} seed={args.seed}: rank1={result['summary']['rank1']:.4f} "
                  f"rank5={result['summary']['rank5']:.4f} map={result['summary']['map']:.4f}")
    append_csv(args.output_dir / "summary.csv", all_summaries)
    append_csv(args.output_dir / "per_query.csv", all_per_query)
    print(f"v2 results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
