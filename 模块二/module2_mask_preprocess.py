"""Mask audit + frozen feature / preprocessing / visualization experiments.

Experiments:
  * Frozen ResNet50 and DINOv2 (no backbone fine-tuning).
  * FIRE and VISTEL identity retrieval.
  * Inputs: original RGB, green-channel CLAHE, optic-disc ROI crop, vessel map.
  * Masks: none, FOV, OD-region mask.
  * Post-processing: none / center / zscore / drop-5-PC / whiten(0.3).
  * ResNet Grad-CAM and DINOv2 attention-rollout heatmaps with OD concentration.

This script does not change any previous model/result files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROI_RATIO = 0.30          # side of square ROI / mask around the optic disc center
OD_REGION_RATIO = 0.15    # side of the square used to score OD heatmap concentration
# mean/std are ImageNet statistics (same as all previous module-2 baselines)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_SPECS = {
    "resnet50": "resnet50.a1_in1k",
    "dinov2": "vit_base_patch14_dinov2.lvd142m",
}

ALL_CONFIGS = [
    ("rgb", "none"), ("rgb", "fov"), ("rgb", "od"),
    ("green_clahe", "none"), ("green_clahe", "fov"), ("green_clahe", "od"),
    ("vessel", "none"), ("vessel", "fov"), ("vessel", "od"),
    ("od_roi", "none"), ("clahe_od_roi", "none"),
]
POSTPROC_MODES = ["none", "center", "zscore", "drop5", "whiten0.3"]
PRIMARY_POSTPROC = {"fire": "drop5", "vistel": "whiten0.3"}

HEATMAP_CONFIGS = [
    ("rgb", "none"), ("rgb", "fov"), ("rgb", "od"),
    ("green_clahe", "fov"), ("od_roi", "none"), ("vessel", "fov"),
]
CONFIG_LABEL = {
    ("rgb", "none"): "RGB, no mask",
    ("rgb", "fov"): "RGB + FOV mask",
    ("rgb", "od"): "RGB + OD mask",
    ("green_clahe", "fov"): "Green CLAHE + FOV",
    ("od_roi", "none"): "OD ROI crop",
    ("clahe_od_roi", "none"): "Green CLAHE + OD ROI",
    ("vessel", "fov"): "Vessel + FOV",
}


@dataclass
class Record:
    dataset: str
    image_id: str
    eye_id: str
    split: str
    path: Path
    vessel_path: Path | None
    od_center: tuple[float, float]  # normalized x, y


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _detect_fire_od_center(path: Path) -> tuple[float, float]:
    """Approximate FIRE OD center from large-sigma green-channel brightness."""
    from scipy import ndimage as ndi

    with Image.open(path) as source:
        image = source.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
    green = np.asarray(image, dtype=np.float32)[..., 1] / 255.0
    yy, xx = np.ogrid[:512, :512]
    fov = ((xx - 255.5) ** 2 + (yy - 255.5) ** 2) <= (0.465 * 512) ** 2
    smooth = ndi.gaussian_filter(green, 18)
    smooth = np.where(fov, smooth, -1.0)
    cy, cx = np.unravel_index(np.argmax(smooth), smooth.shape)
    return float(cx / 512), float(cy / 512)


def load_records(data_root: Path, dataset: str, od_cache_path: Path) -> list[Record]:
    records: list[Record] = []
    if dataset == "fire":
        od_centers: dict[str, list[float]] = {}
        if od_cache_path.is_file():
            od_centers = json.loads(od_cache_path.read_text(encoding="utf-8"))
        rows = _read_csv(data_root / "fire" / "manifest_unique.csv")
        for row in rows:
            if row["clean_split"] not in {"query", "gallery"}:
                continue
            image_id = row["unique_id"]
            path = data_root / "fire" / row["rel_split_path"]
            if image_id not in od_centers:
                od_centers[image_id] = list(_detect_fire_od_center(path))
            records.append(Record(
                dataset="fire", image_id=image_id, eye_id=row["eye_id"],
                split=row["clean_split"], path=path, vessel_path=None,
                od_center=tuple(od_centers[image_id]),
            ))
        od_cache_path.parent.mkdir(parents=True, exist_ok=True)
        od_cache_path.write_text(json.dumps(od_centers, indent=2), encoding="utf-8")
    elif dataset == "vistel":
        metadata_path = data_root / "vistel" / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        rows = _read_csv(data_root / "vistel" / "manifest.csv")
        for row in rows:
            if row["split"] not in {"query", "gallery"}:
                continue
            meta = metadata.get(row["image_id"] + ".png") or metadata.get(row["orig_name"])
            if meta is None:
                raise KeyError(f"VISTEL metadata missing for {row['image_id']}")
            optic = meta["optic"]
            center = ((float(optic["x0"]) + float(optic["x1"])) / 2.0,
                      (float(optic["y0"]) + float(optic["y1"])) / 2.0)
            records.append(Record(
                dataset="vistel", image_id=row["image_id"], eye_id=row["eye_id"],
                split=row["split"], path=data_root / "vistel" / row["rel_img_path"],
                vessel_path=data_root / "vistel" / row["rel_vessel_path"],
                od_center=center,
            ))
    else:
        raise ValueError(dataset)
    records.sort(key=lambda r: (r.split, r.image_id))
    return records


class ImageBank:
    """Decode/cache images once per dataset, then apply input/mask preprocessing."""

    def __init__(self, data_root: Path, dataset: str, cache_size: int, fire_mask_threshold: float = 0.5):
        self.data_root = data_root
        self.dataset = dataset
        self.cache_size = cache_size
        self.fire_mask_threshold = fire_mask_threshold
        self._images: dict[str, np.ndarray] = {}
        self._clahe: dict[str, np.ndarray] = {}
        self._vessel: dict[str, np.ndarray] = {}
        self._fire_mask: np.ndarray | None = None
        self._vistel_fov: np.ndarray | None = None
        self._od_mask_cache: dict[str, np.ndarray] = {}

    def image(self, record: Record) -> np.ndarray:
        if record.image_id not in self._images:
            with Image.open(record.path) as source:
                image = source.convert("RGB").resize(
                    (self.cache_size, self.cache_size), Image.Resampling.BICUBIC)
            self._images[record.image_id] = np.asarray(image, dtype=np.uint8)
        return self._images[record.image_id]

    def fov_mask(self, record: Record) -> np.ndarray:
        if self.dataset == "fire":
            if self._fire_mask is None:
                with Image.open(self.data_root / "fire" / "masks" / "mask.png") as source:
                    mask = source.convert("L").resize((self.cache_size, self.cache_size), Image.Resampling.BILINEAR)
                self._fire_mask = (np.asarray(mask, dtype=np.float32) / 255.0) >= self.fire_mask_threshold
            return self._fire_mask
        if self._vistel_fov is None:
            yy, xx = np.ogrid[: self.cache_size, : self.cache_size]
            center = (self.cache_size - 1) / 2.0
            radius = 0.475 * self.cache_size
            self._vistel_fov = ((xx - center) ** 2 + (yy - center) ** 2) <= radius ** 2
        return self._vistel_fov

    def od_mask(self, record: Record) -> np.ndarray:
        if record.image_id not in self._od_mask_cache:
            size = self.cache_size
            cx, cy = record.od_center[0] * size, record.od_center[1] * size
            half = ROI_RATIO * size / 2.0
            yy, xx = np.ogrid[:size, :size]
            self._od_mask_cache[record.image_id] = (np.abs(xx - cx) <= half) & (np.abs(yy - cy) <= half)
        return self._od_mask_cache[record.image_id]

    def clahe(self, record: Record) -> np.ndarray:
        if record.image_id not in self._clahe:
            from skimage.exposure import equalize_adapthist
            image = self.image(record)
            green = image[..., 1].astype(np.float32) / 255.0
            enhanced = equalize_adapthist(green, clip_limit=0.01, nbins=256)
            gray = np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)
            self._clahe[record.image_id] = gray
        return self._clahe[record.image_id]

    def vessel(self, record: Record) -> np.ndarray:
        if record.image_id not in self._vessel:
            if record.vessel_path is not None and record.vessel_path.is_file():
                with Image.open(record.vessel_path) as source:
                    vessel = source.convert("L").resize((self.cache_size, self.cache_size), Image.Resampling.BICUBIC)
                gray = np.asarray(vessel, dtype=np.uint8)
            else:
                from skimage.filters import sato
                image = self.image(record)
                green = image[..., 1].astype(np.float32) / 255.0
                response = sato(green, sigmas=[1, 2, 3], black_ridges=False)
                response = np.clip(response, 0, None)
                fov = self.fov_mask(record)
                scale = float(np.percentile(response[fov], 99.5)) if fov.any() else 0.01
                scale = max(scale, 1e-6)
                gray = np.clip(response / scale * 255.0, 0, 255).astype(np.uint8)
            self._vessel[record.image_id] = gray
        return self._vessel[record.image_id]

    def _crop_rect(self, record: Record) -> tuple[float, float, float]:
        side = ROI_RATIO
        x0 = min(max(record.od_center[0] - side / 2.0, 0.0), 1.0 - side)
        y0 = min(max(record.od_center[1] - side / 2.0, 0.0), 1.0 - side)
        return x0, y0, side

    def prepare(self, record: Record, input_mode: str, mask_mode: str, image_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Return display uint8 RGB at image_size and normalized CHW tensor."""
        image = self.image(record)
        size = self.cache_size
        if input_mode == "od_roi":
            x0, y0, side = self._crop_rect(record)
            left, top = int(round(x0 * size)), int(round(y0 * size))
            right, bottom = int(round((x0 + side) * size)), int(round((y0 + side) * size))
            array = image[top:bottom, left:right].copy()
        elif input_mode == "clahe_od_roi":
            x0, y0, side = self._crop_rect(record)
            left, top = int(round(x0 * size)), int(round(y0 * size))
            right, bottom = int(round((x0 + side) * size)), int(round((y0 + side) * size))
            clahe_array = np.repeat(self.clahe(record)[..., None], 3, axis=2)
            array = clahe_array[top:bottom, left:right].copy()
        else:
            if input_mode == "rgb":
                array = image.copy()
            elif input_mode == "green_clahe":
                array = np.repeat(self.clahe(record)[..., None], 3, axis=2)
            elif input_mode == "vessel":
                array = np.repeat(self.vessel(record)[..., None], 3, axis=2)
            else:
                raise ValueError(input_mode)
            if mask_mode == "fov":
                array[~self.fov_mask(record)] = 0
            elif mask_mode == "od":
                array[~self.od_mask(record)] = 0
            elif mask_mode != "none":
                raise ValueError(mask_mode)
        resized = Image.fromarray(array, mode="RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
        display = np.asarray(resized, dtype=np.uint8)
        pixels = display.astype(np.float32) / 255.0
        tensor = (pixels - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1))
        return display, tensor

    def od_display_mask(self, record: Record, input_mode: str, image_size: int) -> np.ndarray:
        """Boolean mask of the OD region in display coordinates (for concentration)."""
        if input_mode in ("od_roi", "clahe_od_roi"):
            x0, y0, side = self._crop_rect(record)
            cx = (record.od_center[0] - x0) / side
            cy = (record.od_center[1] - y0) / side
            half = OD_REGION_RATIO / side / 2.0
        else:
            cx, cy = record.od_center
            half = OD_REGION_RATIO / 2.0
        yy, xx = np.ogrid[:image_size, :image_size]
        return ((np.abs((xx + 0.5) / image_size - cx) <= half) &
                (np.abs((yy + 0.5) / image_size - cy) <= half))

    def od_display_bbox(self, record: Record, input_mode: str, image_size: int) -> tuple[float, float, float, float]:
        """Pixel coordinates (x0,y0,x1,y1) of the OD region box in display."""
        if input_mode in ("od_roi", "clahe_od_roi"):
            x0, y0, side = self._crop_rect(record)
            cx = (record.od_center[0] - x0) / side
            cy = (record.od_center[1] - y0) / side
            half = OD_REGION_RATIO / side / 2.0
        else:
            cx, cy = record.od_center
            half = OD_REGION_RATIO / 2.0
        return ((cx - half) * image_size, (cy - half) * image_size,
                (cx + half) * image_size, (cy + half) * image_size)


def create_model(model_key: str, device: Any) -> Any:
    import timm
    if model_key == "dinov2":
        model = timm.create_model(MODEL_SPECS[model_key], pretrained=True, num_classes=0, dynamic_img_size=True)
    elif model_key == "resnet50":
        model = timm.create_model(MODEL_SPECS[model_key], pretrained=True, num_classes=0, global_pool="avg")
    else:
        raise ValueError(model_key)
    return model.to(device).eval()


def embed_records(model, bank: ImageBank, records: list[Record], input_mode: str, mask_mode: str,
                  image_size: int, batch_size: int, device: Any) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            batch = []
            for record in records[offset:offset + batch_size]:
                _, tensor = bank.prepare(record, input_mode, mask_mode, image_size)
                batch.append(torch.from_numpy(tensor))
            features = model(torch.stack(batch).to(device))
            if isinstance(features, (tuple, list)):
                features = features[0]
            if features.ndim > 2:
                features = features.flatten(1)
            rows.append(F.normalize(features.float(), p=2, dim=1).cpu().numpy())
    return np.concatenate(rows, axis=0)


def l2_normalize(array: np.ndarray) -> np.ndarray:
    return array / (np.linalg.norm(array, axis=1, keepdims=True) + 1e-12)


def postprocess(query: np.ndarray, gallery: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode == "none":
        return l2_normalize(query), l2_normalize(gallery)
    mu = gallery.mean(axis=0)
    if mode == "center":
        return l2_normalize(query - mu), l2_normalize(gallery - mu)
    if mode == "zscore":
        sd = gallery.std(axis=0) + 1e-6
        return l2_normalize((query - mu) / sd), l2_normalize((gallery - mu) / sd)
    _, singular_values, vt = np.linalg.svd(gallery - mu, full_matrices=False)
    if mode == "drop5":
        basis = vt[5:].T
    elif mode == "whiten0.3":
        basis = vt.T / (singular_values + 0.3)
    else:
        raise ValueError(mode)
    return l2_normalize((query - mu) @ basis), l2_normalize((gallery - mu) @ basis)


def evaluate(query: np.ndarray, query_eyes: np.ndarray, gallery: np.ndarray, gallery_eyes: np.ndarray) -> tuple[dict[str, float], list[dict[str, Any]]]:
    similarity = query @ gallery.T
    rank1, rank5, average_precision = [], [], []
    per_query: list[dict[str, Any]] = []
    for i, eye in enumerate(query_eyes):
        relevant = gallery_eyes == eye
        order = np.argsort(-similarity[i], kind="stable")
        ranked = relevant[order]
        ranks = np.flatnonzero(ranked) + 1
        r1 = bool(ranked[0])
        r5 = bool(ranked[:5].any())
        ap = float((np.arange(1, ranks.size + 1) / ranks).mean())
        rank1.append(r1); rank5.append(r5); average_precision.append(ap)
        per_query.append({
            "query_id": str(i), "top1_correct": int(r1), "rank5_correct": int(r5),
            "ap": ap, "best_similarity": float(similarity[i, order[0]]),
        })
    return {
        "rank1": float(np.mean(rank1)), "rank5": float(np.mean(rank5)),
        "map": float(np.mean(average_precision)),
    }, per_query


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Metrics phase
# ---------------------------------------------------------------------------

def run_metrics(args, data_root: Path, output_dir: Path) -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    summary_rows: list[dict[str, Any]] = []
    per_query_rows: list[dict[str, Any]] = []

    for dataset in args.datasets:
        records = load_records(data_root, dataset, output_dir / "fire_od_auto.json")
        queries = [r for r in records if r.split == "query"]
        gallery = [r for r in records if r.split == "gallery"]
        all_records = queries + gallery
        query_eyes = np.asarray([r.eye_id for r in queries])
        gallery_eyes = np.asarray([r.eye_id for r in gallery])
        bank = ImageBank(data_root, dataset, args.cache_size)
        print(f"[metrics] {dataset}: {len(queries)} query, {len(gallery)} gallery; building cache", flush=True)

        for model_key in args.models:
            model = create_model(model_key, device)
            for input_mode, mask_mode in ALL_CONFIGS:
                if input_mode not in args.inputs:
                    continue
                t0 = time.time()
                embeddings = embed_records(model, bank, all_records, input_mode, mask_mode,
                                           args.image_size, args.batch_size, device)
                q = embeddings[:len(queries)]
                g = embeddings[len(queries):]
                for postproc in POSTPROC_MODES:
                    qp, gp = postprocess(q, g, postproc)
                    metrics, perq = evaluate(qp, query_eyes, gp, gallery_eyes)
                    summary_rows.append({
                        "dataset": dataset, "model": model_key, "input": input_mode,
                        "mask": mask_mode, "postproc": postproc, **metrics,
                    })
                    for row, record in zip(perq, queries):
                        per_query_rows.append({
                            "dataset": dataset, "model": model_key, "input": input_mode,
                            "mask": mask_mode, "postproc": postproc,
                            **row,
                            "query_id": record.image_id, "true_eye_id": record.eye_id,
                        })
                print(f"[metrics] {dataset} {model_key} {input_mode}+{mask_mode}: "
                      f"raw_rank1={next(r['rank1'] for r in summary_rows if r['dataset']==dataset and r['model']==model_key and r['input']==input_mode and r['mask']==mask_mode and r['postproc']=='none'):.4f} "
                      f"({time.time()-t0:.1f}s)", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del bank

    write_csv(output_dir / "summary.csv", summary_rows)
    write_csv(output_dir / "per_query.csv", per_query_rows)

    audit_rows = [
        {"component": "frozen baseline", "file": "module2_deep_global.py", "uses_mask": "NO",
         "details": "extract_embeddings only resizes RGB/green; no FOV or OD mask"},
        {"component": "P0 v2", "file": "module2_dinov2_finetune_v2.py", "uses_mask": "OPTIONAL (FIRE FOV only)",
         "details": "--mask-fire loads fire/masks/mask.png; VISTEL has no mask; OD mask not supported"},
        {"component": "attention", "file": "module2_dinov2_attention.py", "uses_mask": "OPTIONAL (FIRE FOV only)",
         "details": "--mask-fire only; no OD mask"},
        {"component": "cleaning", "file": "data cleaning", "uses_mask": "IMPLICIT FOV",
         "details": "circular outside-FOV pixels zeroed (FIRE R=0.462, VISTEL R=0.470)"},
        {"component": "mask experiment", "file": "module2_mask_preprocess.py", "uses_mask": "YES (toggle)",
         "details": "evaluates none / fov / od masks, od_roi crop, green CLAHE and vessel maps"},
    ]
    write_csv(output_dir / "mask_audit.csv", audit_rows)
    print(f"[metrics] written to {output_dir}", flush=True)


# ---------------------------------------------------------------------------
# Heatmap phase
# ---------------------------------------------------------------------------

class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.layer = layer
        self.activation = None
        self.gradient = None
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inputs, output):
        self.activation = output

    def _backward_hook(self, _module, _grad_input, grad_output):
        self.gradient = grad_output[0]

    def __call__(self, tensor):
        import torch
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            features = self.model(tensor)
            if isinstance(features, (tuple, list)):
                features = features[0]
            features = features.float()
            loss = features.norm(dim=1).sum()
            loss.backward()
        activation = self.activation.detach()
        gradient = self.gradient.detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1))[0].cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        resized = Image.fromarray(np.uint8(cam * 255)).resize((tensor.shape[-1], tensor.shape[-2]), Image.Resampling.BICUBIC)
        cam = np.asarray(resized, dtype=np.float32) / 255.0
        return cam


def dinov2_setup(device):
    from module2_dinov2_attention import load_dinov2
    return load_dinov2(device)


def run_heatmaps(args, data_root: Path, output_dir: Path) -> None:
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from module2_dinov2_attention import attention_rollout, cls_patch_saliency, overlay_heatmap

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    selected_queries = {
        "fire": ["fire_eye_00_img0", "fire_eye_08_img0", "fire_eye_18_img0", "fire_eye_36_img0"],
        "vistel": ["vistel0_left_0", "vistel15_left_0", "vistel19_left_0", "vistel25_left_0"],
    }
    stats_rows: list[dict[str, Any]] = []
    overlay_store: dict[tuple[str, str, str, str], Any] = {}
    display_store: dict[tuple[str, str], Any] = {}

    for dataset in args.datasets:
        records = load_records(data_root, dataset, output_dir / "fire_od_auto.json")
        queries = [r for r in records if r.split == "query"]
        bank = ImageBank(data_root, dataset, args.cache_size)
        for model_key in args.models:
            if model_key == "dinov2":
                model, attention_outputs, handles, _found = dinov2_setup(device)
                patch_size = int(getattr(model.patch_embed, "patch_size", (14,))[0])
            else:
                model = create_model(model_key, device)
                cam = GradCAM(model, model.layer4[-1])

            for input_mode, mask_mode in HEATMAP_CONFIGS:
                config_key = f"{input_mode}+{mask_mode}"
                print(f"[heatmap] {dataset} {model_key} {config_key}", flush=True)
                for record in queries:
                    display, tensor = bank.prepare(record, input_mode, mask_mode, args.image_size)
                    if model_key == "dinov2":
                        attention_outputs.clear()
                        with torch.inference_mode():
                            model(torch.from_numpy(tensor).unsqueeze(0).to(device))
                        if attention_outputs:
                            heat_1d = attention_rollout(attention_outputs)
                        else:
                            heat_1d = cls_patch_saliency(model, torch.from_numpy(tensor).unsqueeze(0).to(device))
                        grid = args.image_size // patch_size
                        heat = heat_1d[:grid * grid].reshape(grid, grid)
                        heat = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize(
                            (args.image_size, args.image_size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                    else:
                        heat = cam(torch.from_numpy(tensor).unsqueeze(0).to(device))
                    heat = np.clip(heat, 0, None)
                    heat_sum = heat / (heat.sum() + 1e-8)
                    low, high = np.percentile(heat, [1, 99])
                    heat_vis = np.clip((heat - low) / (high - low + 1e-8), 0, 1)
                    od_mask = bank.od_display_mask(record, input_mode, args.image_size)
                    od_mass = float(heat_sum[od_mask].sum())
                    od_area = float(od_mask.mean())
                    stats_rows.append({
                        "dataset": dataset, "model": model_key, "input": input_mode,
                        "mask": mask_mode, "config": config_key,
                        "query_id": record.image_id,
                        "od_mass": od_mass, "od_area_fraction": od_area,
                        "od_enrichment": od_mass / od_area if od_area > 0 else 0.0,
                    })
                    if record.image_id in selected_queries[dataset]:
                        base = display.astype(np.float32) / 255.0
                        cmap = plt.get_cmap("jet")
                        heat_rgb = cmap(heat_vis)[..., :3]
                        overlay = np.clip(base * 0.50 + heat_rgb * 0.50, 0, 1)
                        bbox = bank.od_display_bbox(record, input_mode, args.image_size)
                        overlay_store[(dataset, model_key, config_key, record.image_id)] = (overlay, bbox)
                        display_store[(dataset, model_key, record.image_id)] = display

            if model_key == "dinov2":
                for handle in handles:
                    handle.remove()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del bank

    write_csv(output_dir / "heatmap_od_stats.csv", stats_rows)

    # Compose heatmap panels: rows=configs, cols=selected queries.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for dataset in args.datasets:
        for model_key in args.models:
            qids = selected_queries[dataset]
            fig, axes = plt.subplots(len(HEATMAP_CONFIGS), len(qids),
                                     figsize=(4.0 * len(qids), 3.0 * len(HEATMAP_CONFIGS)))
            if len(HEATMAP_CONFIGS) == 1:
                axes = np.asarray([axes])
            if len(qids) == 1:
                axes = np.asarray(axes).reshape(-1, 1)
            for row_idx, (input_mode, mask_mode) in enumerate(HEATMAP_CONFIGS):
                config_key = f"{input_mode}+{mask_mode}"
                for col_idx, query_id in enumerate(qids):
                    ax = axes[row_idx, col_idx]
                    entry = overlay_store.get((dataset, model_key, config_key, query_id))
                    if entry is None:
                        ax.axis("off")
                        continue
                    overlay, bbox = entry
                    ax.imshow(overlay)
                    from matplotlib.patches import Rectangle
                    ax.add_patch(Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1],
                                           fill=False, edgecolor="cyan", linewidth=1.2))
                    if row_idx == 0:
                        ax.set_title(query_id, fontsize=8)
                    ax.set_xticks([]); ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                axes[row_idx, 0].set_ylabel(CONFIG_LABEL[(input_mode, mask_mode)], fontsize=9)
            fig.suptitle(f"{model_key} | {dataset.upper()} | Grad-CAM / attention rollout with OD region", fontsize=14)
            fig.tight_layout()
            fig.savefig(output_dir / f"heatmap_examples_{model_key}_{dataset}.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
    print(f"[heatmap] written to {output_dir}", flush=True)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _summary_lookup(rows: list[dict[str, str]], dataset: str, model: str, input_mode: str,
                    mask: str, postproc: str) -> dict[str, str] | None:
    for row in rows:
        if (row["dataset"] == dataset and row["model"] == model and row["input"] == input_mode
                and row["mask"] == mask and row["postproc"] == postproc):
            return row
    return None


def make_charts(output_dir: Path, datasets: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    summary = _read_csv(output_dir / "summary.csv")
    models = ["resnet50", "dinov2"]
    model_labels = ["ResNet50", "DINOv2"]
    inputs = [("rgb", "fov", "Original RGB\n(FOV mask)"),
              ("green_clahe", "fov", "Green CLAHE\n(FOV mask)"),
              ("od_roi", "none", "OD ROI\n(crop)"),
              ("vessel", "fov", "Vessel\n(FOV mask)")]
    colors = {"resnet50": "#4C78A8", "dinov2": "#F58518"}

    # 1) Input comparison (raw and fixed postproc), rank1 and mAP.
    for metric, ylabel in (("rank1", "Rank-1"), ("map", "mAP")):
        fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 5 * len(datasets)))
        axes = np.asarray(axes).reshape(len(datasets), 2)
        for row_idx, dataset in enumerate(datasets):
            for col_idx, postproc in enumerate(["none", PRIMARY_POSTPROC[dataset]]):
                ax = axes[row_idx, col_idx]
                x = np.arange(len(inputs)); width = 0.36
                for m_idx, model in enumerate(models):
                    vals = []
                    for input_mode, mask_mode, _ in inputs:
                        row = _summary_lookup(summary, dataset, model, input_mode, mask_mode, postproc)
                        vals.append(float(row[metric]) if row else 0.0)
                    ax.bar(x + (m_idx - 0.5) * width, vals, width, label=model_labels[m_idx], color=colors[model])
                    for xi, value in zip(x + (m_idx - 0.5) * width, vals):
                        ax.text(xi, value + 0.01, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
                ax.set_xticks(x); ax.set_xticklabels([label for _, _, label in inputs], fontsize=8)
                ax.set_ylim(0, 1.08); ax.set_ylabel(ylabel)
                ax.set_title(f"{dataset.upper()} | postproc={postproc} | {ylabel}")
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"input_comparison_{metric}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # 2) Mask effect for RGB: none / fov / od.
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 5 * len(datasets)))
    axes = np.asarray(axes).reshape(len(datasets), 2)
    masks = ["none", "fov", "od"]
    for row_idx, dataset in enumerate(datasets):
        for col_idx, metric in enumerate(["rank1", "map"]):
            ax = axes[row_idx, col_idx]
            x = np.arange(len(models)); width = 0.25
            for k, mask in enumerate(masks):
                vals = []
                for model in models:
                    row = _summary_lookup(summary, dataset, model, "rgb", mask, "none")
                    vals.append(float(row[metric]) if row else 0.0)
                ax.bar(x + (k - 1) * width, vals, width, label=f"mask={mask}")
                for xi, value in zip(x + (k - 1) * width, vals):
                    ax.text(xi, value + 0.01, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x); ax.set_xticklabels(model_labels)
            ax.set_ylim(0, 1.08); ax.set_ylabel(metric)
            ax.set_title(f"{dataset.upper()} RGB | {metric.upper()} (raw features)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "mask_effect.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3) Post-processing gain delta.
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 5 * len(datasets)))
    axes = np.asarray(axes).reshape(len(datasets), 2)
    for row_idx, dataset in enumerate(datasets):
        postproc = PRIMARY_POSTPROC[dataset]
        for col_idx, metric in enumerate(["rank1", "map"]):
            ax = axes[row_idx, col_idx]
            x = np.arange(len(inputs)); width = 0.36
            for m_idx, model in enumerate(models):
                vals = []
                for input_mode, mask_mode, _ in inputs:
                    raw = _summary_lookup(summary, dataset, model, input_mode, mask_mode, "none")
                    improved = _summary_lookup(summary, dataset, model, input_mode, mask_mode, postproc)
                    vals.append(float(improved[metric]) - float(raw[metric]) if raw and improved else 0.0)
                ax.bar(x + (m_idx - 0.5) * width, vals, width, label=model_labels[m_idx], color=colors[model])
                for xi, value in zip(x + (m_idx - 0.5) * width, vals):
                    ax.text(xi, value + (0.005 if value >= 0 else -0.02), f"{value:+.2f}", ha="center", fontsize=7)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x); ax.set_xticklabels([label for _, _, label in inputs], fontsize=8)
            ax.set_ylabel(f"Δ {metric}")
            ax.set_title(f"{dataset.upper()} | postproc gain ({postproc}) | {metric}")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "postproc_gain.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4) OD heatmap concentration.
    stats = _read_csv(output_dir / "heatmap_od_stats.csv")
    configs = HEATMAP_CONFIGS
    fig, axes = plt.subplots(len(datasets), 2, figsize=(14, 5 * len(datasets)))
    axes = np.asarray(axes).reshape(len(datasets), 2)
    for row_idx, dataset in enumerate(datasets):
        for col_idx, metric in enumerate(["od_mass", "od_enrichment"]):
            ax = axes[row_idx, col_idx]
            x = np.arange(len(configs)); width = 0.36
            for m_idx, model in enumerate(models):
                vals = []
                for input_mode, mask_mode in configs:
                    values = [float(r[metric]) for r in stats if r["dataset"] == dataset and r["model"] == model
                              and r["input"] == input_mode and r["mask"] == mask_mode]
                    vals.append(float(np.mean(values)) if values else 0.0)
                ax.bar(x + (m_idx - 0.5) * width, vals, width, label=model_labels[m_idx], color=colors[model])
            ax.set_xticks(x); ax.set_xticklabels([CONFIG_LABEL[c] for c in configs], rotation=25, ha="right", fontsize=7)
            ax.set_ylabel(metric); ax.set_title(f"{dataset.upper()} | OD heatmap {metric}")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "od_concentration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[charts] written to {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mask / input / representation experiments with heatmaps.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_mask_preprocess")
    parser.add_argument("--models", nargs="+", choices=MODEL_SPECS, default=list(MODEL_SPECS))
    parser.add_argument("--datasets", nargs="+", choices=("fire", "vistel"), default=["fire", "vistel"])
    parser.add_argument("--inputs", nargs="+", choices=("rgb", "green_clahe", "od_roi", "vessel"),
                        default=["rgb", "green_clahe", "od_roi", "vessel"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--cache-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--phase", choices=("metrics", "heatmaps", "charts", "all"), default="all")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("metrics", "all"):
        run_metrics(args, args.data_root, args.output_dir)
    if args.phase in ("heatmaps", "all"):
        run_heatmaps(args, args.data_root, args.output_dir)
    if args.phase in ("charts", "all"):
        make_charts(args.output_dir, args.datasets)


if __name__ == "__main__":
    main()
