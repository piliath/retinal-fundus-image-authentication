from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


DEFAULT_CASES = (
    ("fire", "fire_eye_00_img0", True),
    ("fire", "fire_eye_19_img0", False),
    ("vistel", "vistel15_left_0", True),
    ("vistel", "vistel0_left_0", False),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def query_path(data_root: Path, dataset: str, query_id: str) -> Path:
    if dataset == "fire":
        manifest_path = data_root / "fire" / "manifest_unique.csv"
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["unique_id"] == query_id:
                    return data_root / "fire" / row["rel_split_path"]
    else:
        manifest_path = data_root / "vistel" / "manifest.csv"
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["image_id"] == query_id:
                    return data_root / "vistel" / row["rel_img_path"]
    raise ValueError(f"Query image not found: {dataset}/{query_id}")


def load_image(path: Path, size: int, mask_path: Path | None = None) -> tuple[Image.Image, np.ndarray, torch.Tensor]:
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)

    with Image.open(path) as source:
        display = source.convert("RGB")
    if mask_path is not None:
        with Image.open(mask_path) as source:
            mask = source.convert("L").resize(display.size, Image.Resampling.NEAREST)
        mask_array = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
        display_array = np.asarray(display, dtype=np.float32) * mask_array
        display = Image.fromarray(display_array.astype(np.uint8), mode="RGB")
    display = display.resize((size, size), Image.Resampling.BICUBIC)
    pixels = np.asarray(display, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))).unsqueeze(0)
    tensor = (tensor - mean) / std
    return display, pixels, tensor


def attention_rollout(attentions: list[torch.Tensor], num_heads: int = 12) -> np.ndarray:
    if not attentions:
        raise RuntimeError("No attention tensors were captured")

    joint = None
    for qkv in attentions:
        batch, tokens, combined = qkv.shape
        channel = combined // 3
        if channel % num_heads != 0:
            raise RuntimeError(f"Unexpected QKV size: {combined}")
        qkv = qkv.reshape(batch, tokens, 3, num_heads, channel // num_heads).permute(2, 0, 3, 1, 4)
        query, key, _value = qkv
        scale = (channel // num_heads) ** 0.5
        attention = torch.softmax(query @ key.transpose(-2, -1) / scale, dim=-1)
        attention = attention.mean(dim=1)
        attention = attention + torch.eye(attention.shape[-1], device=attention.device)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        joint = attention if joint is None else attention.bmm(joint)

    cls_to_patches = joint[0, 0, 1:].detach().cpu().numpy()
    cls_to_patches -= cls_to_patches.min()
    cls_to_patches /= cls_to_patches.max() + 1e-8
    return cls_to_patches


def attention_entropy(attentions: list[torch.Tensor], num_heads: int = 12) -> float:
    if not attentions:
        return float("nan")
    qkv = attentions[-1]
    batch, tokens, combined = qkv.shape
    channel = combined // 3
    qkv = qkv.reshape(batch, tokens, 3, num_heads, channel // num_heads).permute(2, 0, 3, 1, 4)
    query, key, _value = qkv
    scale = (channel // num_heads) ** 0.5
    last = torch.softmax(query @ key.transpose(-2, -1) / scale, dim=-1).mean(dim=1)[0]
    cls_attention = last[0, 1:].detach().cpu().numpy()
    cls_attention = np.clip(cls_attention, 1e-12, None)
    cls_attention /= cls_attention.sum()
    return float(-(cls_attention * np.log(cls_attention)).sum())


def cls_patch_saliency(model: torch.nn.Module, tensor: torch.Tensor) -> np.ndarray:
    features = model.forward_features(tensor)
    if isinstance(features, dict):
        cls_token = features.get("x_norm_clstoken")
        patch_tokens = features.get("x_norm_patchtokens")
        if cls_token is None or patch_tokens is None:
            cls_token = features.get("cls_token")
            patch_tokens = features.get("patch_tokens")
    else:
        cls_token = features[:, 0]
        patch_tokens = features[:, 1:]
    if cls_token is None or patch_tokens is None:
        raise RuntimeError("DINOv2 forward_features did not return CLS and patch tokens")
    cls_token = cls_token.float()
    patch_tokens = patch_tokens.float()
    cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    patch_tokens = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    saliency = (patch_tokens @ cls_token.unsqueeze(-1)).squeeze(-1)[0]
    saliency = saliency.detach().cpu().numpy()
    saliency -= saliency.min()
    saliency /= saliency.max() + 1e-8
    return saliency


def mask_concentration(map_2d: np.ndarray, mask_path: Path | None) -> float:
    if mask_path is None:
        return float("nan")
    with Image.open(mask_path) as source:
        mask = source.convert("L").resize((map_2d.shape[1], map_2d.shape[0]), Image.Resampling.NEAREST)
    mask_array = np.asarray(mask, dtype=np.float32) / 255.0
    total = map_2d.sum()
    return float((map_2d * mask_array).sum() / total) if total > 0 else 0.0


def concentration_in_region(map_2d: np.ndarray, region: str) -> float:
    h, w = map_2d.shape
    if region == "center":
        mask = np.zeros_like(map_2d, dtype=bool)
        yy, xx = np.ogrid[:h, :w]
        mask[(xx - w / 2) ** 2 / (0.42 * w) ** 2 + (yy - h / 2) ** 2 / (0.42 * h) ** 2 <= 1] = True
    else:
        mask = np.ones_like(map_2d, dtype=bool)
    total = map_2d.sum()
    return float(map_2d[mask].sum() / total) if total > 0 else 0.0


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, cmap_name: str = "jet") -> np.ndarray:
    cmap = plt.get_cmap(cmap_name)
    heatmap_image = cmap(heatmap)[..., :3]
    return np.clip(image * 0.58 + heatmap_image * 0.42, 0, 1)


def load_dinov2(device: torch.device):
    import timm

    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True)
    model = model.to(device).eval()

    attention_outputs: list[torch.Tensor] = []

    def capture(_module, _inputs, output):
        if isinstance(output, torch.Tensor):
            attention_outputs.append(output.detach())

    handles = []
    found = []
    for name, module in model.named_modules():
        if name.endswith(".attn.qkv") or name == "attn.qkv":
            found.append(name)
            handles.append(module.register_forward_hook(capture))

    return model, attention_outputs, handles, found


def select_cases(per_query_rows: list[dict[str, str]]) -> list[tuple[str, str, bool]]:
    selected: list[tuple[str, str, bool]] = []
    for dataset in ("fire", "vistel"):
        rows = [row for row in per_query_rows if row["dataset"] == dataset and row["model"] == "dinov2" and row["input"] == "rgb"]
        success = next((row for row in rows if int(row["top1_correct"] == "1")), None)
        failure = next((row for row in sorted(rows, key=lambda item: float(item["average_precision"])) if int(row["top1_correct"]) == 0), None)
        if success:
            selected.append((dataset, success["query_id"], True))
        if failure:
            selected.append((dataset, failure["query_id"], False))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DINOv2 attention-rollout heatmaps for Module 2 success/failure analysis.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mask-fire", action="store_true", help="Apply the official FIRE effective-field mask before DINOv2 inference")
    parser.add_argument("--cases", nargs="*", help="Optional query IDs; overrides automatic success/failure selection")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve() if args.output_dir else (args.results_dir.resolve() / "attention")
    output_dir.mkdir(parents=True, exist_ok=True)

    per_query = read_csv(args.results_dir.resolve() / "per_query.csv")
    if args.cases:
        cases = []
        for dataset_query in args.cases:
            if ":" in dataset_query:
                dataset, query_id = dataset_query.split(":", 1)
                row = next(row for row in per_query if row["dataset"] == dataset and row["query_id"] == query_id)
                cases.append((dataset, query_id, int(row["top1_correct"]) == 1))
            else:
                row = next(row for row in per_query if row["query_id"] == dataset_query)
                cases.append((row["dataset"], dataset_query, int(row["top1_correct"]) == 1))
    else:
        cases = select_cases(per_query)

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model, attention_outputs, handles, attention_names = load_dinov2(device)
    patch_size = int(model.patch_embed.patch_size[0]) if hasattr(model.patch_embed, "patch_size") else 14

    records = []
    fig, axes = plt.subplots(2, len(cases), figsize=(5 * len(cases), 8))
    if len(cases) == 1:
        axes = np.asarray([axes]).T

    for index, (dataset, query_id, success) in enumerate(cases):
        image_path = query_path(args.data_root.resolve(), dataset, query_id)
        mask_path = args.data_root.resolve() / "fire" / "masks" / "mask.png" if args.mask_fire and dataset == "fire" else None
        display, pixels, tensor = load_image(image_path, args.image_size, mask_path)
        attention_outputs.clear()

        with torch.inference_mode():
            model(tensor.to(device))

        if attention_outputs:
            rollout = attention_rollout(attention_outputs)
        else:
            rollout = cls_patch_saliency(model, tensor.to(device))
        grid_size = args.image_size // patch_size
        heatmap_1d = rollout[:grid_size * grid_size]
        heatmap_2d = heatmap_1d.reshape(grid_size, grid_size)
        heatmap_resized = np.asarray(
            Image.fromarray(np.uint8(heatmap_2d * 255)).resize((args.image_size, args.image_size), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        heatmap_resized = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min() + 1e-8)

        if attention_outputs:
            entropy = attention_entropy(attention_outputs)
            entropy_normalized = entropy / np.log(max(heatmap_resized.size, 2))
        else:
            patch_distribution = heatmap_resized.ravel().astype(np.float64)
            patch_distribution = np.clip(patch_distribution, 1e-12, None)
            patch_distribution /= patch_distribution.sum()
            entropy_normalized = float(-(patch_distribution * np.log(patch_distribution)).sum()) / np.log(max(patch_distribution.size, 2))
        center_concentration = concentration_in_region(heatmap_resized, "center")
        fire_mask_concentration = mask_concentration(heatmap_resized, mask_path)

        result_row = next(row for row in per_query if row["dataset"] == dataset and row["query_id"] == query_id and row["model"] == "dinov2" and row["input"] == "rgb")
        status = "Correct" if success else "Rank-1 Failure"

        axes[0, index].imshow(pixels)
        axes[0, index].set_title(f"{dataset.upper()} | {status}\n{query_id}", fontsize=11)
        axes[0, index].axis("off")

        axes[1, index].imshow(overlay_heatmap(pixels, heatmap_resized))
        axes[1, index].set_title(
            f"Attention rollout\nEntropy={entropy_normalized:.3f}, Center={center_concentration:.3f}",
            fontsize=9,
        )
        axes[1, index].axis("off")

        individual_path = output_dir / f"{dataset}_{query_id}_attention.png"
        individual_fig, individual_axes = plt.subplots(1, 2, figsize=(9, 4.5))
        individual_axes[0].imshow(pixels)
        individual_axes[0].set_title(f"Original | {dataset.upper()} | {status}")
        individual_axes[0].axis("off")
        individual_axes[1].imshow(overlay_heatmap(pixels, heatmap_resized))
        individual_axes[1].set_title("DINOv2 Attention Rollout")
        individual_axes[1].axis("off")
        individual_fig.tight_layout()
        individual_fig.savefig(individual_path, dpi=220, bbox_inches="tight")
        plt.close(individual_fig)

        records.append({
            "dataset": dataset,
            "query_id": query_id,
            "status": status,
            "top1_correct": int(success),
            "average_precision": result_row["average_precision"],
            "best_similarity": result_row["best_similarity"],
            "predicted_eye_id": result_row["best_gallery_eye_id"],
            "normalized_attention_entropy": entropy_normalized,
            "center_concentration": center_concentration,
            "mask_concentration": fire_mask_concentration,
            "attention_capture_modules": len(attention_names),
            "mask_fire": int(mask_path is not None),
        })

    fig.suptitle("DINOv2-RGB Query Attention: Correct vs Rank-1 Failure", fontsize=16, y=0.98)
    fig.tight_layout()
    panel_path = output_dir / "dinov2_attention_success_failure_panel.png"
    fig.savefig(panel_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    analysis_path = output_dir / "dinov2_attention_statistics.csv"
    with analysis_path.open("w", encoding="utf-8-sig", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    for handle in handles:
        handle.remove()

    print("Captured attention modules:", len(attention_names))
    print("Attention panel:", panel_path)
    print("Attention statistics:", analysis_path)


if __name__ == "__main__":
    main()
