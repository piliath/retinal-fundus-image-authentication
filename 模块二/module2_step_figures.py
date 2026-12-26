"""Qualitative 'problem image' / 'before-after' figures for the module-2 path.

Produces:
  step1_clahe_problem.png
  step1_clahe_before_after.png
  step2_roi_problem.png
  step2_roi_before_after.png
  step3_drop_problem.png
  step3_drop_before_after.png
  step_stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from module2_mask_preprocess import ImageBank, l2_normalize, load_records
from module2_path_ablation import load_embeddings, postprocess_drop_k


def fov_mask(size: int) -> np.ndarray:
    yy, xx = np.ogrid[:size, :size]
    return ((xx - (size - 1) / 2.0) ** 2 + (yy - (size - 1) / 2.0) ** 2) <= (0.47 * size) ** 2


def hist_entropy(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    values = gray[mask] if mask is not None else gray
    hist, _ = np.histogram(values, bins=256, range=(0, 255))
    prob = hist.astype(np.float64) / max(hist.sum(), 1)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def contrast_range(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    values = gray[mask] if mask is not None else gray
    lo, hi = np.percentile(values, [5, 95])
    return float((hi - lo) / 255.0)


def load_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--path-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_path_ablation")
    parser.add_argument("--mask-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_mask_preprocess")
    args = parser.parse_args()
    fig_dir = args.path_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    records_by_ds = {}
    banks = {}
    for dataset in ["fire", "vistel"]:
        recs = load_records(args.data_root, dataset, args.mask_dir / "fire_od_auto.json")
        records_by_ds[dataset] = recs
        banks[dataset] = ImageBank(args.data_root, dataset, 1024)

    # ------------------------------------------------------------------
    # Step 1: CLAHE
    # ------------------------------------------------------------------
    selected = {}
    for dataset in ["fire", "vistel"]:
        queries = [r for r in records_by_ds[dataset] if r.split == "query"]
        bank = banks[dataset]
        values = []
        for r in queries:
            g = bank.image(r)[..., 1].astype(np.float32)
            mask = fov_mask(g.shape[0])
            c = contrast_range(g, mask)
            values.append((c, r))
        values.sort(key=lambda t: t[0])
        chosen = values[0][1]
        selected[dataset] = chosen
        before_c = []
        after_c = []
        before_e = []
        after_e = []
        for r in queries:
            g = bank.image(r)[..., 1].astype(np.float32)
            e = bank.clahe(r).astype(np.float32)
            mask = fov_mask(g.shape[0])
            before_c.append(contrast_range(g, mask))
            after_c.append(contrast_range(e, mask))
            before_e.append(hist_entropy(g, mask))
            after_e.append(hist_entropy(e, mask))
        stats.setdefault("clahe", {})[dataset] = {
            "example": chosen.image_id,
            "example_contrast_before": float(values[0][0]),
            "mean_contrast_before": float(np.mean(before_c)),
            "mean_contrast_after": float(np.mean(after_c)),
            "mean_entropy_before": float(np.mean(before_e)),
            "mean_entropy_after": float(np.mean(after_e)),
        }

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for row, dataset in enumerate(["fire", "vistel"]):
        bank = banks[dataset]
        r = selected[dataset]
        rgb = bank.image(r)
        g = rgb[..., 1].astype(np.float32)
        mask = fov_mask(g.shape[0])
        lo, hi = np.percentile(g[mask], [5, 95])
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{dataset}: low-contrast example\n{r.image_id} | green p5-p95={contrast_range(g, mask):.3f}")
        axes[row, 0].axis("off")
        axes[row, 1].hist(g[mask], bins=64, color="#888888", density=True)
        axes[row, 1].axvline(lo, color="red", ls="--")
        axes[row, 1].axvline(hi, color="red", ls="--")
        axes[row, 1].set_title(f"green histogram before CLAHE\np5={lo:.1f}, p95={hi:.1f}")
        axes[row, 1].set_xlabel("pixel intensity")
    fig.suptitle("Step 1 CLAHE - problem: low contrast / narrow green dynamic range", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "step1_clahe_problem.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for row, dataset in enumerate(["fire", "vistel"]):
        bank = banks[dataset]
        r = selected[dataset]
        rgb = bank.image(r)
        green_before = rgb[..., 1].astype(np.float32)
        clahe_after = bank.clahe(r).astype(np.float32)
        mask = fov_mask(green_before.shape[0])
        rgb_display = bank.prepare(r, "rgb", "none", 512)[0]
        clahe_display = bank.prepare(r, "green_clahe", "none", 512)[0]
        axes[row, 0].imshow(rgb_display)
        axes[row, 0].set_title(f"{dataset}: original RGB\n{r.image_id}")
        axes[row, 1].imshow(green_before, cmap="gray")
        axes[row, 1].set_title(f"green channel before\ncontrast={contrast_range(green_before, mask):.3f} entropy={hist_entropy(green_before, mask):.2f}")
        axes[row, 2].imshow(clahe_display)
        axes[row, 2].set_title(f"green CLAHE after\ncontrast={contrast_range(clahe_after, mask):.3f} entropy={hist_entropy(clahe_after, mask):.2f}")
        axes[row, 3].hist(green_before[mask], bins=64, density=True, alpha=0.5, label="before", color="#555555")
        axes[row, 3].hist(clahe_after[mask], bins=64, density=True, alpha=0.5, label="CLAHE", color="#e45756")
        axes[row, 3].legend(fontsize=8)
        axes[row, 3].set_title("green histogram before / after")
        for ax in axes[row, :3]:
            ax.axis("off")
    fig.suptitle("Step 1 CLAHE - before / after on the same image", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "step1_clahe_before_after.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Step 2: ROI
    # ------------------------------------------------------------------
    roi_selected = {}
    for dataset in ["fire", "vistel"]:
        queries = [r for r in records_by_ds[dataset] if r.split == "query"]
        # Avoid FIRE auto-OD outliers: take a visible edge OD with moderate offset.
        if dataset == "fire":
            chosen = next(r for r in queries if r.image_id == "fire_eye_13_img0")
        else:
            chosen = max(queries, key=lambda r: np.hypot(r.od_center[0] - 0.5, r.od_center[1] - 0.5))
        roi_selected[dataset] = chosen
        stats.setdefault("roi", {})[dataset] = {
            "example": chosen.image_id,
            "od_center": [float(chosen.od_center[0]), float(chosen.od_center[1])],
            "offset_from_center": float(np.hypot(chosen.od_center[0] - 0.5, chosen.od_center[1] - 0.5)),
            "roi_area_fraction": 0.09,
        }

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, dataset in zip(axes, ["fire", "vistel"]):
        bank = banks[dataset]
        r = roi_selected[dataset]
        rgb_display = bank.prepare(r, "rgb", "none", 512)[0]
        bbox = bank.od_display_bbox(r, "rgb", 512)
        ax.imshow(rgb_display)
        x0, y0, side = bank._crop_rect(r)
        ax.add_patch(Rectangle((x0 * 512, y0 * 512), side * 512, side * 512,
                               fill=False, edgecolor="cyan", linewidth=2, label="ROI crop box (9% area)"))
        ax.add_patch(Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1],
                               fill=False, edgecolor="yellow", linewidth=1.2, ls="--", label="OD region"))
        ax.set_title(f"{dataset}: OD near edge / small relative area\n{r.image_id} | offset={np.hypot(r.od_center[0]-0.5, r.od_center[1]-0.5):.2f}")
        ax.legend(fontsize=7, loc="lower right")
        ax.axis("off")
    fig.suptitle("Step 2 OD ROI - problem: optic disc occupies a small, off-center part of the full image", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_dir / "step2_roi_problem.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row, dataset in enumerate(["fire", "vistel"]):
        bank = banks[dataset]
        r = roi_selected[dataset]
        full = bank.prepare(r, "green_clahe", "none", 512)[0]
        crop = bank.prepare(r, "clahe_od_roi", "none", 512)[0]
        x0, y0, side = bank._crop_rect(r)
        axes[row, 0].imshow(full)
        axes[row, 0].add_patch(Rectangle((x0 * 512, y0 * 512), side * 512, side * 512,
                                         fill=False, edgecolor="cyan", linewidth=2))
        axes[row, 0].set_title(f"{dataset}: before ROI (green CLAHE)\nROI covers only 9% of pixels")
        axes[row, 1].imshow(crop)
        axes[row, 1].set_title(f"{dataset}: after ROI crop (green CLAHE)\nROI fills 100% of input")
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle("Step 2 OD ROI - before / after", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "step2_roi_before_after.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Step 3: drop-5 PCA
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, dataset in enumerate(["fire", "vistel"]):
        for col, model in enumerate(["resnet50", "dinov2"]):
            data = load_embeddings(args.path_dir / "embeddings", dataset, model, "clahe_od_roi")
            q = data["query"]; g = data["gallery"]
            qe = data["query_eyes"]; ge = data["gallery_eyes"]
            q0, g0 = l2_normalize(q), l2_normalize(g)
            q5, g5 = postprocess_drop_k(q, g, 5)
            sim0 = q0 @ g0.T
            sim5 = q5 @ g5.T
            neg = qe[:, None] != ge[None, :]
            n0 = sim0[neg]
            n5 = sim5[neg]
            ax = axes[row, col]
            ax.hist(n0, bins=60, density=True, alpha=0.5, color="#4c78a8", label=f"raw mean={n0.mean():.3f}")
            ax.hist(n5, bins=60, density=True, alpha=0.5, color="#f58518", label=f"drop5 mean={n5.mean():.3f}")
            ax.axvline(n0.mean(), color="#4c78a8", ls="--", lw=1)
            ax.axvline(n5.mean(), color="#f58518", ls="--", lw=1)
            ax.set_title(f"{dataset.upper()} / {model}")
            ax.set_xlabel("cosine similarity (different-eye pairs)")
            ax.set_ylabel("density")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
            stats.setdefault("drop_negative_sim", {}).setdefault(dataset, {})[model] = {
                "mean_before_raw": float(n0.mean()), "mean_after_drop5": float(n5.mean()),
            }
    fig.suptitle("Step 3 drop-5 PCA - problem: raw features share a common direction; different-eye cosine is high", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "step3_drop_problem.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Retrieval example: pick a query that flips wrong -> right after drop5.
    fig, axes = plt.subplots(4, 7, figsize=(16, 11))
    record_maps = {}
    for dataset in ["fire", "vistel"]:
        for r in records_by_ds[dataset]:
            record_maps[(dataset, r.image_id)] = r
    for row, (dataset, model) in enumerate([("fire", "resnet50"), ("fire", "dinov2"), ("vistel", "resnet50"), ("vistel", "dinov2")]):
        data = load_embeddings(args.path_dir / "embeddings", dataset, model, "clahe_od_roi")
        q = data["query"]; g = data["gallery"]
        qe = data["query_eyes"]; ge = data["gallery_eyes"]
        qids = [str(x) for x in data["query_ids"]]
        gids = [str(x) for x in data["gallery_ids"]]
        q0, g0 = l2_normalize(q), l2_normalize(g)
        q5, g5 = postprocess_drop_k(q, g, 5)
        sim0 = q0 @ g0.T
        sim5 = q5 @ g5.T
        chosen = None
        for i, qid in enumerate(qids):
            rel = ge == qe[i]
            order0 = np.argsort(-sim0[i], kind="stable")
            order5 = np.argsort(-sim5[i], kind="stable")
            if not rel[order0[0]] and rel[order5[0]]:
                chosen = i
                break
        if chosen is None:
            chosen = 0
        i = chosen
        query_record = record_maps[(dataset, qids[i])]
        query_img = load_image(query_record.path, 200)
        axes[row, 0].imshow(query_img)
        axes[row, 0].set_title(f"{dataset}/{model}\nquery {qids[i]}", fontsize=8)
        axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])
        for group, (label, sim, qfeat, gfeat, order) in enumerate([
            ("before", sim0, q0, g0, np.argsort(-sim0[i], kind="stable")),
            ("after", sim5, q5, g5, np.argsort(-sim5[i], kind="stable")),
        ]):
            for j in range(3):
                idx = int(order[j])
                gi = gids[idx]
                rec = record_maps[(dataset, gi)]
                img = load_image(rec.path, 200)
                col = 1 + group * 3 + j
                ax = axes[row, col]
                ax.imshow(img)
                correct = ge[idx] == qe[i]
                color = "lime" if correct else "red"
                for spine in ax.spines.values():
                    spine.set_color(color); spine.set_linewidth(2.5)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{group} top{j+1} {gi}\nsim={sim[i, idx]:.3f}", fontsize=7, color=color if correct else "red")
                if row == 0:
                    group_title = "BEFORE (raw) top-3" if group == 0 else "AFTER (drop5) top-3"
                    ax.text(0.5, 1.30, group_title, transform=ax.transAxes, ha="center", fontsize=9, fontweight="bold")
    fig.suptitle("Step 3 drop-5 PCA - example: raw wrong top-1 -> drop5 correct top-1", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(fig_dir / "step3_drop_before_after.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    (args.path_dir / "step_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[figures] written to {fig_dir}")


if __name__ == "__main__":
    main()
