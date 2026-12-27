"""Build report figures for Module 4 from the final saved configuration.

Run from the workspace root:
    .venv/Scripts/python.exe 模块四/module4_report_figures.py
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from module4_structure_core import (
    build_graph,
    fire_probability,
    prune_spurs,
    skeleton_from_probability,
    vistel_probability,
)
from module4_structural_improved import (
    Config,
    VISTEL_ROOT,
    _manifest,
    _record_path,
    _vessel_path,
    encode_record,
    select_keypoints,
)
from module4_generic_keypoint_baseline import generic_features

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
CFG = Config()
STACK_CSV = HERE / "module4_results_stack" / "summary_stack.csv"
STAGE_LABELS = ["S0", "S1\n+front-end", "S2\n+Sato", "S3\n+thr 0.7", "S4\n+RANSAC", "S5\n+no prune"]


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows, **conditions):
    for row in rows:
        if all(str(row.get(key, "")) == str(value) for key, value in conditions.items()):
            return row
    raise KeyError(conditions)


def load_stack():
    rows = read_csv(STACK_CSV)
    return {
        "rank1": np.asarray([float(row["rank1"]) for row in rows]),
        "rank5": np.asarray([float(row["rank5"]) for row in rows]),
        "map": np.asarray([float(row["map"]) for row in rows]),
        "keypoints": np.asarray([float(row["mean_query_keypoints"]) for row in rows]),
        "components": [row["added_component"] for row in rows],
    }


def load_case(dataset: str, record_id: str):
    records = [r for r in _manifest(dataset) if (r.get("unique_id") or r.get("image_id")) == record_id]
    if not records:
        raise KeyError(f"{dataset}:{record_id}")
    record = records[0]
    if dataset == "fire":
        probability, fov = fire_probability(_record_path(dataset, record), CFG.size, CFG.fire_mode)
        factor = CFG.fire_threshold_factor
    else:
        probability, fov = vistel_probability(_vessel_path(dataset, record), CFG.size)
        factor = CFG.vistel_threshold_factor
    skeleton, _binary, _threshold = skeleton_from_probability(
        probability, fov, threshold_factor=factor, min_object_size=CFG.min_object_size
    )
    skeleton = prune_spurs(
        skeleton, minimum_length=CFG.prune_length, max_iterations=CFG.prune_iterations
    )
    graph = build_graph(skeleton)
    selected = select_keypoints(graph, probability, CFG.keypoint_limit, CFG.keypoint_nms)
    points = np.asarray(
        [[y, x, degree] for _salience, _node, y, x, degree, _total in selected],
        dtype=np.float32,
    ).reshape(-1, 3)
    image = Image.open(_record_path(dataset, record)).convert("RGB").resize(
        (CFG.size, CFG.size), Image.Resampling.BILINEAR
    )
    entry = encode_record((dataset, record, CFG))
    return {
        "record": record,
        "image": np.asarray(image),
        "probability": probability,
        "skeleton": skeleton,
        "graph": graph,
        "points": points,
        "entry": entry,
        "raw_record": record,
    }


def ransac_details(query: dict, gallery: dict, cfg: Config):
    """Two-point similarity RANSAC returning score, inlier pairs and transform."""
    query_points, gallery_points = query["points"], gallery["points"]
    if query_points.shape[0] < 3 or gallery_points.shape[0] < 3:
        return 0.0, [], None
    similarity = query["descriptors"] @ gallery["descriptors"].T
    top_q = min(2, similarity.shape[1])
    candidates = {}
    for qi in range(similarity.shape[0]):
        for gi in np.argsort(similarity[qi])[-top_q:][::-1]:
            if similarity[qi, gi] >= 0.35:
                candidates[(qi, int(gi))] = float(similarity[qi, gi])
    top_g = min(2, similarity.shape[0])
    for gi in range(similarity.shape[1]):
        for qi in np.argsort(similarity[:, gi])[-top_g:][::-1]:
            if similarity[qi, gi] >= 0.35:
                candidates[(int(qi), gi)] = float(similarity[qi, gi])
    correspondences = sorted(candidates.items(), key=lambda item: item[1], reverse=True)[:cfg.max_correspondences]
    if len(correspondences) < 3:
        return 0.0, [], None
    q_index = np.asarray([item[0][0] for item in correspondences], dtype=np.int32)
    g_index = np.asarray([item[0][1] for item in correspondences], dtype=np.int32)
    weights = np.asarray([item[1] for item in correspondences], dtype=np.float64)
    qc = query_points[q_index, 1] + 1j * query_points[q_index, 0]
    gc = gallery_points[g_index, 1] + 1j * gallery_points[g_index, 0]
    pair_i, pair_j = np.triu_indices(len(correspondences), k=1)
    valid = (q_index[pair_i] != q_index[pair_j]) & (g_index[pair_i] != g_index[pair_j])
    pair_i, pair_j = pair_i[valid], pair_j[valid]
    vq, vg = qc[pair_j] - qc[pair_i], gc[pair_j] - gc[pair_i]
    usable = np.abs(vq) >= 6.0
    pair_i, pair_j, vq, vg = pair_i[usable], pair_j[usable], vq[usable], vg[usable]
    ratio = vg / vq
    usable = (np.abs(ratio) >= cfg.ransac_scale_min) & (np.abs(ratio) <= cfg.ransac_scale_max)
    ratio = ratio[usable]
    pair_i = pair_i[usable]
    if len(ratio) == 0:
        return 0.0, [], None
    translation = gc[pair_i] - ratio * qc[pair_i]
    residual = np.abs(ratio[:, None] * qc[None, :] + translation[:, None] - gc[None, :])
    mask = residual < cfg.ransac_tolerance
    counts = mask.sum(axis=1)
    weights_in = (mask * weights[None, :]).sum(axis=1)
    best = int(np.lexsort((weights_in, counts))[-1])
    inliers = mask[best]
    count = int(counts[best])
    if count < 2:
        return 0.0, [], None
    q_in = query_points[q_index[inliers]][:, :2]
    g_in = gallery_points[g_index[inliers]][:, :2]
    x, y, u, v = q_in[:, 1], q_in[:, 0], g_in[:, 1], g_in[:, 0]
    design = np.zeros((2 * count, 4))
    target = np.zeros(2 * count)
    design[0::2, 0], design[0::2, 1], design[0::2, 2] = x, -y, 1.0
    design[1::2, 0], design[1::2, 1], design[1::2, 3] = y, x, 1.0
    target[0::2], target[1::2] = u, v
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    a = complex(solution[0], solution[1])
    b = complex(solution[2], solution[3])
    residual = np.abs(a * qc + b - gc)
    refined = residual < cfg.ransac_tolerance
    pairs = [(int(q_index[k]), int(g_index[k])) for k in np.flatnonzero(refined)]
    count = len(pairs)
    if count < 2:
        return 0.0, pairs, (a, b)
    score = float(count + 0.25 * weights[refined].mean() + 0.05 * weights[refined].sum() / max(len(query_points), 1))
    return score, pairs, (a, b)


def normalise_probability(probability):
    upper = np.percentile(probability, 99.7) + 1e-9
    return np.clip(probability / upper, 0.0, 1.0)


def show_detection(ax, data, title, keypoints=True):
    image = data["image"]
    ax.imshow(image)
    if keypoints:
        ys, xs = np.nonzero(data["skeleton"])
        ax.scatter(xs, ys, s=0.35, c="#39d353", linewidths=0)
        points = data["points"]
        if len(points):
            ax.scatter(points[:, 1], points[:, 0], s=11, facecolors="none", edgecolors="#ff3b30", linewidths=0.8)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def figure_pipeline():
    cases = [
        ("FIRE: fire_eye_00_img0 (clean)", load_case("fire", "fire_eye_00_img0")),
        ("FIRE: fire_eye_24_img0 (low contrast)", load_case("fire", "fire_eye_24_img0")),
        ("VISTEL: vistel0_left_0 (provided map)", load_case("vistel", "vistel0_left_0")),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15.0, 11.0))
    for row, (label, data) in enumerate(cases):
        axes[row, 0].imshow(data["image"])
        axes[row, 0].set_title(label, fontsize=10)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(normalise_probability(data["probability"]), cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"vessel probability (t={data['entry']['stats']['threshold']:.2f})", fontsize=9)
        axes[row, 1].axis("off")
        axes[row, 2].imshow(data["skeleton"], cmap="gray")
        axes[row, 2].set_title("skeleton (final prune=0)", fontsize=9)
        axes[row, 2].axis("off")
        axes[row, 3].imshow(data["image"])
        ys, xs = np.nonzero(data["skeleton"])
        axes[row, 3].scatter(xs, ys, s=0.3, c="#39d353", linewidths=0)
        points = data["points"]
        if len(points):
            axes[row, 3].scatter(points[:, 1], points[:, 0], s=15, facecolors="none", edgecolors="#ff3b30", linewidths=0.9)
        axes[row, 3].set_title(f"keypoints: {len(points)} (skeleton + NMS)", fontsize=9)
        axes[row, 3].axis("off")
    fig.suptitle("Module 4: anatomical keypoint pipeline on FIRE and VISTEL", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(HERE / "fig_module4_pipeline.png", dpi=180)
    plt.close(fig)


def figure_matches():
    rows = [
        ("FIRE true pair (correct rank 1)", "fire", "fire_eye_00_img0", "fire_eye_00_img1", "T"),
        ("VISTEL true pair (correct rank 1)", "vistel", "vistel0_left_0", "vistel0_left_1", "T"),
        ("FIRE failed query: predicted wrong gallery (rank 1)", "fire", "fire_eye_24_img0", "fire_eye_01_img1", "F"),
        ("FIRE failed query: true gallery (rank 5)", "fire", "fire_eye_24_img0", "fire_eye_24_img1", "T"),
    ]
    fig, axes = plt.subplots(len(rows), 1, figsize=(13.0, 18.0))
    for ax, (label, dataset, qid, gid, flag) in zip(axes, rows):
        query = load_case(dataset, qid)
        gallery = load_case(dataset, gid)
        score, pairs, transform = ransac_details(query["entry"], gallery["entry"], CFG)
        width = query["image"].shape[1]
        canvas = np.concatenate([query["image"], gallery["image"]], axis=1)
        ax.imshow(canvas)
        for qi, gi in pairs:
            qy, qx = query["points"][qi][:2]
            gy, gx = gallery["points"][gi][:2]
            ax.plot([qx, gx + width], [qy, gy], color="#00e5ff", linewidth=0.9, alpha=0.85)
            ax.scatter([qx, gx + width], [qy, gy], s=14, facecolors="none", edgecolors="#ff3b30", linewidths=0.8)
        ax.axvline(width, color="white", linewidth=0.7, alpha=0.6)
        ax.set_title(f"{label}  |  score={score:.2f}, inliers={len(pairs)}", fontsize=11,
                     color=("#d62728" if flag == "F" else "#1a7f37"))
        ax.axis("off")
    fig.suptitle("Illustrative two-point similarity RANSAC matches (cyan = inlier correspondence)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(HERE / "fig_module4_matches.png", dpi=170)
    plt.close(fig)


def figure_summary():
    methods = ["Module 4\nold baseline", "Generic SIFT\n(cap 400)", "Generic SIFT\n(cap 80)", "Module 4\nimproved (final)", "Module 2 deep\n(best ablation)"]
    baseline = read_csv(HERE / "module4_results_baseline" / "summary.csv")
    generic = read_csv(HERE / "module4_results_generic" / "summary_generic.csv")
    generic80 = read_csv(HERE / "module4_results_generic_k80" / "summary_generic.csv")
    final = read_csv(HERE / "module4_results_final" / "summary_sweep.csv")
    module2 = read_csv(HERE.parent / "模块二" / "module2_results_path_ablation" / "path_summary.csv")
    rows = [
        (pick(baseline, dataset="fire"), pick(baseline, dataset="vistel")),
        (pick(generic, dataset="fire"), pick(generic, dataset="vistel")),
        (pick(generic80, dataset="fire"), pick(generic80, dataset="vistel")),
        (pick(final, dataset="fire"), pick(final, dataset="vistel")),
        (
            pick(module2, dataset="fire", model="resnet50", input="od_roi", postproc="drop5"),
            pick(module2, dataset="vistel", model="resnet50", input="clahe_od_roi", postproc="drop5"),
        ),
    ]
    fire_r1 = [float(row[0]["rank1"]) for row in rows]
    vistel_r1 = [float(row[1]["rank1"]) for row in rows]
    x = np.arange(len(methods))
    width = 0.36
    stack = load_stack()
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    axes[0].bar(x - width / 2, fire_r1, width, label="FIRE", color="#d62728")
    axes[0].bar(x + width / 2, vistel_r1, width, label="VISTEL", color="#1f77b4")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, fontsize=9)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Recall@1")
    axes[0].set_title("Retrieval Recall@1 by route")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()
    for i, value in enumerate(fire_r1):
        axes[0].text(i - width / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    for i, value in enumerate(vistel_r1):
        axes[0].text(i + width / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)

    x2 = np.arange(len(STAGE_LABELS))
    axes[1].plot(x2, stack["rank1"], marker="o", color="#1f77b4", linewidth=2.0)
    for i, value in enumerate(stack["rank1"]):
        axes[1].text(i, max(0.11, value + 0.045), f"{value:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(STAGE_LABELS, fontsize=8)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("FIRE R@1: positive cumulative stack")
    axes[1].set_ylabel("Recall@1")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Module 4: route comparison and positive cumulative ablation", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE / "fig_module4_summary.png", dpi=170)
    plt.close(fig)


def figure_ablation():
    stack = load_stack()
    x = np.arange(len(STAGE_LABELS))
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))

    for name, values, color in [
        ("R@1", stack["rank1"], "#1f77b4"),
        ("R@5", stack["rank5"], "#ff7f0e"),
        ("mAP", stack["map"], "#2ca02c"),
    ]:
        axes[0].plot(x, values, marker="o", linewidth=1.9, label=name, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(STAGE_LABELS, fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Cumulative FIRE metrics (add one component per step)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")

    previous = 0.0
    for i, value in enumerate(stack["rank1"]):
        gain = value - previous
        bottom = previous
        color = "#2ca02c" if gain >= 0 else "#d62728"
        axes[1].bar(i, gain, bottom=bottom, width=0.62, color=color, alpha=0.85)
        label = f"{value:.3f}" if i == 0 else f"+{gain:.3f}"
        y_text = max(bottom, value) + 0.02
        axes[1].text(i, y_text, label, ha="center", fontsize=8)
        previous = value
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(STAGE_LABELS, fontsize=8)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Cumulative R@1 (bar top = current, not a gain)")
    axes[1].set_title("R@1 gains from positive stacking")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("FIRE positive cumulative ablation: old baseline to final route", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE / "fig_module4_ablation.png", dpi=170)
    plt.close(fig)


def figure_generic_contrast():
    rows = [
        ("FIRE fire_eye_00_img0", "fire", "fire_eye_00_img0"),
        ("VISTEL vistel0_left_0", "vistel", "vistel0_left_0"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 11.0))
    for row, (label, dataset, record_id) in enumerate(rows):
        data = load_case(dataset, record_id)
        generic = generic_features(dataset, data["raw_record"])
        axes[row, 0].imshow(data["image"])
        axes[row, 0].scatter(generic["points"][:, 1], generic["points"][:, 0],
                             s=7, facecolors="none", edgecolors="#ff9f1c", linewidths=0.6)
        axes[row, 0].set_title(f"{label} | generic SIFT: {len(generic['points'])} points", fontsize=10)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(data["image"])
        ys, xs = np.nonzero(data["skeleton"])
        axes[row, 1].scatter(xs, ys, s=0.4, c="#39d353", linewidths=0)
        points = data["points"]
        axes[row, 1].scatter(points[:, 1], points[:, 0], s=18,
                             facecolors="none", edgecolors="#ff3b30", linewidths=1.0)
        axes[row, 1].set_title(f"{label} | structural: {len(points)} branch points", fontsize=10)
        axes[row, 1].axis("off")
    fig.suptitle("Generic automatic keypoints vs. anatomical branch points", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(HERE / "fig_module4_generic_vs_structural.png", dpi=170)
    plt.close(fig)


def figure_factorial():
    rows = read_csv(HERE / "module4_results_factorial" / "summary_sweep.csv")
    cells = {
        "h_p12": pick(rows, label="fact_h_p12"),
        "r_p12": pick(rows, label="fact_r_p12"),
        "h_p0": pick(rows, label="fact_h_p0"),
        "r_p0": pick(rows, label="fact_r_p0"),
    }
    metrics = [("rank1", "R@1"), ("rank5", "R@5"), ("map", "mAP")]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0))
    for ax, (key, label) in zip(axes, metrics):
        x = np.asarray([0.0, 1.0])
        for prune_key, style, color, label_line, label_offset, align in [
            ("p12", "-o", "#4c78a8", "prune 12", (-10, 6), "right"),
            ("p0", "--s", "#f58518", "prune 0", (10, -12), "left"),
        ]:
            values = [float(cells[f"h_{prune_key}"][key]), float(cells[f"r_{prune_key}"][key])]
            ax.plot(x, values, style, color=color, linewidth=1.8, label=label_line)
            for xi, value in zip(x, values):
                ax.annotate(f"{value:.3f}", (xi, value), textcoords="offset points",
                            xytext=label_offset, ha=align, fontsize=8, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(["Hungarian", "RANSAC"])
        ax.set_ylim(0.80, 1.05)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("FIRE factorial ablation: matcher × pruning (final front-end)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(HERE / "fig_module4_factorial.png", dpi=170)
    plt.close(fig)


def figure_threshold():
    rows = read_csv(HERE / "module4_results_final" / "score_threshold_stats.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for ax, dataset, chosen in zip(axes, ["fire", "vistel"], [7.0, 19.0]):
        data = [row for row in rows if row["dataset"] == dataset]
        thresholds = [float(row["threshold"]) for row in data]
        coverage = [float(row["coverage"]) for row in data]
        accuracy = [float(row["accepted_accuracy"]) for row in data]
        ax.plot(thresholds, coverage, "-o", color="#4c78a8", linewidth=1.8, label="coverage")
        ax.plot(thresholds, accuracy, "--s", color="#e45756", linewidth=1.5, label="accepted accuracy")
        ax.axvline(chosen, color="#54a24b", linestyle=":", linewidth=1.3)
        ax.annotate(f"t={chosen:g}", (chosen, 0.90), xytext=(5, 0), textcoords="offset points",
                    color="#54a24b", fontsize=9)
        ax.set_title(dataset.upper())
        ax.set_xlabel("top-1 score threshold")
        ax.set_ylim(0.45, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fraction")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Post-hoc score threshold: coverage vs accepted-answer accuracy", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(HERE / "fig_module4_threshold.png", dpi=170)
    plt.close(fig)


def main():
    figure_pipeline()
    figure_matches()
    figure_generic_contrast()
    figure_summary()
    figure_ablation()
    figure_factorial()
    figure_threshold()
    for name in [
        "fig_module4_pipeline.png",
        "fig_module4_matches.png",
        "fig_module4_generic_vs_structural.png",
        "fig_module4_summary.png",
        "fig_module4_ablation.png",
        "fig_module4_factorial.png",
        "fig_module4_threshold.png",
    ]:
        print("wrote", HERE / name)


if __name__ == "__main__":
    main()
