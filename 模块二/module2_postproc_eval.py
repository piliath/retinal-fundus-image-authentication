"""Evaluate gallery-based post-processing for DINOv2 retrieval (FIRE / VISTEL).

The transform is fit on the *gallery* features only (no query labels):
  center : subtract gallery mean
  zscore : center and divide by gallery per-dimension std
  drop   : center and project out the top-k principal directions
  whiten : center and scale PCA directions by 1/(S+eps)

Both the official test split and a leave-one-gallery-image-out (LOGO) CV split
are reported. Every transform is fit on the gallery used for that evaluation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import timm

from module2_diagnose import extract, load_rows


CONFIGS = [
    ("none", "none", {}),
    ("center", "center", {}),
    ("zscore", "zscore", {}),
    ("drop3", "drop", {"drop": 3}),
    ("drop5", "drop", {"drop": 5}),
    ("whiten0.3", "whiten", {"eps": 0.3}),
    ("whiten0.1", "whiten", {"eps": 0.1}),
]


def l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def fit_apply(ref: np.ndarray, queries: np.ndarray, mode: str, params: dict):
    if mode == "none":
        return l2(queries), l2(ref)
    mu = ref.mean(0)
    if mode == "center":
        return l2(queries - mu), l2(ref - mu)
    if mode == "zscore":
        sd = ref.std(0) + 1e-6
        return l2((queries - mu) / sd), l2((ref - mu) / sd)
    ref0 = ref - mu
    _, S, Vt = np.linalg.svd(ref0, full_matrices=False)
    if mode == "drop":
        basis = Vt[params["drop"]:].T
    else:
        basis = Vt.T / (S + params["eps"])
    return l2((queries - mu) @ basis), l2((ref - mu) @ basis)


def eval_set(query_feats, query_eyes, ref_feats, ref_eyes, mode, params):
    q, r = fit_apply(ref_feats, query_feats, mode, params)
    sim = q @ r.T
    r1, aps = [], []
    for i in range(len(query_eyes)):
        rel_eye = ref_eyes == query_eyes[i]
        order = np.argsort(-sim[i], kind="stable")
        ranked = rel_eye[order]
        pos = np.flatnonzero(ranked) + 1
        if pos.size == 0:
            continue
        r1.append(bool(ranked[0]))
        aps.append(float(np.mean(np.arange(1, pos.size + 1) / pos)))
    return float(np.mean(r1)), float(np.mean(aps))


def logo_eval(query_feats, query_eyes, ref_feats, ref_eyes, mode, params):
    held = [i for i, e in enumerate(ref_eyes) if (ref_eyes == e).sum() >= 2]
    r1s, maps = [], []
    for idx in held:
        keep = np.arange(len(ref_feats)) != idx
        r1, mp = eval_set(
            ref_feats[idx:idx + 1], ref_eyes[idx:idx + 1],
            ref_feats[keep], ref_eyes[keep], mode, params,
        )
        r1s.append(r1)
        maps.append(mp)
    return float(np.mean(r1s)), float(np.mean(maps)), len(held)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gallery-fit post-processing evaluation for DINOv2.")
    parser.add_argument("--datasets", nargs="+", choices=("fire", "vistel"), default=["fire", "vistel"])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "module2_results_postproc")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    rows = []
    for ds in args.datasets:
        query = load_rows(ds, "query")
        gallery = load_rows(ds, "gallery")
        q_eyes = np.asarray([r[1] for r in query])
        g_eyes = np.asarray([r[1] for r in gallery])
        model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True,
        ).to(device).eval()
        qf = extract(model, query, device)
        gf = extract(model, gallery, device)
        del model
        torch.cuda.empty_cache()
        for name, mode, params in CONFIGS:
            test_r1, test_map = eval_set(qf, q_eyes, gf, g_eyes, mode, params)
            logo_r1, logo_map, logo_n = logo_eval(qf, q_eyes, gf, g_eyes, mode, params)
            row = {
                "dataset": ds,
                "postproc": name,
                "test_rank1": round(test_r1, 4),
                "test_map": round(test_map, 4),
                "logo_rank1": round(logo_r1, 4),
                "logo_map": round(logo_map, 4),
                "logo_n": logo_n,
            }
            rows.append(row)
            print(f"{ds:7s} {name:10s} test r1={test_r1:.3f} map={test_map:.3f} | LOGO r1={logo_r1:.3f} map={logo_map:.3f} (n={logo_n})")
    out = args.output_dir / "postproc_eval.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written {out}")


if __name__ == "__main__":
    main()
