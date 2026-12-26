from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def load_rows(dataset: str, split: str):
    dataset_root = ROOT / dataset
    if dataset == "vistel":
        manifest = dataset_root / "manifest.csv"
        split_col, path_col, id_col = "split", "rel_img_path", "image_id"
    else:
        manifest = dataset_root / "manifest_unique.csv"
        split_col, path_col, id_col = "clean_split", "rel_split_path", "unique_id"
    rows = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r[split_col] == split:
                rows.append((r[id_col], r["eye_id"], dataset_root / r[path_col]))
    rows.sort(key=lambda x: x[0])
    return rows


def load_image(path: Path, size: int = 224) -> torch.Tensor:
    with Image.open(path) as src:
        image = src.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    t = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
    return (t - MEAN[0]) / STD[0]


def extract(model, rows, device, batch_size=16):
    feats = []
    with torch.inference_mode():
        for off in range(0, len(rows), batch_size):
            batch = torch.stack([load_image(r[2]) for r in rows[off:off + batch_size]]).to(device)
            f = model(batch)
            if isinstance(f, (tuple, list)):
                f = f[0]
            if f.ndim > 2:
                f = f.flatten(1)
            feats.append(torch.nn.functional.normalize(f.float(), p=2, dim=1).cpu().numpy())
    return np.concatenate(feats, axis=0)


def metrics_identity(sim, q_eyes, g_eyes):
    """Rank-1 and mAP over identity-level score matrix (rows=query, cols=identity)."""
    order = np.argsort(-sim, axis=1)
    rank1, aps = [], []
    for i in range(len(q_eyes)):
        ranked = order[i]
        rel = g_eyes[ranked] == q_eyes[i]
        pos = np.flatnonzero(rel) + 1
        if pos.size == 0:
            continue
        rank1.append(bool(rel[0]))
        aps.append(float(np.mean(np.arange(1, pos.size + 1) / pos)))
    return float(np.mean(rank1)), float(np.mean(aps))


def metrics_image(sim, q_eyes, g_eyes):
    order = np.argsort(-sim, axis=1)
    rank1, aps = [], []
    for i in range(len(q_eyes)):
        ranked = order[i]
        rel = g_eyes[ranked] == q_eyes[i]
        pos = np.flatnonzero(rel) + 1
        rank1.append(bool(rel[0]))
        aps.append(float(np.mean(np.arange(1, pos.size + 1) / pos)))
    return float(np.mean(rank1)), float(np.mean(aps))


def prototype_features(feats, g_eyes):
    eyes = sorted(set(g_eyes))
    protos = []
    for eye in eyes:
        idx = [i for i, e in enumerate(g_eyes) if e == eye]
        p = feats[idx].mean(axis=0)
        p = p / (np.linalg.norm(p) + 1e-12)
        protos.append(p)
    return np.stack(protos), np.asarray(eyes)


def mean_sim_identity(feats_q, feats_g, g_eyes):
    eyes = sorted(set(g_eyes))
    sims = []
    for eye in eyes:
        idx = [i for i, e in enumerate(g_eyes) if e == eye]
        sims.append((feats_q @ feats_g[idx].T).mean(axis=1))
    return np.stack(sims, axis=1), np.asarray(eyes)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import timm

    print("device:", device)
    dataset = "fire"
    q_rows = load_rows(dataset, "query")
    g_rows = load_rows(dataset, "gallery")
    q_eyes = np.asarray([r[1] for r in q_rows])
    g_eyes = np.asarray([r[1] for r in g_rows])

    frozen = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True)
    frozen = frozen.to(device).eval()

    qf = extract(frozen, q_rows, device)
    gf = extract(frozen, g_rows, device)
    sim = qf @ gf.T
    print(f"FROZEN image-level: rank1={metrics_image(sim, q_eyes, g_eyes)}")
    protos, proto_eyes = prototype_features(gf, g_eyes)
    ps = qf @ protos.T
    print(f"FROZEN proto-mean:   rank1/map={metrics_identity(ps, q_eyes, proto_eyes)}")
    ms, meyes = mean_sim_identity(qf, gf, g_eyes)
    print(f"FROZEN mean-sim:     rank1/map={metrics_identity(ms, q_eyes, meyes)}")

    # gallery-size bias: error rate by gallery size of true eye
    from collections import Counter
    size = Counter(g_eyes)
    wrong_by_size = Counter()
    total_by_size = Counter()
    for i, qe in enumerate(q_eyes):
        top = g_eyes[np.argsort(-sim[i])[0]]
        s = size[qe]
        total_by_size[s] += 1
        if top != qe:
            wrong_by_size[s] += 1
    print("error rate by true-eye gallery size:")
    for s in sorted(total_by_size):
        print(f"  size={s}: wrong {wrong_by_size[s]}/{total_by_size[s]}")

    # hubness: how often each gallery eye wins
    winners = Counter(g_eyes[np.argsort(-sim, axis=1)[:, 0]])
    print("top winning gallery eyes:", [(k, v, size[k]) for k, v in winners.most_common(12)])

    # transductive column-mean hubness correction
    centered = sim - sim.mean(axis=0, keepdims=True)
    print("FROZEN col-centered image-level:", metrics_image(centered, q_eyes, g_eyes))

    # gallery leave-one-out for a more stable estimate (81 queries)
    gaze_sim = gf @ gf.T
    np.fill_diagonal(gaze_sim, -np.inf)
    print("FROZEN gallery LOO image-level:", metrics_image(gaze_sim, g_eyes, g_eyes))

    del frozen
    torch.cuda.empty_cache()

    ckpts = sorted((ROOT / "模块二").glob("module2_results_finetune_fire_*/checkpoints/*.pt"))
    for ck in ckpts:
        if "smoke" in str(ck) or "improved" in str(ck):
            continue
        model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, dynamic_img_size=True)
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(obj["model"])
        model = model.to(device).eval()
        qf2 = extract(model, q_rows, device)
        gf2 = extract(model, g_rows, device)
        sim2 = qf2 @ gf2.T
        r1, m = metrics_image(sim2, q_eyes, g_eyes)
        p2, pe = prototype_features(gf2, g_eyes)
        r1p, mp = metrics_identity(qf2 @ p2.T, q_eyes, pe)
        m2, me = mean_sim_identity(qf2, gf2, g_eyes)
        r1m, mm = metrics_identity(m2, q_eyes, me)
        print(f"FINETUNED {ck.parent.parent.name}: image={r1:.4f}/{m:.4f} proto={r1p:.4f}/{mp:.4f} meansim={r1m:.4f}/{mm:.4f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
