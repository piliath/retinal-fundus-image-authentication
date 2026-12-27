"""
Module 5 - Experiment 3: Two-Stage Engineering Cascade
Stage 1 (Coarse Recall): Pretrained ResNet50 (Green+CLAHE + Gallery-only PCA drop5 -> 0 leakage!)
Stage 2 (Fine Verify):   SuperRetina V3 (Mutual + RANSAC Homography) evaluated ONLY on Stage-1 Top-K!

Measures Recall@K, Cascade Top-1, Matching Pair Reduction %, and End-to-End Speedup Ratio
on `data_clean/` (Vistel 40/158 & FIRE CleanSplit 41/81).
"""
import os
import json
import time
import numpy as np
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as T

from clean_loader_m5 import (
    load_clean_vistel, load_clean_fire_split, imread_bgr, evaluate_biometrics, M5_RES_DIR
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def green_clahe_rgb(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    im = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im[:, :, 1])
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


@torch.no_grad()
def extract_resnet_feats(paths: list) -> tuple:
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model = model.to(DEVICE).eval()
    tf = T.Compose([
        T.ToPILImage(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    t0 = time.time()
    feats = []
    bs = 64
    for i in range(0, len(paths), bs):
        imgs = [green_clahe_rgb(imread_bgr(p), 224) for p in paths[i:i+bs]]
        batch = torch.stack([tf(im) for im in imgs]).to(DEVICE)
        out = model(batch).cpu().numpy()
        out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
        feats.append(out)
    dt = time.time() - t0
    return np.vstack(feats).astype(np.float32), dt / len(paths) * 1000.0


def apply_gallery_only_drop_k(q_feats: np.ndarray, g_feats: np.ndarray, k: int = 5):
    """Strictly leakage-free drop-k: fit mean & top-k PCs ONLY on gallery, then transform both!"""
    mu = g_feats.mean(axis=0, keepdims=True)
    gc = g_feats - mu
    qc = q_feats - mu
    _, _, vt = np.linalg.svd(gc, full_matrices=False)
    top_k = vt[:k]
    g_out = gc - (gc @ top_k.T) @ top_k
    q_out = qc - (qc @ top_k.T) @ top_k
    g_out /= (np.linalg.norm(g_out, axis=1, keepdims=True) + 1e-8)
    q_out /= (np.linalg.norm(q_out, axis=1, keepdims=True) + 1e-8)
    return q_out, g_out


def eval_cascade(ds_name: str, ds_obj: dict, sr_scores: np.ndarray, sr_match_total_sec: float, k_list: list):
    q_paths = [q["path"] for q in ds_obj["queries"]]
    g_paths = [g["path"] for g in ds_obj["gallery"]]
    q_ids = [q["eye_id"] for q in ds_obj["queries"]]
    g_ids = [g["eye_id"] for g in ds_obj["gallery"]]
    Q, G = len(q_paths), len(g_paths)

    all_feats, ms_res = extract_resnet_feats(q_paths + g_paths)
    qf_raw, gf_raw = all_feats[:Q], all_feats[Q:]
    qf, gf = apply_gallery_only_drop_k(qf_raw, gf_raw, k=5)

    t0 = time.time()
    coarse_sims = qf @ gf.T
    coarse_search_ms_per_q = (time.time() - t0) / Q * 1000.0

    # Average per-pair SuperRetina matching latency measured in Exp 1
    ms_per_sr_pair = (sr_match_total_sec / (Q * G)) * 1000.0
    full_sr_ms_per_q = G * ms_per_sr_pair

    coarse_top1 = evaluate_biometrics(coarse_sims, ds_obj["queries"], ds_obj["gallery"])["top1"]
    print(f"\n[{ds_name}] Q={Q}, G={G} | Coarse ResNet50(G+CLAHE+drop5) Top-1={coarse_top1*100:.1f}% | "
          f"Full SR match={full_sr_ms_per_q:.1f} ms/query ({ms_per_sr_pair:.2f} ms/pair)", flush=True)

    rows = []
    for K in k_list:
        k_eff = min(K, G)
        recall_hits = 0
        cascade_hits = 0
        for i in range(Q):
            top_k_idx = np.argsort(-coarse_sims[i])[:k_eff]
            if any(g_ids[j] == q_ids[i] for j in top_k_idx):
                recall_hits += 1
            # Stage 2: run SuperRetina ONLY on Top-K candidates!
            best_j = top_k_idx[int(np.argmax(sr_scores[i, top_k_idx]))]
            if g_ids[best_j] == q_ids[i]:
                cascade_hits += 1
        recall_k = recall_hits / Q
        casc_top1 = cascade_hits / Q
        pair_reduction = (1.0 - k_eff / G) * 100.0
        casc_match_ms_q = coarse_search_ms_per_q + k_eff * ms_per_sr_pair
        speedup = full_sr_ms_per_q / max(casc_match_ms_q, 1e-6)
        rows.append({
            "K": k_eff,
            "is_full": (k_eff == G),
            "stage1_recall_at_K": recall_k,
            "cascade_top1": casc_top1,
            "pair_reduction_pct": round(pair_reduction, 1),
            "match_ms_per_query": round(casc_match_ms_q, 2),
            "match_speedup_x": round(speedup, 2),
        })
        tag = "Full" if k_eff == G else f"Top-{k_eff:2d}"
        print(f"  {tag:6s} | Stage1 Recall@K={recall_k*100:5.1f}% | Cascade Top-1={casc_top1*100:5.1f}% | "
              f"Pairs Saved={pair_reduction:5.1f}% | Match={casc_match_ms_q:6.1f} ms/q ({speedup:5.2f}x faster)", flush=True)
    return {
        "Q": Q, "G": G,
        "coarse_only_top1": coarse_top1,
        "coarse_extract_ms_per_img": round(ms_res, 2),
        "sr_ms_per_pair": round(ms_per_sr_pair, 3),
        "full_sr_match_ms_per_query": round(full_sr_ms_per_q, 2),
        "curve": rows,
    }


def run_exp3():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP 3: TWO-STAGE CASCADE (GLOBAL COARSE + SUPERRETINA FINE)", flush=True)
    print("=" * 78, flush=True)
    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    exp1 = json.load(open(os.path.join(M5_RES_DIR, "exp1_ablation.json"), encoding="utf-8"))
    sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))

    v_res = eval_cascade(
        "Vistel (40/158)", vistel,
        sc["sr_v3_homo_vistel"], exp1["sr_v3_homo"]["match_sec"]["Vistel"],
        [1, 3, 5, 10, 15, 20, 30, 158]
    )
    f_res = eval_cascade(
        "FIRE Clean (41/81)", fire_cs,
        sc["sr_v3_homo_fire_cs"], exp1["sr_v3_homo"]["match_sec"]["FIRE_Clean"],
        [1, 3, 5, 10, 15, 20, 30, 81]
    )
    out = {"Vistel": v_res, "FIRE_Clean": f_res}
    out_path = os.path.join(M5_RES_DIR, "exp3_cascade.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp 3 cascade results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp3()
