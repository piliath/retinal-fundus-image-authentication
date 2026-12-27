"""
Module 5 - Experiment C (v2 Upgrade):
  Unified Two-Stage Cascade Benchmark using Chapter 2's EXACT final Stage-1 embeddings
  (`S7_CLAHE_ROI_drop5`: ResNet50 + Green CLAHE + OD ROI + Gallery-only PCA drop5 ->
   Vistel 95.0% / mAP 91.6%, FIRE 65.9% / mAP 68.9%, matching PPT Slide 30 verbatim!)
  paired with Stage-2 SuperRetina V3 (both official knn=0.90 AND tuned knn=0.80 3.2x faster!).
"""
import os
import sys
import json
import time
import numpy as np
import torch

M5_SRC = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\module5\src"
sys.path.insert(0, M5_SRC)

from clean_loader_m5 import load_clean_vistel, load_clean_fire_split, M5_RES_DIR
from models_m5 import compute_score_matrix

CH2_EMB_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\module2_results_path_ablation\embeddings"


def gallery_pca_dropk_cosine(q_emb, g_emb, k_drop=5):
    """Exact leakage-free Gallery-only centering + SVD drop-k + L2-norm cosine similarity."""
    mu = g_emb.mean(axis=0, keepdims=True)
    gc = g_emb - mu
    qc = q_emb - mu
    if k_drop > 0:
        _, _, vt = np.linalg.svd(gc, full_matrices=False)
        basis = vt[:k_drop]
        gc = gc - (gc @ basis.T) @ basis
        qc = qc - (qc @ basis.T) @ basis
    gn = gc / (np.linalg.norm(gc, axis=1, keepdims=True) + 1e-8)
    qn = qc / (np.linalg.norm(qc, axis=1, keepdims=True) + 1e-8)
    return qn @ gn.T


def eval_stage1_metrics(sim, q_eyes, g_eyes):
    top1_c, top5_c, aps = 0, 0, []
    for i in range(len(q_eyes)):
        order = np.argsort(-sim[i])
        rel = np.array([1 if g_eyes[j] == q_eyes[i] else 0 for j in order])
        if rel[0] == 1:
            top1_c += 1
        if rel[:5].sum() > 0:
            top5_c += 1
        pos = np.where(rel == 1)[0]
        ap = np.mean([(k + 1) / (p + 1) for k, p in enumerate(pos)]) if len(pos) > 0 else 0.0
        aps.append(ap)
    return top1_c / len(q_eyes), top5_c / len(q_eyes), float(np.mean(aps))


def run_exp_c():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP C: UNIFIED CHAPTER-2 STAGE-1 + SUPERRETINA STAGE-2 CASCADE", flush=True)
    print("=" * 78, flush=True)

    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    cached = torch.load(os.path.join(M5_RES_DIR, "m5_extracted_feats.pt"), weights_only=False)
    exp1_sc = np.load(os.path.join(M5_RES_DIR, "exp1_scores.npz"))
    exp1_meta = json.load(open(os.path.join(M5_RES_DIR, "exp1_ablation.json"), encoding="utf-8"))
    exp2_meta = json.load(open(os.path.join(M5_RES_DIR, "exp2_sensitivity_threshold.json"), encoding="utf-8"))

    # Compute tuned knn=0.80 full score matrices once so cascade can evaluate BOTH knn=0.90 & knn=0.80
    v_qids = [q["id"] for q in vistel["queries"]]
    v_gids = [g["id"] for g in vistel["gallery"]]
    f_qids = [q["id"] for q in fire_cs["queries"]]
    f_gids = [g["id"] for g in fire_cs["gallery"]]

    t0 = time.time()
    sv_80 = compute_score_matrix(v_qids, v_gids, cached["v_sr_off"], knn_thresh=0.80, mode="homography", ransac_thr=10.0)
    tv_80 = time.time() - t0
    t0 = time.time()
    sf_80 = compute_score_matrix(f_qids, f_gids, cached["f_sr_off"], knn_thresh=0.80, mode="homography", ransac_thr=10.0)
    tf_80 = time.time() - t0

    # Baseline full-gallery match time per query at official knn=0.90
    sr90_ms_pair_v = (exp1_meta["sr_v3_homo"]["match_sec"]["Vistel"] * 1000.0) / (len(v_qids) * len(v_gids))
    sr90_ms_pair_f = (exp1_meta["sr_v3_homo"]["match_sec"]["FIRE_Clean"] * 1000.0) / (len(f_qids) * len(f_gids))
    sr80_ms_pair_v = (tv_80 * 1000.0) / (len(v_qids) * len(v_gids))
    sr80_ms_pair_f = (tf_80 * 1000.0) / (len(f_qids) * len(f_gids))

    results = {}

    for ds_key, npz_name, ds_obj, mat_90, mat_80, ms90, ms80 in [
        ("Vistel", "vistel_resnet50_clahe_od_roi.npz", vistel, exp1_sc["sr_v3_homo_vistel"], sv_80, sr90_ms_pair_v, sr80_ms_pair_v),
        ("FIRE_Clean", "fire_resnet50_clahe_od_roi.npz", fire_cs, exp1_sc["sr_v3_homo_fire_cs"], sf_80, sr90_ms_pair_f, sr80_ms_pair_f),
    ]:
        emb = np.load(os.path.join(CH2_EMB_DIR, npz_name), allow_pickle=True)
        q_ids_e = list(emb["query_ids"])
        g_ids_e = list(emb["gallery_ids"])
        q_emb = emb["query"]
        g_emb = emb["gallery"]

        # Align ordering strictly with ds_obj["queries"] and ds_obj["gallery"]
        q_map = {qid: i for i, qid in enumerate(q_ids_e)}
        g_map = {gid: i for i, gid in enumerate(g_ids_e)}
        q_ord = [q_map[q["id"]] for q in ds_obj["queries"]]
        g_ord = [g_map[g["id"]] for g in ds_obj["gallery"]]
        q_emb = q_emb[q_ord]
        g_emb = g_emb[g_ord]

        q_eyes = [q["eye_id"] for q in ds_obj["queries"]]
        g_eyes = [g["eye_id"] for g in ds_obj["gallery"]]

        t_s1 = time.time()
        sim = gallery_pca_dropk_cosine(q_emb, g_emb, k_drop=5)
        s1_ms_per_q = (time.time() - t_s1) * 1000.0 / len(q_eyes)

        r1, r5, map_s1 = eval_stage1_metrics(sim, q_eyes, g_eyes)
        Q, G = sim.shape
        full_90_ms = ms90 * G
        full_80_ms = ms80 * G

        print(f"\n[{ds_key}] Stage-1 (Ch2 S7_CLAHE_ROI_drop5): Top-1={r1*100:.1f}%, Top-5={r5*100:.1f}%, mAP={map_s1*100:.1f}%", flush=True)
        print(f"  Full SR(knn=0.90): {full_90_ms:.1f} ms/q | Full SR(knn=0.80): {full_80_ms:.1f} ms/q ({full_90_ms/full_80_ms:.2f}x)", flush=True)

        k_list = [1, 3, 5, 10, 15, 20, 30, G]
        curve = []
        for K in k_list:
            k_eff = min(K, G)
            recall_k, top1_90, top1_80 = 0, 0, 0
            for i in range(Q):
                topk_idx = np.argsort(-sim[i])[:k_eff]
                if any(g_eyes[j] == q_eyes[i] for j in topk_idx):
                    recall_k += 1
                best90 = topk_idx[int(np.argmax(mat_90[i, topk_idx]))]
                best80 = topk_idx[int(np.argmax(mat_80[i, topk_idx]))]
                if g_eyes[best90] == q_eyes[i]:
                    top1_90 += 1
                if g_eyes[best80] == q_eyes[i]:
                    top1_80 += 1

            ms_q_90 = s1_ms_per_q + ms90 * k_eff
            ms_q_80 = s1_ms_per_q + ms80 * k_eff
            row = {
                "K": int(k_eff),
                "is_full": bool(k_eff == G),
                "stage1_recall_at_K": recall_k / Q,
                "cascade_top1_knn90": top1_90 / Q,
                "cascade_top1_knn80": top1_80 / Q,
                "pair_reduction_pct": round((1.0 - k_eff / G) * 100, 1),
                "ms_per_q_knn90": round(ms_q_90, 2),
                "speedup_vs_full90_using_knn90": round(full_90_ms / ms_q_90, 2),
                "ms_per_q_knn80": round(ms_q_80, 2),
                "speedup_vs_full90_using_knn80": round(full_90_ms / ms_q_80, 2),
            }
            curve.append(row)
            tag = "FULL" if row["is_full"] else f"Top-{k_eff:2d}"
            print(f"  {tag:6s} | S1 Recall={row['stage1_recall_at_K']*100:5.1f}% | "
                  f"Casc(0.90)={row['cascade_top1_knn90']*100:5.1f}% ({row['ms_per_q_knn90']:5.1f}ms, {row['speedup_vs_full90_using_knn90']:5.1f}x) | "
                  f"Casc(0.80)={row['cascade_top1_knn80']*100:5.1f}% ({row['ms_per_q_knn80']:5.1f}ms, {row['speedup_vs_full90_using_knn80']:5.1f}x)", flush=True)

        results[ds_key] = {
            "Q": Q, "G": G,
            "stage1_name": "Ch2 Final: ResNet50 + Green CLAHE + OD ROI + Gallery PCA drop5",
            "stage1_top1": r1, "stage1_top5": r5, "stage1_mAP": map_s1,
            "full_sr90_ms_per_q": round(full_90_ms, 2),
            "full_sr80_ms_per_q": round(full_80_ms, 2),
            "sr90_ms_per_pair": round(ms90, 3),
            "sr80_ms_per_pair": round(ms80, 3),
            "curve": curve,
        }

    out_path = os.path.join(M5_RES_DIR, "exp6_unified_cascade.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp C results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp_c()
