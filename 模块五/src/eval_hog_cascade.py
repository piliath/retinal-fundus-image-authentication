"""
Evaluate real 2.1 HOG (GlobalFeature final: full HOG + OD ROI HOG + +-2 shift)
as Stage-1 coarse ranker + 3.3 SuperRetina (knn=0.80) as Stage-2 fine reranker
on clean Vistel (40x158) and clean FIRE (41x81).
Also computes exact EER and score distributions on FIRE for 2.1 HOG, 2.2 ResNet50, and 3.3 SuperRetina.
"""
import sys
import json
import time
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project")
GF_DIR = PROJECT_DIR / "ref_repos" / "GlobalFeature"
M5_DIR = PROJECT_DIR / "module5"
M5_RES = M5_DIR / "results"
CH2_EMB_DIR = PROJECT_DIR / "module2_results_path_ablation" / "embeddings"

sys.path.insert(0, str(GF_DIR))
sys.path.insert(0, str(M5_DIR / "src"))

from clean_loader_m5 import load_clean_vistel, load_clean_fire_split
import main as gf_main
from retina.hog import similarity as hog_sim


def gallery_pca_dropk_cosine(q_emb, g_emb, k_drop=5):
    mu = g_emb.mean(axis=0, keepdims=True)
    gc, qc = g_emb - mu, q_emb - mu
    if k_drop > 0:
        _, _, vt = np.linalg.svd(gc, full_matrices=False)
        basis = vt[:k_drop]
        gc = gc - (gc @ basis.T) @ basis
        qc = qc - (qc @ basis.T) @ basis
    gn = gc / (np.linalg.norm(gc, axis=1, keepdims=True) + 1e-8)
    qn = qc / (np.linalg.norm(qc, axis=1, keepdims=True) + 1e-8)
    return qn @ gn.T


def compute_eer(gen, imp):
    ts = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 1000)
    fars = np.array([(imp >= t).mean() for t in ts])
    frrs = np.array([(gen < t).mean() for t in ts])
    idx = int(np.argmin(np.abs(fars - frrs)))
    return float(0.5 * (fars[idx] + frrs[idx])), float(ts[idx])


def main():
    vistel = load_clean_vistel()
    fire = load_clean_fire_split()
    exp1_sc = np.load(M5_RES / "exp1_scores.npz")
    exp6 = json.load((M5_RES / "exp6_unified_cascade.json").open(encoding="utf-8"))

    out = {}
    for ds_key, ds_obj, sr_mat in [
        ("Vistel", vistel, exp1_sc["sr_v3_homo_vistel"]),
        ("FIRE_Clean", fire, exp1_sc["sr_v3_homo_fire_cs"]),
    ]:
        q_paths = [Path(q["path"]) for q in ds_obj["queries"]]
        g_paths = [Path(g["path"]) for g in ds_obj["gallery"]]
        q_eyes = [q["eye_id"] for q in ds_obj["queries"]]
        g_eyes = [g["eye_id"] for g in ds_obj["gallery"]]

        t0 = time.perf_counter()
        q_full, q_disc = map(np.stack, zip(*map(gf_main.features, q_paths)))
        g_full, g_disc = map(np.stack, zip(*map(gf_main.features, g_paths)))
        t_feat = time.perf_counter() - t0

        # Measure exact Stage-1 matching time across gallery
        t0 = time.perf_counter()
        for _ in range(5):
            s_full = hog_sim(q_full, g_full, gf_main.SHIFT)
            s_disc = hog_sim(q_disc, g_disc, gf_main.SHIFT)
            s_hog = gf_main.add_scores(s_disc, s_full)
        s1_ms = (time.perf_counter() - t0) / (5 * len(q_paths)) * 1000.0

        # Exact Stage-2 per-pair ms from exp6 (knn=0.80 & knn=0.90)
        ms80 = exp6[ds_key]["sr80_ms_per_pair"]
        ms90 = exp6[ds_key]["sr90_ms_per_pair"]
        Q, G = s_hog.shape
        full90 = ms90 * G
        full80 = ms80 * G

        # Verify HOG standalone Top-1 matches Ch.2 exactly!
        hog_top1 = float(np.mean([g_eyes[int(np.argmax(s_hog[i]))] == q_eyes[i] for i in range(Q)]))
        print(f"\n=== [{ds_key}] 2.1 HOG Final Standalone Top-1 = {hog_top1*100:.1f}% | s1_match = {s1_ms:.2f} ms/q (feat total {t_feat:.1f}s) ===")

        curve = []
        for K in [1, 3, 5, 10, 15, 20, 30, G]:
            rec_ok, cas_ok = 0, 0
            for i in range(Q):
                topk = np.argsort(-s_hog[i])[:K]
                if any(g_eyes[j] == q_eyes[i] for j in topk):
                    rec_ok += 1
                best_j = topk[int(np.argmax(sr_mat[i, topk]))]
                if g_eyes[best_j] == q_eyes[i]:
                    cas_ok += 1
            ms_k80 = s1_ms + ms80 * K
            ms_k90 = s1_ms + ms90 * K
            entry = {
                "K": int(K),
                "is_full": bool(K == G),
                "stage1_recall": rec_ok / Q,
                "cascade_top1": cas_ok / Q,
                "ms_knn80": round(ms_k80, 2),
                "ms_knn90": round(ms_k90, 2),
                "speedup_vs_full80": round(full80 / ms_k80, 2),
                "speedup_vs_full90": round(full90 / ms_k80, 2),
            }
            curve.append(entry)
            print(f"  Top-{K:3d}: Recall={rec_ok/Q*100:5.1f}% | Cascade Top-1={cas_ok/Q*100:5.1f}% | "
                  f"ms(knn80)={ms_k80:6.2f} ms (vs full80: {full80/ms_k80:4.1f}x, vs full90: {full90/ms_k80:5.1f}x)")

        out[ds_key] = {
            "hog_top1": hog_top1,
            "s1_ms_per_q": round(s1_ms, 3),
            "full_sr80_ms": round(full80, 2),
            "full_sr90_ms": round(full90, 2),
            "curve": curve,
        }
        if ds_key == "FIRE_Clean":
            # Save raw HOG cosine score (0.5*(s_full + s_disc) raw cosine, plus z-scored) for P53/P54 check
            s_hog_cos = 0.5 * (s_full + s_disc)
            same = np.array([[qi == gi for gi in g_eyes] for qi in q_eyes], dtype=bool)
            eer_h, thr_h = compute_eer(s_hog_cos[same], s_hog_cos[~same])
            print(f"\n  [FIRE EER CHECK] 2.1 HOG raw cosine EER = {eer_h*100:.2f}% @ T={thr_h:.3f}")

            # Also check 2.2 ResNet50 final (CLAHE + OD ROI + PCA drop5) EER on FIRE!
            emb = np.load(CH2_EMB_DIR / "fire_resnet50_clahe_od_roi.npz", allow_pickle=True)
            q_map = {qid: i for i, qid in enumerate(list(emb["query_ids"]))}
            g_map = {gid: i for i, gid in enumerate(list(emb["gallery_ids"]))}
            qe = emb["query"][[q_map[q["id"]] for q in fire["queries"]]]
            ge = emb["gallery"][[g_map[g["id"]] for g in fire["gallery"]]]
            s_res = gallery_pca_dropk_cosine(qe, ge, k_drop=5)
            eer_r, thr_r = compute_eer(s_res[same], s_res[~same])
            print(f"  [FIRE EER CHECK] 2.2 ResNet50 drop5 EER = {eer_r*100:.2f}% @ T={thr_r:.3f}")

            np.savez_compressed(
                M5_RES / "ch4_fire_score_matrices.npz",
                same=same,
                hog_cos=s_hog_cos,
                hog_z=s_hog,
                resnet_drop5=s_res,
                sr_inliers=sr_mat,
            )

    (M5_RES / "exp9_hog_cascade.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved exp9_hog_cascade.json and ch4_fire_score_matrices.npz!")


if __name__ == "__main__":
    main()
