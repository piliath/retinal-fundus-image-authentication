"""
Re-evaluate saved FIRE score matrices under the verified true-eye clustering
(merging the hidden JPEG-resaved duplicate pair P06 <-> P33: MAE < 0.06/255).
"""
import os
import json
import numpy as np
from dataset import load_fire, evaluate_score_matrix, RESULTS_DIR


def evaluate_corrected_fire():
    fire = load_fire()
    queries = [dict(q) for q in fire["queries"]]
    gallery = [dict(g) for g in fire["gallery"]]
    excl = fire["same_md5_mask"].copy()

    # Merge P33 into P06's eye_id (verified visually & pixel MAE < 0.06/255)
    p06_eye = [q["eye_id"] for q in queries if q["pair"] == "P06"][0]
    p33_eye = [q["eye_id"] for q in queries if q["pair"] == "P33"][0]
    for item in queries + gallery:
        if item["eye_id"] == p33_eye:
            item["eye_id"] = p06_eye

    # Also exclude near-identical JPEG-resaved photo matches: P06_1==P33_2 and P06_2==P33_1
    p06_1_md5 = [g["md5"] for g in gallery if g["name"] == "P06_1.jpg"][0]
    p06_2_md5 = [q["md5"] for q in queries if q["name"] == "P06_2.jpg"][0]
    p33_1_md5 = [g["md5"] for g in gallery if g["name"] == "P33_1.jpg"][0]
    p33_2_md5 = [q["md5"] for q in queries if q["name"] == "P33_2.jpg"][0]
    near_dup_pairs = {(p06_1_md5, p33_2_md5), (p33_2_md5, p06_1_md5),
                      (p06_2_md5, p33_1_md5), (p33_1_md5, p06_2_md5)}
    for i, q in enumerate(queries):
        for j, g in enumerate(gallery):
            if (q["md5"], g["md5"]) in near_dup_pairs:
                excl[i, j] = True

    print("=" * 72)
    print("FIRE TRUE-EYE CORRECTED STRICT EVALUATION (merging P06 <-> P33 near-dup)")
    print("=" * 72)
    summary = {}
    for name, fn in [
        ("K1 SIFT-V3 (ratio=0.75)", "sift_v3_scores.npz"),
        ("K2 Bifurcation-V2 (pruned+RANSAC)", "bifurcation_v2_scores.npz"),
        ("K3 SuperRetina-V1 (RANSAC)", "superretina_v1_scores.npz"),
    ]:
        p = os.path.join(RESULTS_DIR, fn)
        if not os.path.exists(p):
            continue
        mat = np.load(p)["fire_scores"]
        r = evaluate_score_matrix(mat, queries, gallery, exclude_mask=excl)
        c = r["by_cat"]
        print(f"  {name:35s} | Top-1: {r['top1_acc']*100:5.1f}% ({r['correct_count']:3d}/134) "
              f"[S:{c['S']*100:5.1f}% P:{c['P']*100:5.1f}% A:{c['A']*100:5.1f}%] | EER: {r['eer']*100:4.2f}%")
        summary[name] = {
            "top1_acc": r["top1_acc"],
            "correct": r["correct_count"],
            "by_cat": c,
            "eer": r["eer"],
            "failures": [f["q_name"] for f in r["failures"]],
        }
    out = os.path.join(RESULTS_DIR, "fire_corrected_strict.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Saved:", out)


if __name__ == "__main__":
    evaluate_corrected_fire()
