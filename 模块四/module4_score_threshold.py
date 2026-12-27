"""Summarise the match-score threshold behaviour of the final route.

The task is closed-set retrieval, so this is a selective-retrieval curve, not
a verification ROC: a query whose top-1 score is below the threshold is
rejected instead of being forced to return a gallery identity.
"""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "module4_results_final"
THRESHOLDS = {
    "fire": [0.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0],
    "vistel": [0.0, 10.0, 15.0, 18.0, 19.0, 20.0, 30.0, 50.0],
}

rows = []
top_rows = []
for dataset in ("fire", "vistel"):
    z = np.load(OUT / f"scores_final_{dataset}.npz", allow_pickle=True)
    scores = z["scores"]
    q_eyes = z["query_eyes"]
    g_eyes = z["gallery_eyes"]
    best = scores.argmax(axis=1)
    top1 = scores[np.arange(len(scores)), best]
    correct = g_eyes[best] == q_eyes
    total = len(top1)
    for query_id, eye, pred_eye, score, ok in zip(
        z["query_ids"], q_eyes, g_eyes[best], top1, correct
    ):
        top_rows.append({
            "dataset": dataset,
            "query_id": str(query_id),
            "true_eye": str(eye),
            "predicted_eye": str(pred_eye),
            "top1_score": float(score),
            "rank1": int(ok),
        })
    for t in THRESHOLDS[dataset]:
        accepted = top1 >= t
        covered = int(accepted.sum())
        hit = int((accepted & correct).sum())
        rows.append({
            "dataset": dataset,
            "threshold": t,
            "covered": covered,
            "total": total,
            "coverage": covered / total,
            "accepted_correct": hit,
            "accepted_accuracy": hit / covered if covered else 0.0,
            "overall_rank1": float(correct.mean()),
        })

with (OUT / "score_threshold_stats.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
with (OUT / "top1_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(top_rows[0].keys()))
    writer.writeheader()
    writer.writerows(top_rows)
for row in rows:
    print(row)
print("wrote", OUT / "score_threshold_stats.csv")
