"""运行最终方案，并列出每一步的准确率。

  python main.py                          数据默认在 桌面\\数据集
  python main.py --data-dir E:\\data_clean

输出：results/accuracy.csv 各步准确率；results/details.csv 每张查询图的结果；results/scores.npz 相似度
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from retina.data import DATA_DIR, load
from retina.disc import find_disc
from retina.hog import crop, hog, similarity
from retina.preprocess import circle, enhance_vessels, eye_mask, read

RESULTS = Path(__file__).resolve().parent / "results"
STEPS = ["整图 HOG", "整图 HOG + 允许平移", "视盘 HOG + 允许平移", "最终方案：两者相加"]
DISC_SIDE = 0.6          # 视盘裁剪边长 = 0.6 × 眼底半径
SHIFT = 2                # 允许挪动的格数


def features(path):
    """一张照片 → (整图 HOG, 视盘 HOG)。"""
    # 读图 → 找出圆形眼底区域 → 增强血管
    img = read(path)
    mask = eye_mask(img)
    vessels = enhance_vessels(img, mask)
    cx, cy, R = circle(mask)
    # 要裁的两块：整个眼底；以视盘为中心的一小块
    views = [((cx, cy), 2 * R), (find_disc(img, mask), DISC_SIDE * R)]
    # 分别裁出来提取 HOG；遮罩也一起裁，用来去掉黑边
    return [hog(crop(vessels, c, side), crop(mask, c, side, interp=cv2.INTER_NEAREST)) for c, side in views]


def add_scores(*scores):
    """把两种余弦相似度合成最终分数，用来排名、找出最像的一张。

    两种相似度的数值范围不同，直接加不公平，所以先换算成
    "比图库平均水平高出几个标准差"，再取平均。
    换算后的分数不再是余弦相似度，可以大于 1；判断是否通过（阈值）不用它，见 figures.py 的 threshold。
    """
    return sum((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9) for s in scores) / len(scores)


def match(ds):
    """返回每一步的相似度矩阵（查询 × 图库）。"""
    # 所有查询照片、图库照片都提取两种 HOG
    q_full, q_disc = map(np.stack, zip(*map(features, ds.queries)))
    g_full, g_disc = map(np.stack, zip(*map(features, ds.gallery)))
    # 算余弦相似度，比较时允许挪格
    full = similarity(q_full, g_full, SHIFT)
    disc = similarity(q_disc, g_disc, SHIFT)
    # 依次对应 STEPS 里的四步，第一步不允许挪格
    return [similarity(q_full, g_full), full, disc, add_scores(disc, full)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    accuracy, details, scores = {s: {"步骤": s} for s in STEPS}, [], {}
    # 两个数据集分别评测，每一步都算准确率
    for name in ("Vistel", "FIRE"):
        ds = load(name, args.data_dir)
        for k, (step, S) in enumerate(zip(STEPS, match(ds))):
            scores[f"{name}_{k}"] = S
            best = [ds.gallery[i] for i in S.argmax(1)]              # 最像的一张就是认证结果
            ok = [ds.eye[q] == ds.eye[g] for q, g in zip(ds.queries, best)]
            accuracy[step][name] = f"{100 * np.mean(ok):.1f}% ({sum(ok)}/{len(ok)})"
            details += [{"数据集": name, "步骤": step, "查询": q.name, "类别": ds.category[q], "返回": g.name,
                         "是否正确": "对" if o else "错"} for q, g, o in zip(ds.queries, best, ok)]
    # 保存准确率表、每张照片的结果和相似度
    RESULTS.mkdir(exist_ok=True)
    for file, rows in (("accuracy.csv", list(accuracy.values())), ("details.csv", details)):
        with (RESULTS / file).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    np.savez_compressed(RESULTS / "scores.npz", **scores)
    for r in accuracy.values():
        print(f"Vistel {r['Vistel']:15s} FIRE {r['FIRE']:15s} {r['步骤']}")


if __name__ == "__main__":
    main()
