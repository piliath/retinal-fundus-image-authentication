"""补充实验：HOG 会不会只是在看眼球的方向？

  python rotate_test.py        约 1 分钟；数据不在桌面时加 --data-dir
同一只眼转一个角度，和"方向一致的不同眼睛"比，谁得分高（方向一致 = 都摆正，且黄斑在同一侧）
输出：results/rotation.csv、figures/9_direction.png、10_direction_curve.png
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from figures import BLUE, GRAY, INK, ORANGE, OUT, RGB, grid
from main import DISC_SIDE, RESULTS, SHIFT
from retina.data import DATA_DIR, load
from retina.disc import find_disc
from retina.hog import crop, hog, similarity
from retina.pose import pose, rotate
from retina.preprocess import circle, enhance_vessels, eye_mask, read

ANGLES = [0, 5, 10, 15, 20, 30]


def turned(img, disc, R, angle, side):
    """视盘放到固定位置并转 angle 度。返回 (图, 整图裁剪中心, 视盘位置)。"""
    img, (x, y) = rotate(img, disc, angle)
    return img, (x + 0.36 * R * side, y), (x, y)


def features(job):
    path, extra = job                                    # extra：摆正后再多转的角度
    img = read(path)
    mask = eye_mask(img)
    vessels, disc, R = enhance_vessels(img, mask), find_disc(img, mask), circle(mask)[2]
    angle, side = pose(img, mask, disc)
    # H：裁出一块并提取 HOG
    H = lambda v, m, c, s: hog(crop(v, c, s), crop(m, c, s, interp=cv2.INTER_NEAREST))
    out = {"side": side}
    # 把眼睛摆正后再转 a 度，提取两种 HOG
    for a in extra:
        v, center, d = turned(vessels, disc, R, angle + a, side)
        m = turned(mask, disc, R, angle + a, side)[0]
        out["整图 HOG", abs(a)] = H(v, m, center, 2 * R)
        out["视盘 HOG", abs(a)] = H(v, m, d, DISC_SIDE * R)
    return out


def save(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(map(str, r.values())))


def draw_example(ds, G, q="fire_eye_06_img0", turn=10):
    """待认证的眼 | 同一只眼（另一张照片）转 10° | 方向一致的、最像的别人。"""
    path = {p.stem: p for p in ds.queries + ds.gallery}
    gallery = np.stack([g["视盘 HOG", 0] for g in G])
    me = features((path[q], [0]))
    base = me["视盘 HOG", 0][None]
    mate = next(p for p in ds.gallery if ds.eye[p] == ds.eye[path[q]])
    S = similarity(base, np.concatenate([gallery, features((mate, [turn]))["视盘 HOG", turn][None]]), SHIFT)[0]
    other = max((i for i, g in enumerate(ds.gallery) if ds.eye[g] != ds.eye[mate] and G[i]["side"] == me["side"]), key=lambda i: S[i])
    top, bottom = [], []
    for p, a in ((path[q], 0), (mate, turn), (ds.gallery[other], 0)):
        img = read(p)
        mask = eye_mask(img)
        disc, R = find_disc(img, mask), circle(mask)[2]
        angle, side = pose(img, mask, disc)
        v, center, _ = turned(img, disc, R, angle + a, side)
        top.append(RGB(crop(v, center, 2 * R, 400)))
        v, _, d = turned(enhance_vessels(img, mask), disc, R, angle + a, side)
        bottom.append(crop(v, d, DISC_SIDE * R, 256))
    print("例子", q, "同一只眼转后", round(float(S[-1]), 2), " 别人", ds.gallery[other].stem, round(float(S[other]), 2))
    grid([top, bottom], [["待认证的眼睛", f"同一只眼，转了 {turn}°\n得分 {S[-1]:.2f}", f"不同的眼，方向一致\n得分 {S[other]:.2f}"],
                         [""] * 3], "9_direction.png", ["整张照片", "视盘附近的血管"])


def draw_curve(curve):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, method in zip(axes, ("整图 HOG", "视盘 HOG")):
        mine, other = curve[method]
        ax.plot(ANGLES, mine, color=BLUE, lw=2, marker="o", ms=8, label="同一只眼，转了一个角度")
        ax.axhline(other, color=ORANGE, lw=2, ls="--", label="不同的眼，方向一致（最像的那个）")
        ax.text(30, other + .02, f"{other:.2f}", ha="right", fontsize=11)
        for a, v in zip(ANGLES, mine):
            ax.annotate(f"{v:.2f}", (a, v), xytext=(6, 7) if v > other else (-14, -19), textcoords="offset points", fontsize=11, color=INK)
        ax.set(xlabel="同一只眼转了多少度", ylim=(0, 1), xlim=(-1, 33), xticks=ANGLES)
        ax.set_title(method, fontsize=13)
    axes[0].set_ylabel("得分（相似度）")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "10_direction_curve.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    data_dir = ap.parse_args().data_dir
    # table 是结果表；mine、other 记录同一只眼、不同眼的得分
    table = {(m, a): {"方法": m, "同一只眼转的角度": a} for m in ("整图 HOG", "视盘 HOG") for a in ANGLES}
    mine, other = {k: [] for k in table}, {"整图 HOG": [], "视盘 HOG": []}
    with ProcessPoolExecutor() as pool:
        for name in ("Vistel", "FIRE"):
            ds = load(name, data_dir)
            n = len(ds.queries)
            jobs = [(p, [a if i % 2 else -a for a in ANGLES]) for i, p in enumerate(ds.queries)]     # 一半左转一半右转
            F = list(pool.map(features, jobs + [(p, [0]) for p in ds.gallery], chunksize=4))
            Q, G = F[:n], F[n:]
            # same：是不是同一只眼；facing：黄斑是不是在同一侧（方向一致）
            same = np.array([[ds.eye[q] == ds.eye[g] for g in ds.gallery] for q in ds.queries])
            facing = np.array([[q["side"] == g["side"] for g in G] for q in Q])
            stack = lambda L, k: np.stack([f[k] for f in L])
            # 都用余弦相似度。rival 是方向一致的别人里最像的，s 是同一只眼转 a 度后的得分
            for method in other:
                rival = np.where(~same & facing, similarity(stack(Q, (method, 0)), stack(G, (method, 0)), SHIFT), -1).max(1)
                other[method] += list(rival)
                for a in ANGLES:
                    s = np.where(same, similarity(stack(Q, (method, a)), stack(G, (method, 0)), SHIFT), -1).max(1)
                    mine[method, a] += list(s)
                    table[method, a][f"{name} 同一只眼得分更高"] = f"{(s > rival).sum()}/{n}"
    for (method, a), row in table.items():
        row["同一只眼平均得分"], row["不同眼平均得分"] = round(float(np.mean(mine[method, a])), 2), round(float(np.mean(other[method])), 2)
    save("rotation.csv", list(table.values()))
    draw_example(ds, G)
    draw_curve({m: ([np.mean(mine[m, a]) for a in ANGLES], np.mean(other[m])) for m in other})


if __name__ == "__main__":
    main()
