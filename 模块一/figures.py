"""画 README / PPT 用的图，输出到 figures/。先运行 main.py；数据不在桌面时同样加 --data-dir。"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from main import DISC_SIDE, RESULTS, STEPS
from retina.data import DATA_DIR, load
from retina.disc import find_disc
from retina.hog import crop, hog, similarity
from retina.preprocess import circle, enhance_vessels, eye_mask, read

OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, INK, GRAY = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.edgecolor": "#bbbbbb", "xtick.color": GRAY, "ytick.color": GRAY})
RGB = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def grid(rows, titles, name, row_labels=None, size=3.0):
    """rows：若干行图片；titles：每列（或每格）的标题。"""
    n, m = len(rows), len(rows[0])
    fig, axes = plt.subplots(n, m, figsize=(size * m, size * n + 0.5), squeeze=False)
    for i, row in enumerate(rows):
        for j, img in enumerate(row):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray")
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_visible(False)
            t = titles[i][j] if isinstance(titles[0], (list, tuple)) else (titles[j] if i == 0 else "")
            ax.set_title(t, fontsize=13)
        if row_labels:
            axes[i, 0].set_ylabel(row_labels[i], fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=100)
    plt.close(fig)


def with_box(path):
    """原图上画出视盘裁剪框；返回 (带框原图, 裁剪出的彩色图, 裁剪出的血管图)。"""
    img = read(path)
    mask = eye_mask(img)
    c, side = find_disc(img, mask), DISC_SIDE * circle(mask)[2]
    p, q = (int(c[0] - side / 2), int(c[1] - side / 2)), (int(c[0] + side / 2), int(c[1] + side / 2))
    return (RGB(cv2.rectangle(img.copy(), p, q, (0, 255, 255), 5)), RGB(crop(img, c, side, 256)),
            crop(enhance_vessels(img, mask), c, side, 256))


def shift_experiment(datasets):
    """把同一张照片平移一点再和自己比，看整图 HOG 的相似度掉多少。"""
    # 平移的幅度；每个数据集的曲线；"最像的别人"的得分
    percents, curves, other = [0, 2, 4, 6, 8, 10, 15, 20], [], []
    with np.load(RESULTS / "scores.npz") as z:
        for ds in datasets:
            mine = np.array([[ds.eye[q] == ds.eye[g] for g in ds.gallery] for q in ds.queries])
            other += list(np.where(mine, -1, z[f"{ds.name}_0"]).max(1))      # 最像的"别人"
            views = []
            for p in ds.queries:
                img = read(p)
                mask = eye_mask(img)
                cx, cy, R = circle(mask)
                views.append((crop(enhance_vessels(img, mask), (cx, cy), 2 * R),
                              crop(mask, (cx, cy), 2 * R, interp=cv2.INTER_NEAREST)))
            # 没有平移时的特征，后面都和它比
            base = np.stack([hog(*v) for v in views])
            curve = []
            for pc in percents:
                # 向右平移 pc%，重新提取 HOG
                M = np.float32([[1, 0, 128 * pc / 100], [0, 1, 0]])
                moved = [(cv2.warpAffine(v, M, (128, 128)), cv2.warpAffine(m, M, (128, 128), flags=cv2.INTER_NEAREST) & m)
                         for v, m in views]
                feats = np.stack([hog(np.where(m > 0, v, 0).astype(np.uint8), m) for v, m in moved])
                # 和 similarity 一样：减去平均特征，再算余弦相似度
                a, b = feats - base.mean(0), base - base.mean(0)
                a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
                curve.append((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
            curves.append(np.array(curve))
    y, level = np.concatenate(curves, 1).mean(1), float(np.mean(other))
    print("平移(%直径):相似度", dict(zip(percents, y.round(2).tolist())), " 最像的别人", round(level, 2))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(percents, y, color=BLUE, lw=2, marker="o", ms=8)
    ax.axhline(level, color=GRAY, lw=1.2, ls="--")
    ax.text(20, level + .02, f"最像的“别人”的眼睛：{level:.2f}", ha="right", color=GRAY, fontsize=11)
    for k in (0, 2, 5):
        ax.annotate(f"{y[k]:.2f}", (percents[k], y[k]), xytext=(8, 6), textcoords="offset points", fontsize=11)
    ax.set(xlabel="把照片平移多少（占眼底直径的 %）", ylabel="和自己的相似度", ylim=(min(0, y.min() - .05), 1.08), xticks=range(0, 21, 5))
    ax.set_title("同一张照片平移约 10%，和自己的相似度就低于“别人”了", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "3_shift.png", dpi=120)
    plt.close(fig)


def shift_example(ds, query, cell=(4, 5), percent=10):
    """用一张真实照片说明：挪动后，同一个格子里的血管就变了。cell = (行, 列)。"""
    def views(path, dx=0):
        """返回 (512 的彩色图, 整图 HOG)，内容向右挪 dx（占直径的比例）。"""
        img = read(path)
        mask = eye_mask(img)
        cx, cy, R = circle(mask)
        out = []
        for im, size, interp in ((img, 512, cv2.INTER_AREA), (enhance_vessels(img, mask), 128, cv2.INTER_AREA),
                                 (mask, 128, cv2.INTER_NEAREST), (mask, 512, cv2.INTER_NEAREST)):
            v = crop(im, (cx, cy), 2 * R, size, interp)
            out.append((cv2.warpAffine(v, np.float32([[1, 0, dx * size], [0, 1, 0]]), (size, size), flags=cv2.INTER_NEAREST), v))
        (photo, _), (vessel, _), (m, m0), (big, big0) = out
        m, big = m & m0, big & big0                                  # 挪出眼底圆的部分去掉
        return (RGB(np.where(big[..., None] > 0, photo, 0).astype(np.uint8)),
                hog(np.where(m > 0, vessel, 0).astype(np.uint8), m))

    q = next(p for p in ds.queries if p.stem == query)
    (img, h), (moved, hm) = views(q), views(q, percent / 100)
    G = np.stack([views(p)[1] for p in ds.gallery] + [h])            # 最后一张是原图自己
    s0, s2 = similarity(np.stack([h, hm]), G), similarity(np.stack([h, hm]), G, 2)
    other = max((j for j, p in enumerate(ds.gallery) if ds.eye[p] != ds.eye[q]), key=lambda j: s0[0, j])
    r, c = cell
    panels = [("原图", img, c, 0, 1), (f"原图向右挪 {percent}%", moved, c, 0, s0[1, -1]),
              ("最像的“别人”", views(ds.gallery[other])[0], c, 0, s0[0, other]),
              ("允许挪格：格子跟着挪一格", moved, c + 1, 1, s2[1, -1])]
    print("平移示例", query, [round(float(p[4]), 2) for p in panels])
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.6), height_ratios=[1.5, 1])
    for j, (title, im, col, off, score) in enumerate(panels):
        ax, zoom = axes[:, j]
        ax.imshow(im)
        for k in range(1, 8):
            ax.axhline(64 * k, color="white", lw=.6, alpha=.55)
            ax.axvline(64 * k, color="white", lw=.6, alpha=.55)
        ax.add_patch(plt.Rectangle((64 * col, 64 * r), 64, 64, fill=False, ec="yellow", lw=3))
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("" if j == 0 else f"和原图的相似度 {score:.2f}", fontsize=14, color=INK)
        zoom.imshow(im[64 * r:64 * (r + 1), 64 * col:64 * (col + 1)], interpolation="bicubic")
        zoom.set_xlabel("黄框里的血管（放大）", fontsize=12, color=GRAY)
        for a in (ax, zoom):
            a.set_xticks([]), a.set_yticks([])
            a.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "3_shift_example.png", dpi=100)
    plt.close(fig)


def accuracy_bars():
    rows = list(csv.DictReader((RESULTS / "accuracy.csv").open(encoding="utf-8-sig")))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for k, (name, color) in enumerate((("Vistel", BLUE), ("FIRE", ORANGE))):
        v = [float(r[name].split("%")[0]) for r in rows]
        bars = ax.bar(np.arange(len(rows)) + (k - .5) * .34, v, .32, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=11, color=INK)
    ax.set_xticks(range(len(rows)), [r["步骤"].replace(" + ", "\n+ ").replace("：", "\n") for r in rows], fontsize=11)
    ax.set(ylabel="准确率 (%)", ylim=(0, 118), yticks=range(0, 101, 20))
    ax.legend(loc="upper left", ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "7_accuracy.png", dpi=120)
    plt.close(fig)


def threshold(vistel, fire):
    """最像的那张要多像才放行？比较"本人"和"图库里没有的陌生人"的得分，只用 Vistel 一半员工选阈值。

    得分用视盘 HOG 的余弦相似度：它表示两张照片本身有多像，最高为 1。
    最终方案的分数只表示"比图库里其他照片突出多少"，陌生人也总有一张最突出的，所以不适合当阈值。
    """
    # 按员工编号取一半人来选阈值，另一半人和 FIRE 只用来检验
    person = lambda p: int(p.name.split("_")[0][6:])
    half = set(sorted({person(p) for p in vistel.queries})[::2])
    own, wrong, stranger = {}, {}, {}
    with np.load(RESULTS / "scores.npz") as z:
        for ds in (vistel, fire):
            # 读出 main.py 存的分数：整图、视盘的余弦相似度，以及最终分数
            whole, disc, final = (z[f"{ds.name}_{k}"] for k in (1, 2, 3))
            same = np.array([[ds.eye[q] == ds.eye[g] for g in ds.gallery] for q in ds.queries])
            n = np.arange(len(final))
            best = final.argmax(1)
            # 先用最终分数找出最像的一张（best），再看它的视盘余弦相似度（score）够不够高
            ok, score = same[n, best], disc[n, best]
            own[ds.name], wrong[ds.name] = np.where(ok, score, np.nan), score[~ok]
            # 陌生人：把这只眼从图库里删掉，再认一次
            a, b = (np.where(same, np.nan, s) for s in (whole, disc))
            rest = sum((s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True) for s in (a, b))
            stranger[ds.name] = disc[n, np.nanargmax(rest, 1)]
    # 阈值取中间：陌生人的最高分和本人的最低分的平均
    dev = np.array([person(p) in half for p in vistel.queries])
    low, high = stranger["Vistel"][dev].max(), np.nanmin(own["Vistel"][dev])
    best = round(float(low + high) / 2, 2)
    print(f"选阈值用的 20 只眼：陌生人最高 {low:.2f}，本人最低 {high:.2f}，取中间 {best:.2f}")
    rows = []
    # 换不同的阈值，看本人、陌生人、认错的各通过多少
    for t in sorted({0.30, 0.35, 0.40, best, 0.50, 0.55, 0.60}):
        row = {"阈值": f"{t:.2f}"}
        for name in own:
            row[f"{name} 本人通过"] = f"{(own[name] >= t).sum()}/{np.isfinite(own[name]).sum()}"
            row[f"{name} 陌生人混进来"] = f"{(stranger[name] >= t).sum()}/{len(stranger[name])}"
            row[f"{name} 认错却通过"] = f"{(wrong[name] >= t).sum()}/{len(wrong[name])}"
        rows.append(row)
        print(row)
    with (RESULTS / "threshold.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    # 画图：橙色是陌生人，蓝色是本人，虚线是阈值
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, name in zip(axes, own):
        bins = np.arange(0.2, 1.01, 0.05)
        ax.hist([stranger[name], own[name][np.isfinite(own[name])]], bins, color=[ORANGE, BLUE],
                label=["陌生人（图库里没有这只眼）", "本人"], rwidth=.9)
        ax.axvline(best, color=INK, lw=1.5, ls="--")
        ax.text(best + .01, 21.5, f"阈值 {best:.2f}", fontsize=12)
        ax.text(best - .01, 23.3, "拒绝 ←", ha="right", color=GRAY, fontsize=11)
        ax.text(best + .01, 23.3, "→ 通过", color=GRAY, fontsize=11)
        ax.set(xlabel="和最像的那张的相似度", ylim=(0, 25))
        ax.set_title(name, fontsize=13)
    axes[0].set_ylabel("照片数")
    axes[1].legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "8_threshold.png", dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    data_dir = ap.parse_args().data_dir
    vistel, fire = load("Vistel", data_dir), load("FIRE", data_dir)
    path = {p.stem: p for ds in (vistel, fire) for p in ds.queries + ds.gallery}
    result = {}
    for r in csv.DictReader((RESULTS / "details.csv").open(encoding="utf-8-sig")):
        result[r["步骤"], Path(r["查询"]).stem] = (Path(r["返回"]).stem, r["是否正确"] == "对")
    photo = lambda stem: RGB(read(path[stem]))

    # 1 预处理效果
    img = read(path["vistel0_left_0"])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = eye_mask(img)
    invert = np.where(mask > 0, 255 - img[..., 1], 0).astype(np.uint8)
    grid([[RGB(img), cv2.equalizeHist(gray), invert, enhance_vessels(img, mask)]],
         ["原图", "灰度 + 均衡化", "绿通道反转", "亮度 + 血管增强（采用）"], "1_preprocess.png")

    # 2 整图 HOG 的错例   5 同样的错例，改进后
    cases = ["fire_eye_06_img0", "fire_eye_10_img0", "fire_eye_17_img0"]
    before, after = [], []
    for q in cases:
        wrong, right = result[STEPS[0], q], result[STEPS[3], q]
        assert not wrong[1] and right[1], q
        before.append([photo(q), photo(wrong[0]), photo(right[0])])
        after.append([with_box(path[s])[0] for s in (q, right[0])] + [with_box(path[s])[2] for s in (q, right[0])])
    grid(before, ["待认证的照片", "整图 HOG 认成了（错）", "其实是这只眼"], "2_whole_errors.png")
    grid(after, ["待认证的照片", "改进后认成了（对）", "左图的视盘区域", "右图的视盘区域"], "5_fixed.png")

    # 3 平移实验
    shift_example(fire, "fire_eye_06_img0")
    shift_experiment((vistel, fire))

    # 4 视盘：照片挪动了，视盘附近的血管还是一样
    rows = []
    for a, b in (("fire_eye_05_img0", "fire_eye_05_img1"), ("fire_eye_19_img0", "fire_eye_19_img1")):
        (A, ca, _), (B, cb, _) = with_box(path[a]), with_box(path[b])
        rows.append([A, B, ca, cb])
    grid(rows, ["同一只眼：第一张", "同一只眼：第二张", "第一张的视盘区域", "第二张的视盘区域"], "4_disc.png")

    # 6 最终方案剩下的错例
    left = [p.stem for p in fire.queries if not result[STEPS[3], p.stem][1]]
    print("剩余错例", left)
    with np.load(RESULTS / "scores.npz") as z:
        S = z["FIRE_3"]
    mates = []
    for s in left:
        i = [p.stem for p in fire.queries].index(s)
        j = max((j for j, g in enumerate(fire.gallery) if fire.eye[g] == fire.eye[fire.queries[i]]), key=lambda j: S[i, j])
        mates.append(fire.gallery[j].stem)
    grid([[with_box(path[s])[0] for s in left], [with_box(path[s])[0] for s in mates]],
         [[s[5:11] for s in left], [""] * len(left)], "6_remaining.png", ["待认证", "同一只眼"])

    accuracy_bars()
    threshold(vistel, fire)
    for c in "SPA":
        for step in (STEPS[0], STEPS[3]):
            r = [result[step, p.stem][1] for p in fire.queries if c in fire.category[p]]
            print(c, step, sum(r), len(r))


if __name__ == "__main__":
    main()
