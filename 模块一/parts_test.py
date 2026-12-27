"""补充实验：HOG 靠什么认人？把视盘区域拆成"血管"和"视盘轮廓"两部分分别检验。

  python parts_test.py         约半分钟；数据不在桌面时加 --data-dir
实验 1：同一只眼的得分，有多少来自血管、多少来自视盘轮廓
实验 2：只留一样、去掉一样、两样都去掉，看还认不认得出来
输出：results/score_share.csv、results/parts.csv、figures/11_parts.png
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from figures import OUT, RGB, grid
from main import DISC_SIDE, SHIFT
from retina.data import DATA_DIR, load
from retina.disc import find_disc
from retina.hog import crop, hog, similarity
from retina.preprocess import circle, enhance_vessels, eye_mask, line_response, read
from rotate_test import save

PARTS = ["原来的图", "只留血管", "只留视盘轮廓", "去掉视盘轮廓", "去掉血管", "两样都去掉", "对照：全是随机纹理"]
NEAREST = cv2.INTER_NEAREST


def thicken(area, size):
    """把区域向外扩大一点。"""
    return cv2.dilate(area.astype(np.uint8), np.ones((size, size))) > 0


def find_outline(img, vessels, disc, R):
    """找视盘轮廓。返回 (轮廓点, 每个像素是否属于轮廓)。"""
    # 三种尺度找线条，记下每个像素上最强的那条线的走向
    light = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    strength, angle = np.zeros_like(light), np.zeros_like(light)
    for sigma in (1.5, 2.5, 4.0):
        s, a = line_response(light, sigma)
        angle = np.where(s > strength, a, angle)
        strength = np.maximum(s, strength)
    theta, radii = np.linspace(0, 2 * np.pi, 72, endpoint=False), np.linspace(0.10, 0.30, 41) * R

    def ring(center):
        """以 center 为圆心，看各个角度、各个半径上"沿着圆周走"的线条有多强。血管是穿过圆周的，会被排除。"""
        x = (center[0] + np.outer(radii, np.cos(theta))).astype(np.float32)
        y = (center[1] + np.outer(radii, np.sin(theta))).astype(np.float32)
        along = np.abs(np.sin(cv2.remap(angle, x, y, cv2.INTER_NEAREST) - theta)) ** 4
        return cv2.remap(vessels.astype(np.float32), x, y, cv2.INTER_LINEAR) * along

    # 第 1 步：在视盘中心附近试不同的圆心和半径，找最吻合的圆
    best = (-1, None, None)
    for dx in np.arange(-0.10, 0.101, 0.025) * R:
        for dy in np.arange(-0.10, 0.101, 0.025) * R:
            center = (disc[0] + dx, disc[1] + dy)
            fit = np.convolve(np.minimum(ring(center), 150).mean(1), [0.25, 0.5, 0.25], "same")
            if fit.max() > best[0]:
                best = (fit.max(), center, radii[fit.argmax()])
    _, center, r0 = best
    # 第 2 步：视盘不是正圆，用一条平滑曲线微调每个角度的半径
    near = ring(center) * np.exp(-((radii[:, None] - r0) / (0.035 * R)) ** 2 / 2)
    offset, weight = radii[near.argmax(0)] - r0, np.minimum(near.max(0), 120) + 3
    B = np.stack([np.ones(72)] + [f(k * theta) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)
    smooth = np.diag([0] + [weight.sum() * 0.03] * 6)
    r = r0 + B @ np.linalg.solve(B.T @ (B * weight[:, None]) + smooth, B.T @ (weight * offset))
    points = np.stack([center[0] + r * np.cos(theta), center[1] + r * np.sin(theta)], 1)
    # 第 3 步：离曲线很近、走向又沿着曲线的像素，算作轮廓
    y, x = np.indices(vessels.shape)
    t = np.arctan2(y - center[1], x - center[0])
    distance = np.hypot(x - center[0], y - center[1]) - np.interp(t % (2 * np.pi), np.r_[theta, 2 * np.pi], np.r_[r, r[0]])
    return points, (np.abs(distance) < 0.055 * R) & (np.abs(np.sin(angle - t)) > 0.75)


def split(img, mask, vessels, disc, R):
    """返回 (轮廓点, 轮廓像素, 血管像素)。"""
    points, outline = find_outline(img, vessels, disc, R)
    # 够亮、连成片的粗线条里，除去轮廓，剩下的就是血管
    _, label, stats, _ = cv2.connectedComponentsWithStats((vessels > 60).astype(np.uint8))
    thick = np.isin(label, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 60))
    return points, outline, thick & ~outline


def variants(img, mask, vessels, disc, R, seed):
    """做出 PARTS 里的每一种图，返回 {名字: (图, 裁剪中心)}。"""
    points, outline, vessel = split(img, mask, vessels, disc, R)
    # 只留血管：其余涂黑，去掉零碎小块
    _, label, stats, _ = cv2.connectedComponentsWithStats(((vessels * vessel) > 0).astype(np.uint8))
    only_vessel = vessels * np.isin(label, 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 40))
    # 只留轮廓：重新画一条粗细、亮度都一样的线，只剩形状；并以轮廓为中心裁剪，避免位置透露信息
    only_outline = np.zeros_like(vessels)
    cv2.polylines(only_outline, [np.round(points * 16).astype(np.int32)], True, 200, max(2, int(0.035 * R)), cv2.LINE_AA, 4)
    only_outline = cv2.GaussianBlur(only_outline, (0, 0), 1.5)
    only_outline[mask == 0] = 0
    # 去掉的地方不能涂黑（黑洞的形状会暴露血管），用和背景差不多亮的随机纹理填上
    noise = np.random.default_rng(seed).normal(0, 1, vessels.shape).astype(np.float32)
    noise = line_response(cv2.GaussianBlur(noise, (0, 0), 1), 2)[0]
    back = vessels[~thicken(outline | vessel, 7) & (mask > 0)]
    noise = np.clip((noise - noise.mean()) / noise.std() * back.std() + back.mean(), 0, 255).astype(np.uint8)
    noise[mask == 0] = 0
    fill = lambda area: np.where(area, noise, vessels)
    return dict(zip(PARTS, [
        (vessels, disc), (only_vessel, disc), (only_outline, tuple(points.mean(0))),
        (fill(thicken(outline, 7) & ~vessel), disc), (fill(thicken(vessel, 7) & ~outline), disc),
        (fill(thicken(outline | vessel, 7)), disc), (noise, disc)]))


def line_share(img, mask, vessels, disc, R):
    """HOG 的每一块里，线条有多少属于 血管 / 视盘轮廓 / 其他。返回 (3×7×7 的线条量, 3 类各占多少面积)。"""
    _, outline, vessel = split(img, mask, vessels, disc, R)
    side = DISC_SIDE * R
    small = lambda a: cv2.dilate(crop(a.astype(np.uint8) * 255, disc, side, interp=NEAREST), np.ones((3, 3))) > 0
    outline, vessel = small(outline & (vessels > 30)), small(vessel)
    # 和 hog() 一样算梯度、去掉眼底圆边
    v = crop(vessels, disc, side).astype(np.float32)
    mag = np.hypot(cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=1))
    mag[cv2.erode(crop(mask, disc, side, interp=NEAREST), np.ones((5, 5))) == 0] = 0
    kinds, amount = (vessel & ~outline, outline, ~vessel & ~outline), []
    for kind in kinds:
        c = (mag * kind).reshape(8, 16, 8, 16).sum((1, 3))                        # 每个小格的线条量
        amount.append(c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:])          # 相邻 2×2 格合成一块
    return np.stack(amount), [k.mean() for k in kinds]


def features(job):
    path, seed = job
    img = read(path)
    mask = eye_mask(img)
    vessels, disc, R = enhance_vessels(img, mask), find_disc(img, mask), circle(mask)[2]
    side = DISC_SIDE * R
    out = {k: hog(crop(v, c, side), crop(mask, c, side, interp=NEAREST))
           for k, (v, c) in variants(img, mask, vessels, disc, R, seed).items()}
    out["线条"], out["面积"] = line_share(img, mask, vessels, disc, R)
    return out


def score_share(Q, G, same):
    """把每对同眼照片的余弦相似度拆开：血管、视盘轮廓、其他各贡献多少。"""
    q, g = (np.stack([f["原来的图"] for f in F]) for F in (Q, G))
    q, g = q - g.mean(0), g - g.mean(0)
    unit = lambda a: a / np.linalg.norm(a.reshape(len(a), -1), axis=1)[:, None, None, None]
    q, g = unit(q), unit(g)
    S = np.where(same, np.einsum("iyxc,jyxc->ij", q, g), -1)      # 只看同一只眼，取最像的一张
    block = (q * g[S.argmax(1)]).sum(-1)                          # 每一块对得分的贡献，加起来就是得分
    amount = np.stack([f["线条"] for f in Q])
    kind = amount / (amount.sum(1, keepdims=True) + 1e-6)         # 每一块里三类线条的比例
    share = (kind * block[:, None]).sum((2, 3)) / S.max(1)[:, None]
    return share[S.max(1) >= 0.45]                                # 只统计达到阈值的，太低的分没有拆的意义


def draw(path):
    img = read(path)
    mask = eye_mask(img)
    vessels, disc, R = enhance_vessels(img, mask), find_disc(img, mask), circle(mask)[2]
    _, outline, vessel = split(img, mask, vessels, disc, R)
    paint = np.repeat((vessels // 3)[..., None], 3, 2)
    paint[vessel], paint[outline & (vessels > 30)] = (37, 125, 224), (244, 114, 48)      # 蓝：血管，橙：轮廓
    show = lambda v, c=disc: crop(v, c, DISC_SIDE * R, 300)
    V = variants(img, mask, vessels, disc, R, 0)
    grid([[RGB(show(img)), show(paint), show(V[PARTS[0]][0]), show(V[PARTS[1]][0])],
          [show(*V[PARTS[2]])] + [show(V[k][0]) for k in PARTS[3:6]]],
         [["原图", "蓝：血管　橙：视盘轮廓", PARTS[0], PARTS[1]], PARTS[2:6]], "11_parts.png", size=2.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    data_dir = ap.parse_args().data_dir
    OUT.mkdir(exist_ok=True)
    table, share, area = {k: {"送进 HOG 的图": k} for k in PARTS}, [], []
    with ProcessPoolExecutor() as pool:
        for name in ("Vistel", "FIRE"):
            ds = load(name, data_dir)
            n = len(ds.queries)
            F = list(pool.map(features, [(p, i) for i, p in enumerate(ds.queries + ds.gallery)], chunksize=4))
            Q, G = F[:n], F[n:]
            same = np.array([[ds.eye[q] == ds.eye[g] for g in ds.gallery] for q in ds.queries])
            # 实验 1：拆开得分
            share.append(score_share(Q, G, same))
            area += [f["面积"] for f in Q]
            # 实验 2：每种图都重新认一遍，并记下同一只眼、最像的别人各得多少分
            for k in PARTS:
                S = similarity(np.stack([f[k] for f in Q]), np.stack([f[k] for f in G]), SHIFT)
                ok = same[np.arange(n), S.argmax(1)].sum()
                table[k][name] = f"{100 * ok / n:.1f}% ({ok}/{n})"
                table[k][f"{name} 同一只眼得分"] = f"{np.where(same, S, -1).max(1).mean():.2f}"
                table[k][f"{name} 最像的别人得分"] = f"{np.where(same, -1, S).max(1).mean():.2f}"
    rows = [{"部分": k, "占得分": f"{100 * np.concatenate(share).mean(0)[i]:.0f}%", "占面积": f"{100 * np.mean(area, 0)[i]:.0f}%"}
            for i, k in enumerate(("血管", "视盘轮廓", "其他"))]
    print("统计得分来源的照片数", len(np.concatenate(share)))
    save("score_share.csv", rows)
    save("parts.csv", list(table.values()))
    draw(next(p for p in ds.queries if p.stem == "fire_eye_10_img0"))


if __name__ == "__main__":
    main()
