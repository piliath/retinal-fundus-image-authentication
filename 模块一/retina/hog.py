"""HOG 特征（记录每个小格里线条的方向）和相似度计算。"""
import cv2
import numpy as np


def crop(img, center, side, size=128, interp=cv2.INTER_AREA):
    """以 center 为中心裁出边长 side 的正方形，缩放到 size×size，越界处补黑。"""
    # 裁剪框的边长和左上角
    s = int(round(side))
    x, y = int(round(center[0] - s / 2)), int(round(center[1] - s / 2))
    # 先在四周补一圈黑边，这样框超出图片也能裁
    big = cv2.copyMakeBorder(img, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(big[y + s:y + 2 * s, x + s:x + 2 * s], (size, size), interpolation=interp)


def hog(img, mask, cell=16, bins=9):
    """128×128 的图 → 8×8 个格子，每格统计 9 个方向 → 相邻 2×2 格归一化 → 7×7×36。"""
    # 第 1 步：算每个像素的梯度，也就是线条有多明显（mag）、朝哪个方向（ang）
    f = img.astype(np.float32)
    dx, dy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(dx, dy)
    mag[cv2.erode(mask, np.ones((5, 5), np.uint8)) == 0] = 0      # 去掉眼底圆边，它每张图都有
    ang = np.mod(np.arctan2(dy, dx), np.pi) * (bins / np.pi)
    # 第 2 步：把 0~180 度分成 9 个方向；落在两个方向之间的，按远近分给两边
    low, frac = np.floor(ang).astype(int) % bins, ang - np.floor(ang)
    # 第 3 步：每个 16×16 的小格各自统计，9 个方向上分别有多少线条
    n = img.shape[0] // cell
    ys, xs = np.indices(img.shape)
    idx = (ys // cell * n + xs // cell) * bins
    hist = np.zeros(n * n * bins)
    np.add.at(hist, (idx + low).ravel(), (mag * (1 - frac)).ravel())
    np.add.at(hist, (idx + (low + 1) % bins).ravel(), (mag * frac).ravel())
    hist = hist.reshape(n, n, bins)
    # 第 4 步：相邻 2×2 格合在一起归一化，减少照片明暗不同的影响
    out = np.zeros((n - 1, n - 1, 4 * bins), np.float32)
    for y in range(n - 1):
        for x in range(n - 1):
            v = hist[y:y + 2, x:x + 2].ravel()
            # 限制最大值，避免一条特别亮的血管盖过其他血管
            v = np.minimum(v / (np.linalg.norm(v) + 1e-6), 0.2)
            out[y, x] = v / (np.linalg.norm(v) + 1e-6)
    return out


def _unit(a):
    # 每张照片的特征拉成一长串数字，再把长度缩放成 1
    a = a.reshape(len(a), -1)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def similarity(Q, G, shift=0):
    """余弦相似度：两张照片的 HOG 特征有多像。

    HOG 只负责把图变成一串数字，像不像由这里来算：把两串数字看成两个箭头，
    方向完全一致为 1，越不像越低，也可能是负数。它不是概率。
    返回一张表：每行一张查询照片，每列一张图库照片。
    shift>0 时允许上下左右各挪 shift 格，取最像的一次。
    """
    mean = G.mean(0)                                  # 减去所有眼底共有的部分
    Q, G = Q - mean, G - mean
    # h、w 是特征的格数；best 记录目前为止的最高相似度，先设成负无穷
    h, w = Q.shape[1:3]
    best = np.full((len(Q), len(G)), -np.inf, np.float32)
    # 每种挪法都试一遍，shift=0 时只比较原位置
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            # 挪动后只比较两张图重叠的那部分格子
            q = Q[:, max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            g = G[:, max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
            # 长度都是 1 的两串数字，对应相乘再相加（@）就是余弦相似度；保留最高的一次
            best = np.maximum(best, _unit(q) @ _unit(g).T)
    return best
