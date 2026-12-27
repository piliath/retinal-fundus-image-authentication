"""自动定位视盘：找"比周围亮、血管密、血管都指向它"的位置。"""
import cv2
import numpy as np

from .preprocess import blur_inside, line_response

N = 192
# 三条线索的权重，用 Vistel 一半员工的视盘标注拟合得到
W_BRIGHT, W_DENSE, W_POINT = 0.7953, 1.1383, 0.9651


def find_disc(img, mask):
    """返回视盘中心 (x, y)，单位是 img 的像素。"""
    # 缩小到 192×192 加快速度；取绿通道（血管最清楚），取对数减轻明暗不均
    g = np.log(cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA)[..., 1].astype(np.float32) + 8)
    m = (cv2.resize(mask, (N, N), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    R = np.sqrt(m.sum() / np.pi)
    g = np.where(m > 0, g, blur_inside(g, m, 4))

    # 线索 1：比周围亮
    bright = blur_inside(g, m, 0.07 * R) - blur_inside(g, m, 0.25 * R)

    # 线索 2：血管密
    (v1, a1), (v2, a2) = line_response(g, 1.2), line_response(g, 2.0)
    vessel, angle = np.maximum(v1, v2), np.where(v2 > v1, a2, a1)
    inner = cv2.erode(m, np.ones((5, 5)))
    vessel = vessel * inner
    vessel = np.minimum(vessel / (np.quantile(vessel[inner > 0], 0.97) + 1e-6), 1)
    vessel[vessel < 0.25] = 0
    dense = blur_inside(vessel, m, 0.10 * R)

    # 线索 3：周围血管的走向都指向它
    h = (int(1.4 * R) | 1) // 2
    y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
    dist, direction = np.hypot(x, y) / R, np.arctan2(y, x)
    ring = np.exp(-((dist - 0.425) / 0.275) ** 2 * 1.5) * (dist > 0.03)
    ring /= ring.sum()
    conv = lambda a, k: cv2.filter2D(a.astype(np.float32), cv2.CV_32F, k.astype(np.float32),
                                     borderType=cv2.BORDER_CONSTANT)
    point = (conv(vessel * np.cos(2 * angle), ring * np.cos(2 * direction))
             + conv(vessel * np.sin(2 * angle), ring * np.sin(2 * direction))) / np.maximum(conv(m, ring), 0.35)

    # 三条线索各自标准化后加权相加，得分最高的位置就是视盘中心
    norm = lambda a: (a - a[m > 0].mean()) / (a[m > 0].std() + 1e-6)
    score = W_BRIGHT * norm(bright) + W_DENSE * norm(dense) + W_POINT * norm(point)
    score[m == 0] = -np.inf
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    # 换算回原图的坐标
    return (cx + 0.5) * img.shape[1] / N, (cy + 0.5) * img.shape[0] / N
