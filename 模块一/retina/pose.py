"""眼球方向：视盘 → 黄斑（中央的暗斑）的连线。用来把所有眼睛转正、摆到同一位置。"""
import cv2
import numpy as np

from .preprocess import blur_inside, circle


def find_macula(img, mask, disc):
    """在视盘左右两侧、离视盘约 0.7 个半径处找最暗的斑。返回 (x, y)；没拍到或看不清时返回 None。"""
    R = circle(mask)[2]
    m = (mask > 0).astype(np.float32)
    g = np.log(img[..., 1].astype(np.float32) + 8)
    dark = blur_inside(g, m, 0.30 * R) - blur_inside(g, m, 0.07 * R)      # 比周围暗多少
    # 每个像素到视盘的距离（几个半径）和倾斜角度
    y, x = np.indices(mask.shape)
    dx, dy = x - disc[0], y - disc[1]
    dist, tilt = np.hypot(dx, dy) / R, np.degrees(np.arctan2(dy, np.abs(dx)))
    # 不在眼底边缘附近找，边缘本来就暗
    inside = cv2.erode(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), np.ones((3, 3)),
                       iterations=int(0.10 * R))[1:-1, 1:-1] > 0
    # 黄斑通常离视盘约 0.72 个半径、低约 6 度，越符合权重越大
    prior = np.exp(-((dist - 0.72) / 0.12) ** 2 / 2 - ((tilt - 6) / 12) ** 2 / 2)
    # 既要够暗又要位置合理；最高分仍很低就当作没找到
    score = np.where(inside & (np.abs(tilt) < 35), dark * prior, -1)
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    return (float(cx), float(cy)) if score[cy, cx] > 0.05 else None


TILT = 6        # 黄斑通常比视盘低约 6°，把所有眼睛都转到这个角度


def rotate(img, center, angle):
    """绕 center 旋转（正数为逆时针），画布加大一倍以免转出去。返回 (新图, center 的新位置)。"""
    h, w = img.shape[:2]
    # 旋转矩阵，再平移到加大的画布中间
    M = cv2.getRotationMatrix2D(center, angle, 1)
    M[:, 2] += (w / 2, h / 2)
    # 遮罩只有 0 和 255，不能插值出中间值
    flag = cv2.INTER_NEAREST if img.ndim == 2 and set(np.unique(img[::7, ::7])) <= {0, 255} else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (2 * w, 2 * h), flags=flag), (center[0] + w / 2, center[1] + h / 2)


def pose(img, mask, disc):
    """返回 (需要转多少度才摆正, 黄斑在视盘的哪一侧 ±1)。找不到黄斑就不转。"""
    mac = find_macula(img, mask, disc)
    if mac is None:
        return 0.0, 1 if disc[0] < circle(mask)[0] else -1
    # 视盘到黄斑的连线：先看黄斑在哪一侧，再算离标准角度差多少
    dx, dy = mac[0] - disc[0], mac[1] - disc[1]
    side = 1 if dx > 0 else -1
    return side * (np.degrees(np.arctan2(dy, abs(dx))) - TILT), side
