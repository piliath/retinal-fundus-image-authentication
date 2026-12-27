"""预处理：统一尺寸 → 找出圆形眼底区域 → 取亮度通道并增强血管。"""
import cv2
import numpy as np

SIZE = 512


def read(path):
    """读图并缩放到 512×512（imdecode 支持中文路径）。"""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    s = SIZE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def eye_mask(img):
    """圆形眼底区域（255）和黑边（0）。"""
    # 比较亮的像素算眼底，黑边很暗
    m = (cv2.GaussianBlur(img.max(axis=2), (5, 5), 0) > 20).astype(np.uint8)
    # 只留最大的一块，去掉零星亮点
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # 补上小缺口，再把轮廓里面填满
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, contours, -1, 255, cv2.FILLED)
    # 往里收一点，避开边缘的亮圈
    return cv2.erode(out, np.ones((5, 5), np.uint8))


def circle(mask):
    """眼底区域的圆心和半径。"""
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean(), np.sqrt(len(xs) / np.pi)


def blur_inside(a, m, sigma):
    """只用眼底区域内的像素做高斯模糊，黑边不参与。"""
    return cv2.GaussianBlur(a * m, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-3)


def line_response(img, sigma):
    """Hessian：暗的细线（血管）处响应大。返回 (强度, 血管走向)。"""
    g = cv2.GaussianBlur(img, (0, 0), sigma)
    # 三个二阶导数：亮度在横、竖、斜方向上弯曲得多厉害
    xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    # 暗的细线在垂直于它的方向上弯曲最厉害，取这个最大值
    strength = 0.5 * (xx + yy + np.sqrt((xx - yy) ** 2 + 4 * xy ** 2))
    return sigma ** 2 * np.maximum(strength, 0), 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2


def _stretch(a, mask, high):
    # 按眼底内的亮度范围拉伸到 0~255，忽略最暗和最亮的极端值
    lo, hi = np.percentile(a[mask > 0], [1, high])
    return np.clip((a - lo) * 255 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)


def enhance_vessels(img, mask):
    """亮度通道（Lab 的 L）+ Hessian 血管增强 → 血管亮、背景暗的灰度图。"""
    # 取亮度通道，黑边用附近亮度填上，避免眼底边缘被当成血管
    light = _stretch(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32), mask, 99).astype(np.float32)
    light = np.where(mask > 0, light, blur_inside(light, (mask > 0).astype(np.float32), 20))
    # 用细、中、粗三种尺度找血管，每个像素取最强的一次
    out = _stretch(np.max([line_response(light, s)[0] for s in (1.5, 2.5, 4.0)], axis=0), mask, 99.5)
    out[mask == 0] = 0
    return out
