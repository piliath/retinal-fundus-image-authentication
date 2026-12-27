"""
Standardized ML/CV Preprocessing Operator Library (Pluggable on top of Clean Original RGB Images).
All operators are pure functions that NEVER modify raw files on disk, enabling clean
'V0 Raw Baseline -> V1/V2 Preprocessed Improvement' ablations across all 5 team members.

Pipeline Stages Supported:
  1. Safe I/O (Unicode Windows paths)
  2. Spatial Standardization (aspect-preserving / fixed resize)
  3. FOV Masking (binary FOV mask + eroded feature mask to suppress dark-rim artifacts)
  4. Photometric Normalization (Green channel extraction, CLAHE, Gamma correction, ImageNet tensor norm)
  5. Anatomical Geometric Alignment (Vistel OD-Fovea similarity transform, Left/Right prior, Optic Disc ROI crop)
  6. Domain Vessel Enhancement (Unsupervised multi-scale Black-Hat vessel segmentation for FIRE)
"""
import math
import numpy as np
import cv2


def imread_rgb(path: str) -> np.ndarray:
    """Load original image safely from Unicode path as RGB uint8 (H, W, 3)."""
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imread_bgr(path: str) -> np.ndarray:
    """Load original image safely from Unicode path as BGR uint8 (H, W, 3)."""
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return bgr


def imread_gray(path: str) -> np.ndarray:
    """Load single-channel mask or grayscale image safely from Unicode path."""
    data = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read grayscale image: {path}")
    return gray


def imwrite_safe(path: str, img: np.ndarray, jpeg_quality: int = 98):
    """Save image safely to Unicode path."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(path)


def apply_strict_inscribed_circle(img: np.ndarray, radius_ratio: float = 0.455) -> np.ndarray:
    """
    Remove camera aperture edge bumps/notches and inconsistent flat border cutoffs
    (which cause shortcut learning!) by masking outside a strict centered circle of
    radius = radius_ratio * min(H, W). Inner original pixels are 100% untouched.
    """
    h, w = img.shape[:2]
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    r = radius_ratio * min(h, w)
    yy, xx = np.ogrid[:h, :w]
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r * r)
    out = np.zeros_like(img)
    out[inside] = img[inside]
    return out


def resize_image(img: np.ndarray, size: int = 512, is_mask: bool = False) -> np.ndarray:
    """Resize square fundus image/mask to standard working resolution."""
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(img, (size, size), interpolation=interp)


def compute_fov_masks(bgr: np.ndarray, erode_frac: float = 0.03):
    """
    Generate both:
      - fov_mask: exact valid circular fundus region (0/255)
      - feature_mask: inward-eroded FOV mask (0/255) removing artificial dark-rim edges for keypoint detectors
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    mask = (gray > 8).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8) * 255
    r = max(3, int(min(mask.shape[:2]) * erode_frac))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    feature_mask = cv2.erode(mask, k_erode)
    return mask, feature_mask


def extract_green_clahe(bgr: np.ndarray, clip_limit: float = 2.0, grid: int = 8,
                        gamma: float = 1.0) -> np.ndarray:
    """Green-channel extraction (highest blood-vessel contrast) + CLAHE (+ optional Gamma)."""
    g = bgr[:, :, 1] if bgr.ndim == 3 else bgr
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    out = clahe.apply(g)
    if abs(gamma - 1.0) > 1e-4:
        inv = 1.0 / gamma
        lut = np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)
    return out


def predict_is_left_eye(odf: dict) -> bool:
    """Anatomical prior: left eye has optic disc to the left of fovea (100% accuracy on Vistel)."""
    ox = (odf["optic"]["x0"] + odf["optic"]["x1"]) * 0.5
    return ox < odf["fovea"]["x"]


def align_vistel_geometry(img: np.ndarray, odf: dict, is_left: bool,
                          mode: str = "od_1.0x", out_size: int = 512,
                          is_mask: bool = False) -> np.ndarray:
    """
    Anatomical geometric alignment using Vistel odfovea.json:
      - 'rot'          : rotation-only around image center
      - 'sim'          : full 2D similarity alignment (rotation + scale + translation)
      - 'od_1.0x'      : aligned Optic Disc ROI crop (1.0x OD diameter)
      - 'od_2.5x'      : aligned Peripapillary Optic Disc ROI crop (2.5x OD diameter)
    """
    h, w = img.shape[:2]
    o, f = odf["optic"], odf["fovea"]
    ox = (o["x0"] + o["x1"]) * 0.5 * w
    oy = (o["y0"] + o["y1"]) * 0.5 * h
    fx, fy = f["x"] * w, f["y"] * h
    od_d = ((o["x1"] - o["x0"]) * w + (o["y1"] - o["y0"]) * h) * 0.5

    dx, dy = (fx - ox, fy - oy) if is_left else (ox - fx, oy - fy)
    angle = math.degrees(math.atan2(dy, dx))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    bval = 0 if img.ndim == 2 else (0, 0, 0)

    if mode == "rot":
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        res = cv2.warpAffine(img, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=bval)
        return resize_image(res, out_size, is_mask=is_mask)

    if mode == "sim":
        src = np.array([[ox, oy], [fx, fy]], dtype=np.float32)
        dst = np.array([[0.30 * out_size, 0.50 * out_size], [0.70 * out_size, 0.50 * out_size]], dtype=np.float32) \
            if is_left else np.array([[0.70 * out_size, 0.50 * out_size], [0.30 * out_size, 0.50 * out_size]], dtype=np.float32)
        s_vec, d_vec = src[1] - src[0], dst[1] - dst[0]
        scale = np.linalg.norm(d_vec) / (np.linalg.norm(s_vec) + 1e-6)
        theta = math.atan2(d_vec[1], d_vec[0]) - math.atan2(s_vec[1], s_vec[0])
        ca, sa = math.cos(theta) * scale, math.sin(theta) * scale
        tx = dst[0, 0] - (ca * src[0, 0] - sa * src[0, 1])
        ty = dst[0, 1] - (sa * src[0, 0] + ca * src[0, 1])
        M = np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)
        return cv2.warpAffine(img, M, (out_size, out_size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=bval)

    if mode.startswith("od_"):
        mult = float(mode.replace("od_", "").replace("x", ""))
        roi_d = od_d * mult
        scale = out_size / (roi_d + 1e-6)
        M = cv2.getRotationMatrix2D((ox, oy), angle, scale)
        M[0, 2] += out_size * 0.5 - ox
        M[1, 2] += out_size * 0.5 - oy
        return cv2.warpAffine(img, M, (out_size, out_size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=bval)

    raise ValueError(f"Unsupported mode: {mode}")


def segment_vessels_blackhat(bgr: np.ndarray, feature_mask: np.ndarray,
                             percentile: float = 88.5, min_area: int = 25) -> np.ndarray:
    """Unsupervised multi-scale Black-Hat vessel segmentation (for FIRE)."""
    g = extract_green_clahe(bgr, clip_limit=2.5, grid=8)
    g_blur = cv2.GaussianBlur(g, (3, 3), 0)
    resp = np.zeros_like(g_blur, dtype=np.float32)
    for ksize in (7, 11, 15, 21):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        resp = np.maximum(resp, cv2.morphologyEx(g_blur, cv2.MORPH_BLACKHAT, kernel).astype(np.float32))
    valid = feature_mask > 0
    if not np.any(valid):
        return np.zeros_like(g, dtype=np.uint8)
    thr = np.percentile(resp[valid], percentile)
    vessel = ((resp >= thr) & valid).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    vessel = cv2.morphologyEx(vessel, cv2.MORPH_CLOSE, k3)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(vessel, connectivity=8)
    clean = np.zeros_like(vessel)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return clean


def to_imagenet_tensor(img: np.ndarray, size: int = 224):
    """Convert RGB or Grayscale uint8 image to normalized float32 tensor (3, H, W) for PyTorch CNNs."""
    import torch
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = img
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb - mean) / std
    return torch.from_numpy(norm.transpose(2, 0, 1))
