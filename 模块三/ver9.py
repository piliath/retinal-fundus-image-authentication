from pathlib import Path
import warnings

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ========================= 1. 参数配置 =========================

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "raw_data"
OUTPUT_ROOT = BASE_DIR / "results_v9"

IMAGE_SIZE = 768

# v8 核心改进：按数据集分层配置掩码策略，并加入关键点保底回退与统一圆心/半径统计口径
MASK_MODE = "adaptive_circle"   # "adaptive_circle" | "fixed_circle"
ADAPTIVE_RADIUS_SCALE = 0.97    # 默认缩放
ADAPTIVE_ERODE_PIXELS = 6       # 默认内缩像素
FOREGROUND_LUMA_THRESHOLD = 18  # 判定非黑背景的亮度阈值

DATASET_MASK_POLICY = {
    "FIRE": {
        "mask_mode": "adaptive_circle",
        "radius_ratio": 0.495,
        "adaptive_scale": 0.985,  # v9: 进一步降低对 gray ransac / green ratio 的误伤
        "erode_px": 3,
        "min_keypoints": 45,
        "min_retention_rate": 0.60,
    },
    "VISTEL": {
        "mask_mode": "adaptive_circle",
        "radius_ratio": 0.495,
        "adaptive_scale": 0.975,
        "erode_px": 5,
        "min_keypoints": 80,
        "min_retention_rate": 0.68,
    },
}

FIRE_MASK_RATIO = 0.495
VISTEL_MASK_RATIO = 0.495
CIRCLE_ERODE_PIXELS = 4
FILTER_KEYPOINTS_WITH_MASK = True  # 提取后二次按掩码过滤关键点/描述子

USE_CLAHE_ON_GREEN = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

SIFT_NFEATURES = 2500
SIFT_CONTRAST_THRESHOLD = 0.025
SIFT_EDGE_THRESHOLD = 10
SIFT_SIGMA = 1.6

LOWE_RATIO = 0.75
BASELINE_DISTANCE = 300.0
RUN_GREEN_EXPERIMENT = True

QUICK_TEST = False
MAX_NEGATIVE_PAIRS = 1000
RANDOM_SEED = 42

METHODS = ["baseline", "ratio", "crosscheck", "ransac"]
MAX_DRAW_MATCHES = 80
BORDER_RING_PX = 18

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False


# ========================= 2. 数据集读取 =========================

def find_manifest(root: Path, filename: str) -> Path:
    files = list(root.rglob(filename))
    if not files:
        raise FileNotFoundError(
            f"在 {root.resolve()} 下找不到 {filename}，请检查 DATA_ROOT。"
        )
    return sorted(files, key=lambda p: len(p.parts), reverse=True)[0]


def resolve_image_path(manifest_dir: Path, relative_path: str,
                       clean_name: str = "") -> Path:
    p = manifest_dir / str(relative_path).replace("\\", "/")
    if p.exists():
        return p
    if clean_name:
        matches = list(manifest_dir.rglob(clean_name))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"找不到图像：relative_path={relative_path}, clean_name={clean_name}"
    )


def load_fire():
    manifest_path = find_manifest(DATA_ROOT / "FIRE", "manifest_unique.csv")
    df = pd.read_csv(manifest_path)

    required = {"eye_id", "clean_split", "rel_split_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"FIRE 清单缺少字段：{missing}")

    records = []
    for _, row in df.iterrows():
        split = str(row["clean_split"]).strip().lower()
        if split not in {"query", "gallery"}:
            continue

        image_path = resolve_image_path(
            manifest_path.parent,
            row["rel_split_path"],
            str(row.get("unique_id", "")) + ".png"
        )
        records.append({
            "dataset": "FIRE",
            "image_id": str(row.get("unique_id", image_path.stem)),
            "eye_id": str(row["eye_id"]),
            "split": split,
            "path": image_path,
        })

    return pd.DataFrame(records), manifest_path


def load_vistel():
    manifest_path = find_manifest(DATA_ROOT / "VISTEL", "manifest.csv")
    df = pd.read_csv(manifest_path)

    required = {"eye_id", "split", "rel_img_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"VISTEL 清单缺少字段：{missing}")

    records = []
    for _, row in df.iterrows():
        split = str(row["split"]).strip().lower()
        if split not in {"query", "gallery"}:
            continue

        image_path = resolve_image_path(
            manifest_path.parent,
            row["rel_img_path"],
            str(row.get("clean_name", ""))
        )
        records.append({
            "dataset": "VISTEL",
            "image_id": str(row.get("image_id", image_path.stem)),
            "eye_id": str(row["eye_id"]),
            "split": split,
            "path": image_path,
        })

    return pd.DataFrame(records), manifest_path


# ========================= 3. 圆形掩码与预处理 =========================

def get_mask_radius(height, width, radius_ratio,
                    erode_px=CIRCLE_ERODE_PIXELS):
    """返回实际掩码半径，统一供掩码、统计和可视化使用。"""
    return max(
        1,
        int(min(height, width) * radius_ratio) - int(erode_px)
    )


def estimate_fundus_circle(gray: np.ndarray, radius_ratio: float,
                           adaptive_scale: float = ADAPTIVE_RADIUS_SCALE,
                           erode_px: int = ADAPTIVE_ERODE_PIXELS):
    """
    从眼底灰度图估计前景圆心 (cx, cy) 与半径 r；
    若前景轮廓不可靠，则回退到图像中心与 radius_ratio 对应的圆。
    """
    h, w = gray.shape[:2]
    fallback_center = (w / 2.0, h / 2.0)
    fallback_radius = float(get_mask_radius(h, w, radius_ratio, CIRCLE_ERODE_PIXELS))

    fg = (gray > FOREGROUND_LUMA_THRESHOLD).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback_center, fallback_radius

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 0.15 * h * w:
        return fallback_center, fallback_radius

    (cx, cy), r = cv2.minEnclosingCircle(largest)
    if r < 0.20 * min(h, w):
        return fallback_center, fallback_radius

    eff_r = max(1.0, r * adaptive_scale - erode_px)
    return (float(cx), float(cy)), float(eff_r)


def make_circle_mask(height: int, width: int, radius_ratio: float,
                     erode_px: int = CIRCLE_ERODE_PIXELS,
                     center=None, radius=None) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if center is None:
        center = (width // 2, height // 2)
    if radius is None:
        radius = get_mask_radius(height, width, radius_ratio, erode_px)
    c_int = (int(round(center[0])), int(round(center[1])))
    r_int = max(1, int(round(radius)))
    cv2.circle(mask, c_int, r_int, 255, thickness=-1)
    return mask


def filter_keypoints_by_mask(keypoints, descriptors, mask: np.ndarray):
    """按掩码像素值二次过滤关键点与对应描述子，保证掩码外关键点必然被移除。"""
    if mask is None or not keypoints:
        return list(keypoints) if keypoints else [], descriptors

    h, w = mask.shape[:2]
    kept_kp = []
    kept_idx = []
    for i, kp in enumerate(keypoints):
        x = int(round(kp.pt[0]))
        y = int(round(kp.pt[1]))
        if 0 <= x < w and 0 <= y < h and mask[y, x] > 0:
            kept_kp.append(kp)
            kept_idx.append(i)

    if descriptors is None or len(descriptors) == 0:
        return kept_kp, None
    if not kept_idx:
        return [], None
    return kept_kp, descriptors[kept_idx]


def apply_clahe(channel: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID_SIZE
    )
    return clahe.apply(channel)


def read_and_resize(path: Path, radius_ratio: float, use_mask=True, policy=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV 无法读取图像：{path}")

    image = cv2.resize(
        image, (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    green = image[:, :, 1].copy()

    if USE_CLAHE_ON_GREEN:
        green = apply_clahe(green)

    pol = policy or {}
    mode = pol.get("mask_mode", MASK_MODE)
    a_scale = pol.get("adaptive_scale", ADAPTIVE_RADIUS_SCALE)
    e_px = pol.get("erode_px", ADAPTIVE_ERODE_PIXELS)

    mask_center = (IMAGE_SIZE / 2.0, IMAGE_SIZE / 2.0)
    mask_radius = float(get_mask_radius(IMAGE_SIZE, IMAGE_SIZE, radius_ratio, e_px))

    if use_mask:
        if mode == "adaptive_circle":
            mask_center, mask_radius = estimate_fundus_circle(
                gray, radius_ratio, adaptive_scale=a_scale, erode_px=e_px
            )
        circle_mask = make_circle_mask(
            IMAGE_SIZE, IMAGE_SIZE,
            radius_ratio, e_px,
            center=mask_center, radius=mask_radius
        )
    else:
        circle_mask = None

    return gray, green, circle_mask, mask_center, mask_radius


def create_sift():
    return cv2.SIFT_create(
        nfeatures=SIFT_NFEATURES,
        contrastThreshold=SIFT_CONTRAST_THRESHOLD,
        edgeThreshold=SIFT_EDGE_THRESHOLD,
        sigma=SIFT_SIGMA
    )


# ========================= 4. 关键点区域统计 =========================

def count_border_keypoints(keypoints, radius_ratio,
                            ring_px=BORDER_RING_PX,
                            use_mask=False,
                            mask_center=None,
                            mask_radius=None):
    """
    将关键点分为：
    inner：掩码圆内、边缘保护带以内的关键点；
    ring：实际掩码边界内侧 ring_px 范围内的关键点；
    outer：实际掩码半径以外的关键点。

    注意：Baseline 没有掩码，outer 表示落在目标圆形区域外的关键点；
    Mask 模式正常情况下 outer 应为 0。
    """
    total = len(keypoints)
    if total == 0:
        return {
            "total": 0,
            "inner": 0,
            "ring": 0,
            "outer": 0,
            "ring_ratio": 0.0,
            "outer_ratio": 0.0,
        }

    if mask_center is None:
        cx, cy = IMAGE_SIZE / 2.0, IMAGE_SIZE / 2.0
    else:
        cx, cy = float(mask_center[0]), float(mask_center[1])

    actual_radius = (
        float(mask_radius)
        if mask_radius is not None
        else float(get_mask_radius(IMAGE_SIZE, IMAGE_SIZE, radius_ratio))
    )
    inner_radius = max(0.0, actual_radius - ring_px)

    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    outer_cnt = int(np.sum(dists > actual_radius))
    ring_cnt = int(np.sum((dists >= inner_radius) & (dists <= actual_radius)))
    inner_cnt = int(total - outer_cnt - ring_cnt)

    return {
        "total": total,
        "inner": inner_cnt,
        "ring": ring_cnt,
        "outer": outer_cnt,
        "ring_ratio": ring_cnt / total,
        "outer_ratio": outer_cnt / total,
    }


def extract_features(records, radius_ratio, representation, use_mask=True,
                     policy=None, reference_features=None):
    sift = create_sift()
    feature_dict = {}

    mode_name = (
        f"circle_mask(r={radius_ratio:.3f},"
        f"actual_R={get_mask_radius(IMAGE_SIZE, IMAGE_SIZE, radius_ratio)}px)"
        if use_mask else "nomask"
    )

    for _, row in records.iterrows():
        image_id = str(row["image_id"])

        try:
            gray, green, circle_mask, mask_center, mask_radius = read_and_resize(
                Path(row["path"]), radius_ratio, use_mask=use_mask, policy=policy
            )

            image = gray if representation == "gray" else green
            keypoints, descriptors = sift.detectAndCompute(image, mask=circle_mask)
            keypoints = list(keypoints) if keypoints is not None else []

            if use_mask and FILTER_KEYPOINTS_WITH_MASK and circle_mask is not None:
                keypoints, descriptors = filter_keypoints_by_mask(
                    keypoints, descriptors, circle_mask
                )

            # v8 保底回退：关键点数或保留率过低时，回退为“仅剔除纯黑背景”避免误伤正样本重叠区
            fallback_used = False
            if use_mask and policy:
                min_kp = policy.get("min_keypoints", 0)
                min_ret = policy.get("min_retention_rate", 0.0)
                ref_kp_cnt = 0
                if reference_features and image_id in reference_features:
                    ref_kp_cnt = len(reference_features[image_id]["keypoints"])
                low_kp = len(keypoints) < min_kp
                low_ret = (ref_kp_cnt > 0) and ((len(keypoints) / ref_kp_cnt) < min_ret)
                if low_kp or low_ret:
                    fg_mask = (gray > FOREGROUND_LUMA_THRESHOLD).astype(np.uint8) * 255
                    kps_fb, desc_fb = sift.detectAndCompute(image, mask=fg_mask)
                    kps_fb = list(kps_fb) if kps_fb is not None else []
                    kps_fb, desc_fb = filter_keypoints_by_mask(kps_fb, desc_fb, fg_mask)
                    if len(kps_fb) > len(keypoints):
                        keypoints, descriptors, circle_mask = kps_fb, desc_fb, fg_mask
                        fallback_used = True

            kp_stats = count_border_keypoints(
                keypoints, radius_ratio, use_mask=use_mask,
                mask_center=mask_center, mask_radius=mask_radius
            )

            feature_dict[image_id] = {
                "keypoints": keypoints,
                "descriptors": descriptors,
                "path": str(row["path"]),
                "eye_id": row["eye_id"],
                "mask": circle_mask,
                "mask_center": mask_center,
                "mask_radius": mask_radius,
                "border_kp_count": kp_stats["ring"],
                "border_kp_ratio": kp_stats["ring_ratio"],
                "inner_kp_count": kp_stats["inner"],
                "outer_kp_count": kp_stats["outer"],
                "fallback_used": fallback_used,
            }

            if len(feature_dict) % 20 == 0 or len(feature_dict) == len(records):
                print(
                    f"  特征提取 [{mode_name}] {representation}: "
                    f"{len(feature_dict)}/{len(records)}"
                )

        except Exception as exc:
            print(f"[警告] 图像处理失败：{row['path']}；原因：{exc}")
            feature_dict[image_id] = {
                "keypoints": [],
                "descriptors": None,
                "path": str(row["path"]),
                "eye_id": row["eye_id"],
                "mask": None,
                "border_kp_count": 0,
                "border_kp_ratio": 0.0,
                "inner_kp_count": 0,
                "outer_kp_count": 0,
            }

    return feature_dict


# ========================= 5. 特征差异诊断 =========================

def compare_feature_difference(nomask_features, masked_features):
    """逐图比较 Baseline 和 Mask 的关键点数量、保留率及删除数量。"""
    rows = []

    for image_id in nomask_features:
        if image_id not in masked_features:
            continue

        a = nomask_features[image_id]
        b = masked_features[image_id]

        count_a = len(a["keypoints"])
        count_b = len(b["keypoints"])

        retention = count_b / count_a if count_a > 0 else np.nan

        pts_a = {tuple(np.round(kp.pt, 1)) for kp in a["keypoints"]}
        pts_b = {tuple(np.round(kp.pt, 1)) for kp in b["keypoints"]}
        overlap_ratio = len(pts_a & pts_b) / max(len(pts_a), 1) if count_a > 0 else np.nan
        removed_outer = a["outer_kp_count"] - b["outer_kp_count"]

        rows.append({
            "image_id": image_id,
            "eye_id": a["eye_id"],
            "baseline_kp": count_a,
            "masked_kp": count_b,
            "removed_kp": count_a - count_b,
            "removed_outer_kp": removed_outer,
            "coord_overlap_ratio": overlap_ratio,
            "retention_rate": retention,
            "fallback_used": bool(b.get("fallback_used", False)),
            "baseline_inner_kp": a["inner_kp_count"],
            "baseline_ring_kp": a["border_kp_count"],
            "baseline_outer_kp": a["outer_kp_count"],
            "masked_inner_kp": b["inner_kp_count"],
            "masked_ring_kp": b["border_kp_count"],
            "masked_outer_kp": b["outer_kp_count"],
        })

    result = pd.DataFrame(rows)

    print("\n========== 特征差异诊断 ==========")
    if result.empty:
        print("没有可比较的图像。")
        return result

    print(f"参与比较图像数：{len(result)}")
    print(f"Baseline 平均关键点：{result['baseline_kp'].mean():.3f}")
    print(f"Mask 平均关键点：{result['masked_kp'].mean():.3f}")
    print(f"平均删除关键点：{result['removed_kp'].mean():.3f}")
    print(f"平均保留率：{result['retention_rate'].mean():.6f}")
    print(f"平均删除圆外关键点：{result['removed_outer_kp'].mean():.3f}")
    print(f"平均坐标重合率：{result['coord_overlap_ratio'].mean():.6f}")
    print(f"保底回退触发数：{int(result['fallback_used'].sum())}/{len(result)}")
    if (result["removed_kp"] == 0).all():
        print("[提示] removed_kp 仍全为 0：请检查 MASK_MODE / ADAPTIVE_RADIUS_SCALE / ADAPTIVE_ERODE_PIXELS。")
    print(
        "Baseline 平均目标圆外关键点："
        f"{result['baseline_outer_kp'].mean():.3f}"
    )
    print(
        "Mask 平均目标圆外关键点："
        f"{result['masked_outer_kp'].mean():.3f}"
    )

    return result


# ========================= 6. 匹配与打分 =========================

def safe_descriptors(feature):
    desc = feature["descriptors"]
    if desc is None or len(desc) == 0:
        return None
    return desc.astype(np.float32)


def calculate_pair_scores(feature_a, feature_b):
    desc_a = safe_descriptors(feature_a)
    desc_b = safe_descriptors(feature_b)

    empty = {
        "baseline": 0.0,
        "ratio": 0.0,
        "crosscheck": 0.0,
        "ransac": 0.0,
        "inlier_ratio": 0.0,
        "raw_matches": 0,
    }

    if desc_a is None or desc_b is None:
        return empty

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw_matches = bf.match(desc_a, desc_b)
    baseline_score = float(
        sum(m.distance < BASELINE_DISTANCE for m in raw_matches)
    )

    knn = bf.knnMatch(desc_a, desc_b, k=2)
    good = [
        pair[0] for pair in knn
        if len(pair) == 2
        and pair[0].distance < LOWE_RATIO * pair[1].distance
    ]

    bf_cross = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    cross_matches = bf_cross.match(desc_a, desc_b)

    inlier_count = 0
    inlier_ratio = 0.0

    if len(good) >= 4:
        kp_a = feature_a["keypoints"]
        kp_b = feature_b["keypoints"]

        points_a = np.float32(
            [kp_a[m.queryIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        points_b = np.float32(
            [kp_b[m.trainIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        try:
            _, inlier_mask = cv2.findHomography(
                points_a, points_b, cv2.RANSAC, 5.0,
                maxIters=2000, confidence=0.995
            )
            if inlier_mask is not None:
                inlier_count = int(inlier_mask.ravel().sum())
                inlier_ratio = inlier_count / max(len(good), 1)
        except cv2.error:
            pass

    return {
        "baseline": baseline_score,
        "ratio": float(len(good)),
        "crosscheck": float(len(cross_matches)),
        "ransac": float(inlier_count),
        "inlier_ratio": float(inlier_ratio),
        "raw_matches": int(len(raw_matches)),
    }


def add_normalized_scores(scored_df, methods=METHODS):
    df = scored_df.copy()
    norm_bounds = {}

    for method in methods:
        values = df[method].astype(float).to_numpy()
        vmin = float(np.min(values)) if len(values) else 0.0
        vmax = float(np.max(values)) if len(values) else 0.0
        span = vmax - vmin

        df[f"{method}_norm"] = (
            (values - vmin) / span
            if span > 0 else np.zeros_like(values)
        )
        norm_bounds[method] = {"min": vmin, "max": vmax}

    return df, norm_bounds


def get_matches_for_visualization(feature_a, feature_b, method="baseline"):
    desc_a = safe_descriptors(feature_a)
    desc_b = safe_descriptors(feature_b)

    if desc_a is None or desc_b is None:
        return []

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    if method == "baseline":
        matches = [
            m for m in bf.match(desc_a, desc_b)
            if m.distance < BASELINE_DISTANCE
        ]

    elif method == "crosscheck":
        bf_cross = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        matches = list(bf_cross.match(desc_a, desc_b))

    elif method in {"ratio", "ransac"}:
        knn = bf.knnMatch(desc_a, desc_b, k=2)
        good = [
            pair[0] for pair in knn
            if len(pair) == 2
            and pair[0].distance < LOWE_RATIO * pair[1].distance
        ]

        if method == "ransac" and len(good) >= 4:
            kp_a = feature_a["keypoints"]
            kp_b = feature_b["keypoints"]

            pts_a = np.float32(
                [kp_a[m.queryIdx].pt for m in good]
            ).reshape(-1, 1, 2)

            pts_b = np.float32(
                [kp_b[m.trainIdx].pt for m in good]
            ).reshape(-1, 1, 2)

            try:
                _, inlier_mask = cv2.findHomography(
                    pts_a, pts_b, cv2.RANSAC, 5.0,
                    maxIters=2000, confidence=0.995
                )
                if inlier_mask is not None:
                    good = [
                        m for m, keep in zip(good, inlier_mask.ravel())
                        if keep
                    ]
            except cv2.error:
                good = []

        matches = good

    else:
        matches = list(bf.match(desc_a, desc_b))

    return sorted(matches, key=lambda m: m.distance)[:MAX_DRAW_MATCHES]


def score_pairs(pair_df, features):
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    bf_cross = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    desc_cache = {k: safe_descriptors(v) for k, v in features.items()}

    rows = []
    total = len(pair_df)
    empty = {
        "baseline": 0.0, "ratio": 0.0, "crosscheck": 0.0,
        "ransac": 0.0, "inlier_ratio": 0.0, "raw_matches": 0,
    }

    for i, (_, pair) in enumerate(pair_df.iterrows(), start=1):
        qid, gid = pair["query_id"], pair["gallery_id"]
        desc_a, desc_b = desc_cache[qid], desc_cache[gid]

        if desc_a is None or desc_b is None:
            scores = empty
        else:
            raw_matches = bf.match(desc_a, desc_b)
            baseline_score = float(sum(m.distance < BASELINE_DISTANCE for m in raw_matches))
            knn = bf.knnMatch(desc_a, desc_b, k=2)
            good = [
                p[0] for p in knn
                if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance
            ]
            cross_matches = bf_cross.match(desc_a, desc_b)

            inlier_count, inlier_ratio = 0, 0.0
            if len(good) >= 4:
                kp_a = features[qid]["keypoints"]
                kp_b = features[gid]["keypoints"]
                pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                try:
                    _, mask = cv2.findHomography(
                        pts_a, pts_b, cv2.RANSAC, 5.0,
                        maxIters=2000, confidence=0.995
                    )
                    if mask is not None:
                        inlier_count = int(mask.ravel().sum())
                        inlier_ratio = inlier_count / len(good)
                except cv2.error:
                    pass

            scores = {
                "baseline": baseline_score,
                "ratio": float(len(good)),
                "crosscheck": float(len(cross_matches)),
                "ransac": float(inlier_count),
                "inlier_ratio": float(inlier_ratio),
                "raw_matches": int(len(raw_matches)),
            }

        rows.append({**pair.to_dict(), **scores})
        if i % 500 == 0 or i == total:
            print(f"  图像对匹配：{i}/{total}")

    return pd.DataFrame(rows)


# ========================= 7. 匹配得分差异诊断 =========================

def compare_pair_scores(nomask_df, masked_df):
    """比较相同 query-gallery 图像对在两种特征条件下的得分变化。"""
    keys = ["query_id", "gallery_id"]
    methods = ["baseline", "ratio", "crosscheck", "ransac"]

    merged = pd.merge(
        nomask_df,
        masked_df,
        on=keys,
        suffixes=("_nomask", "_masked"),
        validate="one_to_one"
    )

    summary_rows = []

    print("\n========== 匹配得分差异诊断 ==========")
    print(f"成功匹配的图像对数量：{len(merged)}")

    for method in methods:
        a = merged[f"{method}_nomask"].astype(float).to_numpy()
        b = merged[f"{method}_masked"].astype(float).to_numpy()
        diff = np.abs(a - b)

        exact_ratio = float(np.mean(a == b)) if len(a) else np.nan
        mean_diff = float(np.mean(diff)) if len(diff) else np.nan
        max_diff = float(np.max(diff)) if len(diff) else np.nan

        if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0:
            corr = float(np.corrcoef(a, b)[0, 1])
        else:
            corr = np.nan

        summary_rows.append({
            "method": method,
            "pair_count": len(a),
            "exact_same_ratio": exact_ratio,
            "mean_absolute_difference": mean_diff,
            "max_absolute_difference": max_diff,
            "pearson_correlation": corr,
        })

        merged[f"{method}_abs_diff"] = diff

        print(f"\n方法：{method}")
        print(f"得分完全相同的比例：{exact_ratio:.6f}")
        print(f"平均绝对差异：{mean_diff:.6f}")
        print(f"最大绝对差异：{max_diff:.6f}")
        print(f"Pearson 相关系数：{corr:.6f}")

    return merged, pd.DataFrame(summary_rows)


# ========================= 8. 评估指标 =========================

def evaluate_scores(df, score_column, score_type="raw",
                    method_name=None, norm_bounds=None):
    y_true = df["label"].astype(int).to_numpy()
    scores = df[score_column].astype(float).to_numpy()

    if len(np.unique(y_true)) < 2:
        raise ValueError("正负样本类别不足，无法计算 ROC/AUC。")

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    auc_value = roc_auc_score(y_true, scores)

    far = fpr
    frr = 1.0 - tpr

    eer_index = int(np.nanargmin(np.abs(far - frr)))
    eer = float((far[eer_index] + frr[eer_index]) / 2.0)
    eer_threshold = float(thresholds[eer_index])

    candidates = np.unique(scores)
    if len(candidates) > 2000:
        candidates = np.unique(
            np.quantile(scores, np.linspace(0, 1, 2000))
        )

    best = None

    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        acc = accuracy_score(y_true, pred)

        if best is None or acc > best["accuracy"]:
            negative_count = max(np.sum(y_true == 0), 1)
            positive_count = max(np.sum(y_true == 1), 1)

            # 修正：FAR/FRR 分子使用错误样本数量，不能再除以总样本数
            far_best = (
                np.sum((pred == 1) & (y_true == 0)) / negative_count
            )
            frr_best = (
                np.sum((pred == 0) & (y_true == 1)) / positive_count
            )

            best = {
                "threshold": float(threshold),
                "accuracy": float(acc),
                "far": float(far_best),
                "frr": float(frr_best),
            }

    base_method = method_name or score_column.replace("_norm", "")

    if score_type == "normalized":
        thresh_01 = np.clip(thresholds, 0.0, 1.0)
        eer_thresh_01 = float(np.clip(eer_threshold, 0.0, 1.0))
        best_thresh_01 = float(np.clip(best["threshold"], 0.0, 1.0))
    else:
        bounds = (norm_bounds or {}).get(base_method, {})
        vmin = bounds.get(
            "min", float(np.min(scores)) if len(scores) else 0.0
        )
        vmax = bounds.get(
            "max", float(np.max(scores)) if len(scores) else 0.0
        )
        span = vmax - vmin

        if span > 0:
            thresh_01 = np.clip((thresholds - vmin) / span, 0.0, 1.0)
            eer_thresh_01 = float(
                np.clip((eer_threshold - vmin) / span, 0.0, 1.0)
            )
            best_thresh_01 = float(
                np.clip((best["threshold"] - vmin) / span, 0.0, 1.0)
            )
        else:
            thresh_01 = np.zeros_like(thresholds)
            eer_thresh_01 = 0.0
            best_thresh_01 = 0.0

    result = {
        "method": base_method,
        "score_type": score_type,
        "score_column": score_column,
        "auc": float(auc_value),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "eer_threshold_01": eer_thresh_01,
        "best_threshold": best["threshold"],
        "best_threshold_01": best_thresh_01,
        "accuracy": best["accuracy"],
        "far_at_best": best["far"],
        "frr_at_best": best["frr"],
        "positive_pairs": int(np.sum(y_true == 1)),
        "negative_pairs": int(np.sum(y_true == 0)),
    }

    curve = pd.DataFrame({
        "threshold": thresholds,
        "threshold_01": thresh_01,
        "FAR": far,
        "FRR": frr,
        "TPR": tpr,
    })

    return result, curve


# ========================= 9. 图像与可视化 =========================

def load_resized_rgb(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV 无法读取图像：{path}")

    bgr = cv2.resize(
        bgr, (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def draw_circle_boundary(img_rgb, radius_ratio, erode_px=0,
                         color=(255, 255, 0), thickness=2):
    center = (IMAGE_SIZE // 2, IMAGE_SIZE // 2)
    radius = get_mask_radius(
        IMAGE_SIZE, IMAGE_SIZE, radius_ratio, erode_px
    )
    cv2.circle(img_rgb, center, radius, color, thickness)
    return img_rgb


def save_problem_proof_image(sample_feature, radius_ratio,
                             dataset_name, output_path):
    """展示无掩码关键点分布及其相对目标圆形区域的位置。"""
    img_rgb = load_resized_rgb(Path(sample_feature["path"]))
    vis = img_rgb.copy()
    keypoints = sample_feature["keypoints"]

    center = IMAGE_SIZE / 2.0
    outer_r = get_mask_radius(
        IMAGE_SIZE, IMAGE_SIZE, radius_ratio
    )
    inner_r = max(0.0, outer_r - BORDER_RING_PX)

    dists_norm = []
    inner_cnt = 0
    ring_cnt = 0
    outer_cnt = 0

    for kp in keypoints:
        x, y = kp.pt
        dist = float(np.hypot(x - center, y - center))
        dists_norm.append(dist / max(outer_r, 1))

        if dist > outer_r:
            outer_cnt += 1
            cv2.circle(vis, (int(x), int(y)), 4, (255, 45, 45), 1)
        elif dist >= inner_r:
            ring_cnt += 1
            cv2.circle(vis, (int(x), int(y)), 4, (255, 180, 0), 1)
        else:
            inner_cnt += 1
            cv2.circle(vis, (int(x), int(y)), 3, (40, 220, 90), 1)

    draw_circle_boundary(
        vis, radius_ratio, erode_px=CIRCLE_ERODE_PIXELS,
        color=(255, 255, 0), thickness=2
    )

    total = max(len(keypoints), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))
    axes[0].imshow(vis)
    axes[0].axis("off")
    axes[0].set_title(
        f"无掩码 SIFT 关键点分布（{dataset_name}）\n"
        f"总点={len(keypoints)} | 内部={inner_cnt} | "
        f"边缘带={ring_cnt} | 圆外={outer_cnt}",
        fontsize=11
    )

    axes[1].hist(
        dists_norm, bins=25, color="#3b82f6",
        alpha=0.85, edgecolor="white"
    )
    axes[1].axvline(
        inner_r / max(outer_r, 1), color="#ef4444",
        linestyle="--", linewidth=2,
        label=f"边缘带内界 ({inner_r / max(outer_r, 1):.3f})"
    )
    axes[1].axvline(
        1.0, color="#f59e0b", linestyle=":",
        linewidth=2, label="目标圆边界"
    )
    axes[1].set_xlabel("关键点到圆心的归一化距离（d/R）")
    axes[1].set_ylabel("关键点数量")
    axes[1].set_title("关键点径向分布")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    fig.suptitle(
        f"{dataset_name}：无掩码 SIFT 关键点区域分布",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_visual_before_after_example(
    sample_pair_row, nomask_features, masked_features,
    method, radius_ratio, dataset_name, output_path,
    score_b=None, score_a=None
):
    qid = sample_pair_row["query_id"]
    gid = sample_pair_row["gallery_id"]

    fa_b, fb_b = nomask_features[qid], nomask_features[gid]
    fa_a, fb_a = masked_features[qid], masked_features[gid]

    img_a = load_resized_rgb(Path(fa_b["path"]))
    img_b = load_resized_rgb(Path(fb_b["path"]))

    matches_b = get_matches_for_visualization(fa_b, fb_b, method)
    matches_a = get_matches_for_visualization(fa_a, fb_a, method)

    if score_b is None:
        score_b = calculate_pair_scores(fa_b, fb_b)[method]
    if score_a is None:
        score_a = calculate_pair_scores(fa_a, fb_a)[method]

    img_a_b, img_b_b = img_a.copy(), img_b.copy()
    draw_circle_boundary(
        img_a_b, radius_ratio, CIRCLE_ERODE_PIXELS,
        color=(255, 255, 0)
    )
    draw_circle_boundary(
        img_b_b, radius_ratio, CIRCLE_ERODE_PIXELS,
        color=(255, 255, 0)
    )

    img_a_a, img_b_a = img_a.copy(), img_b.copy()
    draw_circle_boundary(
        img_a_a, radius_ratio, CIRCLE_ERODE_PIXELS,
        color=(0, 255, 255)
    )
    draw_circle_boundary(
        img_b_a, radius_ratio, CIRCLE_ERODE_PIXELS,
        color=(0, 255, 255)
    )

    vis_before = cv2.drawMatches(
        img_a_b, fa_b["keypoints"], img_b_b, fb_b["keypoints"],
        matches_b, None, matchColor=(255, 70, 70),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    vis_after = cv2.drawMatches(
        img_a_a, fa_a["keypoints"], img_b_a, fb_a["keypoints"],
        matches_a, None, matchColor=(45, 220, 110),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    pair_tag = (
        "正样本（同眼）"
        if int(sample_pair_row["label"]) == 1
        else "负样本（异眼）"
    )

    fig, axes = plt.subplots(2, 1, figsize=(14, 12.2))

    axes[0].imshow(vis_before)
    axes[0].axis("off")
    axes[0].set_title(
        f"改进前：无掩码 Baseline | {pair_tag} | "
        f"Q关键点={len(fa_b['keypoints'])}, "
        f"G关键点={len(fb_b['keypoints'])} | "
        f"{method}匹配数={score_b:.0f}",
        fontsize=11
    )

    axes[1].imshow(vis_after)
    axes[1].axis("off")
    axes[1].set_title(
        f"改进后：circle_mask (r={radius_ratio:.3f}, "
        f"内缩{CIRCLE_ERODE_PIXELS}px) | "
        f"Q关键点={len(fa_a['keypoints'])}, "
        f"G关键点={len(fb_a['keypoints'])} | "
        f"{method}匹配数={score_a:.0f}",
        fontsize=11
    )

    fig.suptitle(
        f"{dataset_name} 使用前后匹配对比 | "
        f"Q:{qid}({sample_pair_row['query_eye']}) "
        f"vs G:{gid}({sample_pair_row['gallery_eye']})",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_metric_comparison_bars(
    nomask_raw_df, masked_raw_df, dataset_name, output_path, policy=None
):
    merged = pd.merge(
        nomask_raw_df[["representation", "method", "auc", "eer"]],
        masked_raw_df[["representation", "method", "auc", "eer"]],
        on=["representation", "method"],
        suffixes=("_nomask", "_masked")
    )

    labels = [
        f"{r}\n{m}"
        for r, m in zip(merged["representation"], merged["method"])
    ]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].bar(
        x - width / 2, merged["auc_nomask"], width,
        label="无掩码 Baseline"
    )
    pol = policy or DATASET_MASK_POLICY.get(dataset_name, {})
    mask_label = (
        f"{pol.get('mask_mode', MASK_MODE)} "
        f"(scale={pol.get('adaptive_scale', ADAPTIVE_RADIUS_SCALE)}, "
        f"erode={pol.get('erode_px', CIRCLE_ERODE_PIXELS)}px)"
    )
    axes[0].bar(
        x + width / 2, merged["auc_masked"], width,
        label=mask_label
    )
    axes[0].set_title(f"{dataset_name}：AUC 对比")
    axes[0].set_ylabel("AUC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].bar(
        x - width / 2, merged["eer_nomask"], width,
        label="无掩码 Baseline"
    )
    axes[1].bar(
        x + width / 2, merged["eer_masked"], width,
        label=mask_label
    )
    axes[1].set_title(f"{dataset_name}：EER 对比")
    axes[1].set_ylabel("EER（越低越好）")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(
        0.0,
        max(
            0.5,
            float(max(
                merged["eer_nomask"].max(),
                merged["eer_masked"].max()
            )) * 1.2
        )
    )
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_roc_plot(curves, title, output_path):
    plt.figure(figsize=(8, 6))

    for name, curve in curves.items():
        plt.plot(
            curve["FAR"], curve["TPR"],
            label=name, linewidth=1.8
        )

    plt.plot([0, 1], [0, 1], "--", label="随机分类参考线")
    plt.xlabel("FAR（False Accept Rate）")
    plt.ylabel("TPR（True Positive Rate）")
    plt.title(title)
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_error_cases(df, score_column, threshold, output_csv):
    result = df.copy()
    result["prediction"] = (
        result[score_column] >= threshold
    ).astype(int)

    errors = result[
        result["prediction"] != result["label"]
    ].copy()

    errors["error_type"] = np.where(
        (errors["label"] == 0) & (errors["prediction"] == 1),
        "false_accept",
        "false_reject"
    )

    errors = errors.sort_values(
        score_column, ascending=False
    )
    errors.to_csv(
        output_csv, index=False, encoding="utf-8-sig"
    )
    return errors


# ========================= 10. 统计与报告 =========================

def summarize_feature_stats(features_dict):
    values = list(features_dict.values())

    return {
        "avg_kp": float(np.mean([
            len(v["keypoints"]) for v in values
        ])),
        "avg_border_kp": float(np.mean([
            v["border_kp_count"] for v in values
        ])),
        "avg_border_ratio": float(np.mean([
            v["border_kp_ratio"] for v in values
        ])),
        "avg_inner_kp": float(np.mean([
            v["inner_kp_count"] for v in values
        ])),
        "avg_outer_kp": float(np.mean([
            v["outer_kp_count"] for v in values
        ])),
    }


def save_explanation_and_evidence_report(
    dataset_name, dataset_out, radius_ratio,
    nomask_stats, masked_stats,
    nomask_raw_df, masked_raw_df
):
    merged = pd.merge(
        nomask_raw_df[
            ["representation", "method", "auc", "eer", "accuracy"]
        ],
        masked_raw_df[
            ["representation", "method", "auc", "eer", "accuracy"]
        ],
        on=["representation", "method"],
        suffixes=("_nomask", "_masked")
    )

    rows_md = []
    for _, row in merged.iterrows():
        d_auc = row["auc_masked"] - row["auc_nomask"]
        d_eer = row["eer_masked"] - row["eer_nomask"]

        rows_md.append(
            f"| {row['representation']} | {row['method']} | "
            f"{row['auc_nomask']:.6f} | "
            f"{row['auc_masked']:.6f} ({d_auc:+.6f}) | "
            f"{row['eer_nomask']:.6f} | "
            f"{row['eer_masked']:.6f} ({d_eer:+.6f}) | "
            f"{row['accuracy_masked']:.6f} |"
        )

    table_str = "\n".join(rows_md)

    actual_radius = get_mask_radius(
        IMAGE_SIZE, IMAGE_SIZE, radius_ratio
    )

    report = f"""# {dataset_name} 算法改进原理与分步证据报告（v6）

## 一、实验参数

- 图像尺寸：{IMAGE_SIZE} × {IMAGE_SIZE}
- 掩码半径比例：{radius_ratio}
- 实际掩码半径：{actual_radius}px
- 内缩像素：{CIRCLE_ERODE_PIXELS}px
- 绿色通道 CLAHE：{USE_CLAHE_ON_GREEN}
- SIFT 最大关键点数：{SIFT_NFEATURES}

## 二、关键点统计

| 指标 | 无掩码 Baseline | circle_mask |
|---|---:|---:|
| 平均总关键点 | {nomask_stats['avg_kp']:.3f} | {masked_stats['avg_kp']:.3f} |
| 平均内部关键点 | {nomask_stats['avg_inner_kp']:.3f} | {masked_stats['avg_inner_kp']:.3f} |
| 平均边缘带关键点 | {nomask_stats['avg_border_kp']:.3f} | {masked_stats['avg_border_kp']:.3f} |
| 平均圆外关键点 | {nomask_stats['avg_outer_kp']:.3f} | {masked_stats['avg_outer_kp']:.3f} |
| 平均边缘带占比 | {nomask_stats['avg_border_ratio']*100:.3f}% | {masked_stats['avg_border_ratio']*100:.3f}% |

对应图像：`01_problem_proof_border_keypoints.png`

## 三、特征差异分析

请结合 `feature_difference_gray.csv` 和
`feature_difference_green.csv` 查看每张图像的关键点保留率、
删除关键点数量以及边缘区域关键点变化。

## 四、匹配得分差异分析

请结合 `pair_score_difference_gray.csv`、
`pair_score_difference_green.csv` 查看各图像对在四种匹配方法下的得分变化。
对应汇总文件为 `pair_score_difference_summary_*.csv`。

## 五、识别性能评估（AUC / EER / Accuracy）

| 通道 | 匹配方法 | 无掩码 AUC | 掩码 AUC（变化） | 无掩码 EER | 掩码 EER（变化） | 掩码 Accuracy |
|---|---|---:|---:|---:|---:|---:|
{table_str}

对应图像：
- `02_before_after_visual_example.png`
- `comparison_nomask_vs_masked_metrics.png`
- `baseline_nomask/roc_comparison_raw.png`
- `circle_masked_sift/roc_comparison_raw.png`

## 六、结果解释注意事项

如果关键点数量发生变化，但匹配得分和 AUC/EER 基本不变，
说明被删除的关键点可能不是影响正负样本排序的主要特征。

如果关键点数量和匹配得分都完全相同，应优先检查掩码是否真正作用于
SIFT 特征提取流程，以及两组实验是否意外复用了相同数据。

本报告只记录实验现象，不预先认定掩码一定带来性能提升。
"""

    (dataset_out / "03_algorithm_explanation_and_evidence.md").write_text(
        report, encoding="utf-8"
    )


# ========================= 11. 单模式评估 =========================

def run_mask_mode(
    dataset_name, dataset_out, records, pair_df,
    radius_ratio, use_mask=True, mode_tag="masked",
    policy=None, reference_features_by_rep=None
):
    mode_out = dataset_out / mode_tag
    mode_out.mkdir(parents=True, exist_ok=True)

    mode_label = (
        f"circle_mask(r={radius_ratio:.3f}, "
        f"erode={CIRCLE_ERODE_PIXELS}px)"
        if use_mask else "无掩码 Baseline SIFT"
    )

    representations = (
        ["gray", "green"] if RUN_GREEN_EXPERIMENT else ["gray"]
    )

    raw_results = []
    raw_curves = {}
    features_by_rep = {}
    scored_by_rep = {}
    errors_by_key = {}

    for rep in representations:
        print(f"\n提取 {rep} 图像特征（{mode_label}）……")

        ref_feats = (reference_features_by_rep or {}).get(rep) if use_mask else None
        features = extract_features(
            records, radius_ratio, rep, use_mask=use_mask,
            policy=policy, reference_features=ref_feats
        )
        features_by_rep[rep] = features

        scored = score_pairs(pair_df, features)
        scored, norm_bounds = add_normalized_scores(scored, METHODS)

        scored_by_rep[rep] = scored.copy()

        scored.to_csv(
            mode_out / f"pair_scores_{rep}.csv",
            index=False, encoding="utf-8-sig"
        )

        for method in METHODS:
            curve_name = f"{rep}_{method}"

            res, curve = evaluate_scores(
                scored, method, "raw", method, norm_bounds
            )

            res["representation"] = rep
            res["mask_mode"] = mode_tag
            raw_results.append(res)
            raw_curves[curve_name] = curve

            errors_by_key[curve_name] = save_error_cases(
                scored, method, res["best_threshold"],
                mode_out / f"errors_raw_{curve_name}.csv"
            )

    raw_df = pd.DataFrame(raw_results)
    raw_df.to_csv(
        mode_out / "metrics_summary_raw.csv",
        index=False, encoding="utf-8-sig"
    )

    save_roc_plot(
        raw_curves,
        f"{dataset_name}（{mode_label}）：ROC 曲线",
        mode_out / "roc_comparison_raw.png"
    )

    return {
        "raw_df": raw_df,
        "features_by_rep": features_by_rep,
        "scored_by_rep": scored_by_rep,
        "errors_by_key": errors_by_key,
    }


# ========================= 12. 数据集完整流程 =========================

def run_dataset(dataset_name, records, radius_ratio):
    print("\n" + "=" * 75)
    print(
        f"开始数据集：{dataset_name} | "
        f"ratio={radius_ratio:.3f} | "
        f"实际半径={get_mask_radius(IMAGE_SIZE, IMAGE_SIZE, radius_ratio)}px | "
        f"erode={CIRCLE_ERODE_PIXELS}px"
    )
    print("=" * 75)

    dataset_out = OUTPUT_ROOT / dataset_name
    dataset_out.mkdir(parents=True, exist_ok=True)

    pair_df = build_pairs(records, quick_test=QUICK_TEST)
    pair_df.to_csv(
        dataset_out / "all_pairs.csv",
        index=False, encoding="utf-8-sig"
    )

    print(f"图像数量：{len(records)}")
    print(f"图像对数量：{len(pair_df)}")
    print(f"正样本数量：{int((pair_df['label'] == 1).sum())}")
    print(f"负样本数量：{int((pair_df['label'] == 0).sum())}")

    policy = DATASET_MASK_POLICY.get(dataset_name, {
        "mask_mode": MASK_MODE,
        "radius_ratio": radius_ratio,
        "adaptive_scale": ADAPTIVE_RADIUS_SCALE,
        "erode_px": ADAPTIVE_ERODE_PIXELS,
        "min_keypoints": 40,
        "min_retention_rate": 0.50,
    })

    # A. 无掩码 Baseline
    nomask_out = run_mask_mode(
        dataset_name, dataset_out, records, pair_df,
        radius_ratio, use_mask=False,
        mode_tag="baseline_nomask",
        policy=policy
    )

    # B. 圆形掩码方法（传入 Baseline 特征用于保底保留率判断）
    masked_out = run_mask_mode(
        dataset_name, dataset_out, records, pair_df,
        radius_ratio, use_mask=True,
        mode_tag="circle_masked_sift",
        policy=policy,
        reference_features_by_rep=nomask_out["features_by_rep"]
    )

    # C. 特征差异分析、匹配得分差异分析
    for rep in (["gray", "green"] if RUN_GREEN_EXPERIMENT else ["gray"]):
        feature_diff = compare_feature_difference(
            nomask_out["features_by_rep"][rep],
            masked_out["features_by_rep"][rep]
        )

        feature_diff.to_csv(
            dataset_out / f"feature_difference_{rep}.csv",
            index=False, encoding="utf-8-sig"
        )

        score_diff, score_summary = compare_pair_scores(
            nomask_out["scored_by_rep"][rep],
            masked_out["scored_by_rep"][rep]
        )

        score_diff.to_csv(
            dataset_out / f"pair_score_difference_{rep}.csv",
            index=False, encoding="utf-8-sig"
        )

        score_summary.to_csv(
            dataset_out / f"pair_score_difference_summary_{rep}.csv",
            index=False, encoding="utf-8-sig"
        )

    # D. 问题证明图：选取 Baseline 外圈关键点比例最高的图像
    nomask_gray_feats = nomask_out["features_by_rep"]["gray"]

    worst_id = max(
        nomask_gray_feats,
        key=lambda k: (
            nomask_gray_feats[k]["outer_kp_count"]
            / max(len(nomask_gray_feats[k]["keypoints"]), 1)
        )
    )

    save_problem_proof_image(
        nomask_gray_feats[worst_id],
        radius_ratio,
        dataset_name,
        dataset_out / "01_problem_proof_border_keypoints.png"
    )

    # E. 匹配可视化：优先选择正样本
    positive_pairs = pair_df[pair_df["label"] == 1]
    sample_row = (
        positive_pairs.iloc[0]
        if not positive_pairs.empty
        else pair_df.iloc[0]
    )

    q_mask = nomask_out["scored_by_rep"]["gray"]["query_id"] == sample_row["query_id"]
    g_mask = nomask_out["scored_by_rep"]["gray"]["gallery_id"] == sample_row["gallery_id"]
    row_b = nomask_out["scored_by_rep"]["gray"][q_mask & g_mask]
    row_a = masked_out["scored_by_rep"]["gray"][
        (masked_out["scored_by_rep"]["gray"]["query_id"] == sample_row["query_id"])
        & (masked_out["scored_by_rep"]["gray"]["gallery_id"] == sample_row["gallery_id"])
    ]
    score_b_val = float(row_b["baseline"].iloc[0]) if not row_b.empty else None
    score_a_val = float(row_a["baseline"].iloc[0]) if not row_a.empty else None

    save_visual_before_after_example(
        sample_row,
        nomask_out["features_by_rep"]["gray"],
        masked_out["features_by_rep"]["gray"],
        method="baseline",
        radius_ratio=radius_ratio,
        dataset_name=dataset_name,
        output_path=dataset_out / "02_before_after_visual_example.png",
        score_b=score_b_val,
        score_a=score_a_val,
    )

    # F. AUC/EER 柱状图
    save_metric_comparison_bars(
        nomask_out["raw_df"],
        masked_out["raw_df"],
        dataset_name,
        dataset_out / "comparison_nomask_vs_masked_metrics.png",
        policy=policy
    )

    # G. 定量报告
    nomask_stats = summarize_feature_stats(
        nomask_out["features_by_rep"]["gray"]
    )
    masked_stats = summarize_feature_stats(
        masked_out["features_by_rep"]["gray"]
    )

    save_explanation_and_evidence_report(
        dataset_name, dataset_out, radius_ratio,
        nomask_stats, masked_stats,
        nomask_out["raw_df"], masked_out["raw_df"]
    )

    # H. 汇总指标
    combined = pd.concat(
        [nomask_out["raw_df"], masked_out["raw_df"]],
        ignore_index=True
    )

    combined.to_csv(
        dataset_out / "metrics_comparison_nomask_vs_masked.csv",
        index=False, encoding="utf-8-sig"
    )

    # I. 输出高精度指标差异
    metric_diff = pd.merge(
        nomask_out["raw_df"][
            ["representation", "method", "auc", "eer", "accuracy"]
        ],
        masked_out["raw_df"][
            ["representation", "method", "auc", "eer", "accuracy"]
        ],
        on=["representation", "method"],
        suffixes=("_nomask", "_masked")
    )

    for metric in ["auc", "eer", "accuracy"]:
        metric_diff[f"{metric}_delta"] = (
            metric_diff[f"{metric}_masked"]
            - metric_diff[f"{metric}_nomask"]
        )

    non_sat = metric_diff[
        ~((metric_diff["auc_nomask"] >= 0.999999) & (metric_diff["eer_nomask"] <= 1e-6))
    ]
    if not non_sat.empty:
        print(
            f"[{dataset_name}] 非饱和项均值: "
            f"d_auc={non_sat['auc_delta'].mean():+.6f}, "
            f"d_eer={non_sat['eer_delta'].mean():+.6f}"
        )
    metric_diff.to_csv(
        dataset_out / "metric_delta_high_precision.csv",
        index=False, encoding="utf-8-sig",
        float_format="%.10f"
    )

    print(f"\n{dataset_name} 完成。")
    print("结果目录：", dataset_out.resolve())

    return combined


# ========================= 13. 正负样本构造 =========================

def build_pairs(records, quick_test=False):
    queries = records[records["split"] == "query"]
    galleries = records[records["split"] == "gallery"]

    pairs = []

    for _, q in queries.iterrows():
        for _, g in galleries.iterrows():
            pairs.append({
                "query_id": q["image_id"],
                "gallery_id": g["image_id"],
                "query_eye": q["eye_id"],
                "gallery_eye": g["eye_id"],
                "label": int(q["eye_id"] == g["eye_id"]),
                "query_path": str(q["path"]),
                "gallery_path": str(g["path"]),
            })

    pair_df = pd.DataFrame(pairs)

    if pair_df.empty:
        raise ValueError("没有构造出任何 query-gallery 图像对，请检查数据清单。")

    if quick_test:
        positives = pair_df[pair_df["label"] == 1]
        negatives = pair_df[pair_df["label"] == 0]

        negatives = negatives.sample(
            n=min(MAX_NEGATIVE_PAIRS, len(negatives)),
            random_state=RANDOM_SEED
        )

        pair_df = pd.concat(
            [positives, negatives], ignore_index=True
        )

    if pair_df["label"].nunique() < 2:
        raise ValueError("正负样本类别不足，无法计算 ROC/AUC。")

    return pair_df


# ========================= 14. 主程序 =========================

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("正在读取 FIRE 数据集……")
    fire_records, fire_manifest = load_fire()
    print(f"FIRE 清单：{fire_manifest}")
    print(f"FIRE 图像数：{len(fire_records)}")

    print("\n正在读取 VISTEL 数据集……")
    vistel_records, vistel_manifest = load_vistel()
    print(f"VISTEL 清单：{vistel_manifest}")
    print(f"VISTEL 图像数：{len(vistel_records)}")

    fire_res = run_dataset(
        "FIRE", fire_records, FIRE_MASK_RATIO
    )

    vistel_res = run_dataset(
        "VISTEL", vistel_records, VISTEL_MASK_RATIO
    )

    all_res = pd.concat([
        fire_res.assign(dataset="FIRE"),
        vistel_res.assign(dataset="VISTEL")
    ], ignore_index=True)

    all_res.to_csv(
        OUTPUT_ROOT / "all_datasets_metrics.csv",
        index=False, encoding="utf-8-sig",
        float_format="%.10f"
    )

    print("\n" + "=" * 75)
    print("全部实验完成！")
    print("结果保存位置：", OUTPUT_ROOT.resolve())
    print("=" * 75)


if __name__ == "__main__":
    main()