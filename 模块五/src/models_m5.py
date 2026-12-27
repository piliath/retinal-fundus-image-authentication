"""
Module 5 Deep Keypoint Models & GPU Matching Engine:
  1. SuperPoint (MagicLeap CVPRW 2018) - Generic natural-image self-supervised keypoints
  2. SuperRetina (ECCV 2022)           - Retinal-domain semi-supervised PKE keypoints
  3. Unified GPU matcher supporting Raw / Mutual / RANSAC-Affine / RANSAC-Homography
"""
import os
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
SR_DIR = os.path.join(PROJECT_DIR, "third_party", "SuperRetina")
if SR_DIR not in sys.path:
    sys.path.insert(0, SR_DIR)

from common.common_util import pre_processing, simple_nms, remove_borders, sample_keypoint_desc
from model.super_retina import SuperRetina

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR_WEIGHT = os.path.join(SR_DIR, "save", "SuperRetina.pth")
SP_WEIGHT = os.path.join(PROJECT_DIR, "module5", "weights", "superpoint_v1.pth")


# ============================================================
# 1. Official MagicLeap SuperPoint Architecture (Self-Contained)
# ============================================================
class SuperPointNet(nn.Module):
    """Exact MagicLeap SuperPointNet architecture matching superpoint_v1.pth."""
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5, d1 = 64, 64, 128, 128, 256, 256
        # Shared Encoder
        self.conv1a = nn.Conv2d(1, c1, 3, 1, 1)
        self.conv1b = nn.Conv2d(c1, c1, 3, 1, 1)
        self.conv2a = nn.Conv2d(c1, c2, 3, 1, 1)
        self.conv2b = nn.Conv2d(c2, c2, 3, 1, 1)
        self.conv3a = nn.Conv2d(c2, c3, 3, 1, 1)
        self.conv3b = nn.Conv2d(c3, c3, 3, 1, 1)
        self.conv4a = nn.Conv2d(c3, c4, 3, 1, 1)
        self.conv4b = nn.Conv2d(c4, c4, 3, 1, 1)
        # Detector Head
        self.convPa = nn.Conv2d(c4, c5, 3, 1, 1)
        self.convPb = nn.Conv2d(c5, 65, 1, 1, 0)
        # Descriptor Head
        self.convDa = nn.Conv2d(c4, c5, 3, 1, 1)
        self.convDb = nn.Conv2d(c5, d1, 1, 1, 0)

    def forward(self, x):
        x = self.relu(self.conv1a(x))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))
        # Detector
        cPa = self.relu(self.convPa(x))
        semi = self.convPb(cPa)
        # Descriptor
        cDa = self.relu(self.convDa(x))
        desc = self.convDb(cDa)
        desc = F.normalize(desc, p=2, dim=1)
        return semi, desc


class SuperPointExtractor:
    """Generic natural-image deep keypoint extractor (baseline for domain-specific SuperRetina)."""
    def __init__(self, weight_path=SP_WEIGHT, img_size=768, conf_thresh=0.015, nms_dist=4, max_kps=1000):
        self.device = DEVICE
        self.img_size = img_size
        self.conf_thresh = conf_thresh
        self.nms_dist = nms_dist
        self.max_kps = max_kps
        self.net = SuperPointNet().to(self.device)
        state = torch.load(weight_path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def extract(self, bgr: np.ndarray, preprocess_mode: str = "green_clahe", mask_radius_ratio: float = 0.445):
        """
        preprocess_mode: 'raw_gray' or 'green_clahe' (same retinal enhancement as SuperRetina for fair comparison)
        mask_radius_ratio: filter out artificial circle-rim keypoints so SuperPoint isn't unfairly penalized by black rim
        """
        if preprocess_mode == "green_clahe":
            g = bgr[:, :, 1]
            inp = pre_processing(g)  # float32 in [0, 1]
        else:
            inp = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        inp_r = cv2.resize(inp, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(inp_r)[None, None].to(self.device)
        semi, coarse_desc = self.net(tensor)

        # Convert 65-channel semi to full-res heatmap (H, W)
        dense = F.softmax(semi, dim=1)[:, :-1, :, :]  # (1, 64, H/8, W/8)
        Hc, Wc = dense.shape[2], dense.shape[3]
        heatmap = dense.permute(0, 2, 3, 1).reshape(1, Hc, Wc, 8, 8).permute(0, 1, 3, 2, 4).reshape(1, 1, Hc * 8, Wc * 8)

        # NMS
        scores_nms = simple_nms(heatmap, self.nms_dist)[0, 0]
        H, W = scores_nms.shape
        kps_yx = torch.nonzero(scores_nms > self.conf_thresh)
        if len(kps_yx) == 0:
            return np.zeros((0, 2), dtype=np.float32), None
        kp_scores = scores_nms[kps_yx[:, 0], kps_yx[:, 1]]

        # Filter outer rim & borders
        pts_xy = torch.flip(kps_yx, [1]).float()  # (N, 2)
        cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
        r_max = mask_radius_ratio * min(H, W)
        keep = ((pts_xy[:, 0] - cx) ** 2 + (pts_xy[:, 1] - cy) ** 2) <= (r_max * r_max)
        pts_xy = pts_xy[keep]
        kp_scores = kp_scores[keep]
        if len(pts_xy) == 0:
            return np.zeros((0, 2), dtype=np.float32), None

        # Keep top max_kps by confidence
        if len(pts_xy) > self.max_kps:
            top_idx = torch.topk(kp_scores, k=self.max_kps).indices
            pts_xy = pts_xy[top_idx]

        # Bilinear sample descriptors at keypoint coordinates
        grid = pts_xy.clone()
        grid[:, 0] = (grid[:, 0] / (W - 1.0)) * 2.0 - 1.0
        grid[:, 1] = (grid[:, 1] / (H - 1.0)) * 2.0 - 1.0
        desc = F.grid_sample(coarse_desc, grid.view(1, 1, -1, 2), mode="bilinear", align_corners=True)
        desc = desc.squeeze(0).squeeze(1).permute(1, 0).contiguous()  # (N, 256)
        desc = F.normalize(desc, p=2, dim=1).cpu().numpy().astype(np.float32)
        return pts_xy.cpu().numpy().astype(np.float32), desc


# ============================================================
# 2. Official SuperRetina Wrapper (supports fast NMS-thresh sweep & preprocessing ablation)
# ============================================================
class SuperRetinaExtractorM5:
    def __init__(self, weight_path=SR_WEIGHT, model_size=768, nms_size=10):
        self.device = DEVICE
        self.model_size = model_size
        self.nms_size = nms_size
        ckpt = torch.load(weight_path, map_location=self.device, weights_only=False)
        self.model = SuperRetina()
        self.model.load_state_dict(ckpt["net"])
        self.model.to(self.device).eval()
        self.tf = transforms.Compose([
            transforms.Resize((model_size, model_size)),
            transforms.ToTensor(),
        ])

    @torch.no_grad()
    def forward_maps(self, bgr: np.ndarray, preprocess_mode: str = "official"):
        """
        Run CNN once and return (nms_score_map_gpu, desc_pred_gpu).
        preprocess_mode:
          - 'official': Green channel + normalize + CLAHE + gamma=1.2 (SuperRetina official)
          - 'raw_gray': Plain RGB->Gray / 255.0 (for preprocessing ablation!)
        """
        if preprocess_mode == "official":
            g = bgr[:, :, 1]
            proc = pre_processing(g)
            img_u8 = np.clip(proc * 255.0, 0, 255).astype(np.uint8)
        elif preprocess_mode == "raw_gray":
            img_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(preprocess_mode)

        tensor = self.tf(Image.fromarray(img_u8)).unsqueeze(0).to(self.device)
        det_pred, desc_pred = self.model(tensor)
        nms_scores = simple_nms(det_pred, self.nms_size)[0, 0]  # (H, W) on GPU
        return nms_scores, desc_pred

    @torch.no_grad()
    def decode_from_maps(self, nms_scores: torch.Tensor, desc_pred: torch.Tensor, nms_thresh: float = 0.01):
        h, w = nms_scores.shape
        kps = torch.nonzero(nms_scores > nms_thresh)
        if len(kps) == 0:
            return np.zeros((0, 2), dtype=np.float32), None
        kp_scores = nms_scores[kps[:, 0], kps[:, 1]]
        kps, kp_scores = remove_borders(kps, kp_scores, 4, h, w)
        if len(kps) == 0:
            return np.zeros((0, 2), dtype=np.float32), None
        kps_xy = torch.flip(kps, [1]).float()
        desc = sample_keypoint_desc(kps_xy[None], desc_pred, 8)[0]  # (256, N)
        desc = desc.permute(1, 0).contiguous().cpu().numpy().astype(np.float32)
        return kps_xy.cpu().numpy().astype(np.float32), desc

    @torch.no_grad()
    def extract(self, bgr: np.ndarray, nms_thresh: float = 0.01, preprocess_mode: str = "official"):
        nms_scores, desc_pred = self.forward_maps(bgr, preprocess_mode=preprocess_mode)
        return self.decode_from_maps(nms_scores, desc_pred, nms_thresh=nms_thresh)


# ============================================================
# 3. Unified GPU Pairwise Matcher (Raw / Mutual / Affine / Homography)
# ============================================================
@torch.no_grad()
def match_pair_gpu(q_pts: np.ndarray, q_des_t: torch.Tensor,
                   g_pts: np.ndarray, g_des_t: torch.Tensor,
                   knn_thresh: float = 0.90,
                   mode: str = "homography",
                   ransac_thr: float = 10.0,
                   return_details: bool = False):
    """
    mode:
      - 'raw'        : one-way ratio test only (no mutual, no RANSAC)
      - 'mutual'     : mutual ratio test (cross-check), no RANSAC
      - 'affine'     : mutual ratio test + RANSAC AffinePartial2D
      - 'homography' : mutual ratio test + RANSAC Homography (official SuperRetina)
    """
    if q_des_t is None or g_des_t is None or len(q_des_t) < 2 or len(g_des_t) < 2:
        return (0, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=bool)) if return_details else 0

    dists = torch.cdist(q_des_t, g_des_t, p=2)
    d2, idx2 = torch.topk(dists, k=2, dim=1, largest=False)
    mask_qg = d2[:, 0] < (knn_thresh * d2[:, 1])

    if mode in ("mutual", "affine", "homography"):
        gd2, gidx2 = torch.topk(dists, k=2, dim=0, largest=False)
        rev_ok = gd2[0] < (knn_thresh * gd2[1])
        rev_best = gidx2[0]
        best_g = idx2[:, 0]
        q_idx = torch.arange(len(q_des_t), device=dists.device)
        mask_qg = mask_qg & rev_ok[best_g] & (rev_best[best_g] == q_idx)

    q_sel = torch.nonzero(mask_qg, as_tuple=False).squeeze(1)
    n_good = int(len(q_sel))
    if n_good == 0:
        return (0, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=bool)) if return_details else 0

    g_sel = idx2[q_sel, 0]
    src = q_pts[q_sel.cpu().numpy()]
    dst = g_pts[g_sel.cpu().numpy()]

    if mode in ("raw", "mutual"):
        if return_details:
            return n_good, src, dst, np.ones(n_good, dtype=bool)
        return n_good

    if n_good < 4:
        if return_details:
            return 0, src, dst, np.zeros(n_good, dtype=bool)
        return 0

    if mode == "affine":
        _, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=ransac_thr,
                                             maxIters=300, confidence=0.96)
    elif mode == "homography":
        _, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thr,
                                    maxIters=300, confidence=0.96)
    else:
        raise ValueError(f"Unknown match mode: {mode}")

    if inl is None:
        inl_mask = np.zeros(n_good, dtype=bool)
        score = 0
    else:
        inl_mask = inl.ravel().astype(bool)
        score = int(np.sum(inl_mask))

    if return_details:
        return score, src, dst, inl_mask
    return score


def compute_score_matrix(q_ids, g_ids, feat_map, knn_thresh=0.90, mode="homography", ransac_thr=10.0):
    gpu_des = {k: (torch.from_numpy(d).to(DEVICE) if d is not None else None)
               for k, (_, d) in feat_map.items()}
    cache = {}
    scores = np.zeros((len(q_ids), len(g_ids)), dtype=np.float32)
    for i, qk in enumerate(q_ids):
        qp, qd = feat_map[qk][0], gpu_des[qk]
        for j, gk in enumerate(g_ids):
            key = (qk, gk)
            if key not in cache:
                gp, gd = feat_map[gk][0], gpu_des[gk]
                cache[key] = match_pair_gpu(qp, qd, gp, gd, knn_thresh=knn_thresh,
                                            mode=mode, ransac_thr=ransac_thr)
            scores[i, j] = cache[key]
    return scores


if __name__ == "__main__":
    from clean_loader_m5 import load_clean_vistel, imread_bgr
    v = load_clean_vistel()
    im = imread_bgr(v["queries"][0]["path"])
    sp = SuperPointExtractor()
    sr = SuperRetinaExtractorM5()
    p_sp, d_sp = sp.extract(im, "green_clahe")
    p_sr, d_sr = sr.extract(im, 0.01, "official")
    print(f"Sanity OK on {DEVICE}! SuperPoint: {p_sp.shape}, {d_sp.shape} | SuperRetina: {p_sr.shape}, {d_sr.shape}")
