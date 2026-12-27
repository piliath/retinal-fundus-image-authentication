"""
Module 5 - Experiment B2 (v2 Upgrade):
  Leakage-Free Self-Supervised Rotation-Augmented Fine-Tuning of SuperRetina!
  - Root cause verified in official `third_party/SuperRetina/common/train_util.py` line 35:
      descriptor training hardcodes `degrees=[-3, 3]`, causing collapse at >=20-30 deg!
  - Training set: STRICTLY Vistel Gallery (158 images ONLY — 0 Vistel Query, 0 FIRE images!).
  - Self-supervised objective (teacher-student rotation equivariance + official triplet_margin_loss_gor):
      1. Frozen official SuperRetina teacher generates clean keypoints & detector map `semi_t(x)`.
      2. Random rotation theta in [-45, +45] deg (20% small [-10,+10] + 80% wide [-45,+45]) + mild scale/shift/jitter.
      3. Detector equivariance loss: L_det = BCE/MSE(semi_s(x), semi_t(x)) + MSE(semi_s(W(x)), W(semi_t(x))).
      4. Descriptor invariance loss: official `triplet_margin_loss_gor` (hard + random negatives, margin=0.8)
         between descriptors at matched keypoint pairs (p, W(p)) inside valid FOV!
  - Evaluation (strictly unseen external benchmark!):
      1. FIRE CleanSplit (41x81): continuous rotation 0, 5, 10, 15, 20, 25, 30, 45 deg
      2. FIRE CleanSplit (41x81): Severe Blur (sigma=18) & Dark+Noise (0.25x)
      3. Vistel Clean (40x158): verify zero regression on clean standard benchmark
      4. FIRE 133 Ground-Truth Registration mAUC (verify geometry accuracy preserved!)
"""
import os
import sys
import json
import math
import time
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

M5_SRC = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\module5\src"
sys.path.insert(0, M5_SRC)

from clean_loader_m5 import (
    load_clean_vistel, load_clean_fire_split, load_clean_fire_134,
    imread_bgr, evaluate_biometrics, M5_RES_DIR, M5_DIR
)
from models_m5 import (
    SuperRetinaExtractorM5, compute_score_matrix, match_pair_gpu,
    DEVICE, SR_WEIGHT, SR_DIR
)

if SR_DIR not in sys.path:
    sys.path.insert(0, SR_DIR)
from common.common_util import pre_processing, simple_nms, remove_borders, sample_keypoint_desc
from model.super_retina import SuperRetina
from loss.triplet_loss import triplet_margin_loss_gor

FT_WEIGHT = os.path.join(M5_DIR, "weights", "SuperRetina_rot_ft.pth")
FIRE_GT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project\data_clean\fire\ground_truth"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_rot_affine_theta(batch_size, img_size, device):
    """
    Generate batch of 2D similarity/rotation transforms:
      x_warped = grid_sample(x, grid_fwd) where grid_fwd maps warped_coord -> orig_coord.
      So if p_orig (x, y) in [-1, 1], then p_warped = theta_inv @ [p_orig, 1]^T!
    """
    thetas_fwd = []
    thetas_inv = []
    for _ in range(batch_size):
        if random.random() < 0.20:
            deg = random.uniform(-10.0, 10.0)
        else:
            deg = random.uniform(-45.0, 45.0)
        scale = random.uniform(0.92, 1.08)
        tx = random.uniform(-0.08, 0.08)
        ty = random.uniform(-0.08, 0.08)

        rad = math.radians(deg)
        c, s = math.cos(rad) / scale, math.sin(rad) / scale
        # Forward sampling matrix (warped -> orig) for F.affine_grid
        M_fwd = torch.tensor([
            [c, -s, tx],
            [s,  c, ty],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32, device=device)
        M_inv = torch.linalg.inv(M_fwd)
        thetas_fwd.append(M_fwd[:2])
        thetas_inv.append(M_inv[:2])
    return torch.stack(thetas_fwd, dim=0), torch.stack(thetas_inv, dim=0)


def sample_desc_at_norm_coords(desc_map, coords_norm, img_size=768):
    """
    Exact bit-for-bit identical descriptor sampling to SuperRetina inference (`sample_keypoint_desc`).
    desc_map: (1, D, Hd, Wd)
    coords_norm: (N, 2) in [-1, 1] (x, y)
    returns: (N, D) L2-normalized descriptors
    """
    pts_px = (coords_norm + 1.0) * 0.5 * (img_size - 1.0)
    samp = sample_keypoint_desc(pts_px.unsqueeze(0), desc_map, 8)[0]  # (D, N)
    return samp.permute(1, 0).contiguous()  # (N, D)


def rotate_bgr_clean(bgr, angle_deg):
    if abs(angle_deg) < 1e-6:
        return bgr
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def degrade_blur(bgr):
    return cv2.GaussianBlur(bgr, (0, 0), sigmaX=18.0)


def degrade_dark_noise(bgr, seed=123):
    rng = np.random.default_rng(seed)
    out = bgr.astype(np.float32) * 0.25
    noise = rng.normal(0.0, 8.0, size=out.shape).astype(np.float32)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


def train_rotation_adapted_superretina(vistel_gallery, epochs=18, batch_size=2, img_size=768):
    set_seed(42)
    print(f"\n[Train] Preloading {len(vistel_gallery)} Vistel Gallery images (ZERO FIRE / ZERO Vistel Query!)...", flush=True)
    imgs_tensor = []
    for it in vistel_gallery:
        bgr = imread_bgr(it["path"])
        g = pre_processing(bgr[:, :, 1])  # float32 [0, 1]
        g_r = cv2.resize(g, (img_size, img_size), interpolation=cv2.INTER_AREA)
        imgs_tensor.append(torch.from_numpy(g_r).unsqueeze(0))  # (1, H, W)
    imgs_tensor = torch.stack(imgs_tensor, dim=0)  # (N, 1, H, W) on CPU

    # Load frozen teacher & trainable student
    ckpt = torch.load(SR_WEIGHT, map_location=DEVICE, weights_only=False)
    teacher = SuperRetina(config=None, device=DEVICE)
    teacher.load_state_dict(ckpt["net"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = SuperRetina(config=None, device=DEVICE)
    student.load_state_dict(ckpt["net"])
    student.train()

    # Differential LR: gentle on shared encoder & detector, higher on descriptor head
    desc_params = []
    other_params = []
    for name, p in student.named_parameters():
        if any(k in name for k in ("convDa", "convDb", "convDc", "trans_conv")):
            desc_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": desc_params, "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": other_params, "lr": 4.0e-5, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Precompute teacher detector maps & keypoint normalized coords for all 158 Vistel gallery images!
    print("[Train] Caching frozen teacher keypoints & detector maps on Vistel Gallery...", flush=True)
    teacher_semi_list = []
    teacher_kps_norm_list = []
    with torch.no_grad():
        for i in range(len(imgs_tensor)):
            x = imgs_tensor[i:i+1].to(DEVICE)
            semi_t, _ = teacher.network(x)
            teacher_semi_list.append(semi_t.cpu())
            nms_t = simple_nms(semi_t, 10)
            kps_yx = torch.nonzero(nms_t[0, 0] > 0.01)
            scores = nms_t[0, 0][kps_yx[:, 0], kps_yx[:, 1]]
            kps_yx, scores = remove_borders(kps_yx, scores, border=12, height=img_size, width=img_size)
            # Keep inside FOV radius 0.44
            xy = torch.flip(kps_yx, [1]).float()  # (M, 2)
            xy_norm = (xy / ((img_size - 1) * 0.5)) - 1.0  # in [-1, 1]
            r2 = xy_norm[:, 0] ** 2 + xy_norm[:, 1] ** 2
            keep = r2 <= (0.88 ** 2)
            xy_norm = xy_norm[keep]
            scores = scores[keep]
            if len(xy_norm) > 360:
                topk = torch.topk(scores, 360).indices
                xy_norm = xy_norm[topk]
            teacher_kps_norm_list.append(xy_norm.cpu())

    N = len(imgs_tensor)
    t_start = time.time()
    history = []

    print(f"[Train] Starting {epochs} epochs on {N} Vistel Gallery images (batch={batch_size}, ±45 deg)...", flush=True)
    for ep in range(1, epochs + 1):
        idxs = list(range(N))
        random.shuffle(idxs)
        ep_loss_desc, ep_loss_det, ep_steps = 0.0, 0.0, 0

        for start in range(0, N - batch_size + 1, batch_size):
            b_idx = idxs[start:start + batch_size]
            x = imgs_tensor[b_idx].to(DEVICE)  # (B, 1, H, W)
            semi_t = torch.cat([teacher_semi_list[i] for i in b_idx], dim=0).to(DEVICE)

            theta_fwd, theta_inv = make_rot_affine_theta(batch_size, img_size, DEVICE)
            grid_fwd = F.affine_grid(theta_fwd, x.size(), align_corners=True)
            x_w = F.grid_sample(x, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)
            semi_t_w = F.grid_sample(semi_t, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)

            # Occasional mild contrast/brightness jitter on warped view
            if random.random() < 0.5:
                alpha = random.uniform(0.80, 1.20)
                beta = random.uniform(-0.08, 0.08)
                x_w_in = torch.clamp(x_w * alpha + beta, 0.0, 1.0)
            else:
                x_w_in = x_w

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                semi_s, desc_s = student.network(x)
                semi_s_w, desc_s_w = student.network(x_w_in)

                # Detector preservation + rotation equivariance
                loss_det = 20.0 * (F.mse_loss(semi_s, semi_t) + F.mse_loss(semi_s_w, semi_t_w))

                # Descriptor rotation-invariance loss (official triplet_margin_loss_gor)
                anchors, positives, negs_hard, negs_rand = [], [], [], []
                for b in range(batch_size):
                    pts_n = teacher_kps_norm_list[b_idx[b]].to(DEVICE)  # (M, 2) in [-1, 1]
                    if len(pts_n) < 20:
                        continue
                    ones = torch.ones((len(pts_n), 1), device=DEVICE, dtype=torch.float32)
                    pts_h = torch.cat([pts_n, ones], dim=1)  # (M, 3)
                    # Map orig normalized coord -> warped normalized coord via theta_inv
                    pts_w = pts_h @ theta_inv[b].T  # (M, 2)
                    # Keep points strictly inside warped FOV
                    valid = (pts_w[:, 0].abs() <= 0.90) & (pts_w[:, 1].abs() <= 0.90) & (
                        (pts_w[:, 0] ** 2 + pts_w[:, 1] ** 2) <= 0.88 ** 2
                    )
                    pts_n = pts_n[valid]
                    pts_w = pts_w[valid]
                    M_pts = len(pts_n)
                    if M_pts < 20:
                        continue

                    d_orig = sample_desc_at_norm_coords(desc_s[b:b+1].float(), pts_n, img_size)
                    d_warp = sample_desc_at_norm_coords(desc_s_w[b:b+1].float(), pts_w, img_size)

                    # Hardest negative in cosine/L2 distance + random negative (excluding self & spatial neighbors)
                    with torch.no_grad():
                        sim_mat = d_orig @ d_warp.T  # (M, M), higher = closer
                        # Exclude points within 0.04 normalized distance (~15px) so spatially close points aren't false negatives
                        dist_xy = torch.cdist(pts_n, pts_n)
                        sim_mat[dist_xy < 0.04] = -2.0
                        hard_idx = sim_mat.argmax(dim=1)
                        rand_idx = torch.randint(0, M_pts, (M_pts,), device=DEVICE)
                        same = (rand_idx == torch.arange(M_pts, device=DEVICE))
                        rand_idx[same] = (rand_idx[same] + 1) % M_pts

                    anchors.append(d_orig)
                    positives.append(d_warp)
                    negs_hard.append(d_warp[hard_idx])
                    negs_rand.append(d_warp[rand_idx])

                if len(anchors) > 0:
                    anc = torch.cat(anchors, dim=0)
                    pos = torch.cat(positives, dim=0)
                    nh = torch.cat(negs_hard, dim=0)
                    nr = torch.cat(negs_rand, dim=0)
                    loss_desc = triplet_margin_loss_gor(anc, pos, nh, nr, beta=1.0, margin=0.8)
                else:
                    loss_desc = torch.tensor(0.0, device=DEVICE)

                loss = loss_desc + loss_det

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()

            ep_loss_desc += float(loss_desc.item())
            ep_loss_det += float(loss_det.item())
            ep_steps += 1

        scheduler.step()
        ld = ep_loss_desc / max(ep_steps, 1)
        lt = ep_loss_det / max(ep_steps, 1)
        history.append({"epoch": ep, "loss_desc": round(ld, 4), "loss_det": round(lt, 4)})
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs} | loss_desc={ld:.4f}, loss_det={lt:.4f} | elapsed={time.time()-t_start:.1f}s", flush=True)

    os.makedirs(os.path.dirname(FT_WEIGHT), exist_ok=True)
    torch.save({"net": student.state_dict(), "epochs": epochs, "train_set": "Vistel_Gallery_158_only"}, FT_WEIGHT)
    print(f"[Train] Saved rotation-adapted weights to: {FT_WEIGHT} ({time.time()-t_start:.1f}s total)", flush=True)
    return history


def eval_fire_133_gt(sr_ext, fire_134):
    """Evaluate FIRE 133 GT registration mAUC (excluding corrupted P37)."""
    feats = {}
    all_imgs = {it["id"]: it["path"] for it in fire_134["queries"] + fire_134["gallery"]}
    for uid, p in all_imgs.items():
        feats[uid] = sr_ext.extract(imread_bgr(p), preprocess_mode="official")

    errs_by_cat = {"S": [], "P": [], "A": []}
    for q_it, g_it in zip(fire_134["queries"], fire_134["gallery"]):
        pid = q_it["pair"]
        if pid == "P37":
            continue
        cat = pid[0]
        gt_path = os.path.join(FIRE_GT_DIR, f"control_points_{pid}_1_2.txt")
        pts_gt = np.loadtxt(gt_path)  # cols: x1, y1, x2, y2 (1=gallery/ref, 2=query/mov)
        # Scale from 2912 -> 768
        scale = 768.0 / 2912.0
        p2 = pts_gt[:, 2:4] * scale  # query coords
        p1 = pts_gt[:, 0:2] * scale  # gallery coords

        pq, dq = feats[q_it["id"]]
        pg, dg = feats[g_it["id"]]
        _, sm, dm, im = match_pair_gpu(
            pq, torch.from_numpy(dq).to(DEVICE), pg, torch.from_numpy(dg).to(DEVICE),
            0.90, "homography", 10.0, True
        )
        in_idx = np.where(im)[0]
        if len(in_idx) >= 4:
            H, _ = cv2.findHomography(sm[in_idx], dm[in_idx], cv2.RANSAC, 10.0)
        else:
            H = None
        if H is None:
            errs_by_cat[cat].append(999.0)
        else:
            p2_h = np.hstack([p2, np.ones((len(p2), 1))])
            pred = (H @ p2_h.T).T
            pred = pred[:, :2] / (pred[:, 2:3] + 1e-8)
            # Back to 2912px error
            err = float(np.mean(np.linalg.norm((pred - p1) / scale, axis=1)))
            errs_by_cat[cat].append(err)

    res = {}
    all_e = []
    for c in ("S", "P", "A"):
        arr = np.array(errs_by_cat[c])
        all_e.extend(errs_by_cat[c])
        # FIRE official AUC over threshold 1..25 px
        aucs = [float(np.mean(arr <= t)) for t in range(1, 26)]
        res[c] = round(float(np.mean(aucs)), 4)
    all_e = np.array(all_e)
    res["mAUC"] = round((res["S"] + res["P"] + res["A"]) / 3.0, 4)
    res["acc_25px"] = round(float(np.mean(all_e <= 25.0)), 4)
    res["median_err_px"] = round(float(np.median(all_e)), 2)
    return res


def run_exp_b2():
    print("=" * 78, flush=True)
    print("MODULE 5 EXP B2: LEAKAGE-FREE ROTATION FINE-TUNING (VISTEL-ONLY -> UNSEEN FIRE)", flush=True)
    print("=" * 78, flush=True)

    vistel = load_clean_vistel()
    fire_cs = load_clean_fire_split()
    fire_134 = load_clean_fire_134()

    # 1. Fine-tune strictly on Vistel Gallery (158 images)
    history = train_rotation_adapted_superretina(vistel["gallery"], epochs=18, batch_size=2, img_size=768)

    # 2. Load fine-tuned model
    sr_ft = SuperRetinaExtractorM5(weight_path=FT_WEIGHT)

    results = {
        "train_protocol": "Self-supervised ±45° rotation equivariance + official triplet_margin_loss_gor on Vistel Gallery ONLY (158 imgs, 0 Vistel Query, 0 FIRE)",
        "train_history": history,
        "vistel_clean": {},
        "fire_rotation_curve": [],
        "fire_stress_other": {},
        "fire_133_gt_reg": {},
    }

    # 3. Vistel Clean check (40x158)
    print("\n--- [Eval 1/4] Vistel Clean (40 Query x 158 Gallery) ---", flush=True)
    v_feats = {it["id"]: sr_ft.extract(imread_bgr(it["path"]), preprocess_mode="official")
               for it in vistel["queries"] + vistel["gallery"]}
    v_qids = [q["id"] for q in vistel["queries"]]
    v_gids = [g["id"] for g in vistel["gallery"]]
    sv = compute_score_matrix(v_qids, v_gids, v_feats, knn_thresh=0.80, mode="homography", ransac_thr=10.0)
    rv = evaluate_biometrics(sv, vistel["queries"], vistel["gallery"])
    results["vistel_clean"] = {k: rv[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
    print(f"  Vistel Clean (FT, knn=0.80): Top1={rv['top1']*100:.1f}%, EER={rv['eer']*100:.2f}%, "
          f"gen_min/mean/imp={rv['gen_min']:.0f}/{rv['gen_mean']:.1f}/{rv['imp_max']:.0f}", flush=True)

    # 4. External Unseen FIRE CleanSplit Rotation Curve (0..45 deg) - SINGLE PASS!
    print("\n--- [Eval 2/4] External Unseen FIRE CleanSplit Rotation Curve (Single-Pass FT) ---", flush=True)
    f_qids = [q["id"] for q in fire_cs["queries"]]
    f_gids = [g["id"] for g in fire_cs["gallery"]]
    g_feats = {g["id"]: sr_ft.extract(imread_bgr(g["path"]), preprocess_mode="official") for g in fire_cs["gallery"]}
    q_bgrs_full = {q["id"]: imread_bgr(q["path"]) for q in fire_cs["queries"]}
    q_bgrs = {qid: cv2.resize(im, (768, 768), interpolation=cv2.INTER_AREA) for qid, im in q_bgrs_full.items()}

    for ang in [0, 5, 10, 15, 20, 25, 30, 45]:
        t0 = time.time()
        feats = dict(g_feats)
        for qid in f_qids:
            feats[qid] = sr_ft.extract(rotate_bgr_clean(q_bgrs[qid], ang), preprocess_mode="official")
        sf = compute_score_matrix(f_qids, f_gids, feats, knn_thresh=0.80, mode="homography", ransac_thr=10.0)
        elapsed = time.time() - t0
        rf = evaluate_biometrics(sf, fire_cs["queries"], fire_cs["gallery"])
        row = {
            "angle": ang, "sec": round(elapsed, 2),
            **{k: rf[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        }
        results["fire_rotation_curve"].append(row)
        print(f"  Rot +{ang:2d}° | Top1={rf['top1']*100:5.1f}%, mAP={rf['mAP']*100:5.1f}%, EER={rf['eer']*100:5.2f}%, "
              f"gen_min/mean/imp={rf['gen_min']:3.0f}/{rf['gen_mean']:5.1f}/{rf['imp_max']:2.0f} ({elapsed:.1f}s)", flush=True)

    # 5. External Unseen FIRE Blur & Dark+Noise check (make sure no degradation!)
    print("\n--- [Eval 3/4] External Unseen FIRE Blur & Dark+Noise Stress Check ---", flush=True)
    for tag, fn in [("blur_s18", degrade_blur), ("dark_noise", degrade_dark_noise)]:
        feats = dict(g_feats)
        for qid in f_qids:
            feats[qid] = sr_ft.extract(fn(q_bgrs_full[qid]), preprocess_mode="official")
        sf = compute_score_matrix(f_qids, f_gids, feats, knn_thresh=0.80, mode="homography", ransac_thr=10.0)
        rf = evaluate_biometrics(sf, fire_cs["queries"], fire_cs["gallery"])
        results["fire_stress_other"][tag] = {k: rf[k] for k in ("top1", "mAP", "eer", "gen_mean", "gen_min", "imp_max")}
        print(f"  {tag:12s} | Top1={rf['top1']*100:5.1f}%, EER={rf['eer']*100:5.2f}%, "
              f"gen_min/mean/imp={rf['gen_min']:3.0f}/{rf['gen_mean']:5.1f}/{rf['imp_max']:2.0f}", flush=True)

    # 6. FIRE 133 GT Registration mAUC
    print("\n--- [Eval 4/4] External Unseen FIRE 133 GT Registration mAUC ---", flush=True)
    gt_res = eval_fire_133_gt(sr_ft, fire_134)
    results["fire_133_gt_reg"] = gt_res
    print(f"  FIRE 133 GT (FT): S={gt_res['S']}, P={gt_res['P']}, A={gt_res['A']}, "
          f"mAUC={gt_res['mAUC']}, Acc@25px={gt_res['acc_25px']*100:.1f}%, MedErr={gt_res['median_err_px']}px", flush=True)

    out_path = os.path.join(M5_RES_DIR, "exp8_rotation_finetune.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp B2 results to: {out_path}", flush=True)


if __name__ == "__main__":
    run_exp_b2()
