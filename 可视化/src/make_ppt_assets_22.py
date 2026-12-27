"""
Generate 100% real, pure-white-canvas visual assets for Section 2.2 (Deep Global Features — Frozen ResNet50, P21-P25).
Computes real ResNet50 Grad-CAM heatmaps on CUDA, real CLAHE before/after & histograms, real negative-pair cosine
distributions before/after drop5, real drop-k sweep curves, and 4-step monotonic progression charts.
"""
import os
import sys
import csv
import json
from pathlib import Path
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = r"C:\Users\lidi1\Desktop\计算机视觉\大作业\project"
REPO_M2 = os.path.join(PROJECT_DIR, "ref_repos", "DeepGlobal", "模块二")
DATA_ROOT = Path(os.path.join(PROJECT_DIR, "data_clean"))
PATH_RES = Path(os.path.join(PROJECT_DIR, "module2_results_path_ablation"))
ASSETS_DIR = os.path.join(PROJECT_DIR, "ppt_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

sys.path.insert(0, REPO_M2)
from module2_mask_preprocess import (
    ImageBank, create_model, load_records, l2_normalize,
)
from module2_path_ablation import load_embeddings, postprocess_drop_k


def compute_resnet_gradcam(model, tensor_chw: torch.Tensor, device) -> np.ndarray:
    """Exact ResNet50 layer4[-1] Grad-CAM by backpropagating the L2 norm of the frozen global embedding."""
    acts, grads = [], []
    target_layer = model.layer4[-1]
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        model.zero_grad(set_to_none=True)
        x = torch.as_tensor(tensor_chw, dtype=torch.float32).unsqueeze(0).to(device).requires_grad_(True)
        feat = model(x)
        loss = torch.linalg.vector_norm(feat, dim=1).sum()
        loss.backward()
        A = acts[0][0].detach()   # (C, H, W)
        G = grads[0][0].detach()  # (C, H, W)
        w = G.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((w * A).sum(dim=0)).cpu().numpy()
        cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
    finally:
        h1.remove()
        h2.remove()


def overlay_cam_rgb(rgb_224: np.ndarray, cam_224: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    hm_bgr = cv2.applyColorMap((np.clip(cam_224, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    blended = np.clip(rgb_224.astype(np.float32) * (1.0 - alpha) + hm_rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return blended

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#1E4E8C"
C_RED = "#C62828"
C_GREEN = "#1E7A3E"
C_AMBER = "#B45309"
C_GRAY = "#7A828E"
C_INK = "#14171A"
C_BODY = "#3D444D"


def save_rgb_png(name: str, rgb_arr: np.ndarray):
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    buf.tofile(os.path.join(ASSETS_DIR, name))
    print("  [ASSET 2.2]", name, rgb_arr.shape)


def to_circle_bgra_from_rgb(rgb: np.ndarray, size: int = 320, r_frac: float = 0.465, pad_frac: float = 0.025):
    bgr = cv2.cvtColor(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    yy, xx = np.ogrid[:size, :size]
    dist = np.hypot(xx - (size - 1) * 0.5, yy - (size - 1) * 0.5)
    alpha = np.clip((r_frac * size - dist + 0.6) / 1.2, 0.0, 1.0)
    pad = int(pad_frac * size)
    return np.dstack([bgr, (alpha * 255).astype(np.uint8)])[pad:size - pad, pad:size - pad]


def save_bgra(name: str, arr: np.ndarray):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(os.path.join(ASSETS_DIR, name))
    print("  [ASSET 2.2]", name, arr.shape)


def main():
    print("Generating Section 2.2 (Frozen ResNet50) assets...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    model = create_model("resnet50", device)

    # ------------------------------------------------------------
    # 1. P21: Real ResNet50 Grad-CAM (RGB vs Hard OD Mask vs OD ROI) on Vistel & FIRE
    # ------------------------------------------------------------
    od_cache = PATH_RES / "fire_od_auto.json"
    recs_v = load_records(DATA_ROOT, "vistel", od_cache)
    recs_f = load_records(DATA_ROOT, "fire", od_cache)
    bank_v = ImageBank(DATA_ROOT, "vistel", 512)
    bank_f = ImageBank(DATA_ROOT, "fire", 512)

    # Pick clean, representative samples with visible optic discs
    rv = next(r for r in recs_v if r.image_id == "vistel14_left_0")
    rf = next(r for r in recs_f if r.image_id == "fire_eye_13_img0")

    for tag, bank, rec in [("v", bank_v, rv), ("f", bank_f, rf)]:
        # Raw RGB & Grad-CAM
        disp_rgb, tens_rgb = bank.prepare(rec, "rgb", "none", 224)
        cam_rgb = compute_resnet_gradcam(model, tens_rgb, device)
        ov_rgb = overlay_cam_rgb(disp_rgb, cam_rgb)
        # Draw crisp cyan OD box on RGB Grad-CAM so audience sees attention misses/diffuses around OD!
        bx = bank.od_display_bbox(rec, "rgb", 224)
        ov_rgb_box = ov_rgb.copy()
        cv2.rectangle(ov_rgb_box, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 235, 255), 2)

        # Hard OD Mask & Grad-CAM
        disp_odm, tens_odm = bank.prepare(rec, "rgb", "od", 224)
        cam_odm = compute_resnet_gradcam(model, tens_odm, device)
        ov_odm = overlay_cam_rgb(disp_odm, cam_odm)

        # OD ROI crop & Grad-CAM
        disp_roi, tens_roi = bank.prepare(rec, "od_roi", "none", 224)
        cam_roi = compute_resnet_gradcam(model, tens_roi, device)
        ov_roi = overlay_cam_rgb(disp_roi, cam_roi)

        save_rgb_png(f"p21_{tag}_rgb.png", cv2.resize(disp_rgb, (260, 260), interpolation=cv2.INTER_CUBIC))
        save_rgb_png(f"p21_{tag}_cam_rgb.png", cv2.resize(ov_rgb_box, (260, 260), interpolation=cv2.INTER_CUBIC))
        save_rgb_png(f"p21_{tag}_cam_odmask.png", cv2.resize(ov_odm, (260, 260), interpolation=cv2.INTER_CUBIC))
        save_rgb_png(f"p21_{tag}_cam_roi.png", cv2.resize(ov_roi, (260, 260), interpolation=cv2.INTER_CUBIC))

    # ------------------------------------------------------------
    # 2. P22: Step 1 CLAHE visual + histogram & Step 2 OD ROI crop + Grad-CAM visual
    # ------------------------------------------------------------
    # Pick low-contrast Vistel query so CLAHE boost is visually unmistakable!
    v_queries = [r for r in recs_v if r.split == "query"]
    def c_range(r):
        g = bank_v.image(r)[..., 1].astype(np.float32)
        h, w = g.shape
        yy, xx = np.ogrid[:h, :w]
        m = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) <= (0.46 * w) ** 2
        lo, hi = np.percentile(g[m], [5, 95])
        return float((hi - lo) / 255.0)
    r_low = min(v_queries, key=c_range)
    rgb_low = bank_v.prepare(r_low, "rgb", "none", 360)[0]
    g_low = rgb_low[..., 1]
    clahe_low = bank_v.prepare(r_low, "green_clahe", "none", 360)[0]

    save_bgra("p22_s1_rgb.png", to_circle_bgra_from_rgb(rgb_low, 320))
    save_bgra("p22_s1_green.png", to_circle_bgra_from_rgb(np.stack([g_low]*3, axis=-1), 320))
    save_bgra("p22_s1_clahe.png", to_circle_bgra_from_rgb(clahe_low, 320))

    # Compact histogram before vs after CLAHE (pure white, clean!)
    yy, xx = np.ogrid[:360, :360]
    m360 = ((xx - 179.5) ** 2 + (yy - 179.5) ** 2) <= (0.46 * 360) ** 2
    fig, ax = plt.subplots(figsize=(3.4, 1.95), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.hist(g_low[m360], bins=48, density=True, alpha=0.55, color="#8C95A1", label="绿通道原图")
    ax.hist(clahe_low[..., 1][m360], bins=48, density=True, alpha=0.60, color=C_BLUE, label="CLAHE 后")
    ax.set_xlabel("像素强度", fontsize=9, color=C_BODY)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CFD6DF")
    ax.tick_params(axis="x", labelsize=8.5, colors=C_GRAY)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p22_s1_hist.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.2] p22_s1_hist.png")

    # Step 2 ROI visuals on rf (FIRE off-center optic disc -> CLAHE full with cyan 9% box -> zoomed ROI -> Grad-CAM)
    full_clahe = bank_f.prepare(rf, "green_clahe", "none", 360)[0].copy()
    x0, y0, side = bank_f._crop_rect(rf)
    cv2.rectangle(full_clahe, (int(x0 * 360), int(y0 * 360)), (int((x0 + side) * 360), int((y0 + side) * 360)), (0, 220, 255), 4)
    crop_clahe, tens_croi = bank_f.prepare(rf, "clahe_od_roi", "none", 224)
    cam_croi = compute_resnet_gradcam(model, tens_croi, device)
    ov_croi = overlay_cam_rgb(crop_clahe, cam_croi)
    save_bgra("p22_s2_full_box.png", to_circle_bgra_from_rgb(full_clahe, 320, r_frac=0.460))
    save_rgb_png("p22_s2_roi_crop.png", cv2.resize(crop_clahe, (260, 260), interpolation=cv2.INTER_CUBIC))
    save_rgb_png("p22_s2_roi_cam.png", cv2.resize(ov_croi, (260, 260), interpolation=cv2.INTER_CUBIC))

    # ------------------------------------------------------------
    # 3. P23: Real Negative-Pair Cosine Similarity Distribution (Raw vs drop5) + drop-k Sweep Curve!
    # ------------------------------------------------------------
    emb_v = load_embeddings(PATH_RES / "embeddings", "vistel", "resnet50", "clahe_od_roi")
    emb_f = load_embeddings(PATH_RES / "embeddings", "fire", "resnet50", "clahe_od_roi")

    def neg_pos_sims(emb, k):
        q, g, qe, ge = emb["query"], emb["gallery"], emb["query_eyes"], emb["gallery_eyes"]
        if k < 0:
            qp, gp = l2_normalize(q), l2_normalize(g)
        else:
            qp, gp = postprocess_drop_k(q, g, k)
        sim = qp @ gp.T
        same = qe[:, None] == ge[None, :]
        return sim[~same], sim[same]

    n0_v, p0_v = neg_pos_sims(emb_v, -1)
    n5_v, p5_v = neg_pos_sims(emb_v, 5)
    n0_f, _ = neg_pos_sims(emb_f, -1)
    n5_f, _ = neg_pos_sims(emb_f, 5)
    print(f"  [Cosine Neg Mean] Vistel: raw={n0_v.mean():.3f} -> drop5={n5_v.mean():.3f} | FIRE: raw={n0_f.mean():.3f} -> drop5={n5_f.mean():.3f}")

    # Plot Vistel raw vs drop5 negative-pair & positive-pair separation cleanly!
    fig, ax = plt.subplots(figsize=(5.6, 2.75), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    bins = np.linspace(-0.35, 1.0, 56)
    ax.hist(n0_v, bins=bins, density=True, alpha=0.55, color=C_RED, label=f"原始特征 · 陌生眼（均值 {n0_v.mean():.2f}）")
    ax.hist(n5_v, bins=bins, density=True, alpha=0.60, color=C_BLUE, label=f"drop5 后 · 陌生眼（均值 {n5_v.mean():.2f}）")
    ax.axvline(n0_v.mean(), color=C_RED, ls="--", lw=1.4)
    ax.axvline(n5_v.mean(), color=C_BLUE, ls="--", lw=1.4)
    ax.annotate("", xy=(n5_v.mean() + 0.03, 4.15), xytext=(n0_v.mean() - 0.03, 4.15),
                arrowprops=dict(arrowstyle="->", color=C_INK, lw=1.8))
    ax.text((n0_v.mean() + n5_v.mean()) * 0.5, 4.55, "去除共同偏移方向", ha="center", fontsize=9.5, fontweight="bold", color=C_INK)
    ax.set_xlabel("不同眼睛特征对的余弦相似度（ResNet50 · CLAHE+ROI）", fontsize=9.5, color=C_BODY)
    ax.set_ylabel("密度", fontsize=9.5, color=C_BODY)
    ax.set_xlim(-0.38, 1.02)
    ax.set_ylim(0, 7.8)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.30)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p23_neg_sim_shift.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.2] p23_neg_sim_shift.png")

    # drop-k sweep curve (k = 0..40, CLAHE + OD ROI, Vistel & FIRE Rank-1 + mAP)
    k_rows = list(csv.DictReader((PATH_RES / "drop_k_sweep.csv").open(encoding="utf-8-sig")))
    fig, ax = plt.subplots(figsize=(5.7, 3.05), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    ax.axvspan(3, 12, color="#EEF4FC", alpha=0.90, label="稳健高分区 (k=3~12)")
    for ds_key, col, lbl in [("vistel", C_BLUE, "Vistel Rank-1"), ("fire", C_RED, "FIRE Rank-1")]:
        sub = [r for r in k_rows if r["dataset"] == ds_key and r["input"] == "clahe_od_roi" and int(r["k"]) <= 40]
        sub.sort(key=lambda r: int(r["k"]))
        ks = [int(r["k"]) for r in sub]
        r1 = [float(r["rank1"]) * 100 for r in sub]
        mp = [float(r["map"]) * 100 for r in sub]
        ax.plot(ks, r1, color=col, lw=2.2, marker="o", ms=4.5, label=lbl)
        ax.plot(ks, mp, color=col, lw=1.3, ls="--", alpha=0.65, label=f"{ds_key.upper()} mAP")
    ax.axvline(5, color=C_GRAY, ls=":", lw=1.3)
    ax.text(5.7, 79.5, "默认 k=5", fontsize=9, fontweight="bold", color=C_BODY)
    ax.set_xlabel("丢弃前 k 个主成分（k=0 为仅中心化）", fontsize=9.5, color=C_BODY)
    ax.set_ylabel("准确率 / mAP (%)", fontsize=9.5, color=C_BODY)
    ax.set_xlim(-1, 41)
    ax.set_ylim(28, 105)
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower left", fontsize=8.2, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p23_drop_k_sweep.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.2] p23_drop_k_sweep.png")

    # ------------------------------------------------------------
    # 4. P24: 4-step monotonic ResNet50 progression bar chart (Rank-1 & mAP!)
    # ------------------------------------------------------------
    p_rows = list(csv.DictReader((PATH_RES / "path_summary.csv").open(encoding="utf-8-sig")))
    def get_m(ds, st, metric):
        return float(next(r[metric] for r in p_rows if r["dataset"] == ds and r["stage"] == st)) * 100.0

    stages = ["S0_RGB", "S4_CLAHE", "S6_CLAHE_ROI", "S7_CLAHE_ROI_drop5"]
    st_lbls = ["原图 RGB", "+绿通道 CLAHE", "+视盘 ROI", "+PCA drop5"]
    v_r1 = [get_m("vistel", s, "rank1") for s in stages]
    f_r1 = [get_m("fire", s, "rank1") for s in stages]

    fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    x = np.arange(len(stages))
    w = 0.34
    b1 = ax.bar(x - w / 2, v_r1, w, color=C_BLUE, alpha=0.90, label="Vistel Rank-1")
    b2 = ax.bar(x + w / 2, f_r1, w, color=C_RED, alpha=0.88, label="FIRE Rank-1")
    ax.bar_label(b1, fmt="%.1f", padding=3, fontsize=9.5, fontweight="bold", color=C_BLUE)
    ax.bar_label(b2, fmt="%.1f", padding=3, fontsize=9.5, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(st_lbls, fontsize=10, color=C_INK)
    ax.set_ylabel("Top-1 准确率 (%)", fontsize=10.5, color=C_BODY)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_color("#CFD6DF"); ax.spines["bottom"].set_color("#CFD6DF")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "p24_resnet_path_bars.png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  [ASSET 2.2] p24_resnet_path_bars.png")

    print("All Section 2.2 assets generated successfully!")


if __name__ == "__main__":
    main()
