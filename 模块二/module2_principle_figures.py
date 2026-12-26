from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "module2_results_path_ablation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MASK = ROOT / "module2_results_mask_preprocess"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc="#eef4fb", ec="#4d7aa8", fs=12):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.5, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#4d7aa8"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=18, linewidth=1.6, color=color))


def base_canvas(title):
    fig = plt.figure(figsize=(17, 8.5), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(0.5, 0.955, title, ha="center", va="center", fontsize=19, weight="bold")
    return fig, ax


def crop_panel(path, row, col):
    im = Image.open(path).convert("RGB")
    # Panels detected from the 4-column, 6-row example grids.
    xs = [50, 732, 1413, 2094]
    ys = [74, 594, 1114, 1633, 2153, 2673]
    w, h = 493, 493
    return im.crop((xs[col], ys[row], xs[col] + w, ys[row] + h))


def step1():
    fig, ax = base_canvas("Step 1 原理：限制对比度自适应直方图均衡化（CLAHE）")

    boxes = [
        ("RGB 眼底图\n（原始彩色图）"),
        ("取绿色通道 G\n（血管/视盘对比高）"),
        ("分块 tile\n（局部小窗口）"),
        ("直方图限幅均衡\n（clip_limit 截断）"),
        ("插值融合\n（输出增强绿通道）"),
    ]
    x0, w, gap = 0.025, 0.165, 0.025
    y, h = 0.70, 0.155
    for i, txt in enumerate(boxes):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, txt, fs=11)
        if i < len(boxes) - 1:
            arrow(ax, x + w + 0.004, y + h / 2, x + w + gap - 0.004, y + h / 2)

    # tile grid illustration
    gax = fig.add_axes([0.055, 0.16, 0.19, 0.34])
    g = np.linspace(0, 1, 256)[None, :] * 0.6 + np.linspace(0, 1, 256)[:, None] * 0.4
    gax.imshow(g, cmap="gray", vmin=0, vmax=1)
    for k in range(1, 5):
        gax.axhline(k * 63.75, color="#d95f02", lw=1.5)
        gax.axvline(k * 63.75, color="#d95f02", lw=1.5)
    gax.set_xticks([]); gax.set_yticks([])
    gax.set_title("图像被切成局部小块", fontsize=11)

    # two histograms
    hist_before = np.exp(-0.5 * ((np.arange(0, 256) - 85) / 14) ** 2)
    hist_after = np.exp(-0.5 * ((np.arange(0, 256) - 95) / 35) ** 2)
    h1 = fig.add_axes([0.32, 0.16, 0.20, 0.31])
    h1.fill_between(np.arange(256), hist_before, color="#8da0cb", alpha=0.8)
    h1.set_title("局部直方图：集中在窄区间", fontsize=11)
    h1.set_xlabel("像素强度"); h1.set_yticks([])
    h2 = fig.add_axes([0.56, 0.16, 0.20, 0.31])
    h2.fill_between(np.arange(256), hist_after, color="#fc8d62", alpha=0.8)
    h2.axhline(0.32, color="#d62728", ls="--", lw=1.3)
    h2.text(5, 0.34, "clip limit：超过限幅的计数被截断", color="#d62728", fontsize=10)
    h2.set_title("限幅均衡后：分布被拉开但不过度放大", fontsize=11)
    h2.set_xlabel("像素强度"); h2.set_yticks([])

    fig.text(0.5, 0.075,
             "CLAHE 全称：Contrast Limited Adaptive Histogram Equalization（限制对比度自适应直方图均衡化）。\n"
             "它只做局部对比度增强，不改变图像尺寸；血管和视盘边缘变清楚，但原始颜色/亮度分布会被改变。",
             ha="center", va="center", fontsize=12, linespacing=1.5)
    fig.savefig(OUT / "step1_clahe_principle.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def step2():
    fig, ax = base_canvas("Step 2 原理：从热图规律到视盘 ROI 裁剪")
    raw_rn = crop_panel(MASK / "heatmap_examples_resnet50_vistel.png", 0, 0)
    raw_dv = crop_panel(MASK / "heatmap_examples_dinov2_vistel.png", 0, 0)
    roi_rn = crop_panel(MASK / "heatmap_examples_resnet50_vistel.png", 4, 0)
    # 在 OD ROI 面板上重新标出视盘边界框（VISTEL 元数据换算到 ROI 内的相对位置）
    dr = ImageDraw.Draw(roi_rn)
    W, H = roi_rn.size
    dr.rectangle([0.31 * W, 0.29 * H, 0.69 * W, 0.71 * H], outline=(0, 188, 212), width=6)

    ax.text(0.22, 0.835, "① 热图现象（raw RGB）", ha="center", va="center", fontsize=13, weight="bold")
    ax.text(0.58, 0.835, "② 由热图得到的裁剪方案", ha="center", va="center", fontsize=13, weight="bold")
    ax.text(0.86, 0.835, "③ 裁剪后热图（OD ROI）", ha="center", va="center", fontsize=13, weight="bold")

    a1 = fig.add_axes([0.035, 0.37, 0.19, 0.38])
    a1.imshow(raw_rn); a1.set_xticks([]); a1.set_yticks([]); a1.set_title("ResNet50 Grad-CAM", fontsize=10)
    a2 = fig.add_axes([0.235, 0.37, 0.19, 0.38])
    a2.imshow(raw_dv); a2.set_xticks([]); a2.set_yticks([]); a2.set_title("DINOv2 attention rollout", fontsize=10)
    ax.text(0.23, 0.33, "OD 热图质量仅 5.1%（ResNet）/ 9.2%（DINOv2）\nOD 面积 2.25%，富集仅 2.3–4.1×",
            ha="center", va="center", fontsize=11, linespacing=1.4)

    # schematic full image + ROI box
    sax = fig.add_axes([0.475, 0.36, 0.20, 0.40])
    sax.set_xlim(0, 1); sax.set_ylim(0, 1); sax.axis("off")
    sax.add_patch(Circle((0.50, 0.50), 0.47, facecolor="#f4c9a8", edgecolor="#222", lw=1.2))
    # vessels / background hints
    for t in np.linspace(-0.3, 0.3, 7):
        sax.plot([0.5 + t, 0.5 - 0.25 * t], [0.22, 0.78], color="#b04a35", lw=0.8, alpha=0.5)
    # OD
    sax.add_patch(Circle((0.23, 0.55), 0.085, facecolor="#fff2b8", edgecolor="#a67c00", lw=1.0))
    # ROI 30% side
    roi = Rectangle((0.08, 0.40), 0.30, 0.30, fill=False, edgecolor="#00bcd4", lw=2.5)
    sax.add_patch(roi)
    sax.text(0.23, 0.26, "ROI 30%×30%\n仅覆盖 9% 像素", ha="center", va="center", fontsize=10, color="#007b8a")
    sax.set_title("整图 → 裁出视盘周围", fontsize=10)

    arrow(ax, 0.445, 0.56, 0.462, 0.56)
    arrow(ax, 0.685, 0.56, 0.705, 0.56)

    a3 = fig.add_axes([0.725, 0.37, 0.25, 0.38])
    a3.imshow(roi_rn); a3.set_xticks([]); a3.set_yticks([]); a3.set_title("OD ROI 内的热图", fontsize=10)
    ax.text(0.85, 0.33, "OD 占输入面积 25%，却拿到 30%–44% 热图质量\nOD 被放大到整个输入，保留周围上下文",
            ha="center", va="center", fontsize=11, linespacing=1.4)

    fig.text(0.5, 0.115,
             "发现链：热图显示 raw 注意力分散、视盘只分到 5.1%–9.2% 的热图质量 → 得到“把视盘周围裁成 ROI”的方法。\n"
             "为什么不是直接硬 mask：硬 OD mask 虽把富集提高到 5.6–8.6×，但把 OD 外全部置零会损失上下文且 raw 检索下降；\n"
             "ROI 裁剪是把视盘从 9% 像素放大到 100% 输入，而不是简单屏蔽背景。",
             ha="center", va="center", fontsize=12, linespacing=1.55)
    fig.savefig(OUT / "step2_roi_principle.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def step3():
    fig, ax = base_canvas("Step 3 原理：gallery 中心化 + 丢弃前 k 个主成分（drop-k）")
    boxes = [
        ("输入特征\nquery + gallery\n（d 维向量）"),
        ("估计 gallery 均值 μ\n（所有图的共同方向）"),
        ("中心化 F − μ\n（去掉共同偏移）"),
        ("SVD / PCA\n（找主方向 PC）"),
        ("丢前 k 个 PC\n（k=5 默认）\n投影 + L2 归一化"),
    ]
    x0, w, gap = 0.025, 0.17, 0.022
    y, h = 0.70, 0.155
    for i, txt in enumerate(boxes):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, txt, fs=10.5)
        if i < len(boxes) - 1:
            arrow(ax, x + w + 0.003, y + h / 2, x + w + gap - 0.003, y + h / 2)

    # raw vector cluster with common mean direction
    rng = np.random.default_rng(7)
    vax = fig.add_axes([0.045, 0.15, 0.27, 0.34])
    vax.set_xlim(-0.15, 1.05); vax.set_ylim(-0.15, 1.05); vax.axis("off")
    pts = np.array([0.68, 0.46]) + rng.normal(0, 0.055, size=(45, 2))
    vax.scatter(pts[:, 0], pts[:, 1], s=14, color="#1f77b4", alpha=0.65)
    vax.add_patch(FancyArrowPatch((0, 0), (0.68, 0.46), arrowstyle="-|>", mutation_scale=18,
                                  lw=2.2, color="#d62728"))
    vax.text(0.69, 0.53, "μ（共同均值方向）", color="#d62728", fontsize=10)
    vax.text(0.50, 0.08, "raw：不同 eye 的 cosine 均值高达 0.70–0.79",
             ha="center", fontsize=10.5)
    vax.set_title("raw 特征共享一个偏移方向", fontsize=11)

    # centered / dropped schematic
    cax = fig.add_axes([0.35, 0.15, 0.27, 0.34])
    cax.set_xlim(-1.05, 1.05); cax.set_ylim(-1.05, 1.05); cax.axis("off")
    cax.axhline(0, color="#999", lw=0.8); cax.axvline(0, color="#999", lw=0.8)
    pts2 = rng.normal(0, 0.22, size=(45, 2))
    cax.scatter(pts2[:, 0], pts2[:, 1], s=14, color="#2ca02c", alpha=0.65)
    cax.plot([-1, 1], [0, 0], color="#d62728", ls="--", lw=1.8)
    cax.text(0.05, 0.10, "被去掉的 top PC 方向", color="#d62728", fontsize=10)
    cax.text(0, -0.88, "center + drop5：不同 eye 的 cosine 均值≈0",
             ha="center", fontsize=10.5)
    cax.set_title("中心化 + 丢弃少量主方向后", fontsize=11)

    ax.text(0.86, 0.31,
            "为什么有效：\n"
            "① 共同均值方向主导余弦相似度，先中心化去掉 μ；\n"
            "② 少数 top PC 方差很大，也混入负样本相似度，\n"
            "   丢掉前 k 个方向可截断负样本长尾；\n"
            "③ k 太大会丢掉身份信息，k=0 即 center-only；\n"
            "   k=5 处在 1–15 的平台区，是稳健默认值。",
            ha="center", va="center", fontsize=12, linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.5", fc="#f6f8fb", ec="#4d7aa8"))

    fig.text(0.5, 0.07,
             "重要：drop5 的完整操作包含两步——“减 gallery 均值做中心化” + “丢掉前 5 个 gallery 主成分（PC）”。\n"
             "中心化是主要收益来源；丢弃少量 top PC 再进一步压缩负样本长尾。",
             ha="center", va="center", fontsize=12, linespacing=1.5)
    fig.savefig(OUT / "step3_drop5_principle.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    step1()
    step2()
    step3()
    print("principle figures written to", OUT)
