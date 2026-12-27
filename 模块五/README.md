# 模块五：深度学习眼底关键点路线（SuperRetina）与两阶段级联系统

本目录包含模块五的全部实验源码、结构化 JSON/NPZ 实验结果、无泄漏自监督旋转微调权重（`SuperRetina_rot_ft.pth`）、完整升级版实验报告与 10 张 300 DPI 高清配图（已按汇报 PPT 极简视觉规范统一重绘）。

> 详细实验数据、消融表格与机理分析请直接阅读：[MODULE5_REPORT_V2.md](MODULE5_REPORT_V2.md)

## 目录结构

```text
模块五/
├── README.md                                  # 本说明文档
├── requirements.txt                           # 模块五运行依赖
├── MODULE5_REPORT_V2.md                       # 模块五完整升级版技术报告（含实验 1~8 全量表格）
├── src/
│   ├── clean_loader_m5.py                     # 洁净数据集统一加载器与生物特征指标评估器（Top-1/mAP/AUC/EER/FAR/FRR）
│   ├── models_m5.py                           # SuperPoint & SuperRetina 封装与 GPU 匹配引擎（Raw/Mutual/Affine/Homography）
│   ├── exp1_ablation_and_comparison.py        # 实验一：SuperPoint vs SuperRetina V0→V3 跨代对比与逐步消融
│   ├── exp2_sensitivity_and_threshold.py      # 实验二：nms/knn/ransac 超参敏感性扫描（发现 knn=0.80 提速 3.2×）与门禁阈值标定
│   ├── exp3_cascade_system.py                 # 实验三（初版）：基础 ResNet50 + SuperRetina 两阶段级联
│   ├── exp4_stress_and_gt_reg.py              # 实验四：FIRE 133 官方真值配准 mAUC + 临床退化压力测试
│   ├── exp5_recovery_and_mechanism.py         # 实验五（升级 A）：第 2 章 5 例失败眼 5/5 回收 + 血管/熵机制量化 + 挖视盘反事实消融
│   ├── exp6_unified_cascade.py                # 实验六（升级 C）：接入第 2 章终版 ResNet50 嵌入重测两阶段级联（最高提速 42.5×）
│   ├── exp7_rotation_curve_and_tta.py         # 实验七（升级 B1）：0°~45° 连续旋转衰减曲线 + 免训练多角度 TTA-3/TTA-5
│   ├── exp8_rotation_finetune.py              # 实验八（升级 B2）：仅 Vistel Gallery 无泄漏 ±45° 自监督旋转微调与外部 FIRE 验收
│   ├── eval_hog_cascade.py                    # 实验九（第 4 章终版）：2.1 HOG 粗排 + SuperRetina (knn=0.80) 两阶段级联与开集 FAR/FRR 标定
│   ├── generate_m5_figures.py                 # v1 绘图脚本
│   └── generate_m5_figures_v2.py              # v2 统一风格 10 张 300 DPI 高清绘图脚本
├── results/
│   ├── exp1_ablation.json                     # 实验一全量指标
│   ├── exp1_scores.npz                        # 实验一 7 组配置全量得分矩阵
│   ├── exp2_sensitivity_threshold.json        # 超参敏感性与 FAR/FRR 曲线数据
│   ├── exp3_cascade.json                      # 初版级联数据
│   ├── exp4_stress_and_gt_reg.json            # FIRE 133 真值配准与临床压力测试数据
│   ├── exp5_recovery_and_mechanism.json       # 第 2 章 5 眼回收、血管命中率/空间熵与挖视盘消融数据
│   ├── exp6_unified_cascade.json              # 与第 2 章终版口径统一的两阶段级联数据
│   ├── exp7_rotation_curve_and_tta.json       # 0°~45° 连续旋转曲线与 TTA-3/TTA-5 数据
│   ├── exp8_rotation_finetune.json            # 仅 Vistel 无泄漏旋转微调验收数据
│   ├── exp9_hog_cascade.json                  # 2.1 HOG 粗排 + SuperRetina (knn=0.80) 终版级联指标（FIRE 95.1% @ 8.7 ms）
│   └── ch4_fire_score_matrices.npz            # 第 4 章 FIRE 多路线原始分数矩阵（供开集 FAR/FRR 标定）
├── weights/
│   └── SuperRetina_rot_ft.pth                 # 仅在 Vistel Gallery (158 图) 上无泄漏 ±45° 自监督微调后的权重（12 MB）
└── figures_v2/                                # 10 张 300 DPI 高清汇报配图（详见 MODULE5_REPORT_V2.md）
```

## 核心结果速览

- **打破 100% 平局（安全带 & 信噪比）**：SuperRetina V3 零错误安全带（Vistel `68` / FIRE `63`）是同输入 SuperPoint 的 `2.1×~3.2×`；双向验证 + RANSAC 单应将陌生人误匹配压缩 72%（`40 → 11`），最差信噪比跃升至 **`6.25×~7.2×`**；推荐门禁阈值 **$T^*=35$**（全三库 `0% FAR & 0% FRR`）。
- **回收第 2 章 5 例失败眼 + 摆脱视盘依赖**：对第 2 章全部 5 例失败眼（`eye_11, 15, 16, 27, 25`）实现 **5/5 Rank-1**（SNR `13.6×~38.8×`）；关键点 `94.9%` 均匀分布于非视盘外围（空间熵 `0.9868`），即使涂黑整个 `1.5×OD`（毁掉 30% 视盘 ROI）双库仍保持 **`100.0% Top-1 / 0.00% EER`**。
- **源码级根因定位 + 旋转破局**：定位官方 `train_util.py` 硬编码 `degrees=[-3, 3]` 导致 `>15°~20°` 断崖崩溃；**TTA-5** 在 `0°~45°` 全程 **`100% / 0% EER`**；仅用 Vistel Gallery 无泄漏微调的 **`SuperRetina_rot_ft.pth`** 在外部未见 FIRE 上**单次前向推理**实现 `0°~30°` 全程 **`100.0% Top-1`**（`+30°` 从 `9.8% → 100.0%`）。
- **两阶段级联工程落地**：接入第 2 章终版全局特征（`Vistel 95.0% / FIRE 65.9%`）+ `SuperRetina (knn=0.80)`，Vistel Top-10 达 **`100.0%`（`7.5 ms/图`，综合提速 `42.5×`）**，FIRE Top-10 拉升至 **`85.4%`（`6.0 ms/图`，提速 `23.9×`）**。

> **注**：运行复现代码需先按 `预处理/` 生成 `data_clean/` 并下载官方预训练权重 `SuperRetina.pth`（ECCV 2022）与 `superpoint_v1.pth`（MagicLeap）；400 MB 中间缓存 `m5_extracted_feats.pt` 未纳入版本控制，运行 `exp1_ablation_and_comparison.py` 即可自动重新生成。
