# 可视化：定稿绘图代码与高清配图素材

本目录收录《基于眼底视网膜图像的身份认证》最终汇报 PPT（62 页 `v22` 定稿）与最终课程项目报告所用的全部**绘图生成代码**与**实际被引用的高清配图素材**。

> **精简原则**：已自动剔除 21 个旧版 `build_ppt_v1~v21.py` 草稿、72 个未被最终版引用的废稿配图，以及 21 个约 350 MB 的历史 `ppt_preview*` 整页预览截图目录，确保仓库清爽可复现。

## 目录结构

```text
可视化/
├── README.md                        # 本说明文档
├── src/                             # 21 个定稿生成与绘图脚本（0.41 MB）
│   ├── build_ppt_v22.py             # 最终 62 页汇报 PPT 主构建脚本
│   ├── render_ppt.ps1               # PowerPoint 逐页渲染辅助脚本
│   ├── make_ppt_assets.py           # 第 1 章：封面、任务背景、数据集与清洗图
│   ├── make_ppt_assets_21.py        # 第 2.1 节：传统全局 HOG 配图
│   ├── make_ppt_assets_21_v4.py     # 第 2.1 节：平移/视盘锚定精修配图
│   ├── make_ppt_assets_22.py        # 第 2.2 节：深度全局 ResNet50 / Grad-CAM / PCA 配图
│   ├── make_ppt_assets_v6.py        # 第 1~2 章：汇总与去共性精修图
│   ├── make_ppt_assets_v7.py        # 第 1~2 章：定稿版阶段汇总柱图
│   ├── make_ppt_assets_31.py        # 第 3.1 节：传统局部 SIFT 匹配与掩码对比图
│   ├── make_ppt_assets_32.py        # 第 3.2 节：血管分叉/交叉点匹配配图
│   ├── make_p36_ransac_real.py      # 第 3.2 节：真实眼底两点相似 RANSAC 对比图
│   ├── make_ppt_assets_33.py        # 第 3.3 节：SuperRetina 原理与消融配图（v1）
│   ├── make_ppt_assets_33_v2.py     # 第 3.3 节：SuperRetina 旋转/机制配图（v2）
│   ├── make_ppt_assets_33_v3.py     # 第 3.3 节：SuperRetina 精修配图（v3）
│   ├── make_ppt_assets_33_v4.py     # 第 3.3 节：SuperRetina 定稿配图（v4）
│   ├── make_ppt_assets_ch4.py       # 第 4 章：多路线全景对比与两阶段级联配图
│   ├── make_ppt_assets_v17.py       # 第 4 章：级联与安全阈值对比精修（v17）
│   ├── make_ppt_assets_v18.py       # 第 4 章：阈值与加速补充图（v18）
│   ├── make_ppt_assets_v19.py       # 第 4 章：最终收尾全景图（v19）
│   ├── make_report_figures.py       # 课程报告组合配图脚本（v1）
│   └── make_report_figures_v2.py    # 课程报告组合配图脚本（v2 最终版）
├── ppt_assets/                      # 最终 PPT 与报告实际引用的 139 个素材文件（50.18 MB）
└── report_figures/                  # 最终课程报告 16 张高清组合配图（20.35 MB）
```
