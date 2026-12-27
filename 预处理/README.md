# 预处理：眼底视网膜图像数据体检、去重与无损边缘清洗

本目录包含全组统一洁净基准数据集（`data_clean/`）的完整构建代码、去重映射表、数据划分清单、捷径学习排查结果与审计报告（原始图像与无损 PNG 底片因体积达 1.37 GB 未直接提交至 Git，可通过脚本一键复现）。

## 目录结构

```text
预处理/
├── README.md                          # 本说明文档
├── README_DATA.md                     # data_clean/ 数据集规范与字段说明
├── src/
│   ├── build_clean_dataset.py         # 主流水线：双阶段去重 + 严格内接正圆裁剪 + 无损 PNG 存盘 + 自动 QA
│   ├── ml_preprocess.py               # 标准化预处理算子库（安全中文路径 I/O、绿通道/CLAHE、视盘定位、圆裁等）
│   ├── dataset.py                     # Vistel 与 FIRE 统一数据加载器
│   ├── verify_shortcut_fix.py         # 零血管纯轮廓捷径排查与清洗前后对比验证脚本
│   └── eval_p06_p33_corrected.py      # FIRE 重编码复图（P06 <-> P33）合并校验脚本
├── results/
│   ├── audit_report.json              # 全量清洗与零泄漏自动化质检报告
│   ├── fire_corrected_strict.json     # FIRE 去重后严格划分基准统计
│   ├── fire/
│   │   ├── dedup_mapping.csv          # FIRE 268 原始文件 -> 122 唯一图 -> 41 眼连通分量映射表
│   │   ├── manifest_unique.csv        # FIRE 122 张唯一图像清单（含 CleanSplit Query 41 / Gallery 81）
│   │   ├── manifest_pairs_134.csv     # FIRE 134 对官方配准清单
│   │   └── exclude_same_photo_mask.npy# 134×134 严格排除同图自匹配掩码
│   └── vistel/
│       ├── manifest.csv               # Vistel 198 张图像清单（40 眼，Query 40 / Gallery 158）
│       └── metadata.json              # Vistel 分辨率、视盘框与黄斑中心凹标注
└── figures/
    └── fig0_shortcut_edge_bump_audit.png  # FIRE 1:30 镜头凸起与 Vistel 平切边捷径排查对比图
```

## 核心清洗结论

1. **双阶段去重（避免同一底片跨集泄漏）**：FIRE 原始 268 文件（134 对）经 MD5 精确去重降至 124 张，再经像素差值比对合并重编码复图（`P06_2` 与 `P33_1`，MAE = 0.13）降至 **122 张唯一图 / 41 只独立眼睛**，按眼拆分为 41 Query + 81 Gallery（0 跨集复图）。
2. **严格内接正圆无损清洗（消除边缘伪影捷径）**：
   - FIRE 采用 `R = 0.462` 削平 1:30 处镜头凸起（`234 → 0 px`）；
   - Vistel 采用 `R = 0.470` 消除顶部平切拐角与侧凸（轮廓方差 `≤ 1.0 px`），保留 >94% 有效眼底；
   - **零血管纯外圈轮廓检索 Top-1** 从清洗前的 **23.1%（FIRE）/ 17.5%（Vistel）** 跌回随机基线 **2.4% / 2.5%**；
   - 全库采用 **无损 PNG** 存盘，圆内像素与原图 `MAE = 0.000`，圆外噪点严格为 `0`。
