# 基于眼底视网膜图像的身份认证

<p align="center">
  <strong>中文</strong> | <a href="README_EN.md">English</a>
</p>

<p align="center">
  <a href="https://www.modelscope.cn/datasets/Lihuahua2022/retinal-fundus-image-authentication"><img src="https://img.shields.io/badge/Dataset-ModelScope-624AFF?style=flat-square" alt="ModelScope Dataset"/></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-EE4C2C?style=flat-square" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Benchmark-Vistel%20%26%20FIRE-1F2937?style=flat-square" alt="Benchmark"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="License: MIT"/></a>
</p>

## 项目简介

视网膜血管位于眼球内部深处，分支结构因人而异且成年后基本稳定，适合高安全等级的生物特征身份认证。本项目在 **Vistel（40 只眼 / 198 张）** 与 **FIRE（去重聚类后 41 只眼 / 122 张）** 两个公开眼底彩照数据集上，构建了从零泄漏数据清洗到多路线算法对比与系统落地的完整评测体系。

项目首先通过 MD5 与像素残差二级去重消除跨对复图泄漏，并以无损 PNG 内接正圆裁剪消除外缘轮廓伪影，确立纯 RGB 洁净基准。在此基础上，全组并行推进并系统演进了五条技术路线：**传统全局特征（HOG）** 通过平移匹配与三线索自动视盘定位攻克大位移子类；**深度全局特征（冻结 ResNet50）** 通过绿通道 CLAHE、视盘 ROI 裁剪与 PCA drop5 消除域共性偏移；**通用局部关键点（SIFT）** 结合绿通道增强、自适应圆形掩码与四点单应 RANSAC 实现双库 100.0% 检索；**血管结构关键点** 以纯 RGB 骨架提取约 44 个语义分叉点，配合极坐标描述子与两点相似 RANSAC 提速近 40 倍；**深度学习关键点（SuperRetina）** 实现端到端均匀布点与 FIRE 0% EER，并经无泄漏自监督旋转微调修复大角度旋转短板。最后，将 HOG 粗排与 SuperRetina 精排级联（`8.7 ms`），并完成开集门禁 FAR/FRR 阈值标定。

- **清洗后数据集（ModelScope）**：https://www.modelscope.cn/datasets/Lihuahua2022/retinal-fundus-image-authentication

---

## 整体流程框架

```text
1. 数据体检与标准化清洗（预处理/）
├── 1.1  原始数据体检、分辨率统一与 MD5 + MAE 二级去重（建立零泄漏划分）
└── 1.2  外缘伪影实证与统一无损 PNG 内接正圆清洗（纯轮廓捷径 17.5%/23.1% → 2.5%/2.4%）

2. 全局图像特征路线（快速匹配，探索整图表示的上限）
├── 2.1  传统全局特征：HOG（模块一/）—— 6 特征对比 → 几何偏移诊断 → ±2 格平移 + 三线索视盘定位
└── 2.2  深度全局特征：ResNet50（模块二/）—— 骨干对比 → Grad-CAM 诊断 → CLAHE + OD ROI + PCA drop5

3. 局部关键点路线（摆脱整图对齐依赖，攻克大位移与视盘出画）
├── 3.1  通用局部关键点：SIFT（模块三/）—— 绿通道 CLAHE + 自适应圆形掩码 + Lowe Ratio + 四点 RANSAC
├── 3.2  血管结构关键点（模块四/）—— 纯 RGB Frangi+Sato 骨架（~44 点）+ 极坐标描述子 + 两点 RANSAC
└── 3.3  深度学习关键点：SuperRetina（模块五/）—— 端到端均匀布点（~474 点）+ 无泄漏自监督旋转微调

4. 全景对比与系统落地（模块五/）
├── 4.1  五路线统一口径对比与速度-精度 Pareto 前沿
├── 4.2  2.1 HOG 粗排 + 3.3 SuperRetina (knn = 0.80) 两阶段级联加速
└── 4.3  FIRE 1:N 开集门禁阈值标定（FAR / FRR）与场景选型
```

---

## 1. 数据体检与标准化清洗（`预处理/`）

### 1.1 体检与二级去重
对原始两库依次执行解码校验、分辨率统计与重复排查：Vistel 198 张图像混有 6 种分辨率且 3 种罕见尺寸仅归属单一员工，因此全组统一规定缩放至固定输入尺寸；FIRE 原为 134 对（268 文件）眼底配准库，存在严重的跨对复用同一底片现象，通过 **MD5 哈希去重（268 → 124）+ 像素 MAE 残差比对（重编码复图 `0.13` vs 同眼真实双拍 `2.66`，124 → 122）** 并按连通分量聚类，整理出 **41 只独立眼睛（41 Query / 81 Gallery）**，Vistel 划分为 **40 只独立眼睛（40 Query / 158 Gallery）**，确保跨集零泄漏。

### 1.2 外缘伪影实证与无损正圆清洗
检查有效视场外缘发现两类几何伪影：FIRE 1:30 方向存在 234 px 镜头凸起，Vistel 外圈存在平切拐角。实测表明，仅凭零血管纯黑白轮廓检索在 Vistel / FIRE 上竟可达 **17.5% / 23.1%**（随机基线 2.5%），且陌生人原图 SIFT 连线大量吸附在黑边与凸起处。为此对全库执行统一居中内接正圆裁剪（FIRE `R = 0.462`，Vistel `R = 0.470`），并将保存格式从 JPEG（q=98 会在圆外产生约 3.8 万个振铃噪点）切换为**无损 PNG**，彻底消除凸起、平切拐角与圆外噪点，将纯轮廓捷径准确率压回随机水平（**2.5% / 2.4%**）。

<p align="center">
  <img src="assets/01_rim_shortcut.png" width="88%" alt="外缘伪影诱发捷径实证"/>
</p>

<p align="center">
  <img src="assets/02_lossless_cleaning.png" width="86%" alt="统一无损正圆清洗前后对比"/>
</p>

---

## 2. 全局图像特征路线

### 2.1 传统全局特征：HOG（`模块一/`）
在 36 组预处理与相似度条件下横向对比 6 种传统全局特征（HOG、缩略图、Gabor、DCT、颜色直方图、LBP），HOG 综合胜出；配合 Lab 亮度均衡与多尺度血管增强后，整图基线在 Vistel / FIRE 上分别为 77.5% / 41.5%。尝试视盘-黄斑自动转正与 ±8° 多角度匹配均无增益（+0.0%），统计全库几何偏移后发现台式相机实拍旋转均 `< 7°`，真正导致失配的是最高达 **61.3%** 的视场平移。据此转向抗平移设计：先引入 `±2 格滑动匹配` 吸收小位移（升至 95.0% / 73.2%），再结合「局部最亮、血管最密、血管汇向」三条线索自动定位视盘、裁出 `0.6R` 区域与整图 HOG 融合，最终将 Vistel 推至 **100.0%**、FIRE 推至 **87.8%**（全部增益来自大位移 FIRE-P 子类，`3/27 → 22/27`），1:81 匹配仅耗时 **0.35 ms**；结构遮挡消融证实 79% 的得分来自血管（47%）与视盘轮廓（32%），主要边界在于视盘完全出画或明暗反差剧烈时无法对齐。

<p align="center">
  <img src="assets/03_route21_hog.png" width="88%" alt="2.1 传统全局 HOG 主线演进"/>
</p>

### 2.2 深度全局特征：冻结 ResNet50（`模块二/`）
在对比多种预训练骨干网络后，以冻结 ResNet50 检验高层语义全局特征能否绕开像素错位。原图 RGB 基线在双库仅得 80.0% / 46.3%；Grad-CAM 热力图显示原图下视盘仅分到 5.1%–6.4% 的注意力能量，而直接涂黑外围的硬掩码会破坏血管上下文使准确率不升反降（60.0% / 41.5%）。改为 `绿通道 CLAHE + 30% 边长视盘 ROI 裁切放大` 后升至 87.5% / 61.0%。针对所有眼底共享相似底色导致异眼原始余弦均分高达 0.75 的域偏移问题，引入仅基于底库计算的均值中心化与 **PCA drop5**（丢弃方差最大的前 5 个共性主成分），将同眼与异眼余弦均值间距从 `0.15` 拉大到 `0.58`，在不微调权重的情况下达到 **Vistel 95.0% / FIRE 65.9%**（mAP 91.6% / 68.9%，耗时 **0.42 ms**）。

<p align="center">
  <img src="assets/04_route22_resnet.png" width="88%" alt="2.2 深度全局 ResNet50 主线诊断"/>
</p>

---

## 3. 局部关键点路线

两条全局路线耗时虽均在 1 ms 以内，但整图压缩表示在 61.3% 大平移与视盘出画下存在天然上限，因此转向不依赖整图对齐的三条局部关键点路线。

### 3.1 通用局部关键点：SIFT（`模块三/`）
灰度 SIFT 加最近邻基线因血管对比度弱（FIRE 均仅 143 点）且误配多，双库 Top-1 仅 92.5% / 65.9%，EER 超过 40%。前端改用 `绿通道 CLAHE` 将 FIRE 平均关键点增至 1957 点，并拟合内缩 3–5 px 的自适应圆形掩码剔除边缘干扰点（Vistel 边缘点占比由 13.7% 压至 1.4%）。后端系统对比 Baseline、CrossCheck、Lowe Ratio（`d1 < 0.75 d2`）与 Ratio + 四点单应 RANSAC 四种策略：加入 Lowe Ratio 后双库 Top-1 即达 **100.0% / 100.0%**，叠加 RANSAC 进一步将 FIRE EER 压至 **1.48%**（mAP 99.3%）。实测也暴露出其局限：FIRE 仍有 3 对开集错判、约 2000 个通用点导致 1:81 耗时高达 **3578 ms**，且大量点落在非血管背景纹理上。

<p align="center">
  <img src="assets/05_route31_sift.png" width="88%" alt="3.1 通用关键点 SIFT 主线演进"/>
</p>

### 3.2 血管结构关键点（`模块四/`）
针对 SIFT 点数庞大且含大量非血管背景点的问题，走医学先验路线并坚持全程纯 RGB 输入（不使用 Vistel 自带血管图）：前端经 `Frangi 主干增强 + 0.5×Sato 细分支增强 → 自适应 0.7 倍 Otsu 二值化 → 单像素骨架细化`，定位 8 邻域度数 ≥ 3 的血管分叉与交叉点，每图仅保留约 **44 个**语义明确的结构点（不足 SIFT 的 3%）。描述子结合「实拍旋转 `< 7°`」先验设计 3 环 × 16 扇区局部极坐标直方图，刻意保留分支绝对朝向（较旋转不变 Shape Context 在 FIRE 上高出 12.2%）；匹配阶段改用两点相似变换 RANSAC 滤除 Hungarian 局部错配。纯 RGB 五步演进最终达到 **Vistel 100.0% / FIRE 97.6%**（mAP 97.3%），匹配耗时降至 **91.3 ms**（较 SIFT 快近 40 倍），仅在共享分叉不足 5 点的极小重叠样本（`eye_24`）上失手。

<p align="center">
  <img src="assets/06_route32_vessel.png" width="88%" alt="3.2 血管结构关键点主线流程"/>
</p>

### 3.3 深度学习关键点：SuperRetina 与旋转微调（`模块五/`）
复现 ECCV 2022 眼底专用半监督模型 SuperRetina，端到端一次前向同时输出关键点概率热力图与 256 维稠密描述子，依靠渐进式扩点（PKE）在眼底均匀布点（单图约 **474 点**，94.9% 位于视盘外围）。因官方预训练权重含 Vistel 来源图像，严格仅在未参与预训练的 FIRE 上评测，达到 **100.0% Top-1 与 0.00% EER**（`45.2 ms`），且在严重失焦模糊与暗光噪声下均保持 100.0%。压力测试暴露出 `+30°` 旋转骤降至 **9.8%** 的短板，排查源码 `train_util.py` 第 35 行定位到训练旋转增强被写死在 `degrees=[-3, 3]`。仅用 Vistel 底库 **158 张原图**（完全不接触 Query 与 FIRE），冻结教师稳住找点热力图、以 `1 : 3.75` 分层学习率微调 18 轮（5.4 分钟），在**不增推理耗时（1×）**前提下将 FIRE `+25° / +30°` 拉升至 **100.0%**，`+45°` 提至 **61.0%**（对照 5× 耗时的 TTA-5 在 `0°–45°` 全达 100.0%）。

<p align="center">
  <img src="assets/07_route33_superretina_pke.png" width="86%" alt="SuperRetina 与手工分叉点对比及 PKE 扩点示意"/>
</p>

<p align="center">
  <img src="assets/08_route33_rotation_ft.png" width="88%" alt="SuperRetina 自监督旋转微调前后效果与曲线对比"/>
</p>

---

## 4. 五路线全景对比、两阶段级联与开集门禁（`模块五/`）

### 4.1 统一口径横向对比与 Pareto 前沿

| 技术路线 | 对应目录 | FIRE Top-1 | Vistel Top-1 | 1:81 匹配耗时 | 是否训练 | 主要特点与边界 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **2.1 传统全局 (HOG)** | `模块一/` | 87.8% | 100.0% | **0.35 ms** | 否 | 毫秒级极速；视盘完全出画或强明暗反差下失效 |
| **2.2 深度全局 (ResNet50)** | `模块二/` | 65.9% | 95.0% | 0.42 ms | 冻结预训练 | 免手工特征；全局池化在大位移下易失准 |
| **3.1 通用关键点 (SIFT)** | `模块三/` | **100.0%** | **100.0%** | 3578 ms | 否 | 免训练精度高；约 2000 点匹配极慢，FIRE EER 1.48% |
| **3.2 血管结构关键点** | `模块四/` | 97.6% | **100.0%** | 91.3 ms | 否 | 纯 CPU 仅约 44 点；极小重叠共享分叉不足时漏检 |
| **3.3 深度关键点 (SuperRetina)** | `模块五/` | **100.0%** | 不纳入\* | 45.2 ms | 半监督+微调 | FIRE EER 0.00%；微调后单次推理抗 ±30° 旋转 |

> \* SuperRetina 官方预训练权重包含 Vistel 来源图像，为避免训练集重叠，不纳入 Vistel 排名。匹配耗时均按底库特征预提取后的在线 `1:81` 检索口径实测。

<p align="center">
  <img src="assets/09_pareto_frontier.png" width="86%" alt="五条路线 FIRE 准确率与匹配耗时 Pareto 前沿"/>
</p>

### 4.2 两阶段级联加速与开集 FAR/FRR 标定
由 Pareto 前沿可见，高速端 **2.1 HOG（0.35 ms）** 与高精度端 **3.3 SuperRetina（45.2 ms）** 之间存在跨越两个数量级的空白。我们以 **2.1 HOG 粗排**（Top-15 召回率 95.1%，明显高于 ResNet50 的 85.4%）结合 **SuperRetina (`knn = 0.80`) 精排**（收紧 `knn_thresh` 由 0.90 至 0.80 提速约 3 倍）：FIRE 上 Top-15 级联仅需 **8.7 ms** 即把准确率提至 **95.1%**（较全库精排提速 **5.2×**），Vistel 上 Top-5 仅 **3.8 ms** 即达 **100.0%**。在 FIRE `1:N` 开集门禁口径下，异眼最高 12 内点、粗排召回同眼最低 88 内点，在宽达 76 点的安全区间 `[13, 88]` 内取推荐阈值 **`T = 35`**，可实现 **`FAR = 0.0%`** 与 **`FRR = 4.9%`**（全库精排时 `FRR = 0.0%`）。

<p align="center">
  <img src="assets/10_cascade_results.png" width="86%" alt="两阶段级联准确率与耗时对比"/>
</p>

<p align="center">
  <img src="assets/11_far_frr_curve.png" width="76%" alt="级联系统开集门禁 FAR 与 FRR 曲线"/>
</p>

---

## 仓库目录结构与快速复现

```text
retinal-fundus-image-authentication/
├── README.md                # 中文说明文档
├── README_EN.md             # English README
├── assets/                  # README 配图素材（11 张实拍与实验图）
├── 预处理/                  # 1. 数据体检、MD5+MAE 二级去重、无损正圆清洗与零泄漏划分
│   ├── src/                 # 清洗、去重与校验脚本
│   ├── results/             # 清洗统计与划分清单
│   └── README_DATA.md       # 数据集说明文档
├── 模块一/                  # 2.1 传统全局特征（6 特征对比、HOG 平移匹配、三线索视盘定位与消融）
│   ├── main.py              # 主评测入口
│   ├── parts_test.py        # 视盘血管/轮廓结构遮挡消融
│   └── retina/              # 特征与定位核心代码
├── 模块二/                  # 2.2 深度全局特征（冻结 ResNet50、Grad-CAM 诊断、OD ROI 与 PCA drop5）
│   ├── module2_deep_global.py
│   ├── module2_diagnose.py
│   └── README_MODULE2.md
├── 模块三/                  # 3.1 通用局部关键点（绿通道 CLAHE SIFT、自适应圆形掩码与 RANSAC）
│   ├── ver9.py              # 完整评测与可视化脚本
│   └── results_v9/          # 双库实测分数矩阵与可视化结果
├── 模块四/                  # 3.2 血管结构关键点（纯 RGB Frangi+Sato 骨架、极坐标与两点 RANSAC）
│   ├── README_MODULE4.md
│   └── REPORT_MODULE4.md
├── 模块五/                  # 3.3 & 4. SuperRetina 复现、自监督旋转微调、两阶段级联与 FAR/FRR 标定
│   ├── src/                 # 推理、压力测试、微调与 HOG/ResNet 级联脚本
│   ├── weights/             # 旋转微调权重
│   ├── results/             # 实验指标 JSON 与分数矩阵
│   ├── requirements.txt     # 模块五运行依赖
│   └── MODULE5_REPORT_V2.md
├── 可视化/                  # 最终 62 页 PPT 与课程报告的全部定稿绘图脚本及配图素材
│   ├── src/                 # PPT 构建脚本（build_ppt_v22.py）与 19 个配图脚本
│   ├── ppt_assets/          # 最终 PPT 实际引用的 139 个高清素材
│   └── report_figures/      # 最终课程报告 16 张高清组合配图
├── 展示PPT/                 # 脱敏版最终汇报 PPT（62 页）与逐页演讲稿（DOCX + MD）
└── LICENSE                  # MIT 开源许可证
```

### 运行环境与复现步骤
- **测试环境**：Windows 11 / Intel Core i5-14600K / NVIDIA GeForce RTX 5070（CUDA 12.8）/ Python 3.12.10 / PyTorch 2.11.0+cu128 / OpenCV 5.0.0 / NumPy 2.4.4 / scikit-learn 1.9.1
- **快速开始**：
  1. 克隆本仓库：`git clone https://github.com/piliath/retinal-fundus-image-authentication.git`
  2. 从 [ModelScope 数据集仓库](https://www.modelscope.cn/datasets/Lihuahua2022/retinal-fundus-image-authentication) 下载清洗完毕的 Vistel / FIRE 无损 PNG 图像与划分清单（或运行 `预处理/src/` 从原始数据重新生成）。
  3. 按各模块目录下的说明文档分别运行对应路线的评测、微调或级联脚本。

---

## 参考文献

1. Liu J, Li X, Wei Q, et al. *Semi-supervised Keypoint Detector and Descriptor for Retinal Image Matching*. ECCV 2022.
2. Hernandez-Matas C, Zabulis X, Triantafyllou A, et al. *FIRE: Fundus Image Registration Dataset*. Modeling and Artificial Intelligence in Ophthalmology, 2017.
3. Lowe D G. *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV, 2004.
4. Dalal N, Triggs B. *Histograms of Oriented Gradients for Human Detection*. CVPR 2005.
5. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*. CVPR 2016.
6. Fischler M A, Bolles R C. *Random Sample Consensus: A Paradigm for Model Fitting*. Communications of the ACM, 1981.
