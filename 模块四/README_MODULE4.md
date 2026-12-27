# 模块 4：利用眼底血管解剖结构定位关键点

## 目标

不训练深度网络，利用眼底自身的血管结构完成同眼检索，并与模块 3 的通用自动选点形成对照。

- **VISTEL**：直接使用 manifest 提供的血管概率图；另保留“用 FIRE 前端从 RGB 自提取血管”的对照配置。
- **FIRE**：绿色通道 → FOV mask → CLAHE → Frangi + 0.5×Sato → 自适应 Otsu。
- 概率图 → 骨架 → 分叉/交叉图 → 关键点 + 局部极坐标描述子。
- 用两两相似变换 RANSAC 做几何一致性匹配，拒绝局部像但整体对不上的对应。

最终方法在 `module4_structural_improved.py`；旧基线保留在 `module4_structural_vessels.py`。

## 环境与数据

- 本模块目录包含**可复现代码、全部实验结果、报告和图**；不包含 FIRE / VISTEL 原始图像与概率图。
- 运行前把数据放到仓库根目录的 `fire/` 和 `vistel/`，清单路径按脚本约定（FIRE 使用 `manifest_unique.csv`，VISTEL 使用 `manifest.csv`）。
- 新建虚拟环境并安装依赖：`python -m venv .venv`，然后 `.venv\Scripts\python.exe -m pip install -r 模块四\requirements-module4.txt`。
- 结果目录已随包提供，直接阅读报告或运行复现命令时可先确认 `module4_results_final/` 是否存在。

## 最终结果

详细分析、消融、失败案例、与模块 3 的机制对比，以及用 SIFT 代理做的数值对照见 [`REPORT_MODULE4.md`](REPORT_MODULE4.md)；排版后的交付版为 `模块4实验报告_修订版.pdf`。

| 方法 | FIRE R@1 | FIRE R@5 | FIRE mAP | VISTEL R@1 | VISTEL R@5 | VISTEL mAP |
|---|---:|---:|---:|---:|---:|---:|
| 旧基线 | 0.024 | 0.122 | 0.091 | 1.000 | 1.000 | 1.000 |
| 通用 SIFT 代理 + 同款 RANSAC（cap 400） | 0.902 | 0.951 | 0.911 | 1.000 | 1.000 | 0.9998 |
| 通用 SIFT 代理 + 同款 RANSAC（cap 80） | 0.878 | 0.927 | 0.866 | 1.000 | 1.000 | 0.9666 |
| **改进（最终）** | **0.976** | **1.000** | **0.973** | **1.000** | **1.000** | **1.000** |
| 模块 2 深度最佳（参考） | 0.756 | 0.780 | 0.740 | 0.950 | 0.950 | 0.916 |

- FIRE 唯一 Rank-1 失败：`fire_eye_24_img0`，真实身份排第 5，属于低对比 + 小重叠场景；该 query 被 SIFT 代理答对。
- 与 SIFT 代理逐样本比较：FIRE 上结构路线 vs SIFT cap400 为 4:1（McNemar p = 0.375），vs 点数更接近的 cap80 为 5:1（p = 0.219）；VISTEL 同眼 R@1 持平、mAP 高 0.0002（SIFT400）或 0.033（SIFT80）。结构路线平均只用 44.0/60.8 个点，SIFT 代理为 148.2/350.0（cap400）与 71.4/80.0（cap80）。
- 评测是 **image-level 同眼检索**：gallery 同眼多张图都算 relevant，R@5 为 top-5 中任意同眼图，与模块 2 的实验口径一致。
- 旧基线的 FIRE 每张 query 都是 0 个关键点，排序完全退化到 gallery 文件顺序；0.024 不代表结构路线的能力上限，而是固定阈值 + 视野边缘伪响应导致的失败。
- 正向叠加消融（S0→S5，FIRE R@1）：旧基线 0.024 → 新骨架图前端 0.537 → 加 Sato 0.902 → 阈值 0.7 仍 0.902（R@5 0.976、mAP 0.909）→ 加 RANSAC 0.951 → 保留短叶枝 0.976；关键点从 0 → 11.1 → 22.1 → 28.5 → 28.5 → 44.0。
- 2×2 因子对照（最终前端，Hungarian/RANSAC × prune12/prune0）：RANSAC 主效应约 +6.1pp、prune 主效应约 +1.2pp，交互项约 +2.4pp；在 Hungarian 下不剪枝反而把 mAP 从 0.909 降到 0.866，所以剪枝收益依赖匹配器。
- 方向敏感的极坐标描述子比旋转不变 shape context 高 12.2 个百分点（后者为早期对照，未进入正向叠加链）。
- VISTEL 自提取对照：用 FIRE 前端从 RGB 自提取血管，FIRE/VISTEL R@1 仍为 1.000/1.000；VISTEL 提供概率图时关键点更多（60.8 vs 44.0），但排序已饱和，说明干净概率图不是通过“更多点”才拿到满分。
- 分数阈值审计（post-hoc，非校准）：FIRE t=7 接受 40/41 且全部正确，Vistel t=19 接受 39/40 且全部正确；这只说明低分可被拒识，不能直接部署。
- 数据审计：FIRE 41 query/81 gallery/41 眼，Vistel 40 query/158 gallery/40 眼；无缺失、无重复文件哈希、query-gallery 图像 ID 不重叠；Vistel 无人工逐图分叉/侧别标注，因此本工作只能定位到“可复现的血管分叉”，不能宣称“人工标注的解剖真实点”。
- 本报告所有关键配置都在同一评测集上做消融选定，R@1 是内部诊断而非盲测泛化；FIRE 40/41 的 95% Wilson 区间约 [0.874, 0.996]。

![最终路线与正向叠加消融汇总](fig_module4_summary.png)

![正向叠加消融](fig_module4_ablation.png)

## 运行

在工作区根目录：

```powershell
# 最终配置：FIRE + VISTEL
.venv\Scripts\python.exe 模块四\module4_structural_improved.py --dataset both --variant final --workers 8 --output-dir 模块四\module4_results_final

# 单个数据集
.venv\Scripts\python.exe 模块四\module4_structural_improved.py --dataset fire --variant final --workers 8 --output-dir 模块四\module4_results_final
.venv\Scripts\python.exe 模块四\module4_structural_improved.py --dataset vistel --variant final --workers 8 --output-dir 模块四\module4_results_final

# FIRE 正向叠加消融（S1-S5；S0 旧基线见下方复现命令）
.venv\Scripts\python.exe 模块四\module4_structural_improved.py --dataset fire --ablation s1_frontend s2_sato s3_threshold s4_ransac s5_unpruned --workers 8 --output-dir 模块四\module4_results_stack

# 合并 S0 旧基线与 S1-S5，生成报告使用的 summary_stack.csv
.venv\Scripts\python.exe 模块四\module4_make_stack_summary.py

# 通用自动选点代理（标准 SIFT，不加 CLAHE；400 点上限，默认）
.venv\Scripts\python.exe 模块四\module4_generic_keypoint_baseline.py 2>&1 | Tee-Object 模块四\_run_generic400.log

# 80 点预算对照
.venv\Scripts\python.exe 模块四\module4_generic_keypoint_baseline.py --max-keypoints 80 --output-dir 模块四\module4_results_generic_k80 2>&1 | Tee-Object 模块四\_run_generic80.log

# 2×2 因子对照（matcher × pruning，最终骨架图前端）
.venv\Scripts\python.exe 模块四\module4_structural_improved.py --dataset fire --ablation fact_h_p12 fact_h_p0 fact_r_p12 fact_r_p0 --workers 4 --output-dir 模块四\module4_results_factorial 2>&1 | Tee-Object 模块四\_run_factorial.log

# VISTEL 自提取对照（不用提供的概率图）
.venv\Scripts\python.exe 模块四\module4_structural_improved.py --dataset vistel --variant vistel_selfextract --workers 8 --output-dir 模块四\module4_results_vistel_selfextract 2>&1 | Tee-Object 模块四\_run_vistel_selfextract.log

# 数据审计、top-1 分数阈值审计
.venv\Scripts\python.exe 模块四\module4_data_audit.py
.venv\Scripts\python.exe 模块四\module4_score_threshold.py

# 重新生成报告图
.venv\Scripts\python.exe 模块四\module4_report_figures.py

# 生成报告 DOCX（再由 office_convert 转 PDF）
.venv\Scripts\python.exe 模块四\build_module4_report_docx.py
```

旧基线可这样复现：

```powershell
.venv\Scripts\python.exe 模块四\module4_structural_vessels.py --data-root . --output-dir 模块四\module4_results_baseline
```

## 关键参数（最终配置）

| 参数 | 值 | 说明 |
|---|---:|---|
| `size` | 512 | 统一处理分辨率 |
| `fire_mode` | `combo` | Frangi + 0.5×Sato |
| `fire_threshold_factor` | 0.7 | FIRE Otsu 系数，低于 1 以召回细分支 |
| `vistel_threshold_factor` | 1.0 | VISTEL 概率图干净，直接用 Otsu |
| `prune_length` | 0.0 | 保留短叶枝；正向叠加 S4→S5 显示不剪枝使 R@1 0.951→0.976 |
| `min_object_size` | 60 | 删除小连通域 |
| `keypoint_limit` | 80 | 每图最多关键点 |
| `keypoint_nms` | 14.0 | 关键点非极大值抑制半径（px） |
| `descriptor` | `polar` | 3 环 × 16 方向 bin + 度数 |
| `matcher` | `ransac` | 两点相似变换 RANSAC |
| `ransac_tolerance` | 8.0 | 512×512 下的 inlier 容差（px） |
| `ransac_scale_min/max` | 0.55 / 1.70 | 允许的均匀缩放范围 |
| `max_correspondences` | 80 | 每对图最多候选对应数 |

## 输出

`module4_results_final/`：

- `summary_sweep.csv`：数据集级 R@1/R@5/mAP、关键点统计、编码/匹配耗时、完整配置。
- `per_query_final_*.csv`：逐 query 的预测身份、真实排名、AP、关键点数量。
- `top5_final_*.csv`：每个 query 的 top-5 gallery、分数、inlier 数、是否正确。
- `features_final_*.csv`：每张图的阈值、二值像素、骨架像素、候选分叉数、关键点数。
- `scores_final_*.npz`：完整得分矩阵和 query/gallery 身份，便于复算指标或做融合。

`module4_results_stack/`：FIRE 正向叠加消融结果，`summary_sweep.csv` 为 S1–S5，`summary_stack.csv` 为合并 S0 后的完整表。

`module4_results_factorial/`：2×2 因子对照（Hungarian/RANSAC × prune12/prune0）。

`module4_results_vistel_selfextract/`：VISTEL 自提取对照结果。

`module4_results_generic/`：SIFT 代理（cap 400）结果 `summary_generic.csv`、`per_query_generic.csv`；`module4_results_generic_k80/`：cap 80 结果。

`module4_results_ablation/`：早期负向消融结果，仅作历史对照。

`data_audit_module4.csv`：数据审计；`module4_results_final/score_threshold_stats.csv`、`top1_scores.csv`：top-1 分数阈值审计。

图表：

- `fig_module4_pipeline.png`：原图 → 血管概率图 → 骨架 → 关键点。
- `fig_module4_matches.png`：正确/错误匹配的 RANSAC inlier 对比。
- `fig_module4_generic_vs_structural.png`：SIFT 通用关键点与血管骨架分叉点的空间分布对比。
- `fig_module4_summary.png`：路线 R@1 对比（旧基线/SIFT cap400/SIFT cap80/结构改进/模块 2）+ FIRE 正向叠加 R@1。
- `fig_module4_ablation.png`：FIRE 正向叠加的累计指标与 R@1 增益瀑布图。
- `fig_module4_factorial.png`：RANSAC × 剪枝的 2×2 因子结果。
- `fig_module4_threshold.png`：FIRE/VISTEL top-1 分数阈值—覆盖率—接受准确率。

## 优势

- **语义明确**：关键点就是血管分叉/交叉，可解释、可视化、可定位失败环节。
- **本路线无需训练**：CPU 传统图像处理即可运行，跨 FIRE/VISTEL 直接迁移（SIFT 代理和模块 2 使用外部预训练模型，不计入本路线的“无训练”）。
- **几何约束强**：两两相似变换 RANSAC 要求多个分叉符合同一旋转/缩放/平移，天然压制局部错配。
- **对全局外观变化不依赖**：输入是血管结构而非颜色/亮度统计。
- **在更低点数预算下保持排序质量**：相对 SIFT cap400，结构路线用约 1/3（FIRE）到 1/6（VISTEL）的点；相对更接近预算的 cap80，仍用 0.62～0.76 倍点数取得 FIRE R@1 0.976 vs 0.878、VISTEL mAP 1.000 vs 0.967。逐样本差异为 4:1 或 5:1，两次 McNemar 均不显著。
- **与深度方法互补且在本评测中更强**：FIRE 上覆盖模块 2 的全部成功样本，并额外答对 9 个模块 2 失败样本；但模块 2 配置也在同评测集上选出，且其特征提取用 GPU/外部预训练权重，不能等价成“同算力传统路线更优”。

## 瓶颈

- 依赖血管概率图质量；FIRE 的细血管召回、低对比和 FOV 边缘伪响应是主要误差源。
- 分叉点对骨架断裂、毛刺、交叉误判敏感；剪枝与保存短分支存在权衡。
- 只支持旋转 + 均匀缩放 + 平移，不能处理明显仿射/局部形变。
- 部分重叠且共享分支很少时，真实 inlier 可能只有 5 个，错误身份也能达到 6 个；裸 inlier 数缺少重叠归一化。
- 极坐标描述子保留方向、判别性强，但旋转后描述子会变；旋转不变 shape context 又太弱。二者之间需要方向归一化来调和。
- 样本量较小：FIRE R@1 的 95% Wilson 区间约 [0.874, 0.996]；VISTEL 的 1.000 是提供高质量血管图下的上界，需外部数据验证。
- 评测是 image-level 同眼检索（同眼多张图都算 relevant）；scores 中有同眼多图，且没有独立调参集：阈值 0.7、prune 0、RANSAC 等配置都是在同一评测集上做消融选出的，因此这是内部诊断而非盲测泛化。
- 没有人工逐图分叉/侧别/异常标注；VISTEL 也没有提供共享分叉真值，所以本工作只能证明“可复现的血管分叉”可匹配，不能宣称解剖真实点或临床可靠性。
- 非逐样本支配：少结构/部分重叠时 SIFT 可能补上结构路线漏掉的样本（如 FIRE `eye_24`），说明结构点不应被当作唯一候选来源。

## 下一步

1. 用视盘-黄斑轴或血管主方向做方向归一化，再使用方向敏感描述子。
2. 引入覆盖度/随机期望归一化的 inlier 显著性评分，处理少结构场景。
3. 尝试仿射 RANSAC、薄板样条或图匹配，处理非均匀缩放与部分重叠。
4. 多阈值/多尺度骨架融合，按跨阈值稳定性筛掉噪声分叉。
5. 在 DRIVE/STARE/HRF 等外部数据集上测试泛化。
6. 若做深度融合，只在结构路线低置信且深度特征高置信时启用，避免简单 z-score 融合引入新错误。
7. 把结构分叉点与 SIFT 关键词放进同一候选集/统一 RANSAC（或只在结构点不足时触发 SIFT），验证“语义约束 + 少结构召回”的互补收益。
