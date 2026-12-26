# 模块 2：深度全局特征身份检索

本模块在 FIRE 与 VISTEL 上对比冻结的 ImageNet 预训练 ResNet-50 和 DINOv2 ViT-B/14 全局嵌入。默认同时运行原彩照与绿通道输入两种设置，以原彩照作为两模型的必做对比，绿通道作为免训练改进尝试。

## 数据与评测

- FIRE 使用 `fire/manifest_unique.csv` 的 `clean_split`，即去重后的 41 张 query 和 81 张 gallery，不使用存在同底片泄漏风险的原始 134 对。
- VISTEL 使用 `vistel/manifest.csv` 的官方 40 张 query 和 158 张 gallery。
- 两个数据集都以 `eye_id` 作为身份标签。进入模型前将图像统一缩放至 224×224，使用 ImageNet 均值/标准差归一化；输入缩放、模型和距离设置在同一数据集内保持一致。
- 两模型均冻结参数，以全局平均池化得到嵌入，并做 L2 归一化；余弦相似度降序排序。报告 Rank-1、Rank-5、mAP。mAP 对每个 query 的正确身份 gallery 图像计算 AP 后取平均。
- 绿通道设置把绿色通道复制为 RGB 三通道，再沿用相同预训练归一化和评测流程。它是输入模态消融，不是微调；不需要用测试身份训练参数。

## 运行

在工作区根目录创建并激活虚拟环境后安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-module2.txt
```

先检查清单路径、query/gallery 图像哈希隔离以及 query 身份是否存在于 gallery；此步骤不加载 PyTorch：

```powershell
python module2_deep_global.py --check-data-only
```

完整运行两个模型、两种输入：

```powershell
python module2_deep_global.py --device auto --hf-endpoint https://hf-mirror.com
```

模型权重首次运行时由 `timm` 下载，需要可访问模型权重源的网络连接。若只需必做的原彩照对比，可加 `--no-green`；可用 `--models resnet50` 或 `--models dinov2` 单独运行，也可调整 `--batch-size`、`--image-size` 和 `--output-dir`。较大输入尺寸或批大小会增加显存/内存占用。

若当前网络可直接访问 `huggingface.co`，可从命令中省略 `--hf-endpoint https://hf-mirror.com`。

结果写入 `module2_results/summary.csv` 与 `module2_results/per_query.csv`。前者每行对应一个数据集、模型和输入设置；后者保留每个 query 的最佳候选、相似度、正确性和 AP。

## 结果可视化

评测完成后，可生成模型对比、绿通道消融、逐 query AP 分布和综合仪表盘：

```powershell
python module2_visualize.py --results-dir module2_results --output-dir module2_results/visualizations
```

输出包括 `module2_results_dashboard.png`、`module2_model_input_comparison.png`、`module2_rgb_model_comparison.png`、`module2_green_ablation.png` 和 `module2_ap_distribution.png`。

## 结果讨论建议

先比较 RGB 条件下两模型在两个数据集上的 Rank-1/mAP，再对照同一模型的 RGB 与 green_only 结果。不同数据集的身份数、gallery 大小及拍摄条件不同，横向比较绝对分数时需谨慎；应重点看模型排序是否稳定，以及绿通道是否在两个数据集上都带来一致变化。

预期局限需结合实际结果验证：通用预训练特征可能偏重 ImageNet 语义/纹理而非视网膜个体血管结构；颜色、照明和视场变化可能造成域偏移。绿通道可能突出血管，也可能丢失颜色和背景线索。数据规模小且身份划分有限，因此本基线不在测试身份上微调；后续若扩展，可按身份隔离训练/验证/测试后再尝试度量学习或眼底领域预训练模型。

不要在脚本运行前预填性能结论。实际分数以生成的 CSV 为准。

## 分工要求覆盖

- 必做对比：分别在 FIRE 和 VISTEL 上使用预训练 ResNet-50 与 DINOv2 做深度全局嵌入对比。
- 输入改进：固定原彩照基线，并对绿通道输入、预训练模型、池化形式和距离度量进行可控消融。
- 错例分析：使用逐 query CSV 找出 Rank-1 错例、低 AP 查询和被误认身份，并输出典型失败列表。
- 阈值调优：对每个数据集、模型和输入组合计算候选相似度阈值下的 FAR、FRR、TAR/TNR 和 Youden 指数。
- 横向比较：统一使用去重后的 FIRE 与官方 VISTEL 清单、相同评测口径和可视化模板。

运行完整基线与典型错例/阈值分析：

```powershell
python module2_deep_global.py --device auto
python module2_analysis.py --results-dir module2_results --output-dir module2_results/analysis
python module2_visualize.py --results-dir module2_results --output-dir module2_results/visualizations
```

分析输出包括 `threshold_summary.csv`、逐组合的 `threshold_*.csv` 和 `typical_failures.csv`。这里的阈值采用身份认证口径：查询与 Gallery 的最佳余弦相似度超过阈值时接受；Top-1 命中作为真实接受，Top-1 错误作为假接受观察对象。

## DINOv2 注意力错因分析

自动选择 FIRE 和 VISTEL 中 DINOv2-RGB 的成功与最低 AP 失败案例，并生成原图、注意力 rollout叠加图、成对对比面板和注意力统计：

```powershell
python module2_dinov2_attention.py --data-root .. --results-dir module2_results --output-dir module2_results/attention --device auto
```

也可指定案例：

```powershell
python module2_dinov2_attention.py --data-root .. --results-dir module2_results --cases fire:fire_eye_00_img0 fire:fire_eye_19_img0 vistel:vistel15_left_0 vistel:vistel0_left_0
```

输出包括每张 query 的单独叠加图、`dinov2_attention_success_failure_panel.png` 和 `dinov2_attention_statistics.csv`。统计中的注意力熵越低表示注意力越集中，中心区域集中度表示热力值落在眼底中心椭圆区域的比例。

注意力热力图是解释性可视化，不等于模型训练证据。报告中应先描述热力图客观现象，再将高集中于视盘和附近血管的成功案例与失败案例的散点、边缘和全图关注进行对照，最后由定量消融验证裁切、血管或分叉点特征是否真正提升指标。

## DINOv2 微调与冻结基线对比

新增独立微调脚本，不修改原冻结基线和已有图表：

```powershell
python module2_dinov2_finetune.py --datasets fire vistel --devices auto --input-mode rgb --train-blocks 1 --epochs 5
```

微调流程在 Gallery identity 上划分训练/验证记录，仅微调最后一个 Transformer block 和分类头；查询仍按原 Query/Gallery 口径评测。可指定环境：

```powershell
python module2_dinov2_finetune.py --devices cpu
python module2_dinov2_finetune.py --devices cuda
python module2_dinov2_finetune.py --devices both
```

`both` 会顺序运行 CPU 和可用 CUDA；如果当前环境没有 CUDA，则明确跳过 CUDA，不伪造 GPU 结果。FIRE 可选官方有效视野 mask：

```powershell
python module2_dinov2_finetune.py --datasets fire --devices cpu --mask-fire --input-mode rgb
```

微调结果写入 `module2_results_finetune/`，包括 checkpoint、`summary.csv` 和 `per_query.csv`。报告应同时保留冻结基线与微调结果，不能直接混用两套分数。