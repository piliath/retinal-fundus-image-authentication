# 模块二最终有效代码

本包包含模块二最终实验与报告生成所需的 Python 脚本、依赖说明和原 README；不包含 `.venv`、数据集、结果目录、图片输出、临时 `_*.py` 试算脚本。

## 1. 最终报告主链路

按顺序运行即可复现最终报告的 mask、输入、后处理与叠加路径实验：

1. `module2_mask_preprocess.py`：mask 审计、四种输入与后处理对比、Grad-CAM / attention rollout 热图、统计表与图表。
2. `module2_path_ablation.py`：叠加路径 `RGB → green CLAHE → OD ROI → drop5`、drop-k 调优曲线。
3. `module2_step_figures.py`：三步的“问题图 + 前后对比”图。
4. `module2_principle_figures.py`：三步的原理图（CLAHE / OD ROI / drop-k）。

`module2_step_figures.py` 依赖 `module2_mask_preprocess.py` 和 `module2_path_ablation.py`；`module2_path_ablation.py` 依赖 `module2_mask_preprocess.py`。

## 2. 基线与模型对比

- `module2_deep_global.py`：ResNet50 / DINOv2 冻结特征基线。
- `module2_analysis.py`：错例、阈值与典型失败分析。
- `module2_visualize.py`：基线结果可视化。
- `module2_dinov2_attention.py`：DINOv2 注意力 rollout 与错因分析。

## 3. 微调与诊断（P0 阶段的辅助代码）

- `module2_dinov2_finetune.py`：DINOv2 微调基础实现。
- `module2_dinov2_finetune_v2.py`：最终微调/冻结对照实现，包含 LOGO 验证、PK 采样、投影头、后处理和固定 epoch 选择。
- `module2_diagnose.py`、`module2_postproc_eval.py`：诊断与后处理评测。
- `module2_finetune_compare.py`、`module2_finetune_history_plot.py`、`module2_plot_training_history.py`：微调结果对比与训练曲线。

`module2_dinov2_finetune_v2.py` 依赖 `module2_dinov2_finetune.py`，两个文件需放在同一目录。

## 4. 报告导出

- `export_report.py`：把 `module2_report.md` 转成单文件 HTML/PDF，图片内嵌，适合直接发送。
- 运行前需有 `module2_report.md` 及报告引用的图片目录；脚本默认会查找本目录下的 `module2_report.md`。

## 5. 环境与数据

- 依赖见 `requirements-module2.txt`。
- 数据与清单说明见 `README_DATA.md`。
- 原基线说明见 `README_MODULE2.md`。
- 运行时可使用现有 `.venv`，例如：`.\.venv\Scripts\python.exe module2_mask_preprocess.py --help`。

## 6. 未包含的内容

- `.venv/`、`__pycache__/`
- `fire/`、`vistel/` 数据集
- `module2_results*/` 结果目录和图片输出
- 临时探索脚本 `_*.py` 和临时图片
