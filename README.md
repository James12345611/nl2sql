# NL2SQL 课程作业脚手架（数据集驱动）

本项目围绕一个可复现实验主线组织：

- 核心评测数据集：**BIRD Mini-Dev（SQLite split）**
- 可选训练集：**BIRD23 Train-Filtered**
- 先评测后分析：SQL 可解析率、Exact Match、Token F1 等指标
- 直接用于展示：`metrics.json` + 可视化图表

整体结构适配课程汇报中的关键部分：

- 背景与任务定义（简洁）
- 评价指标体系（重点）
- 训练与调优过程
- 结果可视化与误差分析

## 项目结构

```text
nl2sql-coursework/
  data/
    raw/
    processed/
    runs/
    figures/
  docs/
    presentation_outline.md
    references.md
  scripts/
    download_bird_data.py
    prepare_text2sql_data.py
    train_flan_t5.py
    predict_flan_t5.py
    evaluate_bird_like.py
    plot_metrics.py
    smoke_test.py
  .env.example
  environment.yml
  requirements.txt
```

## 快速开始

1. 创建并激活环境：

```powershell
conda env create -f environment.yml
conda activate nl2sql-bird
```

2. 检查依赖：

```powershell
python scripts/smoke_test.py
```

3. 下载并准备数据：

```powershell
python scripts/download_bird_data.py
python scripts/prepare_text2sql_data.py
```

4. 训练基线模型（示例）：

```powershell
python scripts/train_flan_t5.py `
  --model_name google/flan-t5-small `
  --train_file data/processed/bird_train_text2sql.jsonl `
  --output_dir data/runs/flan_t5_small_baseline `
  --num_train_epochs 1 `
  --max_train_samples 2000
```

5. 在 mini-dev 上推理：

```powershell
python scripts/predict_flan_t5.py `
  --model_dir data/runs/flan_t5_small_baseline `
  --eval_file data/processed/bird_mini_dev_text2sql.jsonl `
  --output_file data/runs/flan_t5_small_predictions.jsonl
```

6. 评估并可视化：

```powershell
python scripts/evaluate_bird_like.py `
  --pred_file data/runs/flan_t5_small_predictions.jsonl `
  --output_file data/runs/flan_t5_small_metrics.json

python scripts/plot_metrics.py `
  --metrics_file data/runs/flan_t5_small_metrics.json `
  --output_png data/figures/flan_t5_small_metrics.png
```

## 说明

- `evaluate_bird_like.py` 支持按 `difficulty` 分组统计指标。
- 如果后续补齐 Mini-Dev 完整数据库文件，可扩展对接 BIRD 官方 EX/R-VES/Soft-F1 评测脚本。

## 最新实验记录

- 轻量版 Schema 注入训练与评测总结（2026-03-31）：
  - `docs/schema_lite_training_report_20260331.md`
