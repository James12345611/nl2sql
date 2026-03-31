# 2026-03-31 实验记录：轻量版 Schema 注入 + FLAN-T5

## 1. 目标
- 在现有 BIRD mini-dev 流程中加入“轻量版 schema 注入”。
- 重点观察 3 个指标：`Exact Match (EM)`、`Valid SQL Rate`、`Token F1`。
- 优先级：`EM > Valid SQL Rate > Token F1`。

## 2. 代码改动（具体）

本次核心改动文件：
- `scripts/prepare_text2sql_data.py`

改动点：
1. 新增基于 `sqlglot` 的 SQL 解析逻辑，从训练集 SQL 自动抽取每个 `db_id` 的表名与列名。
2. 新增 schema 索引构建：
   - `build_schema_index(...)`
   - 结构：`{db_id: {"tables": [...], "columns": [...]}}`
3. 新增 schema 提示拼接：
   - `schema_hint_text(...)`
   - 支持 `cn/en` 两种 prompt 风格。
4. 在输入构造函数中注入 schema hint：
   - `build_input_text(...)` 新增 `schema_hint` 参数并拼接到 `input_text`。
5. 新增 CLI 参数：
   - `--inject_schema`
   - `--schema_max_tables`
   - `--schema_max_columns`
6. 开启注入后输出摘要文件：
   - `schema_hint_summary.json`

## 3. 数据与训练配置

### 3.1 轻量 schema 数据构建
命令：

```bash
python scripts/prepare_text2sql_data.py \
  --processed_dir data/processed_schema_lite \
  --inject_schema \
  --prompt_style cn \
  --schema_max_tables 10 \
  --schema_max_columns 25
```

输出：
- `data/processed_schema_lite/bird_train_text2sql.jsonl`
- `data/processed_schema_lite/bird_mini_dev_text2sql.jsonl`
- `data/processed_schema_lite/schema_hint_summary.json`

### 3.2 训练（已完成）
硬件环境：
- Apple Silicon（MPS），16GB 内存环境

训练命令（稳定版）：

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 .venv/bin/python scripts/train_flan_t5.py \
  --model_name data/runs/flan_t5_small_full_2ep \
  --train_file data/processed_schema_lite/bird_train_text2sql.jsonl \
  --output_dir data/runs/flan_t5_small_schema_lite_continue1_retry2 \
  --num_train_epochs 1 \
  --learning_rate 5e-5 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --max_input_length 320 \
  --max_target_length 160 \
  --val_ratio 0.05 \
  --logging_steps 50 \
  --save_steps 400 \
  --eval_steps 400
```

训练日志关键结果：
- `train_runtime`: `1334s`
- `train_loss`: `7.782`
- `eval_loss`: `0.3801`

## 4. 评测流程与结果

### 4.1 推理与评测命令

```bash
.venv/bin/python scripts/predict_flan_t5.py \
  --model_dir data/runs/flan_t5_small_schema_lite_continue1_retry2 \
  --eval_file data/processed_schema_lite/bird_mini_dev_text2sql.jsonl \
  --output_file data/runs/flan_t5_small_schema_lite_continue1_retry2_predictions.jsonl

.venv/bin/python scripts/evaluate_bird_like.py \
  --pred_file data/runs/flan_t5_small_schema_lite_continue1_retry2_predictions.jsonl \
  --output_file data/runs/flan_t5_small_schema_lite_continue1_retry2_metrics.json
```

### 4.2 指标对比（500 条 mini-dev）

| 模型 | EM | Valid SQL Rate | Token F1 |
|---|---:|---:|---:|
| flan_t5_small_full_2ep | 0.004 | 0.816 | 0.60598 |
| flan_t5_small_full_2ep_continue1 | 0.004 | 0.814 | 0.61703 |
| flan_t5_small_full_3ep_en | 0.002 | 0.812 | 0.59857 |
| flan_t5_small_schema_lite_continue1_retry2 | **0.006** | **0.838** | 0.60082 |

相对 `flan_t5_small_full_2ep` 的变化：
- `EM`: `+0.002`（+0.2 个百分点）
- `Valid SQL Rate`: `+0.022`（+2.2 个百分点）
- `Token F1`: `-0.00515`（-0.515 个百分点）

## 5. 结论

- 轻量 schema 注入在当前实验下对高优先级指标是正向的：
  - `EM` 提升
  - `Valid SQL Rate` 明显提升
- `Token F1` 略有下降，说明生成 SQL 的词级相似度仍有优化空间。
- 该方案改动小、成本低、可直接纳入课程展示主线。

## 6. 后续建议

1. 在解码阶段加入 schema 约束（限制表/列名越界）。
2. 增加执行准确率（Execution Accuracy）评估，补齐数据库执行层指标。
3. 继续在 `schema_max_tables / schema_max_columns` 上做小网格搜索，平衡输入长度与召回。
