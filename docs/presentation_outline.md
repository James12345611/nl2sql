# NL2SQL 汇报大纲（单数据集驱动）

本大纲围绕一个现实可用数据集组织，适合课程作业展示。

## 1. 背景与动机（1页）

- 为什么做 NL2SQL：
  - 降低 SQL 使用门槛
  - 支持自然语言数据分析入口
- 任务难点：
  - 语言歧义
  - schema grounding
  - SQL 语法与语义正确性

## 2. 任务定义（1页）

- 输入：
  - 自然语言问题 `question`
  - 可选外部证据 `evidence`
  - 数据库上下文（`db_id`，可扩展 schema）
- 输出：
  - 可执行 SQL
- 本项目任务设定：
  - BIRD Mini-Dev（`mini_dev_sqlite`）上的 text-to-SQL

## 3. 数据集与实验设置（1-2页）

- 评测集：
  - `birdsql/bird_mini_dev`（500条）
  - 字段包含 `question`、`evidence`、`SQL`、`difficulty`、`db_id`
- 训练集：
  - `birdsql/bird23-train-filtered`（6601条）
- 基线模型：
  - `google/flan-t5-small` 或 `google/flan-t5-base`
- 运行设置：
  - batch size、epoch、max length、decode 策略、硬件配置

## 4. 评价指标体系（2页，核心）

- `valid_sql_rate`：
  - 生成 SQL 可解析比例
- `exact_match`（规范化后）：
  - 预测 SQL 与参考 SQL 是否一致
- `token_f1`：
  - SQL 文本层面的局部重合程度
- 可选 `execution_accuracy`：
  - 在数据库可用时比较执行结果是否一致
- 分难度报告：
  - simple / moderate / challenging

如需对齐 BIRD 官方口径，可补充：
- EX
- R-VES
- Soft F1

## 5. 训练过程（2页）

- 数据预处理：
  - 构造 `input_text`（question + evidence + db_id）
  - 以 `gold_sql` 作为监督目标
- 监督微调：
  - Seq2Seq 生成 SQL
- 可复现实验：
  - 固定随机种子
  - 固定数据切分与参数
  - 保存 checkpoint 与配置

## 6. 调优过程（2页）

- 超参数调优：
  - learning rate、epoch、max length、beam size
- 输入模板调优：
  - 有/无 evidence
  - 包含/不包含 db_id
- 解码调优：
  - num_beams、max_new_tokens、length penalty
- 错误驱动迭代：
  - 按难度和 SQL 模式统计失败样本
  - 针对高频错误方向定向调参

## 7. 结果可视化（2页）

- 总体指标柱状图：
  - exact_match、valid_sql_rate、token_f1（可加 execution_accuracy）
- 难度分组图：
  - simple / moderate / challenging 对比
- 消融对比图（可选）：
  - baseline vs +evidence vs tuned decoding

## 8. 结果分析与局限（1页）

- 典型错误：
  - join 错误
  - 过滤条件缺失/错配
  - 聚合函数错误
  - 数值或实体 grounding 错误
- 当前局限：
  - 基线未进行完整 schema linking
  - SQL 文本一致性不等于语义完全等价

## 9. 总结与展望（1页）

- 结论：
  - 指标体系可以清晰定位模型改进方向
- 下一步：
  - 加入 schema linking
  - 引入 constrained decoding（如 PICARD 思路）
  - 对接 BIRD 官方完整评测链路
