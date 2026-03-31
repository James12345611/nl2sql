# 参考文献（面向本次实验）

下列文献只服务你这次“单数据集 + 指标体系 + 训练调优 + 可视化”的作业目标。

## 一、数据集与基准

1. Yu et al., 2018, *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*  
   https://aclanthology.org/D18-1425/  
   用途：跨领域 text-to-SQL 任务定义与基准设置。

2. Li et al., 2024, *Can LLM Already Serve as a Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQLs*（BIRD）  
   https://arxiv.org/abs/2305.03111  
   用途：现实数据场景下的 NL2SQL 评测动机与方法。

3. BIRD Mini-Dev 官方仓库  
   https://github.com/bird-bench/mini_dev  
   用途：官方 EX / R-VES / Soft-F1 评测脚本与数据说明。

4. BIRD Mini-Dev 数据卡（Hugging Face）  
   https://huggingface.co/datasets/birdsql/bird_mini_dev  
   用途：可复现下载与字段定义。

## 二、评价指标与评测可靠性

5. Zhong et al., 2020, *Semantic Evaluation for Text-to-SQL with Distilled Test Suites*  
   https://arxiv.org/abs/2003.09093  
   用途：说明仅看字符串匹配不够，需重视执行层评估。

6. Min et al., 2023, *Evaluating Cross-Domain Text-to-SQL Models and Benchmarks*  
   https://aclanthology.org/2023.emnlp-main.99/  
   用途：分析不同指标下的评测偏差与可靠性问题。

## 三、训练与调优可借鉴方法

7. Scholak et al., 2021, *PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models*  
   https://aclanthology.org/2021.emnlp-main.779/  
   用途：提升 SQL 可执行性与生成约束能力。

8. Li et al., 2023, *RESDSQL: Decoupling Schema Linking and Skeleton Parsing for Text-to-SQL*  
   https://arxiv.org/abs/2302.05965  
   用途：面向 schema linking 的误差优化思路。

9. Pourreza and Rafiei, 2023, *DIN-SQL: Decomposed In-Context Learning of Text-to-SQL with Self-Correction*  
   https://arxiv.org/abs/2304.11015  
   用途：分解式推理与自纠错调优策略。

## 四、PPT 引用建议

- 数据集页：引用 1、2、4
- 指标体系页：引用 5、6，并补 3（实现来源）
- 调优方法页：引用 7、8、9
