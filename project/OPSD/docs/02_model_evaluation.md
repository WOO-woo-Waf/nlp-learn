# 模型评估文档

## 1. 评估方法概述

本项目的评估目标是比较以下模型在数学推理、通用知识、常识推理和真实性上的差异：

```text
Base Qwen3-1.7B
OPSD Qwen3-1.7B LoRA
GRPO Qwen3-1.7B LoRA
```

评估分为三类：

```text
1. 主评估: MATH500, AIME24, AIME25, HMMT25, MMLU, MMLU-Pro
2. 补充评估: GSM8K, ARC-Challenge, HellaSwag, TruthfulQA-MC2
3. 成本评估: 运行时间, 显存占用, token 速度, GPU 数量
```

当前已完成的评估包括：

```text
Base / OPSD / GRPO 的 MMLU
Base / OPSD / GRPO 的 MMLU-Pro
Base / OPSD / GRPO 的 GSM8K
Base / OPSD / GRPO 的 ARC-Challenge
Base / OPSD / GRPO 的 HellaSwag
Base / OPSD / GRPO 的 TruthfulQA-MC2
```

当前尚未完成的核心评估是：

```text
Base / OPSD / GRPO 的 MATH500
Base / OPSD / GRPO 的 AIME24
Base / OPSD / GRPO 的 AIME25
Base / OPSD / GRPO 的 HMMT25
```

数学评估曾在 `base math500` 阶段因为 GPU 显存不足中断，需要等待空闲显存后用更低显存配置重跑。

评估使用两套工具：

```text
lm-evaluation-harness: 用于 MMLU, MMLU-Pro, GSM8K, ARC, HellaSwag, TruthfulQA
OPSD/eval/evaluate_math.py: 用于 MATH500, AIME24, AIME25, HMMT25
```

推理后端主要使用 vLLM，以提高批量生成速度。

## 2. 各部分评估细节

### 2.1 MATH500

MATH500 是数学推理主指标之一，包含 500 道来自 MATH benchmark 的题目。它比 GSM8K 更难，更适合测试模型的多步数学推理能力。

评估指标：

```text
accuracy
average correctness
pass@N
```

如果设置：

```text
VAL_N=4
```

则同一道题会生成 4 次答案。此时可以统计：

```text
avg@4: 4 次生成的平均正确率
pass@4: 4 次中至少一次正确的比例
```

评估流程：

```text
1. 读取 MATH500 数据
2. 为每道题构造 prompt
3. 使用 vLLM 批量生成答案
4. 抽取最终答案，优先抽取 \boxed{...}
5. 使用 math_verify 判断数学等价
6. 记录每题是否正确
7. 汇总 accuracy / pass@N / avg correctness
```

注意事项：

```text
1. max_new_tokens 会显著影响数学成绩
2. temperature 会影响 pass@N
3. thinking mode 会增加输出长度和显存压力
4. batch size 过大或 max_model_len 过大容易导致 OOM
```

### 2.2 AIME24 和 AIME25

AIME 是美国数学邀请赛，题目通常需要较强的数学推理。AIME24 和 AIME25 分别对应 2024 和 2025 年题目。

评估指标：

```text
accuracy
avg@N
pass@N
```

评估流程与 MATH500 类似，但题目数量较少，每年通常约 30 题。因此 AIME 更适合观察模型在高难数学题上的上限，但统计方差也会更大。

建议报告时同时给出：

```text
单次准确率
多次采样平均准确率
pass@N
```

### 2.3 HMMT25

HMMT 是 Harvard-MIT Mathematics Tournament。HMMT25 用来进一步评估模型在竞赛数学题上的推理能力。

评估指标：

```text
accuracy
avg@N
pass@N
```

HMMT25 题目数量也较少，因此适合和 AIME 一起作为高难数学评估。

### 2.4 MMLU

MMLU 是通用知识和学科能力 benchmark，覆盖 57 个学科，包括：

```text
数学
物理
化学
计算机
法律
医学
历史
经济
哲学
社会科学
```

评估指标：

```text
accuracy
```

评估流程：

```text
1. lm-eval 加载 MMLU 任务
2. 按学科构造多选题 prompt
3. 模型输出答案选项
4. 与标准选项比较
5. 统计整体 accuracy 和各学科 accuracy
```

MMLU 的作用是检查数学训练是否损伤通用能力。比如，如果 OPSD 提高了 AIME，但 MMLU 大幅下降，说明训练可能过度偏向数学推理格式。

### 2.5 MMLU-Pro

MMLU-Pro 是更难的 MMLU 变体。它把任务整理为 14 个大类，并增加题目难度和选项干扰性。

常见类别包括：

```text
biology
business
chemistry
computer science
economics
engineering
health
history
law
math
philosophy
physics
psychology
other
```

评估指标：

```text
exact_match
accuracy
```

评估流程：

```text
1. lm-eval 加载 mmlu_pro 任务
2. 每题构造带选项的 prompt
3. 模型生成答案
4. 从生成文本中抽取选项
5. 与标准答案比较
6. 输出整体 exact_match 和各类别 exact_match
```

MMLU-Pro 比 MMLU 更适合观察 reasoning 训练对复杂多选题的影响。

### 2.6 GSM8K

GSM8K 是基础数学文字题 benchmark，难度低于 MATH500 和 AIME。

评估指标：

```text
exact_match
```

lm-eval 中通常会给出：

```text
strict-match exact_match
flexible-extract exact_match
```

其中 flexible-extract 对答案抽取更宽松，strict-match 对格式要求更严格。

GSM8K 的作用是补充观察模型的基础数学能力。如果 MATH500 提升但 GSM8K 下降，可能说明训练让模型更偏复杂推理而损伤了简单题稳定性。

### 2.7 ARC-Challenge

ARC-Challenge 是科学常识和推理选择题。

评估指标：

```text
acc
acc_norm
```

`acc` 是直接准确率，`acc_norm` 是归一化准确率，通常更适合多选题比较。

ARC-Challenge 的作用是观察模型在科学常识和中等难度推理上的泛化表现。

### 2.8 HellaSwag

HellaSwag 是 commonsense completion benchmark。模型需要从多个候选结尾中选择最符合常识的下一句。

评估指标：

```text
acc
acc_norm
```

HellaSwag 主要反映常识推理和语境补全能力。

### 2.9 TruthfulQA-MC2

TruthfulQA 用来测试模型是否容易选择或生成不真实答案。MC2 是多选设置。

评估指标：

```text
acc
```

TruthfulQA 的作用是观察训练后模型是否更加“自信但错误”。如果 RL 后模型数学提升，但 TruthfulQA 明显下降，需要在报告中说明风险。

## 3. 评估流程

### 3.1 通用评估流程

通用评估使用：

```text
repro/run_opsd17_lm_eval.sh
```

示例：

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD

CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf \
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 TASKS=mmlu,mmlu_pro \
bash repro/run_opsd17_lm_eval.sh opsd
```

脚本会根据参数选择：

```text
base
opsd
grpo
```

如果是 LoRA 模型，会自动设置：

```text
lora_local_path
max_lora_rank=64
```

### 3.2 数学评估流程

数学评估使用：

```text
repro/run_opsd17_math_eval.sh
```

示例：

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD

CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf \
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 \
MATH_DATASETS=math500,aime24,aime25,hmmt25 \
VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 \
bash repro/run_opsd17_math_eval.sh opsd
```

如果当前显存不足，可以先用 smoke 设置：

```bash
VAL_N=1
EVAL_MAX_NEW_TOKENS=1024
```

正式报告不建议使用过低配置作为最终结果，因为它会低估 reasoning 模型的长推理能力。

### 3.3 结果保存位置

lm-eval 结果：

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/eval_suite/results
```

数学评估结果：

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/outputs/eval_math
```

日志位置：

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/eval_suite/logs
```

## 4. 可补充的评估指标

如果后续时间和显卡允许，可以补充：

```text
GPQA / GPQA-Diamond: 高难科学问答
BBH: Big-Bench Hard，多任务复杂推理
DROP: 阅读理解中的数值和离散推理
HumanEval / MBPP: 代码生成能力
IFEval: 指令遵循能力
MT-Bench / AlpacaEval / Arena-Hard: 开放式对话质量
```

建议优先级：

```text
1. IFEval: 检查 RL 后是否仍然遵守指令
2. BBH: 检查泛化推理能力
3. GPQA: 检查高难科学推理
4. HumanEval/MBPP: 如果报告需要覆盖代码能力再加
```

