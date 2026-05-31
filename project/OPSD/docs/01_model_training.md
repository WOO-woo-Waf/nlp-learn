# 模型训练文档

## 1. 项目概述

本项目围绕论文 **Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models** 中的 OPSD 方法展开，目标是在同一基础模型、同一批训练数据和相近训练预算下，对比不同强化学习或蒸馏训练方法对数学推理能力和通用能力的影响。

当前项目采用的基础模型为：

```text
Qwen3-1.7B
```

服务器侧准备的本地路径为：

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B
```

训练完成的 1.7B checkpoint 位于：

```text
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7
```

其中包含 OPSD 和 GRPO 两组 LoRA checkpoint：

```text
OPSD:
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/opsd1.7/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005/checkpoint-125

GRPO:
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/GRPO_1_7/qwen1.7b-2epoch/checkpoint-125
```

项目的核心比较对象是：

```text
Base Qwen3-1.7B
GRPO-trained Qwen3-1.7B LoRA
OPSD-trained Qwen3-1.7B LoRA
```

训练和评估均使用局部 conda 环境，避免污染服务器全局环境：

```text
/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf
```

## 2. 训练方法

### 2.1 目标是什么

训练目标不是重新从零训练一个大模型，而是在 Qwen3-1.7B 的基础上，通过轻量化 LoRA 微调提升模型的数学推理能力，同时观察这种训练是否会影响通用知识、常识推理和真实性。

本项目重点比较两类方法：

```text
GRPO: Group Relative Policy Optimization
OPSD: On-Policy Self-Distillation
```

GRPO 的目标是利用奖励信号直接优化模型生成策略。它通常让模型对同一个问题生成多条回答，再根据答案正确性或奖励函数比较这些回答，从而强化更优的生成模式。

OPSD 的目标是让模型在自己的 on-policy 生成轨迹上完成自蒸馏。它把同一个模型分成“学生视角”和“教师视角”：

```text
学生视角: 只看到题目
教师视角: 看到题目和参考解法或更强上下文
```

训练时，学生沿自己的生成轨迹产生 token；教师在更充分上下文下给出 token 分布。OPSD 用 token-level distribution matching 让学生靠近教师分布，从而把带参考解法的推理能力蒸馏回普通推理场景中。

### 2.2 经过多少轮

当前已训练好的 1.7B checkpoint 按 step 保存，主要包括：

```text
checkpoint-25
checkpoint-50
checkpoint-75
checkpoint-100
checkpoint-125
```

本轮评估默认选择最终 checkpoint：

```text
checkpoint-125
```

从目录命名看，GRPO 训练目录为：

```text
qwen1.7b-2epoch
```

说明 GRPO 训练设置按约 2 个 epoch 组织；OPSD 则以固定 step checkpoint 形式保存。报告中建议统一以 step 作为横向比较单位，并把最终模型写为 step 125。

### 2.3 具体流程

完整训练流程可以分为以下几步。

第一步，准备基础模型：

```text
Qwen3-1.7B
```

模型下载或复制到项目自己的目录下，不使用全局缓存作为唯一依赖。这样后续训练、评估、复现实验都能稳定引用同一个本地模型。

第二步，准备训练数据。

训练数据是数学推理类样本，每条样本一般包含：

```text
problem: 题目
solution: 参考解答或标准推理过程
answer: 标准答案
```

第三步，启动 LoRA 训练。

本项目不是全参数训练，而是对 Qwen3-1.7B 添加 LoRA adapter。LoRA 的好处是显存和存储成本低，训练后只保存 adapter 权重：

```text
adapter_model.safetensors
adapter_config.json
```

第四步，按方法分别训练：

```text
SFT: 监督微调基线，可选
GRPO: 强化学习基线
OPSD: on-policy 自蒸馏方法
```

第五步，保存中间 checkpoint。

每隔一定步数保存一次 checkpoint，便于后续分析训练过程中的能力变化。例如可以比较 step 25、50、75、100、125 上的 MATH500、AIME、MMLU-Pro 分数。

第六步，评估训练产物。

评估时不需要合并 LoRA。vLLM/lm-eval 可以使用：

```text
base model + lora_local_path
```

加载方式。这一点可以降低磁盘占用，也方便同一个 base model 搭配多个 LoRA checkpoint。

## 3. 训练数据

### 3.1 数据来源

项目准备的训练数据主要来自数学推理数据集，当前计划文档中记录的训练集为：

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/openthoughts_math_30k_opsd/hf_dataset
```

数据规模约为：

```text
29,434 条
```

这一数据集可以理解为 OpenThoughts 数学推理样本的项目内整理版本，用于训练模型解决数学题、生成推理过程和输出最终答案。

### 3.2 数据预处理

训练前需要把原始样本转换为模型可直接使用的 chat/message 格式。一般包含以下处理：

```text
1. 统一字段名
2. 清理空样本或答案缺失样本
3. 统一 prompt 模板
4. 处理 thinking / non-thinking 模式
5. 构造学生输入和教师输入
6. tokenize 并按最大长度截断或过滤
```

对于 OPSD 来说，数据预处理尤其要保证同一道题能够构造两种上下文：

```text
学生输入: 题目本身
教师输入: 题目 + 参考解法或答案相关上下文
```

这样模型才能在训练中学习“没有参考解法时也尽量接近有参考解法时的推理分布”。

对于 GRPO 来说，数据预处理重点是保证每条题目可以用于多次采样和奖励计算。通常训练时模型对同一个题目生成多条回答，再根据答案正确性或奖励函数得到相对优势。

### 3.3 数据质量要求

数学推理数据对格式很敏感。为了保证训练和评估一致，建议训练集中尽量统一最终答案格式，例如：

```text
\boxed{...}
```

或者至少保证答案字段可以被后续 verifier 抽取。否则模型可能学会生成长推理，但最终答案格式不稳定，导致评估时正确答案无法被识别。

## 4. 训练出的模型种类

当前项目涉及以下模型类型。

### 4.1 Base 模型

未经过本项目训练的基础模型：

```text
Qwen3-1.7B
```

它作为所有方法的起点，也作为评估中的 baseline。

### 4.2 SFT 模型

SFT 是监督微调模型，用标准答案或参考解法直接训练模型。它可以作为简单基线，用于判断 RL 或 OPSD 是否比普通监督学习更有效。

当前主要结果集中重点不在 SFT，但项目代码中包含：

```text
sft_train.py
scripts/run_sft.sh
```

### 4.3 GRPO 模型

GRPO 是强化学习模型。当前已训练好的 GRPO checkpoint 是 LoRA adapter：

```text
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/GRPO_1_7/qwen1.7b-2epoch/checkpoint-125
```

评估时需要搭配 base model 加载。

### 4.4 OPSD 模型

OPSD 是本项目最核心的方法。当前已训练好的 OPSD checkpoint 也是 LoRA adapter：

```text
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/opsd1.7/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005/checkpoint-125
```

OPSD 的关键特点是：模型训练时使用教师视角提供的 token 分布作为软目标，并且匹配发生在学生自己的 on-policy 轨迹上，因此比普通离线蒸馏更贴近模型实际推理时会遇到的状态分布。

### 4.5 Checkpoint 形式

当前训练产物不是完整模型副本，而是 LoRA adapter。典型 checkpoint 文件包括：

```text
adapter_model.safetensors
adapter_config.json
tokenizer.json
tokenizer_config.json
trainer_state.json
```

这种形式的优点是：

```text
1. 节省磁盘空间
2. 便于多个方法共享同一个 base model
3. 便于对比不同 checkpoint step
4. 便于 vLLM 通过 lora_local_path 直接加载
```

