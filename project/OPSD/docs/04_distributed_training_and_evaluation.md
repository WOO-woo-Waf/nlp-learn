# 分布式训练与评估文档

## 1. 分布式训练

### 1.1 为什么需要分布式训练

大语言模型训练通常受限于：

```text
1. 模型权重显存
2. optimizer state 显存
3. activation 显存
4. batch size
5. 序列长度
6. 训练时间
```

虽然 Qwen3-1.7B 不算特别大，但在 RL 或 OPSD 训练中，模型可能需要生成多条样本、保存 logprob、计算 KL 或奖励，因此显存和计算压力仍然较高。

分布式训练的目标是：

```text
1. 把训练负载分到多张 GPU
2. 提高有效 batch size
3. 缩短训练时间
4. 支持更长上下文或更多采样
5. 降低单卡 OOM 风险
```

### 1.2 多卡训练方法

本项目使用 HuggingFace Accelerate 和 DeepSpeed 风格的配置进行多卡训练。

项目中包含：

```text
accelerate.yaml
```

训练脚本包括：

```text
sft_train.py
grpo_train.py
opsd_train.py
opsd_trainer.py
```

典型启动方式是：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf \
bash repro/run_train.sh opsd
```

其中：

```text
CUDA_VISIBLE_DEVICES=0,1,2,3
```

表示只让程序看到 0、1、2、3 四张卡。

训练脚本内部通常会通过 accelerate 启动多进程，每张 GPU 一个进程。每个进程负责一部分 batch，并在反向传播后同步梯度。

### 1.3 数据并行

最常见的分布式训练方式是数据并行。每张卡持有一份模型副本，但处理不同的数据样本。

流程：

```text
1. 每张 GPU 加载同一个模型
2. 每张 GPU 读取不同 mini-batch
3. 各自前向传播和反向传播
4. all-reduce 同步梯度
5. 每张 GPU 更新出相同模型参数
```

优点：

```text
实现简单
适合 LoRA 微调
训练吞吐高
```

缺点：

```text
每张卡都需要放下一份模型
显存不能按 GPU 数量线性合并
```

### 1.4 ZeRO 优化

DeepSpeed ZeRO 可以把 optimizer state、gradient、parameter 分片到多张卡上，减少单卡显存压力。

常见阶段：

```text
ZeRO-1: 切 optimizer state
ZeRO-2: 切 optimizer state 和 gradient
ZeRO-3: 连 parameter 也切分
```

OPSD README 中提到修复过 zero2 相关问题，因此项目训练中可以使用 ZeRO-2 类配置来降低显存。

对于 LoRA 训练，参数量较少，ZeRO-2 通常已经够用。

### 1.5 LoRA 分布式训练

本项目训练产物是 LoRA adapter，而不是完整模型。LoRA 训练时：

```text
base model 大部分参数冻结
只训练低秩 adapter 参数
```

优点：

```text
1. 训练显存低
2. checkpoint 小
3. 多个方法可以共享同一个 base model
4. 便于对比 OPSD 和 GRPO
```

保存后的 checkpoint 主要包括：

```text
adapter_model.safetensors
adapter_config.json
```

## 2. 分布式评估

### 2.1 为什么需要分布式评估

评估看起来不需要反向传播，但仍然可能很耗资源，原因是：

```text
1. benchmark 样本多
2. 数学题生成 token 多
3. pass@N 需要多次采样
4. vLLM 会为 KV cache 预留显存
5. MMLU-Pro 等任务需要批量处理大量 prompt
```

因此多卡评估可以显著缩短时间。

### 2.2 多卡评估流程

通用评估使用：

```text
repro/run_opsd17_lm_eval.sh
```

多卡示例：

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD

CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf \
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 \
TASKS=mmlu,mmlu_pro \
bash repro/run_opsd17_lm_eval.sh opsd
```

这里：

```text
CUDA_VISIBLE_DEVICES=0,1,2,3
NUM_GPUS=4
```

会让 vLLM 设置：

```text
tensor_parallel_size=4
```

模型会以 tensor parallel 方式切到 4 张卡上推理。

数学评估多卡示例：

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf \
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 \
MATH_DATASETS=math500,aime24,aime25,hmmt25 \
VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 \
bash repro/run_opsd17_math_eval.sh opsd
```

### 2.3 单卡评估流程

如果只允许占一张卡，可以设置：

```bash
CUDA_VISIBLE_DEVICES=0
NUM_GPUS=1
```

单卡适合：

```text
MMLU
MMLU-Pro
GSM8K
ARC
HellaSwag
TruthfulQA
```

但对于数学长生成，单卡需要谨慎设置：

```text
max_model_len
gpu_memory_utilization
max_new_tokens
VAL_N
```

本项目曾在单卡数学评估中遇到 OOM，原因是数学生成配置较长，vLLM 显存预留较大，同时 GPU 上还存在其他进程。

### 2.4 评估任务切分

评估可以从两个层面切分。

第一种是模型维度切分：

```text
base
opsd
grpo
```

分别跑，最后汇总结果。

第二种是任务维度切分：

```text
MMLU/MMLU-Pro
GSM8K/ARC/HellaSwag/TruthfulQA
MATH500/AIME/HMMT
```

这样做的好处是：某一类任务失败不会影响已经完成的其他结果。

本项目实际运行中，通用评估已经完成，数学评估因 OOM 中断。因此后续只需要单独重跑数学部分。

## 3. 分布式推理模型

### 3.1 什么是分布式推理

分布式推理是指模型推理时使用多张 GPU。它和分布式训练不同，不需要梯度同步，只需要让多个 GPU 协同完成前向计算。

常见方式：

```text
1. Tensor Parallel
2. Pipeline Parallel
3. Data Parallel Serving
```

本项目主要使用 vLLM 的 tensor parallel。

### 3.2 Tensor Parallel

Tensor parallel 会把模型中的大矩阵切分到多张 GPU 上。例如一个线性层的权重矩阵可以按列或按行拆分，多个 GPU 各自计算一部分结果，再通过通信合并。

优点：

```text
1. 单个模型可以使用多张卡
2. 支持更大的模型或更长上下文
3. 可以提高吞吐
```

缺点：

```text
1. GPU 之间需要通信
2. 小模型上多卡不一定更快
3. 需要 tensor_parallel_size 和可见 GPU 数一致
```

vLLM 中对应参数是：

```text
tensor_parallel_size
```

例如：

```text
tensor_parallel_size=4
```

表示模型计算被切到 4 张 GPU 上。

### 3.3 Pipeline Parallel

Pipeline parallel 会把模型不同层放到不同 GPU 上。例如前 1/4 层在 GPU0，中间层在 GPU1/GPU2，最后层在 GPU3。

优点：

```text
可以支持很深、很大的模型
```

缺点：

```text
实现和调度更复杂
小模型收益有限
```

当前 Qwen3-1.7B 不需要 pipeline parallel。

### 3.4 Data Parallel Serving

Data parallel serving 是让多张 GPU 各自加载一份完整模型，然后不同请求分发到不同 GPU。

优点：

```text
吞吐提升直接
不同请求互不影响
适合服务场景
```

缺点：

```text
每张卡都要放下一份完整模型
不能解决单请求显存不足问题
```

对于本项目评估，如果有多张空闲卡，也可以把 base、OPSD、GRPO 分别放到不同卡同时评估。但这需要手动管理日志和输出目录。

### 3.5 LoRA 多卡推理

当前 OPSD 和 GRPO checkpoint 是 LoRA adapter。vLLM 推理时加载方式是：

```text
base model + LoRA adapter
```

多卡时仍然需要指定：

```text
lora_local_path
max_lora_rank=64
tensor_parallel_size=NUM_GPUS
```

这意味着：

```text
1. base model 被 tensor parallel 切分
2. LoRA adapter 被加载到推理引擎中
3. 生成时 adapter 修改对应层的输出
```

### 3.6 多卡评估注意事项

第一，确保 GPU 空闲。

评估前应检查：

```bash
nvidia-smi
```

如果每张卡只剩 10GB-15GB，不适合跑正式数学评估。

第二，控制显存参数。

建议根据空闲显存设置：

```text
gpu_memory_utilization=0.35 - 0.6
max_model_len=8192 或 16384
```

第三，避免多个任务同时抢同一张卡。

使用：

```bash
CUDA_VISIBLE_DEVICES=...
```

明确指定评估可见 GPU。

第四，日志和结果分开保存。

建议每次评估设置独立 `RUN_ID`，避免覆盖结果：

```bash
RUN_ID=opsd_math_lowmem_$(date +%Y%m%d_%H%M%S)
```

第五，先 smoke test。

正式评估前先跑：

```text
LIMIT=2
VAL_N=1
```

确认模型、LoRA、数据和 vLLM 都能正常加载，再跑全量。

