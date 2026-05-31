# vLLM 及相关参数文档

## 1. vLLM 简介

vLLM 是一个高性能大语言模型推理框架，常用于批量评估和在线服务。相比直接使用 HuggingFace Transformers 逐条生成，vLLM 更适合大规模 benchmark，因为它可以更高效地管理显存、请求队列和 KV cache。

本项目使用 vLLM 作为主要推理后端，原因包括：

```text
1. 支持高吞吐批量生成
2. 支持 tensor parallel 多卡推理
3. 支持 LoRA adapter 加载
4. 支持长上下文模型
5. 与 lm-evaluation-harness 可以集成
```

当前项目中 vLLM 主要用于两类任务：

```text
lm-eval 通用评估:
MMLU, MMLU-Pro, GSM8K, ARC, HellaSwag, TruthfulQA

数学生成评估:
MATH500, AIME24, AIME25, HMMT25
```

当前环境版本：

```text
vLLM 0.11.0
torch 2.8.0+cu128
flash-attn 2.8.3
```

## 2. 相关参数讲解

### 2.1 pretrained

`pretrained` 指定基础模型路径。

本项目中为：

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B
```

对 base 模型，vLLM 只加载这个路径。对 OPSD/GRPO 模型，vLLM 会加载 base model，再叠加 LoRA adapter。

### 2.2 lora_local_path

`lora_local_path` 指定 LoRA checkpoint 路径。

例如 OPSD：

```text
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/opsd1.7/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005/checkpoint-125
```

例如 GRPO：

```text
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/GRPO_1_7/qwen1.7b-2epoch/checkpoint-125
```

vLLM 参数中加入该字段后，会启用 LoRA 推理：

```text
enable_lora=True
lora_local_path=...
```

### 2.3 max_lora_rank

`max_lora_rank` 是 vLLM 为 LoRA adapter 预留的最大 rank。当前 checkpoint 使用 LoRA rank 64，因此评估脚本中设置：

```text
max_lora_rank=64
```

如果该值小于实际 rank，LoRA 可能无法加载；如果设得过大，会增加少量资源预留。

### 2.4 dtype

`dtype` 指模型推理时的数值类型。

当前使用：

```text
bfloat16
```

bfloat16 适合 A800/H100 等现代 GPU，通常比 float32 更省显存，也比 float16 在数值范围上更稳。

### 2.5 tensor_parallel_size

`tensor_parallel_size` 指 tensor parallel 使用几张 GPU。

例如：

```text
tensor_parallel_size=1
```

表示单卡推理。

```text
tensor_parallel_size=4
```

表示把模型 tensor 切分到 4 张卡上推理。

Qwen3-1.7B 模型本身不大，单卡也可以加载。多卡的主要作用不是必须装下模型，而是提高吞吐或扩大可用 KV cache。

### 2.6 gpu_memory_utilization

`gpu_memory_utilization` 控制 vLLM 最多使用 GPU 显存的比例。

例如：

```text
gpu_memory_utilization=0.75
```

表示 vLLM 会尝试使用约 75% 的 GPU 显存来存模型权重、KV cache 和运行时 buffer。

这个参数不会直接改变模型答案，但会影响：

```text
1. 显存占用
2. 可支持的并发请求数量
3. OOM 风险
4. 推理吞吐
```

本项目曾使用较高显存配置运行，出现过接近 60GB 以上的显存占用。原因不是 1.7B 模型本身很大，而是 vLLM 给长上下文和并发预留了大量 KV cache。

当服务器共享时，建议降低到：

```text
0.3 - 0.5
```

如果只剩 10GB-15GB 显存，不建议跑正式数学评估。

### 2.7 max_model_len

`max_model_len` 指模型一次请求允许的最大上下文长度，包括输入 prompt 和输出 token。

本项目中 Qwen3 thinking 模式默认可能使用：

```text
max_model_len=40960
```

这个值很大，会显著增加 KV cache 预留，导致显存占用很高。

对于 MMLU/MMLU-Pro：

```text
8192 或 16384 通常已经足够
```

对于数学长推理：

```text
8192 可以作为低显存设置
16384 更稳妥
40960 更接近长思考配置，但显存压力很大
```

### 2.8 最大输出 token

最大输出 token 通常由以下参数控制：

```text
max_new_tokens
max_gen_toks
max_tokens
```

不同工具中名字略有不同：

```text
evaluate_math.py: --max_new_tokens
lm-eval: task 内部使用 max_gen_toks
vLLM SamplingParams: max_tokens
```

它们的含义相近：限制模型最多生成多少个新 token。

数学评估中这个参数很关键：

```text
max_new_tokens=4096
```

表示每道题最多生成 4096 个 token。这个设置能允许模型写较长推理，但会显著增加耗时和显存压力。

如果设置过小，例如：

```text
max_new_tokens=512
```

模型可能还没推理完就被截断，数学成绩会偏低。

如果设置过大，例如：

```text
max_new_tokens=38912
```

更接近论文中的长思考评估设置，但单卡评估会非常慢，也更容易 OOM。

### 2.9 temperature

`temperature` 控制生成随机性。

```text
temperature=0.0
```

接近确定性生成，适合 MMLU/MMLU-Pro 这种多选题。

```text
temperature=1.0
```

更适合 pass@N 数学评估，因为同一题多次采样可以探索不同解法。

### 2.10 top_p 和 top_k

`top_p` 和 `top_k` 控制采样范围。

```text
top_p=0.95
```

表示从累计概率 95% 的 token 集合中采样。

```text
top_k=-1
```

通常表示不启用 top-k 限制。

数学 pass@N 中，适当采样可以提高“至少一次答对”的概率。但如果采样太随机，也会降低平均正确率。

## 3. K/V Cache 机制

题目中提到“ K 为开始的机制”，这里按 vLLM 中最重要的 **K/V Cache 机制** 解释。

Transformer 在生成每个 token 时，会计算 attention 中的 Key、Value 向量。如果每生成一个新 token 都重新计算前面所有 token 的 Key 和 Value，推理会非常慢。

K/V cache 的做法是：

```text
1. 输入 prompt 时计算所有 token 的 Key/Value
2. 把这些 Key/Value 存在显存里
3. 后续每生成一个新 token，只计算新 token 的 Key/Value
4. attention 时复用缓存中的历史 Key/Value
```

这样可以大幅提高自回归生成速度。

但是 K/V cache 也会占用大量显存。它的大小大致受以下因素影响：

```text
模型层数
hidden size
batch size / 并发请求数量
上下文长度 max_model_len
生成长度 max_new_tokens
dtype
```

因此，当设置：

```text
max_model_len=40960
gpu_memory_utilization=0.75
```

时，vLLM 会为长上下文和并发请求预留很大的 KV cache。即使模型只有 1.7B，也可能占用 60GB 以上显存。

## 4. 本项目推荐参数

### 4.1 MMLU/MMLU-Pro 推荐

```text
temperature=0.0
max_model_len=8192 或 16384
gpu_memory_utilization=0.35 - 0.5
```

MMLU/MMLU-Pro 输出通常较短，不需要非常大的 max_new_tokens。

### 4.2 数学正式评估推荐

```text
VAL_N=4
temperature=1.0
max_new_tokens=4096
max_model_len=8192 或 16384
gpu_memory_utilization=0.4 - 0.6
```

如果要更接近论文长思考设置，可以提高 max_new_tokens，但需要更多显存和时间。

### 4.3 数学 smoke test 推荐

```text
VAL_N=1
max_new_tokens=1024
max_model_len=4096
gpu_memory_utilization=0.1 - 0.2
```

该配置只适合验证脚本是否能跑通，不适合作为最终报告结果。

## 5. 常见问题

### 5.1 为什么 1.7B 模型占了 60GB 显存

主要原因不是模型权重，而是：

```text
1. max_model_len 太大
2. vLLM 为 KV cache 预留显存
3. gpu_memory_utilization 设置较高
4. 批量评估会产生较多并发请求
```

模型权重本身约几 GB，真正的大头是 KV cache 和运行时 buffer。

### 5.2 显存只剩 10GB 能不能继续评估

可以跑很小的 smoke test，但不建议跑正式评估。

10GB 剩余显存适合：

```text
小 batch
短输出
VAL_N=1
max_new_tokens=512 或 1024
max_model_len=4096
```

不适合：

```text
MATH500 正式评估
AIME pass@N
长思考生成
大规模 MMLU-Pro 全量评估
```

