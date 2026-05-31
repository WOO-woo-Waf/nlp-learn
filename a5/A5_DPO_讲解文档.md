# A5 DPO 作业讲解文档

## 1. 作业目标

本作业要求在已经 SFT 过的 GPT-2 Medium 355M 模型基础上继续做 DPO（Direct Preference Optimization）训练。训练数据是偏好数据集 `instruction-data-with-preference.json`，每条样本包含同一个 prompt 下的 `chosen` 好回答和 `rejected` 差回答。

最终需要提交：

- `run_dpo.py`：完整 DPO 训练脚本。
- `model_outputs.json`：用 DPO 后模型在 AlpacaEval 数据集上生成的回答。
- 报告 PDF：包含 loss 曲线、reward margin 曲线、AlpacaEval win rate 截图。

## 2. 代码结构说明

### 2.1 数据格式化

`format_input(entry)` 把 instruction 和可选 input 拼成模型提示词：

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
...

### Input:
...
```

`format_response(response)` 把回答拼成：

```text
### Response:
...
```

`PreferenceDataset` 会分别构造：

- `prompt`：只包含问题部分。
- `chosen`：`prompt + chosen response` 的完整 token 序列。
- `rejected`：`prompt + rejected response` 的完整 token 序列。

这样做的原因是 DPO loss 需要比较同一个 prompt 下 chosen 和 rejected 两个回答的平均 log probability。

### 2.2 batch padding 和 mask

`custom_collate_fn` 会把同一个 batch 中的 chosen/rejected 序列 padding 到相同长度，并生成：

- `chosen_mask`
- `rejected_mask`

mask 中 padding token 是 `False`，prompt token 也会被设为 `False`。因此 loss 只在回答部分计算，不会把 prompt 本身算进偏好优化目标。

### 2.3 DPO loss

DPO 的核心公式是比较 policy model 和 reference model 对 chosen/rejected 的相对偏好：

```text
model_logratio = log pi(chosen|x) - log pi(rejected|x)
ref_logratio   = log pi_ref(chosen|x) - log pi_ref(rejected|x)
loss = -log sigmoid(beta * (model_logratio - ref_logratio))
```

代码中对应三个函数：

- `compute_logprobs`：从 logits 中取出 label token 对应的 log probability，并按 mask 求平均。
- `compute_dpo_loss`：计算 DPO loss、chosen reward、rejected reward。
- `compute_dpo_loss_batch`：对一个 batch 分别跑 policy/reference，再调用 DPO loss。

其中：

```text
chosen_reward = log pi(chosen|x) - log pi_ref(chosen|x)
rejected_reward = log pi(rejected|x) - log pi_ref(rejected|x)
reward_margin = chosen_reward - rejected_reward
```

训练过程中理想现象是 loss 下降，reward margin 上升。

### 2.4 训练流程

`train_model_dpo_simple` 做以下事情：

1. `policy_model.train()`：policy model 参与训练。
2. `reference_model.eval()`：reference model 固定不更新。
3. 每个 batch 计算 DPO loss。
4. 反向传播并更新 policy model。
5. 每隔 `eval_freq` 步，在训练集和验证集上记录：
   - train/val loss
   - train/val chosen reward
   - train/val rejected reward
   - tokens_seen

训练结束后脚本会保存：

- `gpt2-medium355M-dpo.pth`
- `dpo_training_metrics.json`
- `dpo_loss_curve.pdf`
- `dpo_reward_margin_curve.pdf`

## 3. 运行方法

建议在有 GPU 的环境中运行。当前本机 `env2AI` 是 CPU 版 PyTorch，能通过代码 smoke test，但不适合实际训练 355M 模型。

进入目录：

```powershell
cd D:\buff\nlp\a5
```

安装依赖（如果环境还没有）：

```powershell
pip install torch tiktoken tqdm matplotlib alpaca_eval
```

运行 DPO 训练：

```powershell
python run_dpo.py
```

训练完成后，用 DPO 模型生成 AlpacaEval 输出：

```powershell
python generate_dpo_responses.py `
  --input alpaca_eval.json `
  --output model_outputs.json `
  --model gpt2-medium355M-dpo.pth
```

运行 AlpacaEval：

```powershell
$env:OPENAI_CLIENT_CONFIG_PATH = "D:\buff\nlp\a5\openai_configs.yaml"
$env:HF_ENDPOINT = "https://huggingface.co"
alpaca_eval evaluate `
  --model_outputs "D:\buff\nlp\a5\model_outputs.json" `
  --reference_outputs "D:\buff\nlp\a5\reference_outputs.json" `
  --annotators_config "D:\buff\nlp\a5\qwen_judge"
```

注意：`--annotators_config` 必须使用 `qwen_judge` 文件夹的完整路径。本目录已经从 `qwen_judge.zip` 解压出 `qwen_judge` 文件夹。

## 4. 报告建议内容

报告 PDF 可以按下面结构写：

1. 简要介绍 DPO 目标：让 policy model 相对 reference model 更偏向 chosen response。
2. 数据处理：说明 prompt/chosen/rejected 的拼接方式，以及 mask 只保留回答部分。
3. DPO loss：写出 logratio、reward、reward margin 的定义。
4. 训练结果：放入 `dpo_loss_curve.pdf` 和 `dpo_reward_margin_curve.pdf`。
5. 生成和评估：说明用 `generate_dpo_responses.py` 生成 `model_outputs.json`，再用 AlpacaEval + qwen_judge 评估。
6. AlpacaEval 结果：放入命令行 win rate 截图，目标通常应大于 50%。

## 5. 本次完成情况

已经完成：

- 补全 `run_dpo.py` 中的数据集、DataLoader、DPO 训练循环、模型加载、模型保存和曲线保存逻辑。
- 修复 `generate_dpo_responses.py`，现在 `--model` 参数会真正决定加载哪个 checkpoint。
- 补入 `instruction-data-with-preference.json`。
- 解压 `qwen_judge.zip` 得到 `qwen_judge` 文件夹。
- 通过 `py_compile` 语法检查。
- 在 `env2AI` 环境中完成数据集和 batch 逻辑的轻量 smoke test。

服务器上已完成：

- 在 `zjgGroup-A800` 的 `/home/data/nas_hdd/jinglong/waf/a5_dpo` 目录中完成训练、生成和 AlpacaEval 评估。
- 使用的局部环境是 `/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf`。
- 缓存目录固定在 A5 作业目录下，例如 `cache/hf`、`cache/xdg`、`tmp`，没有放到全局缓存。

## 6. 关于 reference output 和 SFT checkpoint 的排查

排查时发现，A5 给出的 `reference_outputs.json` 质量和 `gpt2-355M-sft.pth` 直接生成的结果并不完全一致。更关键的是，WAF 中 Lab10/A5 使用的 `gpt2-355M-sft.pth` 与 A4 的 base checkpoint 哈希相同：

```text
66bcfb4d049a5dc790c5ab743bfd03962ed428b13348393ede25e811d509e9bb
```

对应文件包括：

- `/home/data/nas_hdd/jinglong/waf/a5_dpo/gpt2-355M-sft.pth`
- `/home/data/nas_hdd/jinglong/waf/nlp_lab10/gpt2-355M-sft.pth`
- `/home/data/nas_hdd/jinglong/waf/A4/gpt2-355M.pth`

因此，原始文件名虽然叫 `gpt2-355M-sft.pth`，但从哈希看它更像是 base GPT-2 355M，而不是 A4 中真正训过的 SFT 模型。用这个 checkpoint 做 DPO 起点时，生成内容会出现大量重复，最终 AlpacaEval 结果较低：

```text
model: gpt2-medium355M-dpo
win_rate: 36.7625
length_controlled_winrate: 30.3764
n_wins / n_wins_base / n_draws / n_total: 293 / 509 / 3 / 805
avg_length: 1047
```

之后改用 A4 中表现更像 SFT 的 checkpoint：

```text
/home/data/nas_hdd/jinglong/waf/A4/sft_355M_mask1_lr3e5_seed888_epoch4.pth
sha256: 467a506efe573a41463894cc8320b3cef0d5f33af3d146befb84ca338f84cd3e
```

在同一套 DPO 代码下重新训练、生成和评估，结果明显超过 50%：

```text
model: gpt2-medium355M-dpo-a4sft-lr3e5-seed888-e4
win_rate: 79.2790
length_controlled_winrate: 87.5560
n_wins / n_wins_base / n_draws / n_total: 637 / 157 / 11 / 805
avg_length: 107
```

对应服务器文件：

- DPO checkpoint: `/home/data/nas_hdd/jinglong/waf/a5_dpo/gpt2-medium355M-dpo-a4sft-lr3e5-seed888-e4.pth`
- 生成结果: `/home/data/nas_hdd/jinglong/waf/a5_dpo/model_outputs_a4sft_lr3e5_seed888_e4_dpo.json`
- 评估结果: `/home/data/nas_hdd/jinglong/waf/a5_dpo/eval_a4sft_lr3e5_seed888_e4_dpo/leaderboard.csv`
- 评估日志: `/home/data/nas_hdd/jinglong/waf/a5_dpo/logs/eval_a4sft_lr3e5_seed888_e4_dpo_no_proxy.log`

这个现象说明：DPO 本身可以达到作业要求，但前提是 policy/reference 初始化要来自一个合理的 SFT checkpoint。如果起点其实是 base GPT-2，模型回答质量太差，即使 DPO loss 正常下降，也很难在 AlpacaEval 上赢过给定 reference output。

## 7. 2026-05-21 作业更新说明

助教后续补充上传了一个更强的 SFT 模型：

```text
gpt2-355M-sft-instruction-mask1.pth
```

以及它对应生成的：

```text
gpt2-355M-sft_model_outputs.json
```

这版 SFT baseline 更强，DPO 后不一定能稳定超过它。但作业说明同时明确：旧模型和旧 baseline generation 仍然保留，也就是仍可使用：

```text
gpt2-355M-sft.pth
reference_outputs.json
```

只要 DPO 输出相对旧的 `reference_outputs.json` 获得超过 50% 的 win rate，就可以被接受。

因此最终提交时使用已经通过评估的高分 DPO 输出：

```text
model_outputs.json
```

本地该文件已经替换为服务器上 `model_outputs_a4sft_lr3e5_seed888_e4_dpo.json` 的内容。对应旧 baseline 的 AlpacaEval 结果是：

```text
win_rate: 79.2790
length_controlled_winrate: 87.5560
n_wins / n_wins_base / n_draws / n_total: 637 / 157 / 11 / 805
```

额外核验结果如下，这两组不是最终提交口径，只用于理解助教更新：

```text
新强 SFT vs 旧 reference_outputs.json:
win_rate: 76.2356
length_controlled_winrate: 83.1250
n_wins / n_wins_base / n_draws / n_total: 611 / 187 / 7 / 805

最终 DPO 输出 vs 新强 SFT 输出:
win_rate: 51.1203
length_controlled_winrate: 49.8920
n_wins / n_wins_base / n_draws / n_total: 395 / 382 / 28 / 805
```

因此，最终结论是：按助教明确保留的旧 baseline 验收口径，本次结果满足 `win_rate > 50%` 要求；新强 SFT 只是额外参考，不是本次必须击败的 reference baseline。

## 8. 2026-05-26 进一步核验后的最终提交口径

重新检查作业 PDF 后，需要特别注意第一句要求：在一个 SFT 版 GPT-2 模型上运行 DPO。为了让训练起点和 PDF 文字完全一致，最终又使用助教 2026-05-21 上传的强 SFT checkpoint 重新跑了一版 DPO：

```text
起点模型: gpt2-355M-sft-instruction-mask1.pth
DPO 后模型: gpt2-medium355M-dpo-instruction-mask1.pth
训练数据: instruction-data-with-preference.json
训练轮数: 1 epoch
```

训练日志显示 loss 下降、reward margin 上升：

```text
初始附近: Train loss 0.692, Val loss 0.693, Train margin 0.014, Val margin 0.004
结束附近: Train loss 0.607, Val loss 0.617, Train margin 1.976, Val margin 1.768
训练耗时: 3.12 minutes
```

用这版 DPO 模型生成 AlpacaEval 输出后，与旧 `reference_outputs.json` 评测：

```text
model: gpt2-medium355M-dpo-instruction-mask1
win_rate: 74.8270
length_controlled_winrate: 77.0688
n_wins / n_wins_base / n_draws / n_total: 602 / 197 / 6 / 805
avg_length: 123
```

本地最终提交文件 `model_outputs.json` 已经切换为这版 `model_outputs_instruction_mask1_dpo.json` 的内容。这样提交口径最干净：使用助教提供的强 SFT 模型作为 DPO 起点，DPO 训练后生成 `model_outputs.json`，并且 against 旧 `reference_outputs.json` 的 win rate 大于 50%。
