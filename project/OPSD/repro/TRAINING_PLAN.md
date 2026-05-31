# OPSD WAF Training Plan

## Goal

Prepare a clean reproduction comparing SFT, GRPO, and OPSD under the same base model, data, and step budget. No training should start until the environment and assets pass the checks below.

## Environment

Use the isolated environment:

```bash
/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf
```

Create or refresh it with:

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD
bash repro/prepare_env.sh
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf bash repro/check_env.sh
```

The script uses:

```bash
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
PIP_EXTRA_INDEX_URL=https://pypi.org/simple
PIP_CACHE_DIR=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/cache/pip
TMPDIR=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/cache/tmp
HF_HOME=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/cache/huggingface
MODELSCOPE_CACHE=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/cache/modelscope
```

## Models

Primary model for the project:

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B
```

Available WAF models found:

| Model | Path | Size | Use |
|---|---|---:|---|
| Qwen3-1.7B | `/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B` | 4.3G | Main experiments |
| Qwen3-1.7B | `/home/data/nas_hdd/jinglong/waf/nlp_lab11/Qwen3-1.7B` | 4.3G | Source copy / backup |
| Qwen3-0.6B | `/home/data/nas_hdd/jinglong/waf/nlp_lab9/Qwen3-0.6B` | 1.5G | Cheap smoke tests |
| Qwen3-0.6B-Base | `/home/data/nas_hdd/jinglong/waf/nlp_lab9/Qwen3-0.6B-Base` | 1.2G | Cheap ablation |
| Qwen2.5-7B-Instruct | `/home/data/nas_hdd/jinglong/waf/nlp_lab11/Qwen2.5-7B-Instruct` | 15G | Not primary; heavier baseline only if time allows |

## Data

All prepared under the project directory:

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/openthoughts_math_30k_opsd/hf_dataset
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/eval/math500
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/eval/aime24
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/eval/aime25
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/eval/hmmt25
```

Counts:

| Dataset | Rows |
|---|---:|
| OpenThoughts math OPSD train | 29,434 |
| MATH500 | 500 |
| AIME24 | 30 |
| AIME25 | 30 |
| HMMT25 | 30 |

## Training Schedule

Run only after environment check passes.

1. Smoke test on free GPUs:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf MAX_STEPS=5 CUDA_VISIBLE_DEVICES=1,2,3 bash repro/run_train.sh sft
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf MAX_STEPS=5 CUDA_VISIBLE_DEVICES=1,2,3 bash repro/run_train.sh grpo
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf MAX_STEPS=5 CUDA_VISIBLE_DEVICES=1,2,3 bash repro/run_train.sh opsd
```

2. Main matched-budget run:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf MAX_STEPS=100 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_train.sh sft
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf MAX_STEPS=100 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_train.sh grpo
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf MAX_STEPS=100 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_train.sh opsd
```

3. Evaluation:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh base
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh sft final
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh grpo 100
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh opsd 100
```

## Report Evidence To Collect

- `logs/train_*_time.txt`: wall-clock time and CPU memory from `/usr/bin/time -v`.
- `logs/train_*_gpu_before.txt`: GPU memory snapshot before each run.
- `outputs/train/*`: checkpoints.
- `outputs/eval/*/*.json`: benchmark results.
- Optional WandB offline files under `wandb/`.
