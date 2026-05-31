# CS310 Project Reproduction: OPSD vs GRPO vs SFT

## Research question

With the same base model and the same math-training dataset, how do SFT, GRPO, and On-Policy Self-Distillation (OPSD) differ in:

1. downstream math benchmark accuracy,
2. wall-clock/GPU compute cost,
3. training stability and intermediate checkpoint behavior?

The official OPSD code already includes all three entries: `sft_train.py`, `grpo_train.py`, and `opsd_train.py`. The dataset is fixed in the upstream scripts as `siyanzhao/Openthoughts_math_30k_opsd`, which keeps the comparison clean.

## Server layout

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/
  OPSD/                 # cloned official code plus this repro/ folder
  models/Qwen3-1.7B/    # local base model copy
  data/
    openthoughts_math_30k_opsd/
    eval/
      math500/
      aime24/
      aime25/
      hmmt25/
  outputs/
    train/
    eval/
  logs/
  cache/huggingface/
  wandb/
```

Defaults are set in `repro/common.sh`:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf
MODEL_PATH=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B
OPSD_DATASET_PATH=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/openthoughts_math_30k_opsd/hf_dataset
OPSD_EVAL_DATA_ROOT=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/data/eval
CUDA_VISIBLE_DEVICES=0,1,2,3
MAX_STEPS=100
MAX_COMPLETION_LENGTH=1024
WANDB_MODE=offline
```

Override them at launch time if the server is busy:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 MAX_STEPS=5 bash repro/run_train.sh opsd
```

## Environment

Check the server environment first:

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD
bash repro/check_env.sh
```

If packages are missing or mismatched:

```bash
source /home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf/bin/activate
pip install -r repro/requirements_opsd.txt
pip install flash-attn==2.8.3 --no-build-isolation
```

Safer isolated option:

```bash
bash repro/prepare_env.sh
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf bash repro/check_env.sh
```

## Assets only

Prepare model and datasets without starting training:

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD
bash repro/prepare_assets.sh
```

The script first copies the already available ModelScope Qwen3-1.7B model from:

```text
/home/data/nas_hdd/jinglong/waf/nlp_lab11/Qwen3-1.7B
```

If that source is unavailable, it downloads `Qwen/Qwen3-1.7B` from ModelScope into `models/Qwen3-1.7B`. Training data and benchmark data are saved with `datasets.save_to_disk()` under `data/`, plus JSONL copies for inspection.

## Training

Smoke test each method:

```bash
MAX_STEPS=5 CUDA_VISIBLE_DEVICES=1,2,3 bash repro/run_train.sh sft
MAX_STEPS=5 CUDA_VISIBLE_DEVICES=1,2,3 bash repro/run_train.sh grpo
MAX_STEPS=5 CUDA_VISIBLE_DEVICES=1,2,3 bash repro/run_train.sh opsd
```

Main runs:

```bash
MAX_STEPS=100 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_train.sh sft
MAX_STEPS=100 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_train.sh grpo
MAX_STEPS=100 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_train.sh opsd
```

Each run writes:

- checkpoints under `outputs/train/<method>/...`
- full logs under `logs/train_*.log`
- `/usr/bin/time -v` reports under `logs/train_*_time.txt`
- GPU memory snapshots under `logs/train_*_gpu_before.txt`

## Evaluation

Fast project evaluation:

```bash
VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh base
VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh sft final
VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh grpo 100
VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh opsd 100
```

Paper-like evaluation can be run later with `VAL_N=12` and larger `EVAL_MAX_NEW_TOKENS`, but it is much more expensive.

## Suggested report table

| Method | Steps | Effective batch | Dataset | Wall time | Max GPU mem | MATH500 | AIME24 | AIME25 | HMMT25 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base | 0 | - | - | - | - | | | | |
| SFT | 100 | 4 x 2 x GPUs | OpenThoughts math 30k | | | | | | |
| GRPO | 100 | 1 x 4 x GPUs, 8 generations | OpenThoughts math 30k | | | | | | |
| OPSD | 100 | 4 x 2 x GPUs | OpenThoughts math 30k | | | | | | |

For the presentation, include one training curve figure from logs/WandB and one table comparing wall-clock time with benchmark scores.
