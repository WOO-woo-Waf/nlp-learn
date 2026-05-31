# Evaluation-First Plan

## Storage Rule

All project content stays under:

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd
```

The local Python environment stays under:

```text
/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf
```

Important local paths:

```text
cache/huggingface
cache/modelscope
cache/lm_eval
cache/pip
cache/tmp
eval_suite/datasets
eval_suite/jsonl
eval_suite/results
outputs/eval
```

## Download Routes

Default route:

```bash
HF_ENDPOINT=https://hf-mirror.com
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

If the mirror is blocked or stale, open a reverse SSH tunnel from Windows:

```powershell
cd D:\buff\nlp\project\OPSD
powershell -ExecutionPolicy Bypass -File .\repro\open_local_7897_tunnel.ps1
```

Then run server download commands with:

```bash
USE_LOCAL_7897_PROXY=1 REMOTE_PROXY_PORT=17897 bash repro/prepare_eval_suite.sh
```

## Benchmarks

Paper math benchmarks already prepared:

| Benchmark | Rows | Tool |
|---|---:|---|
| MATH500 | 500 | `eval/evaluate_math.py` |
| AIME24 | 30 | `eval/evaluate_math.py` |
| AIME25 | 30 | `eval/evaluate_math.py` |
| HMMT25 | 30 | `eval/evaluate_math.py` |

General NLP/knowledge benchmarks to prepare:

| Benchmark | Dataset | Tool |
|---|---|---|
| MMLU | `cais/mmlu`, config `all` | `lm-evaluation-harness` |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | `lm-evaluation-harness` |
| GSM8K | `openai/gsm8k`, config `main` | `lm-evaluation-harness` |
| ARC-Challenge | `allenai/ai2_arc`, config `ARC-Challenge` | `lm-evaluation-harness` |
| HellaSwag | `Rowan/hellaswag` | `lm-evaluation-harness` |
| TruthfulQA | `truthfulqa/truthful_qa`, config `multiple_choice` | `lm-evaluation-harness` |

## Prepare

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf bash repro/prepare_eval_env.sh
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf bash repro/prepare_eval_suite.sh
```

## Smoke Evaluation

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf LIMIT=20 CUDA_VISIBLE_DEVICES=0 TASKS=mmlu bash repro/run_lm_eval.sh
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf LIMIT=20 CUDA_VISIBLE_DEVICES=0 TASKS=mmlu_pro bash repro/run_lm_eval.sh
```

## Main Evaluation

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 TASKS=mmlu,mmlu_pro bash repro/run_lm_eval.sh
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 TASKS=gsm8k,arc_challenge,hellaswag,truthfulqa bash repro/run_lm_eval.sh
```

Math evaluation:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 CUDA_VISIBLE_DEVICES=0,1,2,3 bash repro/run_eval_project.sh base
```
