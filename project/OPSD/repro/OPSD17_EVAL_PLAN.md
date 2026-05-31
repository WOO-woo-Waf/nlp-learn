# Qwen3-1.7B OPSD/GRPO Evaluation Plan

## Checkpoints

The trained checkpoints are readable at:

```text
/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7
```

Prepared targets:

| Target | Checkpoint |
|---|---|
| Base | `/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B` |
| OPSD | `/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/opsd1.7/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005/checkpoint-125` |
| GRPO | `/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/GRPO_1_7/qwen1.7b-2epoch/checkpoint-125` |

Both OPSD and GRPO checkpoints are LoRA adapters (`adapter_model.safetensors`, `adapter_config.json`), so evaluation uses the local base model plus LoRA.

## Metrics

Math reasoning:

- `math500`: exact/verifier accuracy over MATH-500.
- `aime24`, `aime25`, `hmmt25`: pass@N and average correctness over generated samples, using `math_verify` plus string fallback after `\boxed{}` extraction.

Knowledge and general reasoning:

- `mmlu`: multiple-choice accuracy across 57 MMLU subjects.
- `mmlu_pro`: harder multiple-choice accuracy across 14 MMLU-Pro categories.
- Optional: `gsm8k`, `arc_challenge`, `hellaswag`, `truthfulqa`.

## Smoke Test

Use small `LIMIT` first:

```bash
cd /home/data/nas_hdd/jinglong/waf/nlp_project_opsd/OPSD
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf LIMIT=20 CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 TASKS=mmlu bash repro/run_opsd17_lm_eval.sh base
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf LIMIT=20 CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 TASKS=mmlu bash repro/run_opsd17_lm_eval.sh opsd
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf LIMIT=20 CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 TASKS=mmlu bash repro/run_opsd17_lm_eval.sh grpo
```

## Full Evaluation

MMLU/MMLU-Pro:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 TASKS=mmlu,mmlu_pro bash repro/run_opsd17_lm_eval.sh base
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 TASKS=mmlu,mmlu_pro bash repro/run_opsd17_lm_eval.sh opsd
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 TASKS=mmlu,mmlu_pro bash repro/run_opsd17_lm_eval.sh grpo
```

Math:

```bash
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 bash repro/run_opsd17_math_eval.sh base
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 bash repro/run_opsd17_math_eval.sh opsd
CONDA_ENV=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 VAL_N=4 EVAL_MAX_NEW_TOKENS=4096 bash repro/run_opsd17_math_eval.sh grpo
```

Results are written under:

```text
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/eval_suite/results
/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/outputs/eval_math
```
