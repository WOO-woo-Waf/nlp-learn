# Qwen3-1.7B OPSD/GRPO Evaluation Summary

Date: 2026-05-31

## Scope

This report summarizes the completed one-GPU lm-eval benchmarks and four-GPU math generation benchmarks for:

- Base: `/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-1.7B`
- OPSD LoRA: `/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/opsd1.7/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005/checkpoint-125`
- GRPO LoRA: `/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7/GRPO_1_7/qwen1.7b-2epoch/checkpoint-125`

All caches and generated outputs were kept under `/home/data/nas_hdd/jinglong/waf/nlp_project_opsd`.

## lm-eval Results

Scores are percentages. For ARC-Challenge and HellaSwag the normalized accuracy is reported. For GSM8K the flexible exact-match extraction is reported.

| Model | MMLU | MMLU-Pro | GSM8K | ARC-Challenge | HellaSwag | TruthfulQA MC2 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 55.65 | 41.77 | 69.45 | 43.00 | 60.48 | 45.99 |
| OPSD | 55.16 | 41.60 | 62.93 | 42.92 | 60.98 | 47.14 |
| GRPO | 55.46 | 41.93 | 68.46 | 43.17 | 60.23 | 45.78 |

## Math Results

Generation settings: `val_n=4`, `temperature=1.0`, `top_p=0.95`, `max_new_tokens=4096`, `max_model_len=8192`.

| Model | Dataset | pass@4 | avg@4 | majority@4 | format rate |
|---|---|---:|---:|---:|---:|
| Base | MATH500 | 74.40 | 63.55 | 73.80 | 65.10 |
| Base | AIME24 | 6.67 | 3.33 | 6.67 | 3.33 |
| Base | AIME25 | 16.67 | 9.17 | 16.67 | 9.17 |
| Base | HMMT25 | 6.67 | 4.17 | 6.67 | 5.00 |
| OPSD | MATH500 | 60.60 | 48.30 | 60.60 | 49.55 |
| OPSD | AIME24 | 3.33 | 1.67 | 3.33 | 1.67 |
| OPSD | AIME25 | 0.00 | 0.00 | 0.00 | 0.00 |
| OPSD | HMMT25 | 0.00 | 0.00 | 0.00 | 0.00 |
| GRPO | MATH500 | 72.00 | 62.50 | 71.60 | 64.05 |
| GRPO | AIME24 | 6.67 | 1.67 | 6.67 | 1.67 |
| GRPO | AIME25 | 13.33 | 9.17 | 13.33 | 9.17 |
| GRPO | HMMT25 | 6.67 | 4.17 | 6.67 | 4.17 |

## Current Reading

The 1.7B evaluation is complete for the agreed benchmark set. GRPO is slightly above base on MMLU-Pro and ARC-Challenge, but below base on GSM8K, HellaSwag, TruthfulQA MC2, and most math metrics. OPSD is weaker on math in this run and only improves TruthfulQA MC2 and HellaSwag relative to base.

The next evaluation target is the 4B GRPO LoRA adapter at `/home/data/nas_hdd/cbx/AR+RL/OPSD/output/Qwen34b-GRPO/qwen4b-2epoch/checkpoint-150`, using a separately downloaded project-local Qwen3-4B base model.
