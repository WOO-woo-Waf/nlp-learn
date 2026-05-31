#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash repro/run_train.sh {opsd|grpo|sft}" >&2
  exit 2
fi

METHOD="$1"
case "$METHOD" in
  opsd|grpo|sft) ;;
  *) echo "Unknown method: $METHOD" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
activate_env

cd "$CODE_DIR"

RUN_NAME="${RUN_NAME:-qwen3_1p7b_${METHOD}_steps${MAX_STEPS}_gen${MAX_COMPLETION_LENGTH}}"
TRAIN_OUT="$(method_output_dir "$METHOD" "$RUN_NAME")"
FINAL_OUT="$(final_checkpoint_root "$METHOD" "$RUN_NAME")"
LOG_FILE="$LOG_ROOT/train_${RUN_NAME}_$(timestamp).log"
TIME_FILE="$LOG_ROOT/train_${RUN_NAME}_time.txt"
GPU_SNAPSHOT="$LOG_ROOT/train_${RUN_NAME}_gpu_before.txt"

mkdir -p "$TRAIN_OUT" "$FINAL_OUT" "$(dirname "$LOG_FILE")"
nvidia-smi --query-gpu=timestamp,index,name,memory.total,memory.used,utilization.gpu --format=csv > "$GPU_SNAPSHOT" || true

echo "method=$METHOD"
echo "run_name=$RUN_NAME"
echo "model=$MODEL_PATH"
echo "output=$FINAL_OUT"
echo "log=$LOG_FILE"
echo "cuda=$CUDA_VISIBLE_DEVICES num_gpus=$NUM_GPUS"

COMMON_ACCELERATE=(
  accelerate launch
  --config_file accelerate.yaml
  --num_processes "$NUM_GPUS"
  --gradient_accumulation_steps 2
  --main_process_port "$MAIN_PROCESS_PORT"
)

LORA_ARGS=(
  --use_peft
  --lora_r 64
  --lora_alpha 128
  --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
)

case "$METHOD" in
  opsd)
    CMD=(
      "${COMMON_ACCELERATE[@]}"
      opsd_train.py
      --model_name_or_path "$MODEL_PATH"
      --learning_rate "$LEARNING_RATE"
      --max_grad_norm 0.1
      --per_device_train_batch_size 4
      --gradient_checkpointing
      --gradient_accumulation_steps 2
      --output_dir "$TRAIN_OUT"
      --run_config "$RUN_NAME"
      --max_steps "$MAX_STEPS"
      --num_train_epochs 30
      --max_completion_length "$MAX_COMPLETION_LENGTH"
      --save_steps "$SAVE_STEPS"
      --logging_steps "$LOGGING_STEPS"
      --attn_implementation flash_attention_2
      --torch_dtype bfloat16
      --max_length "$MAX_LENGTH"
      --beta 0
      --use_vllm
      --vllm_mode colocate
      --vllm_gpu_memory_utilization 0.6
      --vllm_tensor_parallel_size 1
      "${LORA_ARGS[@]}"
      --temperature 1.1
      --top_p 0.95
      --top_k 20
      --lmbda 1
      --fixed_teacher
      --jsd_token_clip 0.05
      --wandb_project "$WANDB_PROJECT"
    )
    ;;
  grpo)
    CMD=(
      "${COMMON_ACCELERATE[@]}"
      grpo_train.py
      --model_name_or_path "$MODEL_PATH"
      --learning_rate "$LEARNING_RATE"
      --per_device_train_batch_size 1
      --gradient_accumulation_steps 4
      --output_dir "$TRAIN_OUT"
      --run_config "$RUN_NAME"
      --max_steps "$MAX_STEPS"
      --num_train_epochs 30
      --num_iterations 2
      --gradient_checkpointing
      "${LORA_ARGS[@]}"
      --max_prompt_length 2048
      --max_completion_length "$MAX_COMPLETION_LENGTH"
      --num_generations 8
      --temperature 1.2
      --use_vllm
      --vllm_mode colocate
      --logging_steps 10
      --save_steps "$SAVE_STEPS"
      --beta 0.0
      --loss_type grpo
      --scale_rewards group
      --wandb_project "$WANDB_PROJECT"
    )
    ;;
  sft)
    CMD=(
      "${COMMON_ACCELERATE[@]}"
      sft_train.py
      --model_name_or_path "$MODEL_PATH"
      --learning_rate "$LEARNING_RATE"
      --per_device_train_batch_size 4
      --gradient_accumulation_steps 2
      --output_dir "$TRAIN_OUT"
      --max_steps "$MAX_STEPS"
      --num_train_epochs 30
      --gradient_checkpointing
      "${LORA_ARGS[@]}"
      --max_length "$MAX_LENGTH"
      --logging_steps "$LOGGING_STEPS"
      --save_steps "$SAVE_STEPS"
    )
    ;;
esac

printf '%q ' "${CMD[@]}" | tee "$LOG_FILE"
echo | tee -a "$LOG_FILE"

/usr/bin/time -v -o "$TIME_FILE" "${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "Done. Final output: $FINAL_OUT"
echo "Time report: $TIME_FILE"
