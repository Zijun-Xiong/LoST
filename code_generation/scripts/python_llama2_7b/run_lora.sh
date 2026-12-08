#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-2-7b-hf}"
OUTPUT_PATH="${OUTPUT_PATH:-output/python-LoST-b128}"
DATA_PATH="${DATA_PATH:-pissa-dataset}"

# batch size = per_device_train_batch_size * gradient_accumulation_steps * num_gpus = 4
deepspeed --master_port="${MASTER_PORT:-16971}" --include="localhost:${GPU_IDS:-0,1}" train.py \
    --deepspeed configs/ds_config_zero2_no_offload.json \
    --model_name_or_path "$BASE_MODEL" \
    --full_finetune False \
    --init_weights True \
    --target_modules "q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj" \
    --data_path "$DATA_PATH" \
    --sub_task python:100000 \
    --dataset_split train \
    --dataset_field instruction output \
    --output_dir "$OUTPUT_PATH" \
    --num_train_epochs 1 \
    --model_max_length 512 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --logging_steps 1 \
    --lr_scheduler_type "cosine" \
    --report_to "tensorboard" \
    --merge True \
    --bf16 "$@"

#python utils/gen_vllm.py --model $OUTPUT_PATH --sub_task python --output_file $OUTPUT_PATH/python_response.jsonl
#python utils/test_acc.py --input_file $OUTPUT_PATH/python_response.jsonl
