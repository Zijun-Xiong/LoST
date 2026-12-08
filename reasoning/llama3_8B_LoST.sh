#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

BASE_MODEL=${BASE_MODEL:-'meta-llama/Meta-Llama-3-8B'}
OUTPUT_DIR=${OUTPUT_DIR:-'./trained_models/llama3_8b_lost_b64'}

source scripts/launch.sh
launch_training \
    --base_model "$BASE_MODEL" \
    --data_path "${DATA_DIR:-.}/ft-training_set/commonsense_170k.json" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size 16 --micro_batch_size 2 --num_epochs 2 \
    --learning_rate 1e-4 --cutoff_len 256 --val_set_size 120 \
    --eval_step 80 --save_step 80 --adapter_name lora \
    --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]' \
    --lora_dropout 0.05 \
    --lost_block_size 64 \
    --lost_num_pattern_groups 8 \
    --lost_num_hidden_layers 32 \
    --use_gradient_checkpointing \
    --train_on_inputs False "$@"
