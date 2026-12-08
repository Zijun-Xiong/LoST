#!/usr/bin/env bash
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source scripts/launch.sh
launch_training \
    --base_model "${BASE_MODEL:-huggyllama/llama-7b}" \
    --data_path "${DATA_DIR:-.}/ft-training_set/math_10k.json" \
    --output_dir "${OUTPUT_DIR:-./trained_models/math_llama_lost_b64}" \
    --batch_size 16  --micro_batch_size 2 --num_epochs 3 \
    --learning_rate 8e-4 --cutoff_len 256 --val_set_size 0 \
    --eval_step 80 --save_step 80  --adapter_name lora \
    --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]' \
    --use_gradient_checkpointing \
    --train_on_inputs False --precision bf16 "$@"
