#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

BASE_MODEL=${BASE_MODEL:-'meta-llama/Meta-Llama-3-8B'}
MODEL_PATH=${MODEL_PATH:-'./trained_models/llama3_8b_lost_b64'}

mkdir -p "$MODEL_PATH"

for ds in ${DATASETS:-openbookqa ARC-Easy social_i_qa ARC-Challenge winogrande piqa boolq hellaswag}
do
  python commonsense_evaluate.py \
    --model LLaMA3-8B \
    --adapter LoRA \
    --dataset "$ds" \
    --batch_size 1 \
    --base_model "$BASE_MODEL" \
    --lora_weights "$MODEL_PATH" "$@" | tee -a "$MODEL_PATH/$ds.txt"
done
