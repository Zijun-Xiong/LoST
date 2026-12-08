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
base_model=${BASE_MODEL:-huggyllama/llama-7b}
model_path=${MODEL_PATH:-./trained_models/math_llama_lost_b64}
for ds in ${DATASETS:-gsm8k SVAMP AddSub MultiArith SingleEq}
do
  python evaluate.py \
    --model LLaMA-7B --adapter LoRA --dataset "$ds" \
    --base_model "$base_model" --lora_weights "$model_path" "$@"
done
