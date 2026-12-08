#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-2-7b-hf}"
OUTPUT_PATH="${OUTPUT_PATH:-output/python-LoST-b128}"
DATA_PATH="${DATA_PATH:-pissa-dataset}"
length=(--max_tokens 1024)
if [[ -n "${MAX_NEW_TOKENS:-}" ]]; then length=(--max_new_tokens "$MAX_NEW_TOKENS"); fi

python utils/gen_humaneval.py \
    --base_model "$BASE_MODEL" \
    --lora_weights "$OUTPUT_PATH" \
    --output_file "$OUTPUT_PATH/python_response.jsonl" \
    --data "$DATA_PATH/python" "${length[@]}" "$@"

#python utils/test_acc.py --input_file "$OUTPUT_PATH/python_response.jsonl"

python utils/code_process.py --path "$OUTPUT_PATH/python_response.jsonl"
evalplus.evaluate --dataset humaneval --samples "$OUTPUT_PATH/humaneval.jsonl"
evalplus.evaluate --dataset mbpp --samples "$OUTPUT_PATH/mbpp.jsonl"
