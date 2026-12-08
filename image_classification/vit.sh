#!/usr/bin/env bash
set -euo pipefail
BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT_DIR=${OUT_DIR:-"$BASE_DIR/runs/vision"}
DATA_ROOT=${DATA_ROOT:-"$BASE_DIR/dataset/~data"}
cd "$BASE_DIR/goat"

function Train(){

tasklist=("$@")
if (( $# == 0 )); then tasklist=(Cars DTD EuroSAT GTSRB RESISC45 SVHN); fi
# download dataset use single process first to avoid ddp racing
python download_data.py --data-root "$DATA_ROOT" "${tasklist[@]}"
PORT=${PORT:-19987}
CUDA_NUM=${CUDA_NUM:-4}
run_command=(python)
if (( CUDA_NUM > 1 )); then
    run_command=(torchrun --nnodes=1 --nproc-per-node="$CUDA_NUM" --master-port "$PORT")
fi
lora=src.goat
totalbz=${TOTAL_BATCH_SIZE:-512}
model=${MODEL:-openai/clip-vit-base-patch32}
rank=8
alpha=16
bz=${BATCH_SIZE:-64}
if (( CUDA_NUM < 1 || bz < 1 || totalbz < bz * CUDA_NUM || totalbz % (bz * CUDA_NUM) )); then
    echo "TOTAL_BATCH_SIZE must be a positive multiple of BATCH_SIZE times CUDA_NUM." >&2
    exit 2
fi
gacc=$(( totalbz / bz / CUDA_NUM ))
block=${BLOCK_SIZE:-64}
lr=${LR:-1e-3}
if [[ -z ${LR:-} && $block == 128 ]]; then lr=8e-4; fi
#lora=$1

declare -A eps=(
    ["Cars"]=35
    ["DTD"]=76
    ["EuroSAT"]=12
    ["GTSRB"]=11
    ["MNIST"]=5
    ["RESISC45"]=15
    ["SUN397"]=14
    ["SVHN"]=4
    ["CIFAR10"]=6
    ["CIFAR100"]=6
    ["STL10"]=60
    ["Food101"]=4
    ["Flowers102"]=147
    ["FER2013"]=10
    ["PCAM"]=1
    ["OxfordIIITPet"]=82
    ["RenderedSST2"]=39
    ["EMNIST"]=2
    ["FashionMNIST"]=5
    ["KMNIST"]=5
)

for task in "${tasklist[@]}"; do

if [[ ! -v "eps[$task]" ]]; then echo "Unknown task: $task" >&2; exit 2; fi
prj="${model##*/}-$task-${lora}-total${totalbz}dp${CUDA_NUM}bz${bz}lr${lr}"
out="$OUT_DIR/$task"
ep=${EPOCHS:-${eps[$task]}}
init_command=(--lora "$lora" --task "$task" --bz "$bz" --model "$model"
              --gacc "$gacc" --ep "$ep" --lr "$lr" --prj "$prj"
              --rank "$rank" --alpha "$alpha" --output "$out" --seed 0
              --result "${RESULT_DIR:-$OUT_DIR}" --block-size "$block" --data-root "$DATA_ROOT")
if [[ ${SAVE_ADAPTER:-0} == 1 ]]; then init_command+=(--save-adapter); fi
if [[ ${WANDB:-0} == 1 ]]; then init_command+=(--wandb); fi
"${run_command[@]}" train_vit.py "${init_command[@]}"
done

}

Train "$@"
