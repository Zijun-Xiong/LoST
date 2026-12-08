# Invoke from an experiment's training script after changing to its directory.
launch_training() {
    local ranks=${NPROC_PER_NODE:-1}
    if [[ "$ranks" == 1 ]]; then
        python finetune.py "$@"
    else
        python -m torch.distributed.run --nproc_per_node="$ranks" \
            --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-29500}" finetune.py "$@"
    fi
}
