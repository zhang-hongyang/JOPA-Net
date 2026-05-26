#!/bin/bash -l

set -euo pipefail
SCRIPTPATH=$(dirname "$(readlink -f "$0")")
PROJECT_DIR="${SCRIPTPATH}/../../"

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
cd "$PROJECT_DIR"

TRAIN_IMG_SIZE=832
n_nodes=1
gpus=1
torch_num_workers=${TORCH_NUM_WORKERS:-4}
batch_size=${BATCH_SIZE:-2}
pin_memory=true

DEFAULT_EXP_NAME='gpu1-dggt'
EXP_NAME=${1:-${DEFAULT_EXP_NAME}}
exp_name="outdoor-ds-${TRAIN_IMG_SIZE}-bs=$((${gpus} * ${n_nodes} * ${batch_size}))-${EXP_NAME}"
main_cfg_path="configs/jopa/jopa_full.py"
data_cfg_path="configs/data/megadepth_trainval_${TRAIN_IMG_SIZE}.py"

if [[ -n "${JOPA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${JOPA_VISIBLE_DEVICES}"
fi

python -u ./train.py \
    "${data_cfg_path}" \
    "${main_cfg_path}" \
    --exp_name="${exp_name}" \
    --gpus=${JOPA_NUM_GPUS:-${gpus}} --num_nodes=${n_nodes} --accelerator="gpu" --strategy="ddp" \
    --batch_size=${batch_size} --num_workers=${torch_num_workers} --pin_memory=${pin_memory} \
    --check_val_every_n_epoch=1 \
    --log_every_n_steps=100 \
    --limit_val_batches=1.0 \
    --num_sanity_val_steps=10 \
    --benchmark=True \
    --max_epochs=${MAX_EPOCHS:-30} \
    --thr 0.1 \
    --disable_mp \
    --deter
