#!/bin/bash
# 双卡全量训练启动脚本 (GPU0+GPU1, dggt 环境)
# 使用方式: bash run_train_2gpu.sh [exp_name] [resume_ckpt] [logger_version]

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

EXP_NAME="${1:-outdoor-ds-832-2gpu-bs4}"
LOG_ROOT="${JOPA_LOG_ROOT:-logs}"
DEFAULT_RESUME_CKPT="${LOG_ROOT}/tb_logs/outdoor-ds-832-2gpu-bs4/version_0/checkpoints/epoch=1-auc@5=0.527-auc@10=0.688-auc@20=0.810.ckpt"
RESUME_CKPT="${2:-$DEFAULT_RESUME_CKPT}"
LOGGER_VERSION="${3:-0}"

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
if [[ -n "${JOPA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${JOPA_VISIBLE_DEVICES}"
fi
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

LOG_FILE="${LOG_ROOT}/train_${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${LOG_ROOT}"

echo "[$(date)] Starting training | exp: ${EXP_NAME}" | tee "$LOG_FILE"
echo "[$(date)] Visible devices: ${CUDA_VISIBLE_DEVICES:-all}" | tee -a "$LOG_FILE"
echo "[$(date)] Resume checkpoint: ${RESUME_CKPT}" | tee -a "$LOG_FILE"
echo "[$(date)] Logger version: ${LOGGER_VERSION}" | tee -a "$LOG_FILE"

if [[ -n "${RESUME_CKPT}" && ! -f "${RESUME_CKPT}" ]]; then
    echo "Resume checkpoint not found: ${RESUME_CKPT}" | tee -a "$LOG_FILE"
    exit 1
fi

PYTHON="${JOPA_DGGT_PYTHON:-python}"

CMD=(
    "$PYTHON" -u ./train.py
    configs/data/megadepth_trainval_832.py
    configs/jopa/jopa_full.py
    --exp_name="${EXP_NAME}"
    --gpus=${JOPA_NUM_GPUS:-2} --num_nodes=1 --accelerator="gpu" --strategy="ddp"
    --batch_size=2 --num_workers=8 --pin_memory=true
    --check_val_every_n_epoch=1
    --log_every_n_steps=100
    --limit_val_batches=1.0
    --num_sanity_val_steps=10
    --benchmark=True
    --max_epochs=30
    --thr 0.1
    --disable_mp
    --deter
)

if [[ -n "${LOGGER_VERSION}" ]]; then
    CMD+=(--logger_version="${LOGGER_VERSION}")
fi

if [[ -n "${RESUME_CKPT}" ]]; then
    CMD+=(--resume_from_checkpoint="${RESUME_CKPT}")
fi

"${CMD[@]}" 2>&1 | tee -a "$LOG_FILE"
