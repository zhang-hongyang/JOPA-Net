#!/bin/bash -l

set -euo pipefail
SCRIPTPATH=$(dirname "$(readlink -f "$0")")
PROJECT_DIR="${SCRIPTPATH}/../../"

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
cd "$PROJECT_DIR"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <ckpt_path> [dump_dir]"
  exit 1
fi

ckpt_path="$1"
dump_dir="${2:-dump/jopa_full_megadepth_gpu1}"
main_cfg_path="configs/jopa/jopa_full.py"
data_cfg_path="configs/data/megadepth_test_1500.py"
size="1152"

if [[ -n "${JOPA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${JOPA_VISIBLE_DEVICES}"
fi

python ./test_mega.py \
    "${data_cfg_path}" \
    "${main_cfg_path}" \
    --ckpt_path="${ckpt_path}" \
    --dump_dir="${dump_dir}" \
    --gpus=1 --num_nodes=1 --accelerator="gpu" --strategy="ddp" \
    --batch_size=1 --num_workers=4 \
    --profiler_name=inference \
    --benchmark \
    --megasize "${size}" \
    --npe \
    --thr 0.1 \
    --deter \
    --ransac_times 5
