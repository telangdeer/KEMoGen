#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

GPU=${GPU:-4}
MASTER_PORT=${MASTER_PORT:-29646}
CONFIG=${CONFIG:-./all_speaker/config.yaml}

if [[ ! -f ./all_speaker/artifacts/train_only_ket/emotion_centroid_representatives.json ]]; then
  echo "[ERROR] Train-only KET representatives are missing. Run: bash all_speaker/prepare.sh" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES=${GPU} \
WANDB_MODE=offline \
torchrun --nproc_per_node 1 --master-port "${MASTER_PORT}" --nnodes 1 \
  all_speaker/train.py --config "${CONFIG}" --wandb "$@"
