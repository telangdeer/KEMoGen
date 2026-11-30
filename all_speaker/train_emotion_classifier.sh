#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

GPU=${GPU:-4}
CONFIG=${CONFIG:-./all_speaker/emotion_classifier_config.yaml}
PYTHON_BIN=${PYTHON_BIN:-python}

export CUDA_VISIBLE_DEVICES=${GPU}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}

"${PYTHON_BIN}" all_speaker/train_emotion_classifier.py --config "${CONFIG}" "$@"

