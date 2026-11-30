#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN=${PYTHON_BIN:-python}
GPU=${GPU:-4}
CONFIG=${CONFIG:-./all_speaker/config.yaml}
CKPT_PATH=${CKPT_PATH:-}
OUTPUT_DIR=${OUTPUT_DIR:-./all_speaker/results}
SEED=${SEED:-2026}
DDIM_STEPS=${DDIM_STEPS:-400}
DDIM_ETA=${DDIM_ETA:-0.3}
GUIDANCE_SCALE=${GUIDANCE_SCALE:-1.0}
MAX_SEQUENCES=${MAX_SEQUENCES:-}
REUSE_PREDICTIONS=${REUSE_PREDICTIONS:-0}
EMOTION_CKPT=${EMOTION_CKPT:-}

if [[ -z "${EMOTION_CKPT}" && -f ./all_speaker/emotion_classifier/outputs/latest_best_checkpoint.txt ]]; then
  EMOTION_CKPT=$(cat ./all_speaker/emotion_classifier/outputs/latest_best_checkpoint.txt)
fi

if [[ -z "${CKPT_PATH}" ]]; then
  echo "[ERROR] CKPT_PATH is required." >&2
  exit 1
fi
if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "[ERROR] Checkpoint not found: ${CKPT_PATH}" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=${GPU}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export PYTHONPATH=.:${PYTHONPATH:-}

if [[ "${REUSE_PREDICTIONS}" != "1" ]]; then
  ARGS=(
    --config "${CONFIG}"
    --ckpt_path "${CKPT_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --seed "${SEED}"
    --ddim_steps "${DDIM_STEPS}"
    --ddim_eta "${DDIM_ETA}"
    --guidance_scale "${GUIDANCE_SCALE}"
    --device cuda
  )
  if [[ -n "${MAX_SEQUENCES}" ]]; then
    ARGS+=(--max_sequences "${MAX_SEQUENCES}")
  fi
  "${PYTHON_BIN}" all_speaker/infer.py "${ARGS[@]}"
fi

if [[ ! -f "${OUTPUT_DIR}/latest_run_dir.txt" ]]; then
  echo "[ERROR] Missing ${OUTPUT_DIR}/latest_run_dir.txt" >&2
  exit 1
fi
RUN_DIR=$(cat "${OUTPUT_DIR}/latest_run_dir.txt")

EVAL_ARGS=(
  --pred_dir "${RUN_DIR}"
  --output_dir "${RUN_DIR}/evaluation"
  --gpu 0
)
if [[ -n "${EMOTION_CKPT}" ]]; then
  EVAL_ARGS+=(--emotion_classifier_ckpt "${EMOTION_CKPT}")
  echo "[INFO] AllSpeaker emotion classifier: ${EMOTION_CKPT}"
else
  echo "[WARN] EMOTION_CKPT is unset; evaluator will use its legacy default classifier." >&2
fi

"${PYTHON_BIN}" all_speaker/evaluate.py "${EVAL_ARGS[@]}"

echo "[INFO] Predictions: ${RUN_DIR}"
echo "[INFO] Combined metrics: ${RUN_DIR}/evaluation/result.txt"
