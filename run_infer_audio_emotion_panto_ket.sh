#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN=${PYTHON_BIN:-python}
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-4}}
CONFIG=${CONFIG:-./configs/old_ablations/KEMoGen_old_full.yaml}
CKPT_PATH=${CKPT_PATH:-./outputs/KEMoGen_old_full_20260630-1654/checkpoints/last/pytorch_model.bin}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/infer}
DDIM_STEPS=${DDIM_STEPS:-400}
DDIM_ETA=${DDIM_ETA:-0.3}
GUIDANCE_SCALE=${GUIDANCE_SCALE:-2.0}
SEED=${SEED:-8013}
OUTPUT_NAME=${OUTPUT_NAME:-}

if [[ -z "${AUDIO_PATH:-}" ]]; then
  echo "[ERROR] AUDIO_PATH is required." >&2
  echo "Example: AUDIO_PATH=/path/to.wav EMOTION=happiness bash run_infer_audio_emotion_panto_ket.sh" >&2
  exit 1
fi

if [[ -z "${EMOTION:-}" ]]; then
  echo "[ERROR] EMOTION is required. Use neutral/happiness/anger/sadness/contempt/surprise/fear/disgust or 0-7." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=${GPU}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}

ARGS=(
  --audio_path "${AUDIO_PATH}"
  --emotion "${EMOTION}"
  --config "${CONFIG}"
  --ckpt_path "${CKPT_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --ddim_steps "${DDIM_STEPS}"
  --ddim_eta "${DDIM_ETA}"
  --guidance_scale "${GUIDANCE_SCALE}"
  --seed "${SEED}"
  --device cuda
)

if [[ -n "${OUTPUT_NAME}" ]]; then
  ARGS+=(--output_name "${OUTPUT_NAME}")
fi

echo "[INFO] GPU=${GPU}"
echo "[INFO] AUDIO_PATH=${AUDIO_PATH}"
echo "[INFO] EMOTION=${EMOTION}"
echo "[INFO] CONFIG=${CONFIG}"
echo "[INFO] CKPT_PATH=${CKPT_PATH}"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"

"${PYTHON_BIN}" infer_audio_emotion_panto_ket.py "${ARGS[@]}"
