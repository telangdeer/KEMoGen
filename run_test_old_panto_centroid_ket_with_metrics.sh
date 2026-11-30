#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_BIN=${PYTHON_BIN:-python}
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-4}}
CONFIG=${CONFIG:-./configs/old_ablations/KEMoGen_old_full.yaml}
CKPT_PATH=${CKPT_PATH:-./outputs/KEMoGen_old_full_20260630-1654/checkpoints/last/pytorch_model.bin}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/KEMoGen_old_full_20260630-1654/panto_centroid_ket_test}
DDIM_STEPS=${DDIM_STEPS:-400}
DDIM_ETA=${DDIM_ETA:-0.3}
GUIDANCE_SCALE=${GUIDANCE_SCALE:-1.0}
SEED=${SEED:-8013}
MAX_SEQUENCES=${MAX_SEQUENCES:-}
RUN_METRICS=${RUN_METRICS:-1}
REUSE_PREDICTIONS=${REUSE_PREDICTIONS:-0}

export CUDA_VISIBLE_DEVICES=${GPU}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}
export PYTHONPATH=.:${PYTHONPATH:-}

ARGS=(
  --config "${CONFIG}"
  --ckpt_path "${CKPT_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --ddim_steps "${DDIM_STEPS}"
  --ddim_eta "${DDIM_ETA}"
  --guidance_scale "${GUIDANCE_SCALE}"
  --seed ${SEED}
  --device cuda
)

if [[ -n "${MAX_SEQUENCES}" ]]; then
  ARGS+=(--max_sequences "${MAX_SEQUENCES}")
fi

echo "[INFO] GPU=${GPU}"
echo "[INFO] CONFIG=${CONFIG}"
echo "[INFO] CKPT_PATH=${CKPT_PATH}"
echo "[INFO] OUTPUT_DIR=${OUTPUT_DIR}"
echo [INFO] SEED=${SEED}

if [[ "${REUSE_PREDICTIONS}" == "1" ]]; then
  if [[ ! -f "${OUTPUT_DIR}/latest_run_dir.txt" ]]; then
    echo "[ERROR] No existing inference run under ${OUTPUT_DIR}" >&2
    exit 1
  fi
else
  "${PYTHON_BIN}" test_old_full_panto_centroid_ket.py "${ARGS[@]}"
fi

RUN_DIR=$(cat "${OUTPUT_DIR}/latest_run_dir.txt")
if [[ ! -d "${RUN_DIR}" ]] || ! find "${RUN_DIR}" -maxdepth 1 -name '*_output.npz' -print -quit | grep -q .; then
  echo "[ERROR] No generated NPZ files in ${RUN_DIR}" >&2
  exit 1
fi
echo "[INFO] Inference output: ${RUN_DIR}"

if [[ "${RUN_METRICS}" == "1" ]]; then
  if [[ "${REUSE_PREDICTIONS}" != "1" ]] || [[ ! -f "${RUN_DIR}/eval_semtalk/metrics.json" ]]; then
    "${PYTHON_BIN}" test_ket_inference_pipeline/sem_metric.py \
      --pred_dir "${RUN_DIR}" \
      --output_dir "${RUN_DIR}/eval_semtalk" \
      --gpu 0
  fi
  echo "[INFO] SemTalk metrics: ${RUN_DIR}/eval_semtalk/result.txt"
  if [[ "${REUSE_PREDICTIONS}" != "1" ]] || [[ ! -f "${RUN_DIR}/eval_emage/metrics.json" ]]; then
    "${PYTHON_BIN}" test_ket_inference_pipeline/evaluate_npz_folder.py \
      --pred_dir "${RUN_DIR}" \
      --output_dir "${RUN_DIR}/eval_emage" \
      --gpu 0
  fi
  echo "[INFO] EMAGE metrics: ${RUN_DIR}/eval_emage/result.txt"
else
  echo "[INFO] RUN_METRICS=0, skipped both metric suites."
fi
