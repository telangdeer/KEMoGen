#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON_BIN=${PYTHON_BIN:-python}
GPU=${GPU:-7}
AUDIO=${AUDIO:?Set AUDIO to an input wav path}
KET_TEXT=${KET_TEXT:-}
KET_TEXT_FILE=${KET_TEXT_FILE:-}
MODEL_MODULE=${MODEL_MODULE:-models.KEMoGen_old}
MODEL_CLASS=${MODEL_CLASS:-DiT}
CONFIG=${CONFIG:-./configs/old_ablations/KEMoGen_old_full.yaml}
CHECKPOINT=${CHECKPOINT:-./outputs/KEMoGen_old_full_20260716-1808/checkpoints/val_generated_best/pytorch_model.bin}
OUTPUT_ROOT=${OUTPUT_ROOT:-./outputs/infer/text_ket}
GT_TEMPLATE_NPZ=${GT_TEMPLATE_NPZ:-./BEAT2/beat_english_v2.0.0/smplxflame_30/2_scott_0_1_1.npz}
SEED=${SEED:-8013}
DDIM_STEPS=${DDIM_STEPS:-400}
DDIM_ETA=${DDIM_ETA:-0.3}
GUIDANCE_SCALE=${GUIDANCE_SCALE:-1.0}
OVERLAP_FRAMES=${OVERLAP_FRAMES:-30}
RENDER_VIDEO=${RENDER_VIDEO:-1}
RENDER_WORKERS=${RENDER_WORKERS:-1}
RENDER_BATCH_SIZE=${RENDER_BATCH_SIZE:-32}
RENDER_BODY_ONLY=${RENDER_BODY_ONLY:-0}
RENDER_FREEZE_TRANSLATION=${RENDER_FREEZE_TRANSLATION:-0}
SMPLX_MODEL_FOLDER=${SMPLX_MODEL_FOLDER:-./evaltools/smplx_models}

if [[ -n "${KET_TEXT}" && -n "${KET_TEXT_FILE}" ]]; then
  echo "[ERROR] Set only one of KET_TEXT or KET_TEXT_FILE." >&2
  exit 2
fi
if [[ -z "${KET_TEXT}" && -z "${KET_TEXT_FILE}" ]]; then
  echo "[ERROR] Set KET_TEXT or KET_TEXT_FILE." >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=${GPU}
export PYTHONPATH=.:.:${PYTHONPATH:-}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

ARGS=(
  --audio "${AUDIO}"
  --model_module "${MODEL_MODULE}"
  --model_class "${MODEL_CLASS}"
  --config "${CONFIG}"
  --checkpoint "${CHECKPOINT}"
  --output_root "${OUTPUT_ROOT}"
  --gt_template_npz "${GT_TEMPLATE_NPZ}"
  --gpu "${GPU}"
  --seed "${SEED}"
  --ddim_steps "${DDIM_STEPS}"
  --ddim_eta "${DDIM_ETA}"
  --guidance_scale "${GUIDANCE_SCALE}"
  --overlap_frames "${OVERLAP_FRAMES}"
)
if [[ -n "${KET_TEXT}" ]]; then
  ARGS+=(--ket_text "${KET_TEXT}")
else
  ARGS+=(--ket_text_file "${KET_TEXT_FILE}")
fi

"${PYTHON_BIN}" inference/infer_audio_with_ket_text.py "${ARGS[@]}"

if [[ "${RENDER_VIDEO}" == "1" ]]; then
  RUN_DIR=$(cat "${OUTPUT_ROOT}/latest_run_dir.txt")
  RENDER_ARGS=(
    --input-dir "${RUN_DIR}"
    --output-dir "${RUN_DIR}"
    --audio "${AUDIO}"
    --model-folder "${SMPLX_MODEL_FOLDER}"
    --gpu "${GPU}"
    --workers "${RENDER_WORKERS}"
    --batch-size "${RENDER_BATCH_SIZE}"
    --face-scale 3.2
    --face-y-offset -4.0
    --face-follow-head-pose
    --no-recursive
  )
  if [[ "${RENDER_BODY_ONLY}" == "1" ]]; then
    RENDER_ARGS+=(--body-only)
  fi
  if [[ "${RENDER_FREEZE_TRANSLATION}" == "1" ]]; then
    RENDER_ARGS+=(--freeze-translation)
  fi
  "${PYTHON_BIN}" inference/visible_npz_folder.py "${RENDER_ARGS[@]}"
  echo "[DONE] Visualization video saved alongside NPZ in ${RUN_DIR}"
fi
