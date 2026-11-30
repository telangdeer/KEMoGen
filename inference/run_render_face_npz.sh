#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${NPZ:?Set NPZ=/absolute/or/project-relative/input.npz}"

PYTHON="${PYTHON:-python}"
GPU="${GPU:-4}"
WORKERS="${WORKERS:-4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
START_FRAME="${START_FRAME:-0}"

args=(
  inference/render_face_npz.py
  --npz "$NPZ"
  --gpu "$GPU"
  --workers "$WORKERS"
  --batch-size "$BATCH_SIZE"
  --start-frame "$START_FRAME"
  --overwrite
)

[[ -n "${OUTPUT:-}" ]] && args+=(--output "$OUTPUT")
[[ -n "${AUDIO:-}" ]] && args+=(--audio "$AUDIO")
[[ -n "${END_FRAME:-}" ]] && args+=(--end-frame "$END_FRAME")
[[ -n "${FACE_SCALE:-}" ]] && args+=(--face-scale "$FACE_SCALE")
[[ -n "${FACE_Y_OFFSET:-}" ]] && args+=(--face-y-offset "$FACE_Y_OFFSET")
[[ -n "${CANONICAL_TRANS_Y:-}" ]] && args+=(--canonical-trans-y "$CANONICAL_TRANS_Y")
[[ "${USE_PREDICTED_TRANSLATION:-0}" == "1" ]] && args+=(--use-predicted-first-translation)
if [[ "${FOLLOW_HEAD_POSE:-1}" == "1" ]]; then
  args+=(--follow-head-pose)
else
  args+=(--no-follow-head-pose)
fi
[[ "${SAVE_FRAMES:-0}" == "1" ]] && args+=(--save-frames)

echo "[INFO] NPZ=$NPZ"
echo "[INFO] GPU=$GPU"
[[ -n "${OUTPUT:-}" ]] && echo "[INFO] OUTPUT=$OUTPUT"
"$PYTHON" "${args[@]}"
