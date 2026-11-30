#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN=${PYTHON_BIN:-python}

"${PYTHON_BIN}" all_speaker/build_train_only_ket.py
