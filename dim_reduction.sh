#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="scripts/dim_reduction.py"

INPUT_DIR="${INPUT_DIR:-<Your INPUT_DIR>}"
OUTPUT_DIR="${OUTPUT_DIR:-<Your OUTPUT_DIR>}"
N_COMPONENTS="${N_COMPONENTS:-256}"

exec "${PYTHON_BIN}" "${SCRIPT}" \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --n-components "${N_COMPONENTS}" \
  "$@"
