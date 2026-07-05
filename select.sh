#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="scripts/select.py"

INPUT_DIR="${INPUT_DIR:-<Your INPUT_DIR>}"  # directory containing the input episodes

OUTPUT_JSONL="${OUTPUT_JSONL:-<Your OUTPUT_JSONL>}"  # path to the output JSONL file
BUDGET="${BUDGET:-43606}"  # number of episodes to select
STAGEB_MODE="${STAGEB_MODE:-centre}"  # random | centre | unsim
SEED="${SEED:-42}"

exec "${PYTHON_BIN}" "${SCRIPT}" \
  --input-dir "${INPUT_DIR}" \
  --output-jsonl "${OUTPUT_JSONL}" \
  --budget "${BUDGET}" \
  --stageb-mode "${STAGEB_MODE}" \
  --seed "${SEED}" \
  "$@"
