#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="scripts/cluster.py"

INPUT_DIR="${INPUT_DIR:-<Your INPUT_DIR>}"
OUTPUT_DIR="${OUTPUT_DIR:-<Your OUTPUT_DIR>}"

MIN_K="${MIN_K:-2}"
MIN_AVG_CLUSTER_SIZE="${MIN_AVG_CLUSTER_SIZE:-2500}" # robocasa 1000; fractal 2500
NUM_K_CANDIDATES="${NUM_K_CANDIDATES:-20}" # robocasa 20
SUBSET_RATIO="${SUBSET_RATIO:-0.1}"

exec "${PYTHON_BIN}" "${SCRIPT}" \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --min-k "${MIN_K}" \
  --min-avg-cluster-size "${MIN_AVG_CLUSTER_SIZE}" \
  --num-k-candidates "${NUM_K_CANDIDATES}" \
  --subset-ratio "${SUBSET_RATIO}" \
  "$@"
