#!/bin/bash
set -euo pipefail

# Extract V-JEPA features for segmented clips.
# Multi-dataset mode: fill DATA_ROOTS (and optional DATASET_NAMES).

# Configuration
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="scripts/feature.py"
SEGMENTS_JSONL="${SEGMENTS_JSONL:-<Your SEGMENTS_JSONL>}"
MODEL_PATH="${MODEL_PATH:-<Your V-JEPA2 MODEL_PATH>}"
OUTPUT_DIR="${OUTPUT_DIR:-<Your OUTPUT_DIR>}"
VIDEO_KEY="${VIDEO_KEY:-observation.images.image}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_OPEN_READERS="${MAX_OPEN_READERS:-4}"
NUM_WORKERS="${NUM_WORKERS:-0}"
FRAMES_PER_CLIP="${FRAMES_PER_CLIP:-8}"

# Single-dataset fallback (used when DATA_ROOTS is empty)
DATA_ROOT="${DATA_ROOT:-<Your DATA_ROOT>}"

# Multi-dataset inputs (24 datasets)
# DATA_ROOTS=(
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "/mnt/project_ai4edu/share/datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/gr1_unified.PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000"
# )
# DATASET_NAMES=(
#   "gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000"
#   "gr1_unified.PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000"
# )

DATA_ROOTS=()
DATASET_NAMES=()

# Run feature extraction
if [[ ${#DATA_ROOTS[@]} -gt 0 ]]; then
  if [[ ${#DATASET_NAMES[@]} -gt 0 ]]; then
    "${PYTHON_BIN}" "${SCRIPT}" \
      --segments-jsonl "${SEGMENTS_JSONL}" \
      --data-roots "${DATA_ROOTS[@]}" \
      --dataset-names "${DATASET_NAMES[@]}" \
      --model-path "${MODEL_PATH}" \
      --output-dir "${OUTPUT_DIR}" \
      --video-key "${VIDEO_KEY}" \
      --batch-size "${BATCH_SIZE}" \
      --max-open-readers "${MAX_OPEN_READERS}" \
      --num-workers "${NUM_WORKERS}" \
      --frames-per-clip "${FRAMES_PER_CLIP}" \
      "$@"
  else
    "${PYTHON_BIN}" "${SCRIPT}" \
      --segments-jsonl "${SEGMENTS_JSONL}" \
      --data-roots "${DATA_ROOTS[@]}" \
      --model-path "${MODEL_PATH}" \
      --output-dir "${OUTPUT_DIR}" \
      --video-key "${VIDEO_KEY}" \
      --batch-size "${BATCH_SIZE}" \
      --max-open-readers "${MAX_OPEN_READERS}" \
      --num-workers "${NUM_WORKERS}" \
      --frames-per-clip "${FRAMES_PER_CLIP}" \
      "$@"
  fi
else
  "${PYTHON_BIN}" "${SCRIPT}" \
    --segments-jsonl "${SEGMENTS_JSONL}" \
    --data-root "${DATA_ROOT}" \
    --model-path "${MODEL_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --video-key "${VIDEO_KEY}" \
    --batch-size "${BATCH_SIZE}" \
    --max-open-readers "${MAX_OPEN_READERS}" \
    --num-workers "${NUM_WORKERS}" \
    --frames-per-clip "${FRAMES_PER_CLIP}" \
    "$@"
fi
