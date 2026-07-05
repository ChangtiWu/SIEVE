#!/bin/bash
set -euo pipefail

# Save selected episodes back to LeRobot format.
# Multi-dataset mode writes one dataset per subfolder under DST_ROOT.

# Configuration
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="scripts/save_as_lerobot.py"
SELECTED_JSONL="${SELECTED_JSONL:-<Your SELECTED_JSONL_PATH>}"  # Path to the selected episodes JSONL file
BUILD_MODE="${BUILD_MODE:-direct}"  # direct | lerobot

# Single-dataset fallback (used when SRC_DATASETS is empty)
SRC_DATASET="${SRC_DATASET:-<Your SRC_DATASET_PATH>}"  # Path to the source dataset
DST_DATASET="${DST_DATASET:-<Your DST_DATASET_PATH>}"  # Path to the destination dataset

# Multi-dataset inputs (24 datasets)
# SRC_DATASETS=(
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


SRC_DATASETS=()
DATASET_NAMES=()

# In multi-dataset mode, output path is: ${DST_ROOT}/<dataset_name>

DST_ROOT=""

# Run exporter
if [[ ${#SRC_DATASETS[@]} -gt 0 ]]; then
  if [[ -z "${DST_ROOT}" ]]; then
    echo "Error: DST_ROOT must be set when SRC_DATASETS is non-empty" >&2
    exit 1
  fi

  if [[ ${#DATASET_NAMES[@]} -gt 0 ]]; then
    "${PYTHON_BIN}" "${SCRIPT}" \
      --build-mode "${BUILD_MODE}" \
      --selected-jsonl "${SELECTED_JSONL}" \
      --src-datasets "${SRC_DATASETS[@]}" \
      --dataset-names "${DATASET_NAMES[@]}" \
      --dst-root "${DST_ROOT}" \
      "$@"
  else
    "${PYTHON_BIN}" "${SCRIPT}" \
      --build-mode "${BUILD_MODE}" \
      --selected-jsonl "${SELECTED_JSONL}" \
      --src-datasets "${SRC_DATASETS[@]}" \
      --dst-root "${DST_ROOT}" \
      "$@"
  fi
else
  "${PYTHON_BIN}" "${SCRIPT}" \
    --build-mode "${BUILD_MODE}" \
    --selected-jsonl "${SELECTED_JSONL}" \
    --src-dataset "${SRC_DATASET}" \
    --dst-dataset "${DST_DATASET}" \
    "$@"
fi
