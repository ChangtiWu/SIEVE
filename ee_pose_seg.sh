#!/bin/bash
set -euo pipefail

# Segment episodes by gripper/pose events.
# Multi-dataset mode: fill DATA_ROOTS (and optional DATASET_NAMES).

# Configuration
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT="scripts/gripper_pose_seg.py"
OUTPUT_JSONL="${OUTPUT_JSONL:-<Your OUTPUT_JSONL>}"
CONFIRM_FRAMES="${CONFIRM_FRAMES:-5}"
XYZ_SIGN_EPS="${XYZ_SIGN_EPS:-1e-3}"
SPLIT_CONTROL="${SPLIT_CONTROL:-gripper}"  # gripper | dexterous_hand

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

# Run segmentation
if [[ ${#DATA_ROOTS[@]} -gt 0 ]]; then
  if [[ ${#DATASET_NAMES[@]} -gt 0 ]]; then
    "${PYTHON_BIN}" "${SCRIPT}" \
      --data-roots "${DATA_ROOTS[@]}" \
      --dataset-names "${DATASET_NAMES[@]}" \
      --output-jsonl "${OUTPUT_JSONL}" \
      --confirm-frames "${CONFIRM_FRAMES}" \
      --xyz-sign-eps "${XYZ_SIGN_EPS}" \
      --split-control "${SPLIT_CONTROL}" \
      "$@"
  else
    "${PYTHON_BIN}" "${SCRIPT}" \
      --data-roots "${DATA_ROOTS[@]}" \
      --output-jsonl "${OUTPUT_JSONL}" \
      --confirm-frames "${CONFIRM_FRAMES}" \
      --xyz-sign-eps "${XYZ_SIGN_EPS}" \
      --split-control "${SPLIT_CONTROL}" \
      "$@"
  fi
else
  "${PYTHON_BIN}" "${SCRIPT}" \
    --data-root "${DATA_ROOT}" \
    --output-jsonl "${OUTPUT_JSONL}" \
    --confirm-frames "${CONFIRM_FRAMES}" \
    --xyz-sign-eps "${XYZ_SIGN_EPS}" \
    --split-control "${SPLIT_CONTROL}" \
    "$@"
fi
