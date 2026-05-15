#!/bin/bash
# Run Wan2.2-TI2V-5B inference on multi-task test sets (maze, sokoban, flowfree).
#
# Usage:
#   bash scripts/inference_multitask.sh [CHECKPOINT] [OUTPUT_SUBDIR]
#
# Example:
#   bash scripts/inference_multitask.sh ${MODEL_ROOT}/Wan2.2-TI2V-5B_multitask_sft/epoch-1.safetensors multitask_sft
set -euo pipefail
source "$(dirname "$0")/_env.sh"

CHECKPOINT="${1:-}"
OUTPUT_SUBDIR="${2:-multitask_default}"
MASTER_PORT="${MASTER_PORT:-$(shuf -i 30000-65000 -n 1)}"

CHECKPOINT_FLAG=""
if [ -n "$CHECKPOINT" ]; then
    CHECKPOINT_FLAG="--checkpoint $CHECKPOINT"
fi

echo "=== Inference on multi-task test set ==="
torchrun --nproc_per_node=4 --master_port=$MASTER_PORT "${REPO_ROOT}/src/inference_wan.py" \
    --test_dir "${DATA_ROOT}/diffsynth_multitask_test" \
    --output_dir "${OUTPUT_ROOT}/inference/${OUTPUT_SUBDIR}" \
    --num_frames 81 --height 480 --width 832 \
    --metadata_csv metadata_all.csv \
    $CHECKPOINT_FLAG

echo "=== Inference complete ==="
echo "Results: ${OUTPUT_ROOT}/inference/${OUTPUT_SUBDIR}/"
