#!/bin/bash
# Evaluate multi-task inference results (maze, sokoban, flowfree).
#
# Usage:
#   bash scripts/eval_multitask.sh <GEN_DIR> [OUTPUT_DIR]
set -euo pipefail
source "$(dirname "$0")/_env.sh"

GEN_DIR="${1:?Usage: bash scripts/eval_multitask.sh <GEN_DIR> [OUTPUT_DIR]}"
OUTPUT_DIR="${2:-${OUTPUT_ROOT}/eval/$(basename "$GEN_DIR")}"
GT_DIR="${DATA_ROOT}/diffsynth_multitask_test"
SOKOBAN_META="${DATA_ROOT}/sokoban_test/metadata"

echo "=== Multi-Task Evaluation ==="
echo "Generated: ${GEN_DIR}"
echo "GT:        ${GT_DIR}"
echo "Output:    ${OUTPUT_DIR}"

python "${REPO_ROOT}/src/eval/evaluate_multitask.py" \
    --gen_dir "${GEN_DIR}" \
    --gt_dir "${GT_DIR}" \
    --sokoban_metadata_dir "${SOKOBAN_META}" \
    --output_dir "${OUTPUT_DIR}"

echo "=== Done ==="
