#!/bin/bash
# Evaluate maze inference results (F1 + success rate).
#
# Usage:
#   bash scripts/eval_maze.sh <GEN_DIR> [GT_DIR] [OUTPUT_DIR]
set -euo pipefail
source "$(dirname "$0")/_env.sh"

GEN_DIR="${1:?Usage: bash scripts/eval_maze.sh <GEN_DIR> [GT_DIR] [OUTPUT_DIR]}"
GT_DIR="${2:-${DATA_ROOT}/diffsynth_multitask_test/maze/videos}"
OUTPUT_DIR="${3:-${OUTPUT_ROOT}/eval/maze_$(basename "$GEN_DIR")}"

echo "=== Maze Evaluation ==="
echo "Generated: ${GEN_DIR}"
echo "GT:        ${GT_DIR}"
echo "Output:    ${OUTPUT_DIR}"

python "${REPO_ROOT}/src/eval/evaluate_maze.py" \
    --gen_dir "${GEN_DIR}" \
    --gt_dir "${GT_DIR}" \
    --output_dir "${OUTPUT_DIR}"

echo "=== Done ==="
