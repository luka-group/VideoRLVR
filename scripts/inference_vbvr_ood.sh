#!/bin/bash
# Run Wan2.2-TI2V-5B inference on the VBVR-Bench Out-of-Domain_50 split.
#
# Builds a metadata.csv on the fly from
#   ${VBVR_DATA_ROOT}/Out-of-Domain_50/<task>/<sample>/{first_frame.png,prompt.txt,ground_truth.mp4}
# then runs ${REPO_ROOT}/src/inference_wan.py via torchrun.
#
# Usage:
#   bash scripts/inference_vbvr_ood.sh [CHECKPOINT] [OUTPUT_SUBDIR]
#
# Example:
#   bash scripts/inference_vbvr_ood.sh ${SFT_CHECKPOINT} vbvr_ood_sft
set -euo pipefail
source "$(dirname "$0")/_env.sh"

: "${VBVR_DATA_ROOT:=${DATA_ROOT}/VBVR-Bench}"

CHECKPOINT="${1:-}"
OUTPUT_SUBDIR="${2:-vbvr_ood_default}"
NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-$(shuf -i 30000-65000 -n 1)}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-81}"
FPS="${FPS:-15}"
NUM_SAMPLES_PER_TASK="${NUM_SAMPLES_PER_TASK:-0}"  # 0 = all (5/task)

CHECKPOINT_FLAG=""
if [ -n "$CHECKPOINT" ]; then
    CHECKPOINT_FLAG="--checkpoint $CHECKPOINT"
fi

OOD_DIR="${VBVR_DATA_ROOT}/Out-of-Domain_50"
OUTPUT_DIR="${OUTPUT_ROOT}/inference/${OUTPUT_SUBDIR}"
TEMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TEMP_DIR"' EXIT

if [ ! -d "$OOD_DIR" ]; then
    echo "ERROR: $OOD_DIR not found (set VBVR_DATA_ROOT to override)" >&2
    exit 1
fi

echo "=== Step 1: Building metadata.csv from VBVR Out-of-Domain_50 ==="

python - <<PYEOF
import csv
from pathlib import Path

ood_dir = Path("${OOD_DIR}")
out_csv = Path("${TEMP_DIR}/metadata.csv")
n_per_task = int("${NUM_SAMPLES_PER_TASK}")  # 0 = all

rows = []
for task_dir in sorted(ood_dir.iterdir()):
    if not task_dir.is_dir():
        continue
    task = task_dir.name
    samples = sorted(d for d in task_dir.iterdir() if d.is_dir())
    if n_per_task > 0:
        samples = samples[:n_per_task]
    for sample_dir in samples:
        first = sample_dir / "first_frame.png"
        prompt_file = sample_dir / "prompt.txt"
        gt = sample_dir / "ground_truth.mp4"
        if not (first.exists() and prompt_file.exists()):
            continue
        prompt = prompt_file.read_text().strip()
        stem = f"{task}__{sample_dir.name}"
        rows.append({
            "video": stem + ".mp4",
            "input_image": str(first.resolve()),
            "prompt": prompt,
            "task": task,
            "sample_id": sample_dir.name,
            "stem": stem,
        })

with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["video", "input_image", "prompt", "task", "sample_id", "stem"]
    )
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} rows across {len({r['task'] for r in rows})} tasks -> {out_csv}")
PYEOF

echo "=== Step 2: Running inference (NPROC=$NPROC) ==="
mkdir -p "$OUTPUT_DIR"

torchrun --nproc_per_node=$NPROC --master_port=$MASTER_PORT \
    "${REPO_ROOT}/src/inference_wan.py" \
    --test_dir "$TEMP_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --num_frames $NUM_FRAMES --height $HEIGHT --width $WIDTH --fps $FPS \
    --metadata_csv metadata.csv \
    $CHECKPOINT_FLAG

# Persist the metadata so downstream eval can recover task/sample mapping.
cp "$TEMP_DIR/metadata.csv" "$OUTPUT_DIR/metadata.csv"

echo "=== Inference complete ==="
echo "Results: ${OUTPUT_DIR}/videos/  (metadata: ${OUTPUT_DIR}/metadata.csv)"
