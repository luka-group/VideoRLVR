#!/bin/bash
# Run upstream VBVR-EvalKit on a VBVR-OOD inference output dir.
#
# Inference produces videos as <INFERENCE_DIR>/videos/<task>__<idx>.mp4.
# VBVR-EvalKit expects <root>/<split>/<task>/<idx>.mp4, so this script symlinks
# our outputs into that layout, then invokes VBVR-EvalKit/evaluate.py.
#
# Requires the upstream VBVR-EvalKit checkout. Set VBVR_EVAL_KIT to its path,
# or accept the default ${REPO_ROOT}/../VBVR-EvalKit. Get it from:
#   git clone <upstream-VBVR-EvalKit-repo>
#
# Usage:
#   bash scripts/eval_vbvr_ood.sh <INFERENCE_DIR> [SPLIT] [NAME]
#
# Args:
#   INFERENCE_DIR  Required. Directory containing videos/<task>__<idx>.mp4
#   SPLIT          Default Out-of-Domain_50.
#   NAME           Default = basename(INFERENCE_DIR)_<SPLIT>
set -euo pipefail
source "$(dirname "$0")/_env.sh"

: "${VBVR_DATA_ROOT:=${DATA_ROOT}/VBVR-Bench}"
: "${VBVR_EVAL_KIT:=${REPO_ROOT}/../VBVR-EvalKit}"

INFERENCE_DIR="${1:?usage: $0 <INFERENCE_DIR> [SPLIT] [NAME]}"
SPLIT="${2:-Out-of-Domain_50}"
NAME="${3:-$(basename "$INFERENCE_DIR")_${SPLIT}}"

INFERENCE_DIR="$(cd "$INFERENCE_DIR" && pwd)"
LAYOUT_DIR="$INFERENCE_DIR/_eval_layout"
OUTPUT_PATH="$INFERENCE_DIR/eval_results"

if [ ! -d "$VBVR_EVAL_KIT" ]; then
    echo "ERROR: VBVR-EvalKit not found at $VBVR_EVAL_KIT (set VBVR_EVAL_KIT to override)" >&2
    exit 1
fi
if [ ! -d "$INFERENCE_DIR/videos" ]; then
    echo "ERROR: $INFERENCE_DIR/videos not found" >&2
    exit 1
fi

echo "=== Step 1: Symlinking videos into VBVR layout ($SPLIT) ==="
rm -rf "$LAYOUT_DIR"
python - <<PYEOF
from pathlib import Path
src = Path("$INFERENCE_DIR/videos")
root = Path("$LAYOUT_DIR/$SPLIT")
root.mkdir(parents=True, exist_ok=True)
n = 0
for mp4 in sorted(src.glob("*.mp4")):
    stem = mp4.stem
    if "__" not in stem:
        continue
    task, idx = stem.rsplit("__", 1)
    d = root / task
    d.mkdir(exist_ok=True)
    dst = d / f"{idx}.mp4"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(mp4.resolve())
    n += 1
print(f"Linked {n} videos under {root}")
PYEOF

echo "=== Step 2: Running VBVR-EvalKit evaluate.py ==="
cd "$VBVR_EVAL_KIT"
python -u evaluate.py \
    --videos_path "$LAYOUT_DIR" \
    --gt_path "$VBVR_DATA_ROOT" \
    --output_path "$OUTPUT_PATH" \
    --split "$SPLIT" \
    --name "$NAME"

echo "=== Eval complete ==="
echo "Results: $OUTPUT_PATH/"
