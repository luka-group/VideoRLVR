"""Maze-only evaluation: change-mask F1 + binary success rate.

Success = path connects start→end AND no wall violations (0/1 per sample).

Usage:
    python src/eval/evaluate_maze.py \
        --gen_dir output/inference/sft_multitask_EPOCH10 \
        --gt_dir data/diffsynth_multitask_test/maze/videos \
        --output_dir eval_results/maze_eval
"""

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# Add project root for imports
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.rewards.rule_reward import (
    _identify_theme_colors,
    _build_wall_mask,
    _build_corridor_mask,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def load_video_frames(video_path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# Change-mask F1
# ---------------------------------------------------------------------------

CHANGE_THRESHOLD = 30.0


def _detect_changes(frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
    diff = np.linalg.norm(
        frame1.astype(np.float32) - frame2.astype(np.float32), axis=2
    )
    mask = (diff > CHANGE_THRESHOLD).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def compute_f1(gen_frames: List[np.ndarray], gt_frames: List[np.ndarray]) -> Dict:
    gen_first, gen_last = gen_frames[0], gen_frames[-1]
    gt_first, gt_last = gt_frames[0], gt_frames[-1]

    if gen_last.shape[:2] != gt_last.shape[:2]:
        gt_last = cv2.resize(gt_last, (gen_last.shape[1], gen_last.shape[0]))
        gt_first = cv2.resize(gt_first, (gen_first.shape[1], gen_first.shape[0]))

    gen_changed = _detect_changes(gen_first, gen_last) > 0
    gt_changed = _detect_changes(gt_first, gt_last) > 0

    intersection = np.logical_and(gen_changed, gt_changed).sum()
    gen_area = gen_changed.sum()
    gt_area = gt_changed.sum()

    precision = float(intersection / gen_area) if gen_area > 0 else 0.0
    recall = float(intersection / gt_area) if gt_area > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Maze success (binary)
# ---------------------------------------------------------------------------

WALL_VIOLATION_THRESHOLD = 0.05


def _detect_visited(input_bgr: np.ndarray, gen_bgr: np.ndarray,
                    corridor_mask: np.ndarray,
                    change_threshold: float = 30.0) -> np.ndarray:
    diff = gen_bgr.astype(np.float32) - input_bgr.astype(np.float32)
    dist = np.sqrt((diff ** 2).sum(axis=2))
    corridor_dists = dist[corridor_mask > 0]
    if len(corridor_dists) > 0 and corridor_dists.max() > 10.0:
        adaptive_thresh = min(change_threshold, max(10.0, float(np.percentile(corridor_dists, 70))))
    else:
        adaptive_thresh = change_threshold
    changed = (dist > adaptive_thresh).astype(np.uint8) * 255
    visited = cv2.bitwise_and(changed, corridor_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    visited = cv2.morphologyEx(visited, cv2.MORPH_OPEN, kernel)
    visited = cv2.morphologyEx(visited, cv2.MORPH_CLOSE, kernel)
    return visited


def _find_marker(bgr: np.ndarray, color: str) -> Optional[Tuple[int, int]]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if color == "green":
        mask = cv2.inRange(hsv, np.array([25, 10, 30]), np.array([95, 255, 255]))
    else:
        mask = (cv2.inRange(hsv, np.array([0, 10, 30]), np.array([20, 255, 255])) |
                cv2.inRange(hsv, np.array([155, 10, 30]), np.array([180, 255, 255])))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def _check_connectivity(visited_mask: np.ndarray,
                         start: Optional[Tuple[int, int]],
                         end: Optional[Tuple[int, int]],
                         input_bgr: Optional[np.ndarray] = None) -> bool:
    if visited_mask.sum() == 0 or start is None or end is None:
        return False
    # Include start/end marker regions in visited mask so the path only
    # needs to reach near the markers, not paint over them
    combined = visited_mask.copy()
    if input_bgr is not None:
        hsv = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array([25, 10, 30]), np.array([95, 255, 255]))
        red = (cv2.inRange(hsv, np.array([0, 10, 30]), np.array([20, 255, 255])) |
               cv2.inRange(hsv, np.array([155, 10, 30]), np.array([180, 255, 255])))
        combined = combined | green | red
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(combined, dilate_kernel)
    num_labels, label_map = cv2.connectedComponents(dilated)
    if num_labels <= 1:
        return False
    sx, sy = start
    ex, ey = end
    h, w = label_map.shape
    for px, py in [(sx, sy), (ex, ey)]:
        if px < 0 or px >= w or py < 0 or py >= h:
            return False
    start_label = label_map[sy, sx]
    end_label = label_map[ey, ex]
    # If either is on background, search nearby
    radius = 15
    for name, px, py in [("start", sx, sy), ("end", ex, ey)]:
        y1, y2 = max(0, py - radius), min(h, py + radius)
        x1, x2 = max(0, px - radius), min(w, px + radius)
        region = label_map[y1:y2, x1:x2]
        labels_in_region = region[region > 0]
        if name == "start" and (start_label == 0) and len(labels_in_region) > 0:
            start_label = int(np.bincount(labels_in_region).argmax())
        elif name == "end" and (end_label == 0) and len(labels_in_region) > 0:
            end_label = int(np.bincount(labels_in_region).argmax())
    return start_label > 0 and end_label > 0 and start_label == end_label


def _check_wall_preserved(input_bgr: np.ndarray, gen_bgr: np.ndarray,
                           wall_mask: np.ndarray,
                           change_threshold: float = 30.0) -> bool:
    if wall_mask.sum() == 0:
        return True
    diff = gen_bgr.astype(np.float32) - input_bgr.astype(np.float32)
    dist = np.sqrt((diff ** 2).sum(axis=2))
    changed = (dist > change_threshold).astype(np.uint8) * 255
    wall_violations = cv2.bitwise_and(changed, wall_mask)
    violation_ratio = float(wall_violations.sum()) / float(wall_mask.sum() + 1e-8)
    return violation_ratio <= WALL_VIOLATION_THRESHOLD


def compute_maze_success(gen_frames: List[np.ndarray]) -> Dict:
    input_bgr = gen_frames[0]
    gen_bgr = gen_frames[-1]

    theme = _identify_theme_colors(input_bgr)
    wall_mask = _build_wall_mask(input_bgr, theme)
    corridor_mask = _build_corridor_mask(input_bgr, theme)
    visited = _detect_visited(input_bgr, gen_bgr, corridor_mask)

    start = _find_marker(input_bgr, "green")
    end = _find_marker(input_bgr, "red")

    connected = _check_connectivity(visited, start, end, input_bgr)
    wall_preserved = _check_wall_preserved(input_bgr, gen_bgr, wall_mask)

    return {
        "connected": int(connected),
        "wall_preserved": int(wall_preserved),
        "success": int(connected and wall_preserved),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Maze evaluation")
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="Directory containing generated maze videos")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Directory containing GT maze videos")
    parser.add_argument("--output_dir", type=str, default="eval_results/maze")
    parser.add_argument("--num_samples", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    gen_dir = Path(args.gen_dir)
    gt_dir = Path(args.gt_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find generated maze videos — try multiple layouts
    gen_videos = sorted(gen_dir.glob("maze_*.mp4"))
    if not gen_videos:
        gen_videos = sorted((gen_dir / "videos").glob("maze_*.mp4"))
    if not gen_videos:
        gen_videos = sorted((gen_dir / "maze" / "videos").glob("maze_*.mp4"))
    if not gen_videos:
        logger.error(f"No maze videos found under {gen_dir}")
        return

    if args.num_samples:
        gen_videos = gen_videos[:args.num_samples]

    logger.info(f"Found {len(gen_videos)} maze videos in {gen_videos[0].parent}")

    # Find GT videos
    gt_video_dir = gt_dir
    if not list(gt_video_dir.glob("maze_*.mp4")):
        gt_video_dir = gt_dir / "videos"
    if not list(gt_video_dir.glob("maze_*.mp4")):
        gt_video_dir = gt_dir / "maze" / "videos"

    results = []
    for vpath in tqdm(gen_videos, desc="Eval maze"):
        sample_id = vpath.stem
        gt_path = gt_video_dir / f"{sample_id}.mp4"

        if not gt_path.exists():
            logger.warning(f"No GT for {sample_id}")
            continue

        gen_frames = load_video_frames(str(vpath))
        gt_frames = load_video_frames(str(gt_path))

        if not gen_frames or not gt_frames:
            logger.warning(f"Empty video for {sample_id}")
            continue

        f1_metrics = compute_f1(gen_frames, gt_frames)
        success_metrics = compute_maze_success(gen_frames)
        results.append({"sample_id": sample_id, **f1_metrics, **success_metrics})

    if not results:
        logger.error("No results")
        return

    # Write CSV
    csv_path = output_dir / "maze.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Summary
    n = len(results)
    def mean(key):
        vals = [r[key] for r in results if key in r]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n{'='*50}")
    print(f"MAZE — {n} samples")
    print(f"{'='*50}")
    print(f"  Precision:       {mean('precision'):.4f}")
    print(f"  Recall:          {mean('recall'):.4f}")
    print(f"  F1:              {mean('f1'):.4f}")
    print(f"  Connected:       {mean('connected'):.4f}")
    print(f"  Wall preserved:  {mean('wall_preserved'):.4f}")
    print(f"  Success rate:    {mean('success'):.4f}")
    print(f"  Results: {csv_path}")


if __name__ == "__main__":
    main()
