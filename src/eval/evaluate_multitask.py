"""Unified multi-task evaluation for maze, sokoban, and flowfree.

Compares generated videos against GT videos from data/diffsynth_multitask_test/.

Task-aware precision/recall/F1 (CSV columns: precision, recall, f1):
  - Maze:     change-mask P/R/F1 (pixels changed from first→last frame)
  - Sokoban:  action-path P/R/F1 over U/D/L/R sequences derived from detected states
  - FlowFree: per-cell color P/R/F1 on the last frame (endpoint cells excluded)

Additional Sokoban metrics (frame-by-frame process evaluation):
  - process_validity: fraction of valid state transitions
  - teleport_count: player jumps >1 cell
  - phantom_box_count: boxes appear/disappear without valid push

Usage:
    python src/eval/evaluate_multitask.py \
        --gen_dir output/inference/sft_multitask_EPOCH10 \
        --gt_dir data/diffsynth_multitask_test \
        --sokoban_metadata_dir data/sokoban_test/metadata \
        --output_dir eval_results/sft_multitask_EPOCH10
"""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import sys

import cv2
import numpy as np
from tqdm import tqdm

# Add project root to path for imports
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.rewards.rule_reward import (
    _identify_theme_colors,
    _build_wall_mask,
    _build_corridor_mask,
)
from src.eval.evaluate_flowfree import (
    compute_flowfree_success,
    compute_cell_f1,
    _detect_grid_size,
    _detect_endpoints,
)
from src.eval.evaluate_sokoban import (
    compute_action_path_f1,
    detect_state_sequence,
    _states_to_actions,
)

logger = logging.getLogger(__name__)

Pos = Tuple[int, int]
State = Tuple[Optional[Pos], FrozenSet[Pos]]


# ---------------------------------------------------------------------------
# Final-frame metrics (all tasks): change-mask precision / recall / F1
# ---------------------------------------------------------------------------

CHANGE_THRESHOLD = 30.0

def _detect_changes(frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
    """Detect changed pixels between two BGR frames.

    Returns binary mask (H, W) where 1 = pixel changed.
    """
    diff = np.linalg.norm(
        frame1.astype(np.float32) - frame2.astype(np.float32), axis=2
    )
    mask = (diff > CHANGE_THRESHOLD).astype(np.uint8)
    # Morphology to clean noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def compute_final_frame_metrics(gen_frames: List[np.ndarray], gt_frames: List[np.ndarray]) -> Dict:
    """Compare generated vs GT using change-mask precision/recall/F1.

    Detects which pixels changed from first→last frame in both videos,
    then computes overlap metrics between the two change masks.
    """
    gen_first, gen_last = gen_frames[0], gen_frames[-1]
    gt_first, gt_last = gt_frames[0], gt_frames[-1]

    # Resize if needed
    if gen_last.shape[:2] != gt_last.shape[:2]:
        gt_last = cv2.resize(gt_last, (gen_last.shape[1], gen_last.shape[0]))
        gt_first = cv2.resize(gt_first, (gen_first.shape[1], gen_first.shape[0]))

    gen_changed = _detect_changes(gen_first, gen_last)
    gt_changed = _detect_changes(gt_first, gt_last)

    gen_bool = gen_changed > 0
    gt_bool = gt_changed > 0

    intersection = np.logical_and(gen_bool, gt_bool).sum()
    gen_area = gen_bool.sum()
    gt_area = gt_bool.sum()

    precision = float(intersection / gen_area) if gen_area > 0 else 0.0
    recall = float(intersection / gt_area) if gt_area > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Maze success evaluation (binary: path connects start→end AND no wall violation)
# ---------------------------------------------------------------------------

WALL_VIOLATION_THRESHOLD = 0.05  # max fraction of wall pixels that may change


def _detect_visited(input_bgr: np.ndarray, gen_bgr: np.ndarray,
                    corridor_mask: np.ndarray,
                    change_threshold: float = 30.0) -> np.ndarray:
    """Detect visited corridor cells by color change (mirrors MazeRuleReward._detect_visited)."""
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
    """Find start (green) or end (red) marker centroid via HSV."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if color == "green":
        mask = cv2.inRange(hsv, np.array([25, 10, 30]), np.array([95, 255, 255]))
    else:  # red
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
    """Return True if start and end are in the same connected component of visited_mask."""
    if visited_mask.sum() == 0 or start is None or end is None:
        return False
    # Include start/end marker regions so path only needs to reach near markers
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
    # Sample label in a small region around the position
    for pos_x, pos_y in [(sx, sy), (ex, ey)]:
        if pos_x < 0 or pos_x >= w or pos_y < 0 or pos_y >= h:
            return False
    start_label = label_map[sy, sx]
    end_label = label_map[ey, ex]
    if start_label == 0 or end_label == 0:
        # Try nearby pixels
        radius = 15
        for lbl_name, px, py in [("start", sx, sy), ("end", ex, ey)]:
            y1, y2 = max(0, py - radius), min(h, py + radius)
            x1, x2 = max(0, px - radius), min(w, px + radius)
            region = label_map[y1:y2, x1:x2]
            labels_in_region = region[region > 0]
            if lbl_name == "start" and len(labels_in_region) > 0:
                start_label = int(np.bincount(labels_in_region).argmax())
            elif lbl_name == "end" and len(labels_in_region) > 0:
                end_label = int(np.bincount(labels_in_region).argmax())
    return start_label > 0 and end_label > 0 and start_label == end_label


def _check_wall_violation(input_bgr: np.ndarray, gen_bgr: np.ndarray,
                           wall_mask: np.ndarray,
                           change_threshold: float = 30.0) -> bool:
    """Return True if wall is preserved (violation ratio <= threshold)."""
    if wall_mask.sum() == 0:
        return True
    diff = gen_bgr.astype(np.float32) - input_bgr.astype(np.float32)
    dist = np.sqrt((diff ** 2).sum(axis=2))
    changed = (dist > change_threshold).astype(np.uint8) * 255
    wall_violations = cv2.bitwise_and(changed, wall_mask)
    violation_ratio = float(wall_violations.sum()) / float(wall_mask.sum() + 1e-8)
    return violation_ratio <= WALL_VIOLATION_THRESHOLD


def compute_maze_success(gen_frames: List[np.ndarray]) -> Dict:
    """Binary maze success: path connects start→end AND no wall violation.

    Only needs generated video (first frame = input image, last frame = output).
    Returns dict with 'success' (0 or 1), 'connected' (0/1), 'wall_preserved' (0/1).
    """
    input_bgr = gen_frames[0]
    gen_bgr = gen_frames[-1]

    theme = _identify_theme_colors(input_bgr)
    wall_mask = _build_wall_mask(input_bgr, theme)
    corridor_mask = _build_corridor_mask(input_bgr, theme)
    visited = _detect_visited(input_bgr, gen_bgr, corridor_mask)

    start = _find_marker(input_bgr, "green")
    end = _find_marker(input_bgr, "red")

    connected = _check_connectivity(visited, start, end, input_bgr)
    wall_preserved = _check_wall_violation(input_bgr, gen_bgr, wall_mask)

    return {
        "connected": int(connected),
        "wall_preserved": int(wall_preserved),
        "success": int(connected and wall_preserved),
    }


# ---------------------------------------------------------------------------
# Sokoban process evaluation
# ---------------------------------------------------------------------------

class SokobanDetector:
    """Detect player and box positions from video frames using color matching."""

    def __init__(self, grid: List[str], grid_rows: int, grid_cols: int,
                 frame_height: int, frame_width: int, floor_threshold: float = 25.0):
        self.grid = grid
        self.rows = grid_rows
        self.cols = grid_cols
        self.cell_h = frame_height / grid_rows
        self.cell_w = frame_width / grid_cols
        self.floor_threshold = floor_threshold
        self.floor_ref = None
        self.player_ref = None
        self.box_ref = None
        self.non_wall_cells = [
            (r, c) for r in range(grid_rows) for c in range(grid_cols)
            if grid[r][c] != "#"
        ]

    def _cell_mean_color(self, frame: np.ndarray, r: int, c: int) -> np.ndarray:
        y1 = int(r * self.cell_h + self.cell_h * 0.2)
        y2 = int((r + 1) * self.cell_h - self.cell_h * 0.2)
        x1 = int(c * self.cell_w + self.cell_w * 0.2)
        x2 = int((c + 1) * self.cell_w - self.cell_w * 0.2)
        return frame[y1:y2, x1:x2].mean(axis=(0, 1))

    def calibrate(self, first_frame: np.ndarray, player_start: Pos,
                  boxes_start: List[Pos], targets: List[Pos]):
        target_set = set(targets)
        box_set = set(boxes_start)
        floor_cells = [
            (r, c) for r, c in self.non_wall_cells
            if (r, c) != player_start and (r, c) not in box_set and (r, c) not in target_set
        ]
        if floor_cells:
            self.floor_ref = np.mean(
                [self._cell_mean_color(first_frame, r, c) for r, c in floor_cells[:10]], axis=0)
        else:
            self.floor_ref = np.array([166, 184, 196], dtype=float)
        self.player_ref = self._cell_mean_color(first_frame, *player_start)
        if boxes_start:
            self.box_ref = np.mean(
                [self._cell_mean_color(first_frame, *b) for b in boxes_start], axis=0)
        else:
            self.box_ref = np.array([36, 105, 162], dtype=float)

    def detect_state(self, frame: np.ndarray) -> State:
        player_pos = None
        box_positions: Set[Pos] = set()
        best_player_score = float("inf")

        for r, c in self.non_wall_cells:
            cell_mean = self._cell_mean_color(frame, r, c)
            floor_dist = np.linalg.norm(cell_mean - self.floor_ref)
            player_dist = np.linalg.norm(cell_mean - self.player_ref)
            box_dist = np.linalg.norm(cell_mean - self.box_ref)

            if floor_dist < self.floor_threshold:
                continue
            if player_dist <= box_dist:
                if player_dist < best_player_score:
                    if player_pos is not None:
                        box_positions.add(player_pos)
                    player_pos = (r, c)
                    best_player_score = player_dist
                else:
                    box_positions.add((r, c))
            else:
                box_positions.add((r, c))

        return player_pos, frozenset(box_positions)


def validate_transition(prev_state: State, curr_state: State, grid: List[str]) -> Dict:
    prev_player, prev_boxes = prev_state
    curr_player, curr_boxes = curr_state
    result = {"valid": True, "teleport": False, "phantom_box": False, "invalid_push": False}

    if prev_player is None or curr_player is None:
        result["valid"] = False
        return result

    player_dist = abs(curr_player[0] - prev_player[0]) + abs(curr_player[1] - prev_player[1])
    if player_dist > 1:
        result["teleport"] = True
        result["valid"] = False

    removed = prev_boxes - curr_boxes
    added = curr_boxes - prev_boxes

    if len(removed) == 0 and len(added) == 0:
        pass
    elif len(removed) == 1 and len(added) == 1:
        old_box = next(iter(removed))
        new_box = next(iter(added))
        box_move_dist = abs(new_box[0] - old_box[0]) + abs(new_box[1] - old_box[1])
        if box_move_dist != 1:
            result["phantom_box"] = True
            result["valid"] = False
        else:
            push_dir = (new_box[0] - old_box[0], new_box[1] - old_box[1])
            player_dir = (curr_player[0] - prev_player[0], curr_player[1] - prev_player[1])
            if push_dir != player_dir or curr_player != old_box:
                result["invalid_push"] = True
                result["valid"] = False
            if grid[new_box[0]][new_box[1]] == "#":
                result["invalid_push"] = True
                result["valid"] = False
    else:
        result["phantom_box"] = True
        result["valid"] = False

    return result


def evaluate_sokoban_process(gen_frames: List[np.ndarray], metadata: Dict,
                             sample_interval: int = 2) -> Dict:
    """Frame-by-frame Sokoban process evaluation."""
    grid = metadata["grid"]
    rows, cols = metadata["grid_rows"], metadata["grid_cols"]
    targets = frozenset(tuple(t) for t in metadata["targets"])
    H, W = gen_frames[0].shape[:2]

    detector = SokobanDetector(grid, rows, cols, H, W)
    player_start = tuple(metadata["player_start"])
    boxes_start = [tuple(b) for b in metadata["boxes_start"]]
    target_list = [tuple(t) for t in metadata["targets"]]
    detector.calibrate(gen_frames[0], player_start, boxes_start, target_list)

    # Detect states at sampled frames
    raw_states = []
    for fi in range(0, len(gen_frames), sample_interval):
        state = detector.detect_state(gen_frames[fi])
        raw_states.append((fi, state))

    # Deduplicate consecutive identical states
    unique_states = [raw_states[0]]
    for fi, state in raw_states[1:]:
        if state != unique_states[-1][1]:
            unique_states.append((fi, state))

    num_transitions = len(unique_states) - 1
    valid_count = 0
    teleport_count = 0
    phantom_box_count = 0
    invalid_push_count = 0

    for i in range(num_transitions):
        result = validate_transition(unique_states[i][1], unique_states[i + 1][1], grid)
        if result["valid"]:
            valid_count += 1
        if result["teleport"]:
            teleport_count += 1
        if result["phantom_box"]:
            phantom_box_count += 1
        if result["invalid_push"]:
            invalid_push_count += 1

    last_player, last_boxes = unique_states[-1][1]
    final_correct = 1 if last_boxes == targets else 0
    boxes_on_target = len(last_boxes & targets)

    process_validity = valid_count / num_transitions if num_transitions > 0 else 1.0
    success = int(final_correct == 1 and process_validity >= 0.5)

    return {
        "success": success,
        "final_correct": final_correct,
        "boxes_on_target": boxes_on_target,
        "total_targets": len(targets),
        "boxes_on_target_ratio": boxes_on_target / len(targets) if targets else 0.0,
        "process_validity": process_validity,
        "num_states": len(unique_states),
        "num_transitions": num_transitions,
        "valid_transitions": valid_count,
        "teleport_count": teleport_count,
        "phantom_box_count": phantom_box_count,
        "invalid_push_count": invalid_push_count,
        "gt_num_moves": metadata.get("num_moves", -1),
    }


# ---------------------------------------------------------------------------
# Video I/O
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
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Multi-task evaluation")
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="Generated video dir (with videos/ subfolder)")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="GT test data dir (e.g. data/diffsynth_multitask_test)")
    parser.add_argument("--sokoban_metadata_dir", type=str, default="data/sokoban_test/metadata",
                        help="Dir with Sokoban per-sample JSON metadata")
    parser.add_argument("--output_dir", type=str, default="eval_results",
                        help="Output directory for result CSVs")
    parser.add_argument("--tasks", type=str, nargs="+", default=["maze", "sokoban", "flowfree"],
                        help="Tasks to evaluate")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--sample_interval", type=int, default=1,
                        help="Sokoban: evaluate every N-th frame (default=1)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    gen_dir = Path(args.gen_dir)
    gt_dir = Path(args.gt_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_dir = gen_dir / "videos"

    for task in args.tasks:
        logger.info(f"\n{'='*60}\nEvaluating: {task}\n{'='*60}")

        # Find generated videos for this task: prefer nested videos/<task>/, fall back to flat videos/
        nested_dir = video_dir / task
        if nested_dir.is_dir():
            gen_videos = sorted(nested_dir.glob(f"{task}_*.mp4"))
        else:
            gen_videos = sorted(video_dir.glob(f"{task}_*.mp4"))
        if args.num_samples:
            gen_videos = gen_videos[:args.num_samples]

        if not gen_videos:
            logger.warning(f"No generated videos found for {task}, skipping")
            continue

        # GT video directory
        gt_video_dir = gt_dir / task / "videos"
        if not gt_video_dir.exists():
            logger.warning(f"GT video dir not found: {gt_video_dir}, skipping")
            continue

        # Sokoban metadata
        sokoban_meta_dir = Path(args.sokoban_metadata_dir) if task == "sokoban" else None

        results = []
        for vpath in tqdm(gen_videos, desc=f"Eval {task}"):
            sample_id = vpath.stem
            gt_path = gt_video_dir / f"{sample_id}.mp4"

            if not gt_path.exists():
                logger.warning(f"No GT video for {sample_id}")
                continue

            gen_frames = load_video_frames(str(vpath))
            gt_frames = load_video_frames(str(gt_path))

            if not gen_frames or not gt_frames:
                logger.warning(f"Empty video for {sample_id}")
                continue

            row = {"sample_id": sample_id}

            if task == "maze":
                # Task-aware P/R/F1: change-mask (matches evaluate_maze.compute_f1)
                row.update(compute_final_frame_metrics(gen_frames, gt_frames))
                try:
                    maze_metrics = compute_maze_success(gen_frames)
                    row.update(maze_metrics)
                except Exception as e:
                    logger.warning(f"Maze success eval failed for {sample_id}: {e}")

            elif task == "sokoban":
                # Task-aware P/R/F1: action-path (compute_action_path_f1)
                metadata = None
                if sokoban_meta_dir:
                    meta_path = sokoban_meta_dir / f"{sample_id}.json"
                    if meta_path.exists():
                        with open(meta_path) as f:
                            metadata = json.load(f)
                if metadata is not None:
                    try:
                        gen_states = detect_state_sequence(
                            gen_frames, metadata, args.sample_interval)
                        gt_states = detect_state_sequence(
                            gt_frames, metadata, args.sample_interval)
                        ap = compute_action_path_f1(
                            _states_to_actions(gen_states),
                            _states_to_actions(gt_states),
                        )
                        row["precision"] = ap["action_precision"]
                        row["recall"] = ap["action_recall"]
                        row["f1"] = ap["action_f1"]
                        row["gen_action_len"] = ap["gen_action_len"]
                        row["gt_action_len"] = ap["gt_action_len"]
                    except Exception as e:
                        logger.warning(f"Sokoban action-path F1 failed for {sample_id}: {e}")
                        row.update(compute_final_frame_metrics(gen_frames, gt_frames))
                    try:
                        proc_metrics = evaluate_sokoban_process(
                            gen_frames, metadata, args.sample_interval)
                        row.update(proc_metrics)
                    except Exception as e:
                        logger.warning(f"Sokoban process eval failed for {sample_id}: {e}")
                else:
                    row.update(compute_final_frame_metrics(gen_frames, gt_frames))

            elif task == "flowfree":
                # Task-aware P/R/F1: per-cell color (compute_cell_f1)
                try:
                    grid_size = _detect_grid_size(gen_frames[0])
                    endpoints = _detect_endpoints(gen_frames[0], grid_size)
                    cf = compute_cell_f1(gen_frames[-1], gt_frames[-1], grid_size, endpoints)
                    row["precision"] = cf["cell_precision"]
                    row["recall"] = cf["cell_recall"]
                    row["f1"] = cf["cell_f1"]
                    row["gen_filled_cells"] = cf["gen_filled_cells"]
                    row["gt_filled_cells"] = cf["gt_filled_cells"]
                except Exception as e:
                    logger.warning(f"FlowFree cell F1 failed for {sample_id}: {e}")
                    row.update(compute_final_frame_metrics(gen_frames, gt_frames))
                try:
                    ff_success = compute_flowfree_success(gen_frames, gt_frames)
                    row.update(ff_success)
                except Exception as e:
                    logger.warning(f"FlowFree success eval failed for {sample_id}: {e}")

            else:
                row.update(compute_final_frame_metrics(gen_frames, gt_frames))

            results.append(row)

        if not results:
            logger.warning(f"No results for {task}")
            continue

        # Write per-sample CSV
        csv_path = output_dir / f"{task}.csv"
        fieldnames = list(results[0].keys())
        seen = set(fieldnames)
        for r in results[1:]:
            for k in r.keys():
                if k not in seen:
                    fieldnames.append(k)
                    seen.add(k)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

        # Print summary
        n = len(results)
        def mean(key):
            vals = [r[key] for r in results if key in r]
            return sum(vals) / len(vals) if vals else 0.0

        print(f"\n{'='*60}")
        print(f"{task.upper()} — {n} samples")
        print(f"{'='*60}")
        print(f"  Precision:               {mean('precision'):.4f}")
        print(f"  Recall:                  {mean('recall'):.4f}")
        print(f"  F1:                      {mean('f1'):.4f}")

        if task == "maze" and "success" in results[0]:
            print(f"  --- Maze Success ---")
            print(f"  Connected:               {mean('connected'):.4f}")
            print(f"  Wall preserved:          {mean('wall_preserved'):.4f}")
            print(f"  Success rate:            {mean('success'):.4f}")

        if task == "sokoban" and "process_validity" in results[0]:
            print(f"  --- Sokoban ---")
            print(f"  Success rate:            {mean('success'):.4f}")
            print(f"  Final correct:           {mean('final_correct'):.4f}")
            print(f"  Boxes on target ratio:   {mean('boxes_on_target_ratio'):.4f}")
            print(f"  Process validity:        {mean('process_validity'):.4f}")
            print(f"  Avg states detected:     {mean('num_states'):.1f} (GT avg moves: {mean('gt_num_moves'):.1f})")
            print(f"  Avg teleportations:      {mean('teleport_count'):.2f}")
            print(f"  Avg phantom boxes:       {mean('phantom_box_count'):.2f}")
            print(f"  Avg invalid pushes:      {mean('invalid_push_count'):.2f}")

        if task == "flowfree" and "success" in results[0]:
            print(f"  --- FlowFree ---")
            print(f"  Success rate:            {mean('success'):.4f}")
            print(f"  Path validity:           {mean('path_validity'):.4f}")
            print(f"  Endpoint preservation:   {mean('endpoint_preservation'):.4f}")
            print(f"  Color connectivity:      {mean('color_connectivity'):.4f}")
            print(f"  Fill rate:               {mean('fill_rate'):.4f}")
            print(f"  Avg valid/total paths:   {mean('num_valid_paths'):.1f}/{mean('num_color_groups'):.1f}")
            print(f"  Cell accuracy (vs GT):   {mean('cell_accuracy'):.4f}")

        print(f"  Results: {csv_path}")

    print(f"\n{'='*60}")
    print(f"All results saved to: {output_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
