"""Sokoban evaluation: change-mask F1 + frame-by-frame process validity + success rate.

Success = all boxes on target positions in the final frame (0/1 per sample).
Process validity = fraction of state transitions that follow Sokoban rules.

Requires per-sample JSON metadata (grid layout, player/box/target positions).

Usage:
    python src/eval/evaluate_sokoban.py \
        --gen_dir output/inference/sft_multitask_EPOCH10 \
        --gt_dir data/diffsynth_multitask_test/sokoban/videos \
        --metadata_dir data/sokoban_test/metadata \
        --output_dir eval_results/sokoban_eval
"""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)

Pos = Tuple[int, int]
State = Tuple[Optional[Pos], FrozenSet[Pos]]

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
# Sokoban state detection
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


# ---------------------------------------------------------------------------
# Transition validation
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Action-path P/R/F1 (position-aligned per-step)
# ---------------------------------------------------------------------------

def _states_to_actions(states: List[State]) -> List[str]:
    """Derive a U/D/L/R/'-' action sequence from consecutive player positions."""
    actions: List[str] = []
    for prev, curr in zip(states[:-1], states[1:]):
        prev_p, _ = prev
        curr_p, _ = curr
        if prev_p is None or curr_p is None:
            actions.append("-")
            continue
        dr = curr_p[0] - prev_p[0]
        dc = curr_p[1] - prev_p[1]
        if (dr, dc) == (-1, 0):
            actions.append("U")
        elif (dr, dc) == (1, 0):
            actions.append("D")
        elif (dr, dc) == (0, -1):
            actions.append("L")
        elif (dr, dc) == (0, 1):
            actions.append("R")
        else:
            actions.append("-")
    return actions


def compute_action_path_f1(gen_actions: List[str], gt_actions: List[str]) -> Dict:
    """Position-aligned per-step P/R/F1 over action sequences.

    TP at index i requires both sides to have a real (non '-') action and they match.
    Precision is over the count of real gen actions; recall over real gt actions.
    """
    L = max(len(gen_actions), len(gt_actions))
    tp = 0
    for i in range(L):
        g = gen_actions[i] if i < len(gen_actions) else "-"
        t = gt_actions[i] if i < len(gt_actions) else "-"
        if g == t and g != "-":
            tp += 1
    n_gen = sum(1 for a in gen_actions if a != "-")
    n_gt = sum(1 for a in gt_actions if a != "-")
    precision = tp / n_gen if n_gen > 0 else 0.0
    recall = tp / n_gt if n_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "action_precision": precision,
        "action_recall": recall,
        "action_f1": f1,
        "gen_action_len": n_gen,
        "gt_action_len": n_gt,
    }


def detect_state_sequence(frames: List[np.ndarray], metadata: Dict,
                          sample_interval: int = 1) -> List[State]:
    """Run SokobanDetector over sampled frames and return deduplicated states."""
    grid = metadata["grid"]
    rows, cols = metadata["grid_rows"], metadata["grid_cols"]
    H, W = frames[0].shape[:2]
    detector = SokobanDetector(grid, rows, cols, H, W)
    detector.calibrate(
        frames[0],
        tuple(metadata["player_start"]),
        [tuple(b) for b in metadata["boxes_start"]],
        [tuple(t) for t in metadata["targets"]],
    )
    raw = [detector.detect_state(frames[i]) for i in range(0, len(frames), sample_interval)]
    unique = [raw[0]]
    for s in raw[1:]:
        if s != unique[-1]:
            unique.append(s)
    return unique


# ---------------------------------------------------------------------------
# Sokoban success (per-video)
# ---------------------------------------------------------------------------

def compute_sokoban_success(gen_frames: List[np.ndarray], metadata: Dict,
                            sample_interval: int = 2,
                            gt_frames: Optional[List[np.ndarray]] = None) -> Dict:
    """Evaluate a generated Sokoban video against metadata.

    Returns dict with success, process_validity, and detailed metrics.
    """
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
    total_targets = len(targets)
    process_validity = valid_count / num_transitions if num_transitions > 0 else 1.0

    # Success = all boxes on targets AND process is mostly valid
    success = int(final_correct == 1 and process_validity >= 0.5)

    gen_states = [s for _, s in unique_states]
    gen_actions = _states_to_actions(gen_states)
    if gt_frames is not None:
        gt_states = detect_state_sequence(gt_frames, metadata, sample_interval)
        gt_actions = _states_to_actions(gt_states)
        action_metrics = compute_action_path_f1(gen_actions, gt_actions)
    else:
        action_metrics = {
            "action_precision": -1.0,
            "action_recall": -1.0,
            "action_f1": -1.0,
            "gen_action_len": len([a for a in gen_actions if a != "-"]),
            "gt_action_len": -1,
        }

    return {
        "success": success,
        "final_correct": final_correct,
        "boxes_on_target": boxes_on_target,
        "total_targets": total_targets,
        "boxes_on_target_ratio": boxes_on_target / total_targets if total_targets > 0 else 0.0,
        "process_validity": process_validity,
        "num_states": len(unique_states),
        "num_transitions": num_transitions,
        "valid_transitions": valid_count,
        "teleport_count": teleport_count,
        "phantom_box_count": phantom_box_count,
        "invalid_push_count": invalid_push_count,
        "gt_num_moves": metadata.get("num_moves", -1),
        **action_metrics,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Sokoban evaluation")
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="Directory containing generated sokoban videos")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Directory containing GT sokoban videos")
    parser.add_argument("--metadata_dir", type=str, default="data/sokoban_test/metadata",
                        help="Directory with per-sample JSON metadata")
    parser.add_argument("--output_dir", type=str, default="eval_results/sokoban")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--sample_interval", type=int, default=1,
                        help="Evaluate every N-th frame for process validity (default=1)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    gen_dir = Path(args.gen_dir)
    gt_dir = Path(args.gt_dir)
    metadata_dir = Path(args.metadata_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find generated sokoban videos — try multiple layouts
    gen_videos = sorted(gen_dir.glob("sokoban_*.mp4"))
    if not gen_videos:
        gen_videos = sorted((gen_dir / "videos").glob("sokoban_*.mp4"))
    if not gen_videos:
        gen_videos = sorted((gen_dir / "sokoban" / "videos").glob("sokoban_*.mp4"))
    if not gen_videos:
        logger.error(f"No sokoban videos found under {gen_dir}")
        return

    if args.num_samples:
        gen_videos = gen_videos[:args.num_samples]

    logger.info(f"Found {len(gen_videos)} sokoban videos in {gen_videos[0].parent}")

    # Find GT videos
    gt_video_dir = gt_dir
    if not list(gt_video_dir.glob("sokoban_*.mp4")):
        gt_video_dir = gt_dir / "videos"
    if not list(gt_video_dir.glob("sokoban_*.mp4")):
        gt_video_dir = gt_dir / "sokoban" / "videos"

    results = []
    detection_failures = 0

    for vpath in tqdm(gen_videos, desc="Eval sokoban"):
        sample_id = vpath.stem
        gt_path = gt_video_dir / f"{sample_id}.mp4"

        if not gt_path.exists():
            logger.warning(f"No GT for {sample_id}")
            continue

        meta_path = metadata_dir / f"{sample_id}.json"
        if not meta_path.exists():
            logger.warning(f"No metadata for {sample_id}, skipping")
            continue

        gen_frames = load_video_frames(str(vpath))
        gt_frames = load_video_frames(str(gt_path))

        if not gen_frames or not gt_frames:
            logger.warning(f"Empty video for {sample_id}")
            continue

        with open(meta_path) as f:
            metadata = json.load(f)

        try:
            success_metrics = compute_sokoban_success(
                gen_frames, metadata, args.sample_interval, gt_frames=gt_frames
            )
        except Exception as e:
            logger.warning(f"Success eval failed for {sample_id}: {e}")
            detection_failures += 1
            continue

        results.append({"sample_id": sample_id, **success_metrics})

    if not results:
        logger.error("No results")
        return

    # Write CSV
    csv_path = output_dir / "sokoban.csv"
    fieldnames = list(results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Summary
    n = len(results)
    def mean(key):
        vals = [r[key] for r in results if key in r]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n{'='*60}")
    print(f"SOKOBAN — {n} samples")
    print(f"{'='*60}")
    print(f"  Action Precision:        {mean('action_precision'):.4f}")
    print(f"  Action Recall:           {mean('action_recall'):.4f}")
    print(f"  Action F1:               {mean('action_f1'):.4f}")
    print(f"  --- Success ---")
    print(f"  Success rate:            {mean('success'):.4f}")
    print(f"  Final correct:           {mean('final_correct'):.4f}")
    print(f"  Boxes on target ratio:   {mean('boxes_on_target_ratio'):.4f}")
    print(f"  --- Process ---")
    print(f"  Process validity:        {mean('process_validity'):.4f}")
    print(f"  Avg states detected:     {mean('num_states'):.1f} (GT avg: {mean('gt_num_moves'):.1f} moves)")
    print(f"  Avg teleportations:      {mean('teleport_count'):.2f}")
    print(f"  Avg phantom boxes:       {mean('phantom_box_count'):.2f}")
    print(f"  Avg invalid pushes:      {mean('invalid_push_count'):.2f}")
    if detection_failures:
        print(f"  Detection failures:      {detection_failures}")
    print(f"  Results: {csv_path}")


if __name__ == "__main__":
    main()
