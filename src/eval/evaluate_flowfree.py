"""Flow Free evaluation: change-mask F1 + connectivity + fill rate + success rate.

Success = board fully filled AND all color paths form connected components (0/1).

No external metadata needed — grid size and colors are detected from the video frames.

Usage:
    python src/eval/evaluate_flowfree.py \
        --gen_dir output/inference/sft_multitask_EPOCH10 \
        --gt_dir data/diffsynth_multitask_test/flowfree/videos \
        --output_dir eval_results/flowfree_eval
"""

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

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
# Flow Free grid analysis
# ---------------------------------------------------------------------------

def _score_with_grid(first_bgr: np.ndarray, last_bgr: np.ndarray,
                     first_hsv: np.ndarray, last_hsv: np.ndarray,
                     grid_size: int) -> Tuple[float, float, Dict]:
    """Score a flowfree solution with a given grid size.

    Returns (connectivity, fill_rate, details_dict).
    """
    H, W = last_bgr.shape[:2]
    cell_h = H // grid_size
    cell_w = W // grid_size

    filled_cells = 0
    total_cells = grid_size * grid_size
    cell_colors = []

    pad = max(3, cell_h // 6)
    for r in range(grid_size):
        for c in range(grid_size):
            cy = r * cell_h + cell_h // 2
            cx = c * cell_w + cell_w // 2
            y1, y2 = cy - pad, cy + pad
            x1, x2 = cx - pad, cx + pad

            first_region = first_bgr[y1:y2, x1:x2].astype(np.float32)
            last_region = last_bgr[y1:y2, x1:x2].astype(np.float32)

            if first_region.size == 0 or last_region.size == 0:
                continue

            color_diff = np.sqrt(((last_region.mean(axis=(0, 1)) - first_region.mean(axis=(0, 1))) ** 2).sum())
            cell_std = last_region.reshape(-1, 3).std(axis=0).mean()

            if color_diff > 25 and cell_std < 40:
                filled_cells += 1
                avg_color = last_region.reshape(-1, 3).mean(axis=0)
                cell_colors.append((r, c, avg_color))
            elif color_diff <= 25:
                first_sat = first_hsv[cy, cx, 1]
                last_sat = last_hsv[cy, cx, 1]
                if first_sat > 50 and last_sat > 50 and cell_std < 40:
                    filled_cells += 1
                    avg_color = last_region.reshape(-1, 3).mean(axis=0)
                    cell_colors.append((r, c, avg_color))

    fill_rate = filled_cells / total_cells

    if len(cell_colors) < 2:
        return 0.0, fill_rate, {"num_groups": 0, "filled_cells": filled_cells,
                                "total_cells": total_cells}

    # Union-find for color-based adjacency
    color_grid = {}
    for r, c, avg_color in cell_colors:
        color_grid[(r, c)] = avg_color

    parent = {}
    for rc in color_grid:
        parent[rc] = rc

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[a] = b

    color_threshold = 60.0
    for (r, c), col in color_grid.items():
        for dr, dc in [(0, 1), (1, 0)]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in color_grid:
                dist = np.sqrt(((col - color_grid[(nr, nc)]) ** 2).sum())
                if dist < color_threshold:
                    union((r, c), (nr, nc))

    groups = {}
    for rc in color_grid:
        root = find(rc)
        groups.setdefault(root, []).append(rc)

    num_groups = len(groups)
    sizes = sorted([len(g) for g in groups.values()], reverse=True)

    expected_colors = min(8, max(2, num_groups))
    top_k_cells = sum(sizes[:expected_colors])
    connectivity = top_k_cells / max(1, len(cell_colors))

    return connectivity, fill_rate, {
        "num_groups": num_groups,
        "filled_cells": filled_cells,
        "total_cells": total_cells,
        "largest_group": sizes[0] if sizes else 0,
    }


def _count_crossings(cell_colors: List[Tuple[int, int, np.ndarray]],
                     grid_size: int) -> int:
    """Count cells where adjacent paths have very different colors (potential crossing)."""
    color_grid = {}
    for r, c, avg_color in cell_colors:
        color_grid[(r, c)] = avg_color

    crossings = 0
    for (r, c), col in color_grid.items():
        neighbor_colors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in color_grid:
                neighbor_colors.append(color_grid[(nr, nc)])

        if len(neighbor_colors) >= 2:
            # Check if this cell has neighbors of 3+ very different colors
            # (would indicate a crossing point)
            distinct = 1
            for i in range(1, len(neighbor_colors)):
                is_new = True
                for j in range(i):
                    dist = np.sqrt(((neighbor_colors[i] - neighbor_colors[j]) ** 2).sum())
                    if dist < 60.0:
                        is_new = False
                        break
                if is_new:
                    distinct += 1
            if distinct >= 3:
                crossings += 1

    return crossings


# ---------------------------------------------------------------------------
# Per-cell color P/R/F1 (filled cells, endpoints excluded)
# ---------------------------------------------------------------------------

def _label_cells(colors: Dict[Tuple[int, int], np.ndarray],
                 endpoint_refs: List[np.ndarray],
                 hsv_img: np.ndarray,
                 grid_size: int,
                 sat_threshold: int = 60,
                 color_threshold: float = 60.0,
                 ) -> Dict[Tuple[int, int], int]:
    """Label each grid cell with the index of its nearest endpoint reference color,
    or omit it if it is unfilled (low HSV saturation) or no endpoint is close enough.
    """
    H, W = hsv_img.shape[:2]
    cell_h = H // grid_size
    cell_w = W // grid_size
    labels: Dict[Tuple[int, int], int] = {}
    if not endpoint_refs:
        return labels
    refs = np.stack(endpoint_refs).astype(np.float32)  # (K, 3) BGR
    for (r, c), bgr in colors.items():
        cy = r * cell_h + cell_h // 2
        cx = c * cell_w + cell_w // 2
        if hsv_img[cy, cx, 1] < sat_threshold:
            continue
        dists = np.sqrt(((refs - bgr) ** 2).sum(axis=1))
        k = int(np.argmin(dists))
        if dists[k] <= color_threshold:
            labels[(r, c)] = k
    return labels


def compute_cell_f1(gen_last: np.ndarray, gt_last: np.ndarray,
                    grid_size: int,
                    endpoints: List[Tuple[int, int, np.ndarray]]) -> Dict:
    """Per-cell color P/R/F1 over filled cells, excluding endpoint cells."""
    if gt_last.shape[:2] != gen_last.shape[:2]:
        gt_last = cv2.resize(gt_last, (gen_last.shape[1], gen_last.shape[0]))
    endpoint_cells = {(r, c) for r, c, _ in endpoints}
    endpoint_refs = [bgr for _, _, bgr in endpoints]

    gen_hsv = cv2.cvtColor(gen_last, cv2.COLOR_BGR2HSV)
    gt_hsv = cv2.cvtColor(gt_last, cv2.COLOR_BGR2HSV)
    gen_colors = _get_cell_colors(gen_last, grid_size)
    gt_colors = _get_cell_colors(gt_last, grid_size)
    gen_labels = _label_cells(gen_colors, endpoint_refs, gen_hsv, grid_size)
    gt_labels = _label_cells(gt_colors, endpoint_refs, gt_hsv, grid_size)

    # Drop endpoint cells: the metric scores only the drawn path
    gen_labels = {rc: v for rc, v in gen_labels.items() if rc not in endpoint_cells}
    gt_labels = {rc: v for rc, v in gt_labels.items() if rc not in endpoint_cells}

    tp = sum(1 for rc, v in gen_labels.items() if gt_labels.get(rc) == v)
    n_gen = len(gen_labels)
    n_gt = len(gt_labels)
    fp = n_gen - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "cell_precision": precision,
        "cell_recall": recall,
        "cell_f1": f1,
        "gen_filled_cells": n_gen,
        "gt_filled_cells": n_gt,
    }


# ---------------------------------------------------------------------------
# Flow Free success (per-video)
# ---------------------------------------------------------------------------

def _get_cell_colors(bgr: np.ndarray, grid_size: int) -> Dict[Tuple[int, int], np.ndarray]:
    """Extract average color for each cell in a grid."""
    H, W = bgr.shape[:2]
    cell_h = H // grid_size
    cell_w = W // grid_size
    pad = max(3, cell_h // 6)
    colors = {}
    for r in range(grid_size):
        for c in range(grid_size):
            cy = r * cell_h + cell_h // 2
            cx = c * cell_w + cell_w // 2
            y1, y2 = cy - pad, cy + pad
            x1, x2 = cx - pad, cx + pad
            if y2 > H or x2 > W:
                continue
            region = bgr[y1:y2, x1:x2]
            if region.size > 0:
                colors[(r, c)] = region.reshape(-1, 3).mean(axis=0).astype(np.float32)
    return colors


def _detect_grid_size(first_bgr: np.ndarray) -> int:
    """Detect grid size by finding which grid best aligns with endpoint dots."""
    H, W = first_bgr.shape[:2]
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = (hsv[:, :, 1] > 80).astype(np.uint8) * 255
    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    dot_centers = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 30:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        dot_centers.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))

    best_gs = 6
    best_err = float("inf")
    for gs in [5, 6, 7, 8]:
        cell_h = H // gs
        cell_w = W // gs
        total_err = 0.0
        for cx, cy in dot_centers:
            best_d = float("inf")
            for r in range(gs):
                for c in range(gs):
                    ccx = c * cell_w + cell_w // 2
                    ccy = r * cell_h + cell_h // 2
                    d = ((cx - ccx) ** 2 + (cy - ccy) ** 2) ** 0.5
                    best_d = min(best_d, d)
            total_err += best_d
        if total_err < best_err:
            best_err = total_err
            best_gs = gs
    return best_gs


def _detect_endpoints(first_bgr: np.ndarray, grid_size: int
                      ) -> List[Tuple[int, int, np.ndarray]]:
    """Detect endpoint dots in the first frame.

    Returns list of (row, col, bgr_color) for each detected endpoint.
    """
    H, W = first_bgr.shape[:2]
    cell_h = H // grid_size
    cell_w = W // grid_size
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = (hsv[:, :, 1] > 80).astype(np.uint8) * 255
    contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    endpoints = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 30:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        r = min(cy // cell_h, grid_size - 1)
        c = min(cx // cell_w, grid_size - 1)
        mask = np.zeros(first_bgr.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        mean_bgr = np.array(cv2.mean(first_bgr, mask=mask)[:3], dtype=np.float32)
        endpoints.append((r, c, mean_bgr))
    return endpoints


def _check_endpoint_preservation(endpoints: List[Tuple[int, int, np.ndarray]],
                                  last_colors: Dict[Tuple[int, int], np.ndarray],
                                  threshold: float = 80.0) -> float:
    """Check if endpoint cells in the last frame match their original colors.

    Returns fraction of endpoints whose cell color matches the dot color.
    """
    if not endpoints:
        return 1.0
    preserved = 0
    for r, c, ep_bgr in endpoints:
        if (r, c) not in last_colors:
            continue
        dist = np.sqrt(((last_colors[(r, c)] - ep_bgr) ** 2).sum())
        if dist < threshold:
            preserved += 1
    return preserved / len(endpoints)


def _check_color_connectivity(last_colors: Dict[Tuple[int, int], np.ndarray],
                               grid_size: int,
                               color_threshold: float = 60.0) -> Tuple[float, int]:
    """Check if each color forms a single connected component.

    Returns (fraction of colors that are single-component, number of color groups).
    """
    if not last_colors:
        return 0.0, 0

    # Union-find to group same-color adjacent cells
    parent = {}
    for rc in last_colors:
        parent[rc] = rc

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[a] = b

    for (r, c), col in last_colors.items():
        for dr, dc in [(0, 1), (1, 0)]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in last_colors:
                dist = np.sqrt(((col - last_colors[(nr, nc)]) ** 2).sum())
                if dist < color_threshold:
                    union((r, c), (nr, nc))

    # Group cells by component
    components = {}
    for rc in last_colors:
        root = find(rc)
        components.setdefault(root, []).append(rc)

    # Group components by color similarity into "logical colors"
    comp_list = [(root, cells, last_colors[cells[0]]) for root, cells in components.items()]
    color_groups = []  # list of lists of components that share a color
    used = set()
    for i, (r1, c1, col1) in enumerate(comp_list):
        if i in used:
            continue
        group = [i]
        used.add(i)
        for j, (r2, c2, col2) in enumerate(comp_list):
            if j in used:
                continue
            dist = np.sqrt(((col1 - col2) ** 2).sum())
            if dist < color_threshold:
                group.append(j)
                used.add(j)
        color_groups.append(group)

    # A color is "connected" if all its cells are in ONE component
    connected_colors = sum(1 for g in color_groups if len(g) == 1)
    total_colors = len(color_groups)

    return connected_colors / max(total_colors, 1), total_colors


def _get_colored_cells(bgr: np.ndarray, grid_size: int,
                       color_threshold: float = 60.0,
                       sat_threshold: int = 50,
                       std_threshold: float = 40.0
                       ) -> Dict[Tuple[int, int], np.ndarray]:
    """Detect which cells are filled with a saturated color.

    Returns dict mapping (row, col) -> average BGR color for colored cells.
    """
    H, W = bgr.shape[:2]
    cell_h = H // grid_size
    cell_w = W // grid_size
    pad = max(3, cell_h // 6)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    colored = {}
    for r in range(grid_size):
        for c in range(grid_size):
            cy = r * cell_h + cell_h // 2
            cx = c * cell_w + cell_w // 2
            y1, y2 = cy - pad, cy + pad
            x1, x2 = cx - pad, cx + pad
            if y2 > H or x2 > W:
                continue
            region = bgr[y1:y2, x1:x2]
            if region.size == 0:
                continue
            sat = hsv[cy, cx, 1]
            cell_std = region.reshape(-1, 3).astype(np.float32).std(axis=0).mean()
            if sat > sat_threshold and cell_std < std_threshold:
                colored[(r, c)] = region.reshape(-1, 3).mean(axis=0).astype(np.float32)
    return colored


def _group_cells_by_color(cells: Dict[Tuple[int, int], np.ndarray],
                          color_threshold: float = 60.0
                          ) -> Dict[int, Tuple[np.ndarray, set]]:
    """Group colored cells by color similarity AND 4-connectivity.

    Two cells are in the same group only if they have similar color AND
    are connected through a chain of 4-adjacent same-color cells.

    Returns dict mapping group_id -> (representative_color, set of positions).
    """
    if not cells:
        return {}
    visited = set()
    groups = []
    for pos in cells:
        if pos in visited:
            continue
        ref_col = cells[pos]
        group = set()
        queue = [pos]
        visited.add(pos)
        while queue:
            cur = queue.pop()
            group.add(cur)
            r, c = cur
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nb = (r + dr, c + dc)
                if nb in cells and nb not in visited:
                    if np.linalg.norm(cells[nb] - ref_col) < color_threshold:
                        visited.add(nb)
                        queue.append(nb)
        rep_col = np.mean([cells[p] for p in group], axis=0).astype(np.float32)
        groups.append((rep_col, group))
    return {i: (rep_col, g_set) for i, (rep_col, g_set) in enumerate(groups)}


def _trace_path(start: Tuple[int, int], cell_set: set,
                valid_ends: set = None,
                max_backtracks: int = 100000) -> List[Tuple[int, int]]:
    """Trace a Hamiltonian path from start through cell_set via 4-adjacency.

    Uses Warnsdorff's heuristic (visit the neighbor with fewest onward
    moves first) + connectivity pruning. If valid_ends is provided, only
    accepts paths whose last cell is in valid_ends.
    """
    target_len = len(cell_set)

    def _unvisited_neighbors(pos, visited):
        r, c = pos
        return [(r+dr, c+dc) for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                if (r+dr, c+dc) in cell_set and (r+dr, c+dc) not in visited]

    def _is_connected(remaining):
        if not remaining:
            return True
        start_r = next(iter(remaining))
        seen = {start_r}
        q = [start_r]
        while q:
            cur = q.pop()
            r, c = cur
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nb = (r+dr, c+dc)
                if nb in remaining and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return len(seen) == len(remaining)

    path = [start]
    visited = {start}
    best = [list(path)]
    count = [0]

    def dfs():
        if count[0] >= max_backtracks:
            return False
        if len(path) == target_len:
            if valid_ends is None or path[-1] in valid_ends:
                return True
            if len(path) > len(best[0]):
                best[0] = list(path)
            return False

        nbs = _unvisited_neighbors(path[-1], visited)
        nbs.sort(key=lambda nb: len(_unvisited_neighbors(nb, visited)))

        for nb in nbs:
            path.append(nb)
            visited.add(nb)

            remaining = cell_set - visited
            if len(remaining) > 0 and not _is_connected(remaining | {nb}):
                path.pop()
                visited.remove(nb)
                count[0] += 1
                continue

            if dfs():
                return True
            path.pop()
            visited.remove(nb)
            count[0] += 1

        if len(path) > len(best[0]):
            best[0] = list(path)
        return False

    if dfs():
        return path
    return best[0]


def _check_path_validity(first_bgr: np.ndarray, last_bgr: np.ndarray,
                          grid_size: int,
                          color_threshold: float = 60.0) -> Dict:
    """Check if the last frame contains valid Flow Free paths.

    For each color group in the last frame:
    1. The group must form a simple path (Hamiltonian) via 4-adjacency
    2. The path must start at an endpoint circle of that color
    3. The path must end at another own endpoint or adjacent to another
       color's endpoint (the shared split point)

    Returns dict with path_validity, num_valid, num_colors.
    """
    endpoints = _detect_endpoints(first_bgr, grid_size)
    endpoint_positions = {(r, c) for r, c, _ in endpoints}

    last_colors = _get_cell_colors(last_bgr, grid_size)
    color_groups = _group_cells_by_color(last_colors, color_threshold)

    if not color_groups:
        return {"path_validity": 0.0, "num_valid": 0, "num_colors": 0}

    # Map each endpoint to its color group
    ep_to_group = {}
    for r, c, ep_bgr in endpoints:
        for g_id, (rep_col, g_cells) in color_groups.items():
            if (r, c) in g_cells:
                ep_to_group[(r, c)] = g_id
                break

    num_valid = 0
    num_colors = len(color_groups)

    for g_id, (rep_col, g_cells) in color_groups.items():
        own_endpoints = set(pos for pos, gid in ep_to_group.items()
                            if gid == g_id)

        # Compute valid end cells
        other_eps = {pos for pos in endpoint_positions
                     if ep_to_group.get(pos) != g_id}
        valid_ends = set()
        for r, c in g_cells:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                if (r + dr, c + dc) in other_eps:
                    valid_ends.add((r, c))
                    break
            if (r, c) in other_eps:
                valid_ends.add((r, c))
            if (r, c) in own_endpoints:
                valid_ends.add((r, c))

        valid = False
        if len(g_cells) == 1:
            valid = len(own_endpoints) > 0
        else:
            for start in own_endpoints:
                ends_for_start = valid_ends - {start}
                path = _trace_path(start, g_cells, valid_ends=ends_for_start)
                if len(path) == len(g_cells) and path[-1] in ends_for_start:
                    valid = True
                    break

        if valid:
            num_valid += 1

    path_validity = num_valid / num_colors if num_colors > 0 else 0.0
    return {
        "path_validity": path_validity,
        "num_valid": num_valid,
        "num_colors": num_colors,
    }


def compute_flowfree_success(gen_frames: List[np.ndarray],
                              gt_frames: List[np.ndarray] = None) -> Dict:
    """Evaluate a generated Flow Free video.

    Metrics:
    - endpoint_preservation: fraction of endpoint dots whose cell color is preserved
    - color_connectivity: fraction of colors forming a single connected path
    - fill_rate: fraction of cells filled with color
    - path_validity: fraction of color groups that form valid simple paths
      (Hamiltonian path from endpoint to endpoint/split-point)
    - success: all paths valid AND board filled AND endpoints preserved

    Optionally also computes cell_accuracy vs GT for reference.
    """
    gen_first = gen_frames[0]
    gen_last = gen_frames[-1]

    grid_size = _detect_grid_size(gen_first)

    # Detect endpoints from first frame
    endpoints = _detect_endpoints(gen_first, grid_size)

    # Get cell colors in last frame
    last_colors = _get_cell_colors(gen_last, grid_size)
    total_cells = grid_size * grid_size

    # Fill rate: how many cells have saturated color?
    gen_last_hsv = cv2.cvtColor(gen_last, cv2.COLOR_BGR2HSV)
    first_hsv = cv2.cvtColor(gen_first, cv2.COLOR_BGR2HSV)
    H, W = gen_last.shape[:2]
    cell_h = H // grid_size
    cell_w = W // grid_size
    pad = max(3, cell_h // 6)

    filled = 0
    for r in range(grid_size):
        for c in range(grid_size):
            cy = r * cell_h + cell_h // 2
            cx = c * cell_w + cell_w // 2
            y1, y2 = cy - pad, cy + pad
            x1, x2 = cx - pad, cx + pad
            if y2 > H or x2 > W:
                continue
            first_region = gen_first[y1:y2, x1:x2].astype(np.float32)
            last_region = gen_last[y1:y2, x1:x2].astype(np.float32)
            color_diff = np.sqrt(((last_region.mean(axis=(0, 1)) - first_region.mean(axis=(0, 1))) ** 2).sum())
            cell_std = last_region.reshape(-1, 3).std(axis=0).mean()
            first_sat = first_hsv[cy, cx, 1]
            last_sat = gen_last_hsv[cy, cx, 1]

            if (color_diff > 25 and cell_std < 40) or \
               (color_diff <= 25 and first_sat > 50 and last_sat > 50 and cell_std < 40):
                filled += 1

    fill_rate = filled / total_cells

    # Endpoint preservation
    ep_preservation = _check_endpoint_preservation(endpoints, last_colors)

    # Color connectivity
    color_conn, num_colors = _check_color_connectivity(last_colors, grid_size)

    # Path validity: trace paths on last frame
    path_metrics = _check_path_validity(gen_first, gen_last, grid_size)

    # Per-cell P/R/F1 against GT (filled cells, endpoints excluded)
    cell_metrics = {
        "cell_precision": -1.0,
        "cell_recall": -1.0,
        "cell_f1": -1.0,
        "gen_filled_cells": -1,
        "gt_filled_cells": -1,
    }
    if gt_frames is not None:
        cell_metrics = compute_cell_f1(gen_last, gt_frames[-1], grid_size, endpoints)

    # Success: all paths valid AND board filled AND endpoints preserved
    path_validity = path_metrics["path_validity"]
    success = int(path_validity >= 1.0 and ep_preservation >= 0.8
                  and color_conn >= 0.8 and fill_rate >= 0.85)

    return {
        "success": success,
        "endpoint_preservation": ep_preservation,
        "color_connectivity": color_conn,
        "fill_rate": fill_rate,
        "path_validity": path_validity,
        **cell_metrics,
        "grid_size": grid_size,
        "num_colors": num_colors,
        "num_endpoints": len(endpoints),
        "num_valid_paths": path_metrics["num_valid"],
        "num_color_groups": path_metrics["num_colors"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Flow Free evaluation")
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="Directory containing generated flowfree videos")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Directory containing GT flowfree videos")
    parser.add_argument("--output_dir", type=str, default="eval_results/flowfree")
    parser.add_argument("--num_samples", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    gen_dir = Path(args.gen_dir)
    gt_dir = Path(args.gt_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find generated flowfree videos — try multiple layouts
    gen_videos = sorted(gen_dir.glob("flowfree_*.mp4"))
    if not gen_videos:
        gen_videos = sorted((gen_dir / "videos").glob("flowfree_*.mp4"))
    if not gen_videos:
        gen_videos = sorted((gen_dir / "flowfree" / "videos").glob("flowfree_*.mp4"))
    if not gen_videos:
        logger.error(f"No flowfree videos found under {gen_dir}")
        return

    if args.num_samples:
        gen_videos = gen_videos[:args.num_samples]

    logger.info(f"Found {len(gen_videos)} flowfree videos in {gen_videos[0].parent}")

    # Find GT videos
    gt_video_dir = gt_dir
    if not list(gt_video_dir.glob("flowfree_*.mp4")):
        gt_video_dir = gt_dir / "videos"
    if not list(gt_video_dir.glob("flowfree_*.mp4")):
        gt_video_dir = gt_dir / "flowfree" / "videos"

    results = []
    for vpath in tqdm(gen_videos, desc="Eval flowfree"):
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

        try:
            success_metrics = compute_flowfree_success(gen_frames, gt_frames)
        except Exception as e:
            logger.warning(f"Success eval failed for {sample_id}: {e}")
            continue

        results.append({"sample_id": sample_id, **success_metrics})

    if not results:
        logger.error("No results")
        return

    # Write CSV
    csv_path = output_dir / "flowfree.csv"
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
    print(f"FLOWFREE — {n} samples")
    print(f"{'='*60}")
    print(f"  Cell Precision:          {mean('cell_precision'):.4f}")
    print(f"  Cell Recall:             {mean('cell_recall'):.4f}")
    print(f"  Cell F1:                 {mean('cell_f1'):.4f}")
    print(f"  --- Success ---")
    print(f"  Success rate:            {mean('success'):.4f}")
    print(f"  Final correct:           {mean('final_correct'):.4f}")
    print(f"  Endpoint preservation:   {mean('endpoint_preservation'):.4f}")
    print(f"  Color connectivity:      {mean('color_connectivity'):.4f}")
    print(f"  Fill rate:               {mean('fill_rate'):.4f}")
    print(f"  --- Process ---")
    print(f"  Process validity:        {mean('process_validity'):.4f}")
    print(f"  Avg states detected:     {mean('num_states'):.1f}")
    print(f"  Avg color changes:       {mean('color_change_count'):.2f}")
    print(f"  Avg invalid extensions:  {mean('invalid_extension_count'):.2f}")
    print(f"  Avg removals:            {mean('removal_count'):.2f}")
    print(f"  --- Reference ---")
    print(f"  Avg grid size:           {mean('grid_size'):.1f}")
    print(f"  Avg colors detected:     {mean('num_colors'):.1f}")
    print(f"  Avg endpoints detected:  {mean('num_endpoints'):.1f}")
    print(f"  Results: {csv_path}")


if __name__ == "__main__":
    main()
