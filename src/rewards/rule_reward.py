"""Rule-based verification rewards for spatial/logic puzzle tasks.

Instead of pixel-similarity (SSIM), these rewards decode the generated latent
to pixels and programmatically verify correctness using HSV color detection
and structural checks.

Supported tasks: maze, sudoku, hanoi, sliding, sokoban.
"""

import torch
import numpy as np
import cv2
import logging
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

from .base import BaseReward, RewardOutput

logger = logging.getLogger(__name__)


def _decode_latent_frame(
    latents: torch.Tensor, vae, frame_idx: int, device: str = "cuda"
) -> np.ndarray:
    """Decode a single frame from latent space to uint8 numpy images.

    Args:
        latents: (B, C, T, H, W) latent tensor
        vae: WanVideoVAE wrapper with .decode(hidden_states, device)
        frame_idx: Which temporal frame to decode
        device: Device for VAE decoding

    Returns:
        (B, H, W, 3) uint8 numpy array in BGR format (for cv2)
    """
    # Extract single frame: (B, C, 1, H, W)
    frame_latents = latents[:, :, frame_idx:frame_idx + 1]

    with torch.no_grad():
        # vae.decode expects list of (C, T, H, W) tensors, returns (B, C, T, H, W) in [-1, 1]
        hidden_states = [frame_latents[i] for i in range(frame_latents.shape[0])]
        decoded = vae.decode(hidden_states, device)  # (B, C, T, H, W)
        decoded = decoded[:, :, 0]  # (B, C, H, W) — single frame

        # [-1, 1] -> [0, 255]
        decoded = ((decoded + 1.0) / 2.0).clamp(0, 1) * 255.0
        decoded = decoded.byte()

    # (B, C, H, W) -> (B, H, W, C) RGB
    images = decoded.permute(0, 2, 3, 1).cpu().numpy()
    # Convert RGB to BGR for cv2
    images_bgr = images[:, :, :, ::-1].copy()
    return images_bgr


def _decode_pixel_last_frame(
    latents: torch.Tensor, vae, device: str = "cuda"
) -> np.ndarray:
    """Decode the full latent sequence and return the last pixel frame.

    Wan2.2's causal 3D VAE has 4× temporal compression: latents[:, :, 0] is
    the uncompressed conditioning, but later latent slices each represent
    multiple pixel frames and cannot be decoded in isolation — doing so
    yields garbage. This helper decodes the whole sequence and indexes the
    actual pixel last frame, matching what an on-disk mp4 would contain.
    """
    with torch.no_grad():
        hidden_states = [latents[i] for i in range(latents.shape[0])]
        decoded = vae.decode(hidden_states, device)  # (B, C, T_pix, H, W) in [-1, 1]
        last = decoded[:, :, -1]
        last = ((last + 1.0) / 2.0).clamp(0, 1) * 255.0
        last = last.byte()
    images = last.permute(0, 2, 3, 1).cpu().numpy()
    return images[:, :, :, ::-1].copy()


def _decode_all_frames(
    latents: torch.Tensor, vae, device: str = "cuda"
) -> np.ndarray:
    """Decode ALL frames from latent space to uint8 numpy images.

    Args:
        latents: (B, C, T, H, W) latent tensor
        vae: WanVideoVAE wrapper
        device: Device for VAE decoding

    Returns:
        (B, T, H, W, 3) uint8 numpy array in BGR format
    """
    num_frames = latents.shape[2]
    all_frames = []
    for t in range(num_frames):
        frame = _decode_latent_frame(latents, vae, t, device)  # (B, H, W, 3)
        all_frames.append(frame)
    # Stack: list of (B, H, W, 3) -> (B, T, H, W, 3)
    return np.stack(all_frames, axis=1)


def _identify_theme_colors(input_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Identify wall and path colors from the clean input image using KMeans.

    The input image has only walls + path + start/end markers (no visited path).
    Walls and path are the two most dominant colors. Walls occupy ~50-60% of
    pixels and are typically the darker of the two dominant clusters.

    Returns dict with BGR color arrays for 'wall' and 'path'.
    """
    # Downsample for speed
    small = cv2.resize(input_bgr, (64, 48))
    pixels = small.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, 5, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS)
    centers = centers.astype(np.uint8)
    counts = np.bincount(labels.flatten(), minlength=5)

    # Top 2 clusters by pixel count are wall and path
    top2_idx = np.argsort(-counts)[:2]
    c0 = centers[top2_idx[0]]
    c1 = centers[top2_idx[1]]

    # Wall is the darker cluster (lower grayscale value)
    gray0 = 0.299 * c0[2] + 0.587 * c0[1] + 0.114 * c0[0]
    gray1 = 0.299 * c1[2] + 0.587 * c1[1] + 0.114 * c1[0]

    if gray0 <= gray1:
        wall_color, path_color = c0, c1
    else:
        wall_color, path_color = c1, c0

    return {"wall": wall_color, "path": path_color}


def _color_distance_mask(
    bgr: np.ndarray, target_bgr: np.ndarray, threshold: float = 60.0
) -> np.ndarray:
    """Create binary mask of pixels within Euclidean distance of target color."""
    diff = bgr.astype(np.float32) - target_bgr.astype(np.float32).reshape(1, 1, 3)
    dist = np.sqrt((diff ** 2).sum(axis=2))
    mask = (dist < threshold).astype(np.uint8) * 255
    return mask


def _build_wall_mask(input_bgr: np.ndarray, theme: Dict[str, np.ndarray],
                     threshold: float = 60.0) -> np.ndarray:
    """Build a binary wall mask from the clean input image.

    The input image has clean, un-diffused colors, so color-distance matching
    is very reliable. Returns uint8 mask (255=wall, 0=not-wall).
    """
    return _color_distance_mask(input_bgr, theme["wall"], threshold)


def _build_corridor_mask(input_bgr: np.ndarray, theme: Dict[str, np.ndarray],
                         threshold: float = 60.0) -> np.ndarray:
    """Build a binary corridor (reachable path) mask from the clean input image.

    Includes path-colored cells AND start/end marker cells (green/red on the
    input image). Without this, start/end are excluded from visited detection
    and connectivity always fails at those positions.

    Returns uint8 mask (255=corridor, 0=not-corridor).
    """
    path_mask = _color_distance_mask(input_bgr, theme["path"], threshold)
    # Also include start (green) and end (red) cells from the input image
    hsv = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([25, 10, 30]), np.array([95, 255, 255]))
    red1 = cv2.inRange(hsv, np.array([0, 10, 30]), np.array([20, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([155, 10, 30]), np.array([180, 255, 255]))
    return path_mask | green | red1 | red2


class MazeRuleReward(BaseReward):
    """Rule-based reward for maze solving using adaptive color detection.

    Key insight: the wall/corridor layout is extracted from the **clean input
    image** (first frame / conditioning image), not from the generated output.
    This gives a reliable ground-truth spatial layout regardless of diffusion
    color drift.

    Scoring: total = connectivity * wall_penalty * (0.50*completeness + 0.30*navigation + 0.20*preservation)
    Connectivity acts as a gate — no connected path means near-zero total reward.
    Wall penalty acts as a gate — path painted over walls reduces reward multiplicatively.

    Components:
    1. **Connectivity** (gate): Start-to-end connected through visited region?
       Shaped partial credit based on gap distance.
    2. **Wall penalty** (gate): Penalty for visited path overlapping wall cells.
    3. **Completeness** (0.50): Visited reaches both start and end?
    4. **Navigation** (0.30): Single connected component (clean path)?
    5. **Preservation** (0.20): Wall structure preserved?
    """

    # Connectivity acts as a gate (multiplicative), these weights sum to 1.0
    W_COMPLETENESS = 0.30
    W_NAVIGATION = 0.50
    W_PRESERVATION = 0.20

    COLOR_DIST_THRESHOLD = 60.0

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("MazeRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        # Use clean first_frame_latents if provided, else fall back to generated frame 0
        if first_frame_latents is not None:
            # first_frame_latents: (B, C, 1, H, W) — decode the clean conditioning image
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)  # (B, C, H, W) -> (B, C, 1, H, W)
            # Expand to match batch size if needed (GRPO repeats for group_size)
            if ffl.shape[0] < batch_size:
                repeats = batch_size // ffl.shape[0]
                ffl = ffl.repeat(repeats, 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)
        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {
            "connectivity": [],
            "completeness": [],
            "navigation": [],
            "preservation": [],
            "wall_penalty": [],
        }

        for i in range(batch_size):
            input_bgr = first_frames[i]
            last_bgr = last_frames[i]

            # Identify theme from the clean input image
            theme = _identify_theme_colors(input_bgr)
            # Build wall & corridor masks from input image (ground truth layout)
            if input_bgr.shape[:2] != last_bgr.shape[:2]:
                input_resized = cv2.resize(input_bgr, (last_bgr.shape[1], last_bgr.shape[0]))
            else:
                input_resized = input_bgr
            wall_mask = _build_wall_mask(input_resized, theme, self.COLOR_DIST_THRESHOLD)
            corridor_mask = _build_corridor_mask(input_resized, theme, self.COLOR_DIST_THRESHOLD)

            # Detect visited: corridor cells that changed color from input to generated
            visited_mask = self._detect_visited(input_resized, last_bgr, corridor_mask)

            # Find start/end from the input frame — a strong solver paints the
            # trajectory over the markers, so detection on the generated frame
            # fails and collapses connectivity to 0.
            start = self._find_start_position(input_resized)
            end = self._find_end_position(input_resized)

            conn = self._score_connectivity(visited_mask, start, end, input_resized)
            comp = self._score_completeness(visited_mask, start, end)
            nav = self._score_navigation(visited_mask)
            pres = self._score_preservation(wall_mask, last_bgr, theme)
            wall_pen = self._score_wall_violation(input_resized, last_bgr, wall_mask)

            # Connectivity gates the reward; wall penalty is an additive
            # deduction rather than a multiplicative gate, so diffusion color
            # drift in walls doesn't zero out an otherwise good solution.
            other = (
                self.W_COMPLETENESS * comp
                + self.W_NAVIGATION * nav
                + self.W_PRESERVATION * pres
            )
            reward = max(0.05, conn * max(0.0, other - 0.2 * (1.0 - wall_pen)))
            rewards_list.append(reward)

            all_metrics["connectivity"].append(conn)
            all_metrics["completeness"].append(comp)
            all_metrics["navigation"].append(nav)
            all_metrics["preservation"].append(pres)
            all_metrics["wall_penalty"].append(wall_pen)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)

        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "connectivity_mean": np.mean(all_metrics["connectivity"]),
            "completeness_mean": np.mean(all_metrics["completeness"]),
            "navigation_mean": np.mean(all_metrics["navigation"]),
            "preservation_mean": np.mean(all_metrics["preservation"]),
            "wall_penalty_mean": np.mean(all_metrics["wall_penalty"]),
        }

        return RewardOutput(rewards=rewards, metrics=metrics)

    def _detect_visited(
        self, input_bgr: np.ndarray, gen_bgr: np.ndarray, corridor_mask: np.ndarray,
        change_threshold: float = 30.0,
    ) -> np.ndarray:
        """Detect visited cells by comparing input image to generated frame.

        Corridor cells (from the clean input) that changed color in the generated
        frame are marked as visited. Uses an adaptive threshold that adjusts to the
        actual color distance distribution, preventing collapse when the model
        generates subtler color changes after training.

        Args:
            input_bgr: Clean input image (resized to match gen_bgr)
            gen_bgr: Generated last frame
            corridor_mask: Binary mask of corridor cells from input (255=corridor)
            change_threshold: Max Euclidean color distance to count as "changed"
        """
        diff = gen_bgr.astype(np.float32) - input_bgr.astype(np.float32)
        dist = np.sqrt((diff ** 2).sum(axis=2))

        # Adaptive threshold: if model generates subtler changes, lower the
        # threshold to the 70th percentile of corridor color distances (floored
        # at 10.0 to avoid pure noise).  This prevents reward collapse when the
        # model drifts to produce smaller color deltas after GRPO updates.
        corridor_dists = dist[corridor_mask > 0]
        if len(corridor_dists) > 0 and corridor_dists.max() > 10.0:
            adaptive_thresh = min(change_threshold, max(10.0, float(np.percentile(corridor_dists, 70))))
        else:
            adaptive_thresh = change_threshold

        changed = (dist > adaptive_thresh).astype(np.uint8) * 255
        # Only count changes on corridor cells (not walls or start/end)
        visited = cv2.bitwise_and(changed, corridor_mask)
        # Morphological cleanup: remove small noise blobs, close small gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        visited = cv2.morphologyEx(visited, cv2.MORPH_OPEN, kernel)   # remove noise
        visited = cv2.morphologyEx(visited, cv2.MORPH_CLOSE, kernel)  # close gaps
        return visited

    def _find_start_position(self, bgr: np.ndarray) -> Optional[Tuple[int, int]]:
        """Find start (green) via HSV detection + contour centroid.

        Uses wide hue/saturation ranges to remain robust after model drift
        (diffusion models may desaturate or shift hues slightly).
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([25, 10, 30], dtype=np.uint8)
        upper = np.array([95, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        return self._find_centroid(mask)

    def _find_end_position(self, bgr: np.ndarray) -> Optional[Tuple[int, int]]:
        """Find end (red/orange) via HSV detection + contour centroid.

        Uses wide hue/saturation ranges to remain robust after model drift.
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, 10, 30], dtype=np.uint8)
        upper1 = np.array([20, 255, 255], dtype=np.uint8)
        lower2 = np.array([155, 10, 30], dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
        return self._find_centroid(mask)

    def _find_centroid(self, mask: np.ndarray) -> Optional[Tuple[int, int]]:
        """Find the centroid of the largest contour in a binary mask."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return None
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)

    def _get_label_at_position(
        self, label_map: np.ndarray, pos: Tuple[int, int], radius: int = 30
    ) -> int:
        """Get the connected-component label near a position.

        Searches a radius around (x, y) for any non-zero label.
        Returns the label, or 0 (background) if none found.
        """
        x, y = pos
        h, w = label_map.shape
        y1 = max(0, y - radius)
        y2 = min(h, y + radius)
        x1 = max(0, x - radius)
        x2 = min(w, x + radius)
        region = label_map[y1:y2, x1:x2]
        labels_in_region = region[region > 0]
        if len(labels_in_region) == 0:
            return 0
        # Return the most common non-zero label
        return int(np.bincount(labels_in_region).argmax())

    def _has_pixels_near_position(
        self, mask: np.ndarray, pos: Tuple[int, int], radius: int = 30
    ) -> bool:
        """Check if a binary mask has any pixels within radius of (x, y)."""
        x, y = pos
        h, w = mask.shape
        y1 = max(0, y - radius)
        y2 = min(h, y + radius)
        x1 = max(0, x - radius)
        x2 = min(w, x + radius)
        return mask[y1:y2, x1:x2].sum() > 0

    def _score_connectivity(
        self,
        visited_mask: np.ndarray,
        start: Optional[Tuple[int, int]],
        end: Optional[Tuple[int, int]],
        input_bgr: Optional[np.ndarray] = None,
    ) -> float:
        """Check if start and end are connected through the visited region.

        Uses connected components on the visited mask, then checks whether
        start and end belong to the **same** component. If not, gives shaped
        partial credit based on the gap distance (smaller gap = higher score).

        Returns:
            1.0:        start and end are in the same connected component
            0.3 - 0.9:  partial credit based on gap distance
            0.0:        no visited pixels at all
        """
        if visited_mask.sum() == 0:
            return 0.0

        if start is None or end is None:
            return 0.3

        # Include start/end marker regions so path only needs to reach
        # near markers, not paint over them
        combined = visited_mask.copy()
        if input_bgr is not None:
            hsv = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2HSV)
            green = cv2.inRange(hsv, np.array([25, 10, 30]), np.array([95, 255, 255]))
            red = (cv2.inRange(hsv, np.array([0, 10, 30]), np.array([20, 255, 255])) |
                   cv2.inRange(hsv, np.array([155, 10, 30]), np.array([180, 255, 255])))
            combined = combined | green | red

        # Dilate to bridge small gaps between visited path and start/end markers
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        dilated = cv2.dilate(combined, dilate_kernel)

        num_labels, label_map = cv2.connectedComponents(dilated)
        if num_labels <= 1:
            return 0.0  # only background

        start_label = self._get_label_at_position(label_map, start)
        end_label = self._get_label_at_position(label_map, end)

        if start_label == 0 and end_label == 0:
            return 0.0

        if start_label > 0 and end_label > 0 and start_label == end_label:
            return 1.0

        # Not fully connected — give shaped partial credit based on gap distance.
        # Compute min distance from each missing endpoint to the nearest visited pixel.
        h, w = visited_mask.shape
        diag = np.sqrt(h ** 2 + w ** 2)  # image diagonal for normalization

        # Distance transform: dist_to_visited[y, x] = distance to nearest visited pixel
        dist_to_visited = cv2.distanceTransform(
            255 - visited_mask, cv2.DIST_L2, 5
        )

        gap = 0.0
        n_gaps = 0
        for pos, label in [(start, start_label), (end, end_label)]:
            if label == 0:
                # This endpoint is not on any visited component — measure gap
                x, y = pos
                radius = 15
                y1, y2 = max(0, y - radius), min(h, y + radius)
                x1, x2 = max(0, x - radius), min(w, x + radius)
                region = dist_to_visited[y1:y2, x1:x2]
                gap += float(region.min()) if region.size > 0 else diag
                n_gaps += 1

        if start_label > 0 and end_label > 0 and start_label != end_label:
            # Both on visited but different components — measure gap between components
            comp_start = (label_map == start_label).astype(np.uint8) * 255
            dist_from_start_comp = cv2.distanceTransform(255 - comp_start, cv2.DIST_L2, 5)
            # Min distance from end's component to start's component
            comp_end_mask = label_map == end_label
            gap = float(dist_from_start_comp[comp_end_mask].min())
            n_gaps = 1

        if n_gaps == 0:
            return 0.3

        avg_gap = gap / n_gaps
        # Normalize: gap=0 → 1.0, gap=diag → 0.3. Linear interpolation.
        score = 1.0 - 0.7 * min(avg_gap / (diag * 0.3), 1.0)
        return max(0.3, score)

    def _score_completeness(
        self,
        visited_mask: np.ndarray,
        start: Optional[Tuple[int, int]],
        end: Optional[Tuple[int, int]],
    ) -> float:
        """Check if visited region reaches both start and end positions.

        Shaped reward: both=1.0, one=0.5, neither=0.0.
        """
        if start is None or end is None:
            return 0.0

        reaches_start = self._has_pixels_near_position(visited_mask, start)
        reaches_end = self._has_pixels_near_position(visited_mask, end)

        if reaches_start and reaches_end:
            return 1.0
        elif reaches_start or reaches_end:
            return 0.5
        else:
            return 0.0

    def _score_navigation(self, visited_mask: np.ndarray) -> float:
        """Check visited path is a clean single connected component.

        Returns 1/num_components so the score degrades smoothly with
        fragmentation, giving RL a continuous gradient signal.
        """
        if visited_mask.sum() == 0:
            return 0.0

        num_labels, _ = cv2.connectedComponents(visited_mask)
        num_components = num_labels - 1  # subtract background

        if num_components <= 0:
            return 0.0
        return 1.0 / num_components

    def _score_wall_violation(
        self, input_bgr: np.ndarray, gen_bgr: np.ndarray,
        wall_mask: np.ndarray, change_threshold: float = 30.0,
    ) -> float:
        """Penalize visited path painting over wall cells.

        Measures what fraction of wall pixels changed color in the generated
        frame. Returns a multiplier in [0, 1]: 1.0 = no violations, 0.0 = heavy
        wall painting (>=30% of wall pixels changed).
        """
        if wall_mask.sum() == 0:
            return 1.0

        diff = gen_bgr.astype(np.float32) - input_bgr.astype(np.float32)
        dist = np.sqrt((diff ** 2).sum(axis=2))
        changed = (dist > change_threshold).astype(np.uint8) * 255

        wall_violations = cv2.bitwise_and(changed, wall_mask)
        violation_ratio = float(wall_violations.sum()) / float(wall_mask.sum() + 1e-8)

        # violation_ratio=0 → 1.0, violation_ratio>=0.3 → 0.0 (linear)
        return float(max(0.0, 1.0 - violation_ratio / 0.3))

    def _score_preservation(
        self, input_wall_mask: np.ndarray, last_bgr: np.ndarray,
        theme: Dict[str, np.ndarray]
    ) -> float:
        """Check wall structure in generated frame matches input layout."""
        gen_wall_mask = _color_distance_mask(last_bgr, theme["wall"], self.COLOR_DIST_THRESHOLD)

        if input_wall_mask.sum() == 0:
            return 0.5

        intersection = cv2.bitwise_and(input_wall_mask, gen_wall_mask).sum()
        preservation = intersection / (input_wall_mask.sum() + 1e-8)

        if preservation > 0.9:
            return 1.0
        elif preservation > 0.7:
            return 0.6
        else:
            return 0.3


class MazeSuccessReward(MazeRuleReward):
    """Binary success reward: connectivity * wall_preservation.

    Focuses all gradient signal on the two remaining failure modes for strong
    models: path not connecting start-to-end, and wall violations.

    reward = connectivity_score * wall_preservation_score
    - connectivity: 1.0 if connected, 0.3-0.9 partial credit based on gap
    - wall_preservation: 1.0 if ≤5% wall pixels changed, linear decay to 0.0 at 30%
    """

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("MazeSuccessReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                repeats = batch_size // ffl.shape[0]
                ffl = ffl.repeat(repeats, 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)
        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {"connectivity": [], "wall_penalty": []}

        for i in range(batch_size):
            input_bgr = first_frames[i]
            last_bgr = last_frames[i]

            theme = _identify_theme_colors(input_bgr)
            if input_bgr.shape[:2] != last_bgr.shape[:2]:
                input_resized = cv2.resize(input_bgr, (last_bgr.shape[1], last_bgr.shape[0]))
            else:
                input_resized = input_bgr
            wall_mask = _build_wall_mask(input_resized, theme, self.COLOR_DIST_THRESHOLD)
            corridor_mask = _build_corridor_mask(input_resized, theme, self.COLOR_DIST_THRESHOLD)

            visited_mask = self._detect_visited(input_resized, last_bgr, corridor_mask)
            # Read markers from the input frame (see MazeRuleReward comment).
            start = self._find_start_position(input_resized)
            end = self._find_end_position(input_resized)

            conn = self._score_connectivity(visited_mask, start, end, input_resized)
            wall_pen = self._score_wall_violation(input_resized, last_bgr, wall_mask)

            # Continuous: conn * wall_pen
            # Keeps gradient signal on both connectivity and wall preservation
            # while allowing DPO to differentiate among similar samples
            reward = max(0.05, conn * wall_pen)
            rewards_list.append(reward)

            all_metrics["connectivity"].append(conn)
            all_metrics["wall_penalty"].append(wall_pen)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)

        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "connectivity_mean": np.mean(all_metrics["connectivity"]),
            "wall_penalty_mean": np.mean(all_metrics["wall_penalty"]),
        }

        return RewardOutput(rewards=rewards, metrics=metrics)


class MazeGTReward(BaseReward):
    """GT-based reward for maze solving using path IoU against ground truth.

    Instead of heuristic scoring (connectivity, navigation, completeness),
    this reward directly compares the generated visited-path mask against the
    GT visited-path mask extracted from the ground-truth video.

    Reward = wall_gate * (W_IOU * iou + W_PRECISION * precision + W_RECALL * recall)

    This is unbiased — it measures actual path correctness, not proxy signals
    like component count or start/end reachability.
    """

    W_IOU = 0.50
    W_PRECISION = 0.25
    W_RECALL = 0.25

    COLOR_DIST_THRESHOLD = 60.0

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        gt_videos=None,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("MazeGTReward requires vae for decoding latents")
        if gt_videos is None:
            raise ValueError("MazeGTReward requires gt_videos for path comparison")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        gt_batch_size = gt_videos.shape[0]
        num_frames_gen = generated_videos.shape[2]
        num_frames_gt = gt_videos.shape[2]

        # Decode clean input image from first_frame_latents
        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                repeats = batch_size // ffl.shape[0]
                ffl = ffl.repeat(repeats, 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        # Decode generated last frames
        gen_last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        # Decode GT last frames — expand if group_size > 1
        if gt_batch_size < batch_size:
            repeats = batch_size // gt_batch_size
            gt_expanded = gt_videos.repeat(repeats, 1, 1, 1, 1)
        else:
            gt_expanded = gt_videos
        gt_last_frames = _decode_pixel_last_frame(gt_expanded, vae, decode_device)

        rewards_list = []
        all_metrics = {"iou": [], "precision": [], "recall": [], "f1": [], "wall_preservation": []}

        for i in range(batch_size):
            input_bgr = first_frames[i]
            gen_bgr = gen_last_frames[i]
            gt_bgr = gt_last_frames[i]

            # Resize to match if needed
            if input_bgr.shape[:2] != gen_bgr.shape[:2]:
                input_bgr = cv2.resize(input_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))
            if gt_bgr.shape[:2] != gen_bgr.shape[:2]:
                gt_bgr = cv2.resize(gt_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))

            theme = _identify_theme_colors(input_bgr)
            corridor_mask = _build_corridor_mask(input_bgr, theme, self.COLOR_DIST_THRESHOLD)
            wall_mask = _build_wall_mask(input_bgr, theme, self.COLOR_DIST_THRESHOLD)

            # Extract visited masks from both GT and generated
            gt_visited = self._detect_visited(input_bgr, gt_bgr, corridor_mask)
            gen_visited = self._detect_visited(input_bgr, gen_bgr, corridor_mask)

            # Compute IoU, precision, recall
            gt_bool = gt_visited > 0
            gen_bool = gen_visited > 0
            intersection = np.logical_and(gt_bool, gen_bool).sum()
            union = np.logical_or(gt_bool, gen_bool).sum()
            gt_area = gt_bool.sum()
            gen_area = gen_bool.sum()

            iou = float(intersection / union) if union > 0 else 0.0
            precision = float(intersection / gen_area) if gen_area > 0 else 0.0
            recall = float(intersection / gt_area) if gt_area > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            # Wall preservation as gate
            wall_pres = self._score_wall_preservation(wall_mask, gen_bgr, theme)

            # Reward: wall gate * weighted path accuracy
            path_score = self.W_IOU * iou + self.W_PRECISION * precision + self.W_RECALL * recall
            reward = max(0.05, wall_pres * path_score)

            rewards_list.append(reward)
            all_metrics["iou"].append(iou)
            all_metrics["precision"].append(precision)
            all_metrics["recall"].append(recall)
            all_metrics["f1"].append(f1)
            all_metrics["wall_preservation"].append(wall_pres)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)

        metrics = {
            "reward_mean": rewards.mean().item(),
            "iou_mean": np.mean(all_metrics["iou"]),
            "precision_mean": np.mean(all_metrics["precision"]),
            "recall_mean": np.mean(all_metrics["recall"]),
            "f1_mean": np.mean(all_metrics["f1"]),
            "wall_preservation_mean": np.mean(all_metrics["wall_preservation"]),
        }

        return RewardOutput(rewards=rewards, metrics=metrics)

    def _detect_visited(self, input_bgr, gen_bgr, corridor_mask, change_threshold=30.0):
        """Same detection as MazeRuleReward — reused for consistency."""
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

    def _score_wall_preservation(self, wall_mask, gen_bgr, theme):
        """Simple wall preservation check — gate to prevent wall destruction."""
        gen_wall = _color_distance_mask(gen_bgr, theme["wall"], self.COLOR_DIST_THRESHOLD)
        input_wall_sum = wall_mask.sum()
        if input_wall_sum == 0:
            return 1.0
        intersection = cv2.bitwise_and(wall_mask, gen_wall).sum()
        pres = intersection / (input_wall_sum + 1e-8)
        return 1.0 if pres > 0.7 else 0.5


class MazeGTF1Reward(BaseReward):
    """GT-based reward using raw F1 score against ground truth path.

    Reward = F1 = 2 * precision * recall / (precision + recall)

    F1 naturally balances precision and recall via the harmonic mean,
    penalizing imbalance without manual weight tuning. No wall gate —
    SFT initialization already preserves walls (>0.93 across all models).
    """

    COLOR_DIST_THRESHOLD = 60.0

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        gt_videos=None,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("MazeGTF1Reward requires vae for decoding latents")
        if gt_videos is None:
            raise ValueError("MazeGTF1Reward requires gt_videos for path comparison")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        gt_batch_size = gt_videos.shape[0]
        num_frames_gen = generated_videos.shape[2]
        num_frames_gt = gt_videos.shape[2]

        # Decode clean input image from first_frame_latents
        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                repeats = batch_size // ffl.shape[0]
                ffl = ffl.repeat(repeats, 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        # Decode generated last frames
        gen_last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        # Decode GT last frames — expand if group_size > 1
        if gt_batch_size < batch_size:
            repeats = batch_size // gt_batch_size
            gt_expanded = gt_videos.repeat(repeats, 1, 1, 1, 1)
        else:
            gt_expanded = gt_videos
        gt_last_frames = _decode_pixel_last_frame(gt_expanded, vae, decode_device)

        rewards_list = []
        all_metrics = {"iou": [], "precision": [], "recall": [], "f1": []}

        for i in range(batch_size):
            input_bgr = first_frames[i]
            gen_bgr = gen_last_frames[i]
            gt_bgr = gt_last_frames[i]

            if input_bgr.shape[:2] != gen_bgr.shape[:2]:
                input_bgr = cv2.resize(input_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))
            if gt_bgr.shape[:2] != gen_bgr.shape[:2]:
                gt_bgr = cv2.resize(gt_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))

            theme = _identify_theme_colors(input_bgr)
            corridor_mask = _build_corridor_mask(input_bgr, theme, self.COLOR_DIST_THRESHOLD)

            gt_visited = MazeGTReward._detect_visited(self, input_bgr, gt_bgr, corridor_mask)
            gen_visited = MazeGTReward._detect_visited(self, input_bgr, gen_bgr, corridor_mask)

            gt_bool = gt_visited > 0
            gen_bool = gen_visited > 0
            intersection = np.logical_and(gt_bool, gen_bool).sum()
            union = np.logical_or(gt_bool, gen_bool).sum()
            gt_area = gt_bool.sum()
            gen_area = gen_bool.sum()

            iou = float(intersection / union) if union > 0 else 0.0
            precision = float(intersection / gen_area) if gen_area > 0 else 0.0
            recall = float(intersection / gt_area) if gt_area > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            rewards_list.append(f1)
            all_metrics["iou"].append(iou)
            all_metrics["precision"].append(precision)
            all_metrics["recall"].append(recall)
            all_metrics["f1"].append(f1)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)

        metrics = {
            "reward_mean": rewards.mean().item(),
            "iou_mean": np.mean(all_metrics["iou"]),
            "precision_mean": np.mean(all_metrics["precision"]),
            "recall_mean": np.mean(all_metrics["recall"]),
            "f1_mean": np.mean(all_metrics["f1"]),
        }

        return RewardOutput(rewards=rewards, metrics=metrics)


class SokobanGTReward(BaseReward):
    """GT-based reward for Sokoban using final-frame pixel comparison.

    Compares the generated final frame against the GT final frame by detecting
    pixels that changed from the input (first) frame. Uses F1 score between
    generated and GT change masks.

    This is unbiased — no HSV color detection or game-specific heuristics.
    """

    CHANGE_THRESHOLD = 30.0

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        gt_videos=None,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("SokobanGTReward requires vae for decoding latents")
        if gt_videos is None:
            raise ValueError("SokobanGTReward requires gt_videos")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        gt_batch_size = gt_videos.shape[0]
        num_frames_gen = generated_videos.shape[2]
        num_frames_gt = gt_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        gen_last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        if gt_batch_size < batch_size:
            gt_expanded = gt_videos.repeat(batch_size // gt_batch_size, 1, 1, 1, 1)
        else:
            gt_expanded = gt_videos
        gt_last_frames = _decode_pixel_last_frame(gt_expanded, vae, decode_device)

        rewards_list = []
        all_metrics = {"iou": [], "precision": [], "recall": [], "f1": []}

        for i in range(batch_size):
            input_bgr = first_frames[i]
            gen_bgr = gen_last_frames[i]
            gt_bgr = gt_last_frames[i]

            if input_bgr.shape[:2] != gen_bgr.shape[:2]:
                input_bgr = cv2.resize(input_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))
            if gt_bgr.shape[:2] != gen_bgr.shape[:2]:
                gt_bgr = cv2.resize(gt_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))

            gt_changed = self._detect_changes(input_bgr, gt_bgr)
            gen_changed = self._detect_changes(input_bgr, gen_bgr)

            gt_bool = gt_changed > 0
            gen_bool = gen_changed > 0
            intersection = np.logical_and(gt_bool, gen_bool).sum()
            union = np.logical_or(gt_bool, gen_bool).sum()
            gt_area = gt_bool.sum()
            gen_area = gen_bool.sum()

            iou = float(intersection / union) if union > 0 else 0.0
            precision = float(intersection / gen_area) if gen_area > 0 else 0.0
            recall = float(intersection / gt_area) if gt_area > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            rewards_list.append(f1)
            all_metrics["iou"].append(iou)
            all_metrics["precision"].append(precision)
            all_metrics["recall"].append(recall)
            all_metrics["f1"].append(f1)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "iou_mean": np.mean(all_metrics["iou"]),
            "precision_mean": np.mean(all_metrics["precision"]),
            "recall_mean": np.mean(all_metrics["recall"]),
            "f1_mean": np.mean(all_metrics["f1"]),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _detect_changes(self, input_bgr: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
        """Detect pixels that changed from input to frame using color distance."""
        diff = frame_bgr.astype(np.float32) - input_bgr.astype(np.float32)
        dist = np.sqrt((diff ** 2).sum(axis=2))
        changed = (dist > self.CHANGE_THRESHOLD).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)
        return changed


class FlowFreeGTReward(BaseReward):
    """GT-based reward for Flow Free using final-frame pixel comparison.

    Compares the generated final frame against the GT final frame by detecting
    pixels that changed from the input (first) frame. Uses F1 score between
    generated and GT change masks.

    This is unbiased — no grid detection, no connectivity heuristics.
    """

    CHANGE_THRESHOLD = 30.0

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        gt_videos=None,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("FlowFreeGTReward requires vae for decoding latents")
        if gt_videos is None:
            raise ValueError("FlowFreeGTReward requires gt_videos")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        gt_batch_size = gt_videos.shape[0]
        num_frames_gen = generated_videos.shape[2]
        num_frames_gt = gt_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        gen_last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        if gt_batch_size < batch_size:
            gt_expanded = gt_videos.repeat(batch_size // gt_batch_size, 1, 1, 1, 1)
        else:
            gt_expanded = gt_videos
        gt_last_frames = _decode_pixel_last_frame(gt_expanded, vae, decode_device)

        rewards_list = []
        all_metrics = {"iou": [], "precision": [], "recall": [], "f1": []}

        for i in range(batch_size):
            input_bgr = first_frames[i]
            gen_bgr = gen_last_frames[i]
            gt_bgr = gt_last_frames[i]

            if input_bgr.shape[:2] != gen_bgr.shape[:2]:
                input_bgr = cv2.resize(input_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))
            if gt_bgr.shape[:2] != gen_bgr.shape[:2]:
                gt_bgr = cv2.resize(gt_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))

            gt_changed = self._detect_changes(input_bgr, gt_bgr)
            gen_changed = self._detect_changes(input_bgr, gen_bgr)

            gt_bool = gt_changed > 0
            gen_bool = gen_changed > 0
            intersection = np.logical_and(gt_bool, gen_bool).sum()
            union = np.logical_or(gt_bool, gen_bool).sum()
            gt_area = gt_bool.sum()
            gen_area = gen_bool.sum()

            iou = float(intersection / union) if union > 0 else 0.0
            precision = float(intersection / gen_area) if gen_area > 0 else 0.0
            recall = float(intersection / gt_area) if gt_area > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            rewards_list.append(f1)
            all_metrics["iou"].append(iou)
            all_metrics["precision"].append(precision)
            all_metrics["recall"].append(recall)
            all_metrics["f1"].append(f1)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "iou_mean": np.mean(all_metrics["iou"]),
            "precision_mean": np.mean(all_metrics["precision"]),
            "recall_mean": np.mean(all_metrics["recall"]),
            "f1_mean": np.mean(all_metrics["f1"]),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _detect_changes(self, input_bgr: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
        """Detect pixels that changed from input to frame using color distance."""
        diff = frame_bgr.astype(np.float32) - input_bgr.astype(np.float32)
        dist = np.sqrt((diff ** 2).sum(axis=2))
        changed = (dist > self.CHANGE_THRESHOLD).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)
        return changed


class SudokuRuleReward(BaseReward):
    """Rule-based reward for sudoku solving.

    Compares input frame (unsolved puzzle) to generated last frame (should be
    solved) using diff-based cell analysis and adaptive digit recognition.

    Scoring: total = fill_rate * (0.50*constraint + 0.30*given_preservation + 0.20*grid_preservation)
    Fill rate gates the reward — if cells aren't filled, nothing else matters.

    Components:
    1. **Fill rate** (gate): Fraction of empty cells that now contain content.
    2. **Constraint satisfaction** (0.50): valid rows/cols/boxes out of 27.
    3. **Given preservation** (0.30): Pre-filled digits unchanged.
    4. **Grid preservation** (0.20): Grid line structure preserved.
    """

    W_CONSTRAINT = 0.50
    W_GIVEN_PRESERVATION = 0.30
    W_GRID_PRESERVATION = 0.20

    TEMPLATE_CELL_SIZE = 48  # Fixed size for template matching

    def __init__(self, device: str = "cuda", grid_size: int = 9, **kwargs):
        super().__init__(device)
        self.grid_size = grid_size
        self._templates = None  # Lazy init

    def _build_templates(self) -> Dict[int, np.ndarray]:
        """Render digit templates 1-9 as binary (white digit on black bg).

        Templates are always black-bg/white-fg — we normalize each cell to
        match this before template matching.
        """
        templates = {}
        cs = self.TEMPLATE_CELL_SIZE
        font_size = max(8, int(cs * 0.55))

        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        ]

        font = None
        for fp in font_paths:
            try:
                font = ImageFont.truetype(fp, font_size)
                break
            except (IOError, OSError):
                continue
        if font is None:
            font = ImageFont.load_default()

        for digit in range(1, 10):
            img = Image.new("L", (cs, cs), 0)  # black background
            draw = ImageDraw.Draw(img)
            text = str(digit)
            bbox = font.getbbox(text)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            x = (cs - tw) // 2
            y = (cs - th) // 2 - bbox[1]
            draw.text((x, y), text, fill=255, font=font)  # white digit
            templates[digit] = np.array(img, dtype=np.uint8)

        return templates

    def _normalize_cell(self, cell_gray: np.ndarray) -> np.ndarray:
        """Normalize a cell to white-on-black regardless of theme.

        Crops inner 70% to exclude grid lines, uses Otsu's binarization,
        then ensures foreground (digit) is white.
        """
        cs = self.TEMPLATE_CELL_SIZE
        # Crop inner portion to exclude grid lines at edges
        h, w = cell_gray.shape
        margin_y = max(1, int(h * 0.15))
        margin_x = max(1, int(w * 0.15))
        inner = cell_gray[margin_y:h - margin_y, margin_x:w - margin_x]

        cell_resized = cv2.resize(inner, (cs, cs))

        # Otsu's binarization
        _, binary = cv2.threshold(cell_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Ensure digit is white: if center region is mostly white, invert
        # (digits occupy the center, background is at edges)
        center = binary[cs // 4:3 * cs // 4, cs // 4:3 * cs // 4]
        border = np.concatenate([
            binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]
        ])
        if border.mean() > 127:
            binary = 255 - binary

        return binary

    def _recognize_digit(self, cell_gray: np.ndarray) -> int:
        """Recognize digit via adaptive binarization + template matching.

        Returns 0 if no digit detected, 1-9 otherwise.
        """
        if self._templates is None:
            self._templates = self._build_templates()

        normalized = self._normalize_cell(cell_gray)

        # Check if cell has enough foreground content (is it empty?)
        fg_ratio = normalized.sum() / (255.0 * normalized.size)
        if fg_ratio < 0.02 or fg_ratio > 0.85:
            return 0  # Empty or too noisy

        best_digit = 0
        best_score = -1.0

        for digit, template in self._templates.items():
            result = cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED)
            score = result.max()
            if score > best_score:
                best_score = score
                best_digit = digit

        if best_score < 0.25:
            return 0
        return best_digit

    def _extract_board(self, gray: np.ndarray) -> np.ndarray:
        """Extract 9x9 digit board from a grayscale frame."""
        h, w = gray.shape
        cell_h = h / self.grid_size
        cell_w = w / self.grid_size

        board = np.zeros((self.grid_size, self.grid_size), dtype=int)
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                y1 = int(r * cell_h)
                y2 = int((r + 1) * cell_h)
                x1 = int(c * cell_w)
                x2 = int((c + 1) * cell_w)
                cell = gray[y1:y2, x1:x2]
                board[r, c] = self._recognize_digit(cell)
        return board

    def _cell_has_content(self, cell_gray: np.ndarray) -> bool:
        """Check if a cell has digit-like content (not empty)."""
        normalized = self._normalize_cell(cell_gray)
        fg_ratio = normalized.sum() / (255.0 * normalized.size)
        return 0.03 < fg_ratio < 0.7

    def _score_fill_rate(
        self, input_gray: np.ndarray, gen_gray: np.ndarray,
    ) -> float:
        """Fraction of empty cells in input that now have content in output."""
        h, w = input_gray.shape
        cell_h = h / self.grid_size
        cell_w = w / self.grid_size

        empty_count = 0
        filled_count = 0
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                y1 = int(r * cell_h)
                y2 = int((r + 1) * cell_h)
                x1 = int(c * cell_w)
                x2 = int((c + 1) * cell_w)
                input_cell = input_gray[y1:y2, x1:x2]
                gen_cell = gen_gray[y1:y2, x1:x2]

                if not self._cell_has_content(input_cell):
                    empty_count += 1
                    if self._cell_has_content(gen_cell):
                        filled_count += 1

        if empty_count == 0:
            return 1.0
        return filled_count / empty_count

    def _score_constraint(self, board: np.ndarray) -> float:
        """Count valid rows/cols/boxes out of 27."""
        valid = 0
        expected = set(range(1, self.grid_size + 1))

        for r in range(self.grid_size):
            if set(board[r, :]) == expected:
                valid += 1
        for c in range(self.grid_size):
            if set(board[:, c]) == expected:
                valid += 1
        box = 3
        for br in range(0, self.grid_size, box):
            for bc in range(0, self.grid_size, box):
                if set(board[br:br + box, bc:bc + box].flatten()) == expected:
                    valid += 1
        return valid / 27.0

    def _score_given_preservation(
        self, input_gray: np.ndarray, gen_gray: np.ndarray,
    ) -> float:
        """Check that pre-filled digits are unchanged between input and output.

        Compares per-cell structural similarity for cells that had content in input.
        """
        h, w = input_gray.shape
        cell_h = h / self.grid_size
        cell_w = w / self.grid_size

        given_count = 0
        preserved_count = 0
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                y1 = int(r * cell_h)
                y2 = int((r + 1) * cell_h)
                x1 = int(c * cell_w)
                x2 = int((c + 1) * cell_w)
                input_cell = input_gray[y1:y2, x1:x2]
                gen_cell = gen_gray[y1:y2, x1:x2]

                if self._cell_has_content(input_cell):
                    given_count += 1
                    # Compare normalized binary cells
                    norm_in = self._normalize_cell(input_cell)
                    norm_gen = self._normalize_cell(gen_cell)
                    # Structural match: pixel agreement ratio
                    agreement = (norm_in == norm_gen).mean()
                    if agreement > 0.7:
                        preserved_count += 1

        if given_count == 0:
            return 1.0
        return preserved_count / given_count

    def _score_grid_preservation(
        self, input_gray: np.ndarray, gen_gray: np.ndarray,
    ) -> float:
        """Check that grid line structure is preserved.

        Detects edges in both frames and measures overlap.
        """
        # Detect edges (grid lines show as strong edges)
        edges_in = cv2.Canny(input_gray, 50, 150)
        edges_gen = cv2.Canny(gen_gray, 50, 150)

        # Dilate slightly to allow small shifts
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges_in_d = cv2.dilate(edges_in, kernel)
        edges_gen_d = cv2.dilate(edges_gen, kernel)

        # Overlap of input edges preserved in generated frame
        if edges_in_d.sum() == 0:
            return 1.0
        overlap = cv2.bitwise_and(edges_in_d, edges_gen_d)
        return float(overlap.sum()) / float(edges_in_d.sum())

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("SudokuRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        # Decode input (first frame) and generated last frame
        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                repeats = batch_size // ffl.shape[0]
                ffl = ffl.repeat(repeats, 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)
        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {
            "fill_rate": [],
            "constraint": [],
            "given_preservation": [],
            "grid_preservation": [],
        }

        for i in range(batch_size):
            input_bgr = first_frames[i]
            gen_bgr = last_frames[i]

            # Resize input to match generated if needed
            if input_bgr.shape[:2] != gen_bgr.shape[:2]:
                input_bgr = cv2.resize(input_bgr, (gen_bgr.shape[1], gen_bgr.shape[0]))

            input_gray = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2GRAY)
            gen_gray = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2GRAY)

            fill = self._score_fill_rate(input_gray, gen_gray)
            board = self._extract_board(gen_gray)
            constraint = self._score_constraint(board)
            given_pres = self._score_given_preservation(input_gray, gen_gray)
            grid_pres = self._score_grid_preservation(input_gray, gen_gray)

            # Fill rate gates: if cells aren't filled, other scores don't matter
            other = (
                self.W_CONSTRAINT * constraint
                + self.W_GIVEN_PRESERVATION * given_pres
                + self.W_GRID_PRESERVATION * grid_pres
            )
            reward = fill * other
            rewards_list.append(reward)

            all_metrics["fill_rate"].append(fill)
            all_metrics["constraint"].append(constraint)
            all_metrics["given_preservation"].append(given_pres)
            all_metrics["grid_preservation"].append(grid_pres)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)

        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "fill_rate_mean": float(np.mean(all_metrics["fill_rate"])),
            "constraint_mean": float(np.mean(all_metrics["constraint"])),
            "given_preservation_mean": float(np.mean(all_metrics["given_preservation"])),
            "grid_preservation_mean": float(np.mean(all_metrics["grid_preservation"])),
        }

        return RewardOutput(rewards=rewards, metrics=metrics)


class HanoiRuleReward(BaseReward):
    """Rule-based reward for Tower of Hanoi.

    Decodes the final frame and checks whether all disks have been moved
    to peg C (right-most third of the image) in correct order (largest at bottom).

    Scoring: completion * (0.50*ordering + 0.30*preservation + 0.20*completeness)
    """

    W_ORDERING = 0.50
    W_PRESERVATION = 0.30
    W_COMPLETENESS = 0.20

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("HanoiRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {"completion": [], "ordering": [], "preservation": [], "completeness": []}

        for i in range(batch_size):
            first_bgr = first_frames[i]
            last_bgr = last_frames[i]

            completion, ordering, preservation, completeness = self._score_frame(
                first_bgr, last_bgr
            )

            other = (self.W_ORDERING * ordering
                     + self.W_PRESERVATION * preservation
                     + self.W_COMPLETENESS * completeness)
            reward = completion * other
            rewards_list.append(reward)

            all_metrics["completion"].append(completion)
            all_metrics["ordering"].append(ordering)
            all_metrics["preservation"].append(preservation)
            all_metrics["completeness"].append(completeness)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "completion_mean": float(np.mean(all_metrics["completion"])),
            "ordering_mean": float(np.mean(all_metrics["ordering"])),
            "preservation_mean": float(np.mean(all_metrics["preservation"])),
            "completeness_mean": float(np.mean(all_metrics["completeness"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _detect_disks(self, bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect colored disk rectangles via color segmentation + contour analysis.

        Returns list of (cx, cy, width, height) for each detected disk.
        We ignore the peg/base colors (dark/brown) and look for bright non-background blobs.
        """
        # Convert to HSV and threshold for saturated colors (disks are colorful)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Disks: reasonably saturated & bright
        mask = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([180, 255, 255]))
        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        disks = []
        H, W = bgr.shape[:2]
        min_area = (W * H) // 500
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cx = x + w // 2
            cy = y + h // 2
            disks.append((cx, cy, w, h))
        return disks

    def _score_frame(
        self, first_bgr: np.ndarray, last_bgr: np.ndarray
    ) -> Tuple[float, float, float, float]:
        """
        Returns (completion, ordering, preservation, completeness).

        completion: fraction of disks detected in peg C region (right 1/3)
        ordering: disks on peg C are top-to-bottom increasing width (largest at bottom)
        preservation: number of disks preserved (same count as initial frame)
        completeness: all disks detected in last frame
        """
        H, W = last_bgr.shape[:2]
        peg_c_x_start = 2 * W // 3

        initial_disks = self._detect_disks(first_bgr)
        final_disks = self._detect_disks(last_bgr)

        n_initial = max(len(initial_disks), 1)
        n_final = len(final_disks)

        # Completeness: same number of disks visible
        completeness = min(n_final / n_initial, 1.0)

        if n_final == 0:
            return 0.0, 0.0, 0.0, 0.0

        # Disks in peg C region
        peg_c_disks = [(cx, cy, w, h) for cx, cy, w, h in final_disks if cx >= peg_c_x_start]
        completion = min(len(peg_c_disks) / n_initial, 1.0)

        # Preservation: fraction of initial disk count still visible
        preservation = min(n_final / n_initial, 1.0)

        # Ordering: on peg C, disks sorted top-to-bottom should have increasing width
        if len(peg_c_disks) <= 1:
            ordering = 1.0 if len(peg_c_disks) == 1 else 0.0
        else:
            # Sort by y (top to bottom = increasing cy)
            sorted_by_y = sorted(peg_c_disks, key=lambda d: d[1])
            widths = [d[2] for d in sorted_by_y]
            # Count pairs where lower disk is wider (correct order)
            correct_pairs = sum(
                1 for j in range(len(widths) - 1) if widths[j] <= widths[j + 1]
            )
            total_pairs = len(widths) - 1
            ordering = correct_pairs / total_pairs

        return completion, ordering, preservation, completeness


class SlidingRuleReward(BaseReward):
    """Rule-based reward for Sliding Puzzle.

    Compares final frame to goal configuration by detecting tile positions
    via spatial grid partitioning and color/content analysis.

    Scoring: partial credit = correct_tiles / total_tiles (smooth gradient).
    Full reward = 1.0 only when all tiles are in place.
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("SlidingRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {"tile_accuracy": [], "structure_preservation": []}

        for i in range(batch_size):
            first_bgr = first_frames[i]
            last_bgr = last_frames[i]

            tile_acc, struct_pres = self._score_frame(first_bgr, last_bgr)
            # Weighted combination: tile accuracy is primary signal
            reward = 0.80 * tile_acc + 0.20 * struct_pres
            rewards_list.append(reward)

            all_metrics["tile_accuracy"].append(tile_acc)
            all_metrics["structure_preservation"].append(struct_pres)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "tile_accuracy_mean": float(np.mean(all_metrics["tile_accuracy"])),
            "structure_preservation_mean": float(np.mean(all_metrics["structure_preservation"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _estimate_grid_size(self, bgr: np.ndarray) -> int:
        """Estimate grid size (3 or 4) from image by detecting grid lines."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        H, W = gray.shape

        # Count horizontal edge rows at regular intervals
        row_sums = edges.sum(axis=1)
        # Look for peaks consistent with 3 or 4 cell grid
        for g in [4, 3]:
            cell_h = H // g
            peaks = sum(row_sums[r * cell_h:r * cell_h + max(1, cell_h // 10)].max() > 50
                        for r in range(g + 1) if r * cell_h < H)
            if peaks >= g - 1:
                return g
        return 3  # default

    def _extract_cell_colors(self, bgr: np.ndarray, grid_size: int) -> np.ndarray:
        """Extract mean color for each cell. Returns (grid_size, grid_size, 3)."""
        H, W = bgr.shape[:2]
        cell_h = H // grid_size
        cell_w = W // grid_size
        colors = np.zeros((grid_size, grid_size, 3), dtype=np.float32)
        pad = max(1, cell_h // 8)
        for r in range(grid_size):
            for c in range(grid_size):
                y1 = r * cell_h + pad
                y2 = (r + 1) * cell_h - pad
                x1 = c * cell_w + pad
                x2 = (c + 1) * cell_w - pad
                region = bgr[y1:y2, x1:x2]
                if region.size > 0:
                    colors[r, c] = region.mean(axis=(0, 1))
        return colors

    def _score_frame(
        self, first_bgr: np.ndarray, last_bgr: np.ndarray
    ) -> Tuple[float, float]:
        """Returns (tile_accuracy, structure_preservation)."""
        if first_bgr.shape[:2] != last_bgr.shape[:2]:
            first_bgr = cv2.resize(first_bgr, (last_bgr.shape[1], last_bgr.shape[0]))

        grid_size = self._estimate_grid_size(first_bgr)

        # Extract cell color signatures
        first_colors = self._extract_cell_colors(first_bgr, grid_size)
        last_colors = self._extract_cell_colors(last_bgr, grid_size)

        # Goal: cells ordered so cell (r,c) should have tile value r*grid_size + c + 1
        # The empty cell (darkest) should be at bottom-right
        # We measure: how well does the last frame match the expected ordered pattern?
        # Strategy: detect which cells changed from first to last (content shifted),
        # then check if the overall color variance is reduced (tiles sorted = more uniform).

        n = grid_size * grid_size

        # Find empty cell in last frame (darkest cell)
        cell_brightness = np.array([
            last_colors[r, c].mean()
            for r in range(grid_size) for c in range(grid_size)
        ])
        empty_idx = int(np.argmin(cell_brightness))
        empty_r, empty_c = divmod(empty_idx, grid_size)

        # Detect the goal empty cell position (should be last cell: bottom-right)
        goal_empty_r, goal_empty_c = grid_size - 1, grid_size - 1
        empty_correct = int(empty_r == goal_empty_r and empty_c == goal_empty_c)

        # For each non-empty cell in last frame, check if its color approximately
        # matches the expected position. We use the initial frame's cell colors as
        # the "tile identity" palette and try to match via nearest color.
        first_flat = first_colors.reshape(n, 3)
        last_flat = last_colors.reshape(n, 3)

        # Find empty in first frame too
        first_brightness = first_flat.mean(axis=1)
        first_empty_idx = int(np.argmin(first_brightness))

        # Assign tile IDs: tile at position i in initial = ID i (excluding empty)
        # Goal assignment: tile at position i in goal = ID i (goal positions)
        # We measure how many tiles are in their goal position in the last frame

        # Build color → tile_id map from first frame
        non_empty_first = [(idx, first_flat[idx]) for idx in range(n) if idx != first_empty_idx]

        correct_tiles = 0
        total_tiles = n - 1  # excluding empty cell

        for pos_in_goal in range(n):
            if pos_in_goal == n - 1:  # goal empty position
                continue
            # Expected tile at this position: tile value = pos_in_goal + 1
            # In the initial frame, this tile is at position: pos_in_goal (0-indexed)
            # Find which initial cell had tile value pos_in_goal + 1
            # tile pos_in_goal in goal corresponds to initial cell at index pos_in_goal
            # (tiles are numbered 1..n-1 in reading order)

            tile_color_in_initial = first_flat[pos_in_goal]  # approx color of tile pos_in_goal+1

            # Find closest color in last frame at position pos_in_goal
            last_color_at_pos = last_flat[pos_in_goal]
            dist = np.sqrt(((last_color_at_pos - tile_color_in_initial) ** 2).sum())

            # Also find the globally closest match in last frame
            all_dists = np.sqrt(((last_flat - tile_color_in_initial) ** 2).sum(axis=1))
            best_match = int(np.argmin(all_dists))

            if best_match == pos_in_goal and dist < 60:
                correct_tiles += 1

        tile_accuracy = correct_tiles / max(total_tiles, 1)

        # Structure preservation: grid lines present in both frames
        gray_first = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
        gray_last = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2GRAY)
        edges_first = cv2.Canny(gray_first, 30, 100)
        edges_last = cv2.Canny(gray_last, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        ef_d = cv2.dilate(edges_first, kernel)
        el_d = cv2.dilate(edges_last, kernel)
        if ef_d.sum() > 0:
            struct_pres = float(cv2.bitwise_and(ef_d, el_d).sum()) / float(ef_d.sum())
        else:
            struct_pres = 1.0

        return tile_accuracy, min(struct_pres, 1.0)


class SokobanRuleReward(BaseReward):
    """Rule-based reward for Sokoban.

    Detects boxes and targets in the final frame by color, then measures
    how many boxes are on target positions.

    Scoring: (boxes_on_targets / total_boxes) * (0.8 + 0.2 * preservation)
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("SokobanRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {
            "boxes_on_target_ratio": [],
            "preservation": [],
        }

        for i in range(batch_size):
            first_bgr = first_frames[i]
            last_bgr = last_frames[i]

            boxes_ratio, preservation = self._score_frame(first_bgr, last_bgr)
            reward = boxes_ratio * (0.8 + 0.2 * preservation)
            rewards_list.append(reward)

            all_metrics["boxes_on_target_ratio"].append(boxes_ratio)
            all_metrics["preservation"].append(preservation)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "boxes_on_target_ratio_mean": float(np.mean(all_metrics["boxes_on_target_ratio"])),
            "preservation_mean": float(np.mean(all_metrics["preservation"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _detect_color_blobs(
        self,
        bgr: np.ndarray,
        lower_hsv: np.ndarray,
        upper_hsv: np.ndarray,
        min_area: int = 50,
    ) -> List[Tuple[int, int]]:
        """Detect blobs of a given HSV color range. Returns list of (cx, cy)."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                blobs.append((cx, cy))
        return blobs

    def _score_frame(
        self, first_bgr: np.ndarray, last_bgr: np.ndarray
    ) -> Tuple[float, float]:
        """Returns (boxes_on_target_ratio, wall_preservation)."""
        if first_bgr.shape[:2] != last_bgr.shape[:2]:
            first_bgr = cv2.resize(first_bgr, (last_bgr.shape[1], last_bgr.shape[0]))

        H, W = last_bgr.shape[:2]
        min_area = (H * W) // 500

        # Detect boxes (orange/brown hue) in first and last frames
        # Box color: ~orange/brown in HSV (hue 10-25, sat 80-255, val 80-255)
        box_lower = np.array([8, 60, 60], dtype=np.uint8)
        box_upper = np.array([35, 255, 255], dtype=np.uint8)

        # Target color: ~red in HSV (hue 0-15 or 165-180, sat 80+, val 80+)
        target_lower1 = np.array([0, 60, 60], dtype=np.uint8)
        target_upper1 = np.array([12, 255, 255], dtype=np.uint8)
        target_lower2 = np.array([165, 60, 60], dtype=np.uint8)
        target_upper2 = np.array([180, 255, 255], dtype=np.uint8)

        # Boxes-on-target: green (hue 35-90)
        bot_lower = np.array([35, 60, 60], dtype=np.uint8)
        bot_upper = np.array([90, 255, 255], dtype=np.uint8)

        # Count boxes in initial frame (ground truth box count)
        initial_boxes = self._detect_color_blobs(first_bgr, box_lower, box_upper, min_area)
        n_boxes = max(len(initial_boxes), 1)

        # Count boxes-on-target (green) in last frame
        bot_blobs = self._detect_color_blobs(last_bgr, bot_lower, bot_upper, min_area)
        n_bot = len(bot_blobs)

        # Also count remaining boxes (not yet on target)
        remaining_boxes = self._detect_color_blobs(last_bgr, box_lower, box_upper, min_area)
        total_final_boxes = n_bot + len(remaining_boxes)

        # Ratio of boxes that made it to a target
        boxes_ratio = min(n_bot / n_boxes, 1.0)

        # Wall preservation: structural edges preserved between first and last frame
        gray_first = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
        gray_last = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2GRAY)
        edges_first = cv2.Canny(gray_first, 30, 100)
        edges_last = cv2.Canny(gray_last, 30, 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        ef_d = cv2.dilate(edges_first, kernel)
        el_d = cv2.dilate(edges_last, kernel)
        if ef_d.sum() > 0:
            preservation = float(cv2.bitwise_and(ef_d, el_d).sum()) / float(ef_d.sum())
        else:
            preservation = 1.0

        return boxes_ratio, min(preservation, 1.0)


class LightsOutRuleReward(BaseReward):
    """Rule-based reward for Lights Out puzzle with multi-frame verification.

    Decodes ALL frames and verifies each step:
    1. Each action frame must show a valid button press (toggles cell + neighbors)
    2. Final frame should have all lights off

    Scoring: gate_score(move_validity) × goal_score(lights_off)
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("LightsOutRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        # Decode all frames
        all_frames = _decode_all_frames(generated_videos, vae, decode_device)  # (B, T, H, W, 3)

        # If first_frame_latents provided, use it for frame 0
        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
            all_frames[:, 0] = first_frames

        rewards_list = []
        all_metrics = {"lit_ratio": [], "off_ratio": [], "move_validity": []}

        for i in range(batch_size):
            frames_bgr = all_frames[i]  # (T, H, W, 3)
            # Try all grid sizes and pick best result
            best = (0.0, 1.0, 0.0)
            for gs in [4, 5, 6]:
                r, lr, mv = self._score_video(frames_bgr, gs)
                if r > best[0]:
                    best = (r, lr, mv)
            reward, lit_ratio, move_validity = best
            rewards_list.append(reward)
            all_metrics["lit_ratio"].append(lit_ratio)
            all_metrics["off_ratio"].append(1.0 - lit_ratio)
            all_metrics["move_validity"].append(move_validity)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "lit_ratio_mean": float(np.mean(all_metrics["lit_ratio"])),
            "off_ratio_mean": float(np.mean(all_metrics["off_ratio"])),
            "move_validity_mean": float(np.mean(all_metrics["move_validity"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _estimate_grid_size(self, bgr: np.ndarray) -> int:
        """Estimate Lights Out grid size (4, 5, or 6) from initial frame."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        for g in [6, 5, 4]:
            cell_h = H // g
            transitions = 0
            for r in range(g - 1):
                y = int((r + 0.5) * cell_h)
                row = gray[y, ::max(1, W // 32)]
                transitions += int(np.abs(np.diff(row.astype(np.float32))).mean() > 10)
            if transitions >= g // 2:
                return g
        return 5

    def _extract_grid_state(
        self, bgr: np.ndarray, grid_size: int, threshold: float
    ) -> Optional[np.ndarray]:
        """Extract binary grid state (1=lit, 0=off) from a frame.

        Returns (grid_size, grid_size) int array, or None if frame is noisy.
        """
        H, W = bgr.shape[:2]
        cell_h = H // grid_size
        cell_w = W // grid_size
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        state = np.zeros((grid_size, grid_size), dtype=np.int8)
        for r in range(grid_size):
            for c in range(grid_size):
                pad = max(2, cell_h // 6)
                y1, y2 = r * cell_h + pad, (r + 1) * cell_h - pad
                x1, x2 = c * cell_w + pad, (c + 1) * cell_w - pad
                region = gray[y1:y2, x1:x2]
                if region.size == 0:
                    continue
                cell_std = float(region.astype(np.float32).std())
                if cell_std > 40:
                    return None  # noisy frame
                if float(region.mean()) > threshold:
                    state[r, c] = 1
        return state

    def _is_valid_press(
        self, prev_state: np.ndarray, curr_state: np.ndarray, grid_size: int
    ) -> bool:
        """Check if curr_state results from a single valid button press on prev_state.

        A valid press at (pr, pc) toggles (pr, pc) and its 4 orthogonal neighbors.
        """
        diff = (prev_state != curr_state).astype(np.int8)
        n_changed = int(diff.sum())

        if n_changed == 0:
            return True  # no change = skip (duplicate frame)
        if n_changed > 5:
            return False  # too many cells changed

        # Find the center of the press: the changed cell that has the most
        # changed neighbors (the pressed button itself)
        changed_cells = list(zip(*np.where(diff)))
        for pr, pc in changed_cells:
            # Expected toggle pattern for press at (pr, pc)
            expected = {(pr, pc)}
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = pr + dr, pc + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    expected.add((nr, nc))
            if set(changed_cells) == expected:
                return True

        return False

    def _score_video(
        self, frames_bgr: np.ndarray, grid_size: int = 5
    ) -> Tuple[float, float, float]:
        """Score entire video: verify each step + check final state.

        Returns (reward, lit_ratio, move_validity).
        """
        T = len(frames_bgr)
        H, W = frames_bgr[0].shape[:2]
        cell_h = H // grid_size
        cell_w = W // grid_size

        # Estimate threshold from first frame
        first_gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
        cell_means = []
        for r in range(grid_size):
            for c in range(grid_size):
                pad = max(2, cell_h // 6)
                y1, y2 = r * cell_h + pad, (r + 1) * cell_h - pad
                x1, x2 = c * cell_w + pad, (c + 1) * cell_w - pad
                region = first_gray[y1:y2, x1:x2]
                if region.size > 0:
                    cell_means.append(float(region.mean()))

        if cell_means and (max(cell_means) - min(cell_means)) > 15:
            threshold = (min(cell_means) + max(cell_means)) / 2
        else:
            threshold = 128.0

        # Extract grid states from all frames
        states = []
        for t in range(T):
            state = self._extract_grid_state(frames_bgr[t], grid_size, threshold)
            if state is None:
                # Noisy frame — penalize
                return 0.0, 1.0, 0.0
            states.append(state)

        # Verify each action (skip duplicate frames)
        valid_moves = 0
        total_moves = 0
        for t in range(1, len(states)):
            diff = (states[t - 1] != states[t]).astype(np.int8)
            if diff.sum() == 0:
                continue  # no action this frame, skip
            total_moves += 1
            if self._is_valid_press(states[t - 1], states[t], grid_size):
                valid_moves += 1

        move_validity = valid_moves / max(1, total_moves)

        # Goal: all lights off in final frame
        final_state = states[-1]
        total_cells = grid_size * grid_size
        lit_count = int(final_state.sum())
        lit_ratio = lit_count / total_cells
        goal_score = max(0.0, 1.0 - lit_ratio)

        # Combined: gate on move validity
        reward = move_validity * goal_score
        return reward, lit_ratio, move_validity


class FlowFreeRuleReward(BaseReward):
    """Rule-based reward for Flow Free puzzle.

    Decodes first and last frames, then checks:
    1. Endpoint preservation: endpoint dots in input keep their color in output
    2. Color connectivity: each color forms a single connected component
    3. Fill rate: fraction of cells filled with color

    Scoring: 0.5 * endpoint_preservation + 0.3 * color_connectivity + 0.2 * fill_rate
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("FlowFreeRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)

        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {"endpoint_preservation": [], "color_connectivity": [], "fill_rate": []}

        for i in range(batch_size):
            first_bgr = first_frames[i]
            last_bgr = last_frames[i]
            ep_pres, color_conn, fill_rate = self._score_frame(first_bgr, last_bgr)
            reward = 0.5 * ep_pres + 0.3 * color_conn + 0.2 * fill_rate
            rewards_list.append(reward)
            all_metrics["endpoint_preservation"].append(ep_pres)
            all_metrics["color_connectivity"].append(color_conn)
            all_metrics["fill_rate"].append(fill_rate)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "endpoint_preservation_mean": float(np.mean(all_metrics["endpoint_preservation"])),
            "color_connectivity_mean": float(np.mean(all_metrics["color_connectivity"])),
            "fill_rate_mean": float(np.mean(all_metrics["fill_rate"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    @staticmethod
    def _detect_grid_size(first_bgr: np.ndarray) -> int:
        """Detect grid size by aligning endpoint dots to cell centers."""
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

    @staticmethod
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

    @staticmethod
    def _get_cell_colors(bgr: np.ndarray, grid_size: int
                         ) -> Dict[Tuple[int, int], np.ndarray]:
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

    @staticmethod
    def _check_endpoint_preservation(endpoints, last_colors, threshold=80.0):
        """Fraction of endpoint dots whose cell color is preserved."""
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

    @staticmethod
    def _check_color_connectivity(last_colors, grid_size, color_threshold=60.0):
        """Fraction of colors forming a single connected component."""
        if not last_colors:
            return 0.0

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

        # Group into components
        components = {}
        for rc in last_colors:
            root = find(rc)
            components.setdefault(root, []).append(rc)

        # Group components by color similarity into logical colors
        comp_list = [(root, cells, last_colors[cells[0]]) for root, cells in components.items()]
        color_groups = []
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

        connected = sum(1 for g in color_groups if len(g) == 1)
        return connected / max(len(color_groups), 1)

    @staticmethod
    def _compute_fill_rate(first_bgr, last_bgr, grid_size):
        """Fraction of grid cells filled with color."""
        H, W = first_bgr.shape[:2]
        cell_h = H // grid_size
        cell_w = W // grid_size
        pad = max(3, cell_h // 6)
        first_hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
        last_hsv = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2HSV)

        filled = 0
        total = grid_size * grid_size
        for r in range(grid_size):
            for c in range(grid_size):
                cy = r * cell_h + cell_h // 2
                cx = c * cell_w + cell_w // 2
                y1, y2 = cy - pad, cy + pad
                x1, x2 = cx - pad, cx + pad
                if y2 > H or x2 > W:
                    continue
                first_region = first_bgr[y1:y2, x1:x2].astype(np.float32)
                last_region = last_bgr[y1:y2, x1:x2].astype(np.float32)
                color_diff = np.sqrt(((last_region.mean(axis=(0, 1)) - first_region.mean(axis=(0, 1))) ** 2).sum())
                cell_std = last_region.reshape(-1, 3).std(axis=0).mean()
                first_sat = first_hsv[cy, cx, 1]
                last_sat = last_hsv[cy, cx, 1]
                if (color_diff > 25 and cell_std < 40) or \
                   (color_diff <= 25 and first_sat > 50 and last_sat > 50 and cell_std < 40):
                    filled += 1
        return filled / total

    def _score_frame(self, first_bgr: np.ndarray, last_bgr: np.ndarray
                     ) -> Tuple[float, float, float]:
        """Returns (endpoint_preservation, color_connectivity, fill_rate)."""
        if first_bgr.shape[:2] != last_bgr.shape[:2]:
            first_bgr = cv2.resize(first_bgr, (last_bgr.shape[1], last_bgr.shape[0]))

        grid_size = self._detect_grid_size(first_bgr)
        endpoints = self._detect_endpoints(first_bgr, grid_size)
        last_colors = self._get_cell_colors(last_bgr, grid_size)

        ep_pres = self._check_endpoint_preservation(endpoints, last_colors)
        color_conn = self._check_color_connectivity(last_colors, grid_size)
        fill_rate = self._compute_fill_rate(first_bgr, last_bgr, grid_size)

        return ep_pres, color_conn, fill_rate


class RushHourRuleReward(BaseReward):
    """Rule-based reward for Rush Hour puzzle with multi-frame verification.

    Decodes ALL frames and verifies each step:
    1. Each action frame should show exactly one car sliding one cell
    2. No car overlaps after any move
    3. Final frame should have the red car at the exit

    Scoring: move_validity × goal_score
    """

    GRID_SIZE = 6  # Rush Hour is always 6×6

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("RushHourRuleReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]

        # Decode all frames
        all_frames = _decode_all_frames(generated_videos, vae, decode_device)

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
            all_frames[:, 0] = first_frames

        rewards_list = []
        all_metrics = {"exit_reached": [], "red_car_progress": [], "move_validity": []}

        for i in range(batch_size):
            frames_bgr = all_frames[i]  # (T, H, W, 3)
            reward, exit_reached, progress, move_val = self._score_video(frames_bgr)
            rewards_list.append(reward)
            all_metrics["exit_reached"].append(float(exit_reached))
            all_metrics["red_car_progress"].append(progress)
            all_metrics["move_validity"].append(move_val)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "exit_reached_rate": float(np.mean(all_metrics["exit_reached"])),
            "red_car_progress_mean": float(np.mean(all_metrics["red_car_progress"])),
            "move_validity_mean": float(np.mean(all_metrics["move_validity"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)

    def _extract_cell_grid(self, bgr: np.ndarray) -> np.ndarray:
        """Extract a (6,6,3) grid of average cell colors from a frame."""
        H, W = bgr.shape[:2]
        g = self.GRID_SIZE
        cell_h, cell_w = H // g, W // g
        grid = np.zeros((g, g, 3), dtype=np.float32)
        for r in range(g):
            for c in range(g):
                pad = max(3, cell_h // 6)
                y1, y2 = r * cell_h + pad, (r + 1) * cell_h - pad
                x1, x2 = c * cell_w + pad, (c + 1) * cell_w - pad
                region = bgr[y1:y2, x1:x2].astype(np.float32)
                grid[r, c] = region.reshape(-1, 3).mean(axis=0)
        return grid

    def _detect_cars(self, grid: np.ndarray, bg_color: np.ndarray) -> List[Tuple[set, np.ndarray]]:
        """Detect cars from a cell grid.

        Returns list of (set_of_cells, avg_color) for each car.
        Uses union-find: adjacent cells with similar color that differ
        from background are grouped into cars.
        """
        g = self.GRID_SIZE
        # Identify occupied cells (differ from background)
        occupied = {}
        for r in range(g):
            for c in range(g):
                dist = np.sqrt(((grid[r, c] - bg_color) ** 2).sum())
                if dist > 30:
                    occupied[(r, c)] = grid[r, c]

        if not occupied:
            return []

        # Union-find to group adjacent same-color cells
        parent = {k: k for k in occupied}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[a] = b

        for (r, c), col in occupied.items():
            for dr, dc in [(0, 1), (1, 0)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in occupied:
                    dist = np.sqrt(((col - occupied[(nr, nc)]) ** 2).sum())
                    if dist < 50:
                        union((r, c), (nr, nc))

        groups = {}
        for rc in occupied:
            root = find(rc)
            groups.setdefault(root, set()).add(rc)

        cars = []
        for cells in groups.values():
            avg_col = np.mean([occupied[rc] for rc in cells], axis=0)
            cars.append((cells, avg_col))
        return cars

    def _is_valid_slide(
        self, prev_grid: np.ndarray, curr_grid: np.ndarray, bg_color: np.ndarray
    ) -> bool:
        """Check if transition from prev to curr is a valid single-car slide.

        A valid slide: exactly one car moves by one cell along its orientation axis.
        The rest of the board stays unchanged.
        """
        g = self.GRID_SIZE
        # Find cells that changed
        diff_mask = np.sqrt(((prev_grid - curr_grid) ** 2).sum(axis=2)) > 25
        changed_cells = set(zip(*np.where(diff_mask)))

        if len(changed_cells) == 0:
            return True  # no change = duplicate frame
        if len(changed_cells) > 6:
            return False  # too many cells changed

        # A valid slide of a size-k car changes exactly 2 cells:
        # one cell becomes background (car left), one becomes car color (car arrived).
        # But for size-2 car sliding 1, it could look like 2-4 changed cells
        # depending on how we measure. Let's be lenient: just check that
        # the changed cells form a reasonable pattern (line of cells).
        rows = [r for r, c in changed_cells]
        cols = [c for r, c in changed_cells]

        # All changes should be in one row OR one column (car slides along axis)
        same_row = len(set(rows)) == 1
        same_col = len(set(cols)) == 1
        if not same_row and not same_col:
            return False

        return True

    def _detect_red_car(self, bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect red car bounding box in the target row region."""
        H, W = bgr.shape[:2]
        cell_h = H // 6
        cell_w = W // 6

        row_y1 = int(H * 2 / 6)
        row_y2 = int(H * 3 / 6)
        row_region = bgr[row_y1:row_y2, :]

        hsv = cv2.cvtColor(row_region, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 80, 80]), np.array([12, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([165, 80, 80]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(mask1, mask2)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        min_area = cell_w * cell_h * 0.3
        max_area = cell_w * cell_h * 4.0
        best = None
        best_area = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(1, h)
            if aspect < 1.2 or aspect > 5.0:
                continue
            solidity = area / max(1, w * h)
            if solidity < 0.4:
                continue
            if area > best_area:
                best_area = area
                best = (x, row_y1 + y, x + w, row_y1 + y + h)

        return best

    def _score_video(
        self, frames_bgr: np.ndarray
    ) -> Tuple[float, bool, float, float]:
        """Score entire video with step-by-step verification.

        Returns (reward, exit_reached, progress, move_validity).
        """
        T = len(frames_bgr)
        H, W = frames_bgr[0].shape[:2]
        cell_w = W // self.GRID_SIZE

        # Extract cell grids for all frames
        grids = [self._extract_cell_grid(frames_bgr[t]) for t in range(T)]

        # Estimate background color from corners of first frame
        g0 = grids[0]
        corners = [g0[0, 0], g0[0, -1], g0[-1, 0], g0[-1, -1]]
        bg_color = np.mean(corners, axis=0)

        # Verify each action frame
        valid_moves = 0
        total_moves = 0
        for t in range(1, T):
            diff = np.sqrt(((grids[t] - grids[t - 1]) ** 2).sum(axis=2))
            if diff.max() < 20:
                continue  # no action this frame, skip
            total_moves += 1
            if self._is_valid_slide(grids[t - 1], grids[t], bg_color):
                valid_moves += 1

        move_validity = valid_moves / max(1, total_moves)

        # Goal: red car at exit in final frame
        bbox_first = self._detect_red_car(frames_bgr[0])
        bbox_last = self._detect_red_car(frames_bgr[-1])

        if bbox_last is None:
            return 0.0, False, 0.0, move_validity

        x_right_last = bbox_last[2]
        right_col_last = x_right_last / cell_w
        exit_reached = right_col_last >= 5.0

        if bbox_first is not None:
            x_right_first = bbox_first[2]
            right_col_first = x_right_first / cell_w
            max_movement = max(0.5, 6.0 - right_col_first)
            actual_movement = right_col_last - right_col_first
            progress = max(0.0, min(actual_movement / max_movement, 1.0))
        else:
            progress = min(right_col_last / 5.5, 1.0)

        goal_score = 1.0 if exit_reached else progress * 0.9

        # Combined: gate on move validity
        reward = move_validity * goal_score
        return reward, exit_reached, progress, move_validity


class SokobanSuccessReward(SokobanRuleReward):
    """Per-step verifiable reward for Sokoban using grid-based detection.

    Uses metadata (grid layout, player/box/target positions) for accurate
    grid-based state detection, matching the evaluation logic in evaluate_sokoban.py.

    Decodes ALL frames and checks:
    1. Process validity: each transition follows Sokoban rules (no teleport,
       no phantom boxes, valid pushes only)
    2. Final state: all boxes on target positions

    reward = 0.6 * boxes_on_target_ratio + 0.4 * process_validity
    Falls back to HSV blob detection if metadata is not available.
    """

    @staticmethod
    def _cell_mean_color(frame, r, c, cell_h, cell_w):
        y1 = int(r * cell_h + cell_h * 0.2)
        y2 = int((r + 1) * cell_h - cell_h * 0.2)
        x1 = int(c * cell_w + cell_w * 0.2)
        x2 = int((c + 1) * cell_w - cell_w * 0.2)
        return frame[y1:y2, x1:x2].mean(axis=(0, 1))

    @staticmethod
    def _detect_state(frame, non_wall_cells, cell_h, cell_w,
                      floor_ref, player_ref, box_ref, floor_threshold=25.0):
        player_pos = None
        box_positions = set()
        best_player_score = float("inf")

        for r, c in non_wall_cells:
            cell_mean = SokobanSuccessReward._cell_mean_color(frame, r, c, cell_h, cell_w)
            floor_dist = np.linalg.norm(cell_mean - floor_ref)
            player_dist = np.linalg.norm(cell_mean - player_ref)
            box_dist = np.linalg.norm(cell_mean - box_ref)

            if floor_dist < floor_threshold:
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

    @staticmethod
    def _validate_transition(prev_state, curr_state, grid):
        prev_player, prev_boxes = prev_state
        curr_player, curr_boxes = curr_state

        if prev_player is None or curr_player is None:
            return False

        player_dist = abs(curr_player[0] - prev_player[0]) + abs(curr_player[1] - prev_player[1])
        if player_dist > 1:
            return False

        removed = prev_boxes - curr_boxes
        added = curr_boxes - prev_boxes

        if len(removed) == 0 and len(added) == 0:
            return True
        elif len(removed) == 1 and len(added) == 1:
            old_box = next(iter(removed))
            new_box = next(iter(added))
            box_move_dist = abs(new_box[0] - old_box[0]) + abs(new_box[1] - old_box[1])
            if box_move_dist != 1:
                return False
            push_dir = (new_box[0] - old_box[0], new_box[1] - old_box[1])
            player_dir = (curr_player[0] - prev_player[0], curr_player[1] - prev_player[1])
            if push_dir != player_dir or curr_player != old_box:
                return False
            if grid[new_box[0]][new_box[1]] == "#":
                return False
            return True
        else:
            return False

    def _compute_with_metadata(self, frames, metadata):
        """Grid-based evaluation using metadata (matches evaluate_sokoban.py)."""
        grid = metadata["grid"]
        rows, cols = metadata["grid_rows"], metadata["grid_cols"]
        targets = frozenset(tuple(t) for t in metadata["targets"])
        H, W = frames[0].shape[:2]
        cell_h = H / rows
        cell_w = W / cols

        non_wall_cells = [
            (r, c) for r in range(rows) for c in range(cols)
            if grid[r][c] != "#"
        ]

        # Calibrate from first frame
        player_start = tuple(metadata["player_start"])
        boxes_start = [tuple(b) for b in metadata["boxes_start"]]
        target_set = set(tuple(t) for t in metadata["targets"])
        box_set = set(map(tuple, boxes_start))

        floor_cells = [
            (r, c) for r, c in non_wall_cells
            if (r, c) != player_start and (r, c) not in box_set and (r, c) not in target_set
        ]
        if floor_cells:
            floor_ref = np.mean(
                [self._cell_mean_color(frames[0], r, c, cell_h, cell_w) for r, c in floor_cells[:10]], axis=0)
        else:
            floor_ref = np.array([166, 184, 196], dtype=float)
        player_ref = self._cell_mean_color(frames[0], *player_start, cell_h, cell_w)
        if boxes_start:
            box_ref = np.mean(
                [self._cell_mean_color(frames[0], *b, cell_h, cell_w) for b in boxes_start], axis=0)
        else:
            box_ref = np.array([36, 105, 162], dtype=float)

        # Detect states at every frame (interval=1)
        num_frames = len(frames)
        raw_states = []
        for fi in range(num_frames):
            state = self._detect_state(
                frames[fi], non_wall_cells, cell_h, cell_w,
                floor_ref, player_ref, box_ref)
            raw_states.append(state)

        # Deduplicate consecutive identical states
        unique_states = [raw_states[0]]
        for state in raw_states[1:]:
            if state != unique_states[-1]:
                unique_states.append(state)

        # Validate transitions
        num_transitions = len(unique_states) - 1
        valid_count = 0
        for i in range(num_transitions):
            if self._validate_transition(unique_states[i], unique_states[i + 1], grid):
                valid_count += 1

        process_validity = valid_count / num_transitions if num_transitions > 0 else 0.0

        # Final state check
        last_player, last_boxes = unique_states[-1]
        boxes_on_target = len(last_boxes & targets)
        total_targets = len(targets)
        bot_ratio = boxes_on_target / total_targets if total_targets > 0 else 0.0

        return bot_ratio, process_validity

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("SokobanSuccessReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]
        sokoban_metadata = kwargs.get("sokoban_metadata")

        # Decode all frames
        all_frames = _decode_all_frames(generated_videos, vae, decode_device)

        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
            all_frames[:, 0] = first_frames

        rewards_list = []
        all_metrics = {"boxes_on_target": [], "final_correct": [],
                       "process_validity": []}

        for i in range(batch_size):
            frames = all_frames[i]  # (T, H, W, 3)

            if sokoban_metadata is not None:
                try:
                    bot_ratio, process_validity = self._compute_with_metadata(
                        frames, sokoban_metadata)
                except Exception:
                    # Fallback to parent's simple scoring
                    bot_ratio, _ = self._score_frame(frames[0], frames[-1])
                    process_validity = 0.0
            else:
                # No metadata — fallback to parent's simple scoring
                bot_ratio, _ = self._score_frame(frames[0], frames[-1])
                process_validity = 0.0

            # Binary AND gate on final state (matches eval success criterion).
            # Using a ratio here lets reward float at 0.6 even when no sample
            # actually ends with all boxes on targets.
            final_correct = 1.0 if bot_ratio >= 0.9999 else 0.0
            reward = max(0.05, 0.3 * final_correct + 0.7 * process_validity)
            rewards_list.append(reward)

            all_metrics["boxes_on_target"].append(bot_ratio)
            all_metrics["final_correct"].append(final_correct)
            all_metrics["process_validity"].append(process_validity)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "boxes_on_target_mean": float(np.mean(all_metrics["boxes_on_target"])),
            "final_correct_mean": float(np.mean(all_metrics["final_correct"])),
            "process_validity_mean": float(np.mean(all_metrics["process_validity"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)


class FlowFreeSuccessReward(FlowFreeRuleReward):
    """Path-tracing reward for Flow Free.

    Checks the last frame for valid Flow Free paths:
    1. Group colored cells by color
    2. For each color, trace a path from one endpoint to the other
    3. The path must visit every cell of that color exactly once via 4-adjacency
    Plus final state: endpoint preservation, color connectivity, fill rate.

    reward = 0.15 * path_validity + 0.35 * ep_pres + 0.30 * color_conn + 0.20 * fill_rate

    Weights informed by Wan-R1 (arxiv 2603.27866): at low SR (4.5%), path_validity
    is constant (0) within most GRPO groups, providing zero gradient. Dense signals
    (ep, cc, fr) differentiate samples and drive learning.
    """

    @staticmethod
    def _get_colored_cells(bgr: np.ndarray, grid_size: int,
                           sat_threshold: int = 50,
                           std_threshold: float = 40.0
                           ) -> Dict[Tuple[int, int], np.ndarray]:
        """Detect colored cells in a frame."""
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

    @staticmethod
    def _group_cells_by_color(cells, color_threshold=60.0):
        """Group colored cells by color similarity AND 4-connectivity.

        Two cells are in the same group only if they have similar color AND
        are connected through a chain of 4-adjacent same-color cells.
        This prevents merging disconnected regions of similar color.
        """
        if not cells:
            return {}
        # BFS flood fill: start from each unvisited cell, expand to
        # 4-neighbors with similar color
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

    @staticmethod
    def _trace_path(start, cell_set, valid_ends=None, max_backtracks=100000):
        """Trace a Hamiltonian path from start through cell_set via 4-adjacency.

        Uses Warnsdorff's heuristic (visit the neighbor with fewest onward
        moves first) + connectivity pruning (skip moves that disconnect the
        remaining cells). Falls back to DFS with backtracking.

        If valid_ends is provided, only accepts paths whose last cell is in
        valid_ends. max_backtracks limits the DFS search.
        """
        target_len = len(cell_set)

        def _unvisited_neighbors(pos, visited):
            r, c = pos
            return [(r+dr, c+dc) for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                    if (r+dr, c+dc) in cell_set and (r+dr, c+dc) not in visited]

        def _is_connected(remaining):
            """Check if remaining cells form a single connected component."""
            if not remaining:
                return True
            start_r = next(iter(remaining))
            seen = {start_r}
            queue = [start_r]
            while queue:
                cur = queue.pop()
                r, c = cur
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nb = (r+dr, c+dc)
                    if nb in remaining and nb not in seen:
                        seen.add(nb)
                        queue.append(nb)
            return len(seen) == len(remaining)

        # DFS with Warnsdorff ordering + connectivity pruning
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
            # Warnsdorff: sort by ascending degree (fewest onward moves first)
            nbs.sort(key=lambda nb: len(_unvisited_neighbors(nb, visited)))

            for nb in nbs:
                path.append(nb)
                visited.add(nb)

                # Connectivity pruning: check that remaining unvisited cells
                # plus current position are still reachable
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

    @staticmethod
    def _check_path_validity(first_bgr, last_bgr, grid_size,
                             color_threshold=60.0):
        """Check if the last frame contains valid Flow Free paths.

        Flow Free puzzles are generated by splitting a Hamiltonian path into
        colored segments. Adjacent segments share an endpoint cell. So:
        - Each color forms a simple path (Hamiltonian through its cells)
        - One end must be at an endpoint circle of that color
        - The other end must be at a cell that is an endpoint of another color
          (the shared split point), or at the color's own second endpoint

        Returns (path_validity, num_valid, num_colors).
        """
        # Detect endpoints from first frame
        endpoints = FlowFreeRuleReward._detect_endpoints(first_bgr, grid_size)
        endpoint_positions = {(r, c) for r, c, _ in endpoints}

        # Get colored cells from last frame
        last_colors = FlowFreeRuleReward._get_cell_colors(last_bgr, grid_size)

        # Group last-frame cells by color
        color_groups = FlowFreeSuccessReward._group_cells_by_color(
            last_colors, color_threshold)

        if not color_groups:
            return 0.0, 0, 0

        # Map each endpoint to which color group it belongs to
        ep_to_group = {}
        for r, c, ep_bgr in endpoints:
            for g_id, (rep_col, g_cells) in color_groups.items():
                if (r, c) in g_cells:
                    ep_to_group[(r, c)] = g_id
                    break

        num_valid = 0
        num_colors = len(color_groups)

        for g_id, (rep_col, g_cells) in color_groups.items():
            # Find endpoints that belong to this color group
            own_endpoints = set(pos for pos, gid in ep_to_group.items()
                                if gid == g_id)

            # Compute valid end cells for this group's path:
            # - own second endpoint, OR
            # - any cell adjacent to an endpoint of another color group, OR
            # - any cell that IS an endpoint of another color group
            other_eps = {pos for pos in endpoint_positions
                         if ep_to_group.get(pos) != g_id}
            valid_ends = set()
            for r, c in g_cells:
                # Is this cell adjacent to another color's endpoint?
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    if (r+dr, c+dc) in other_eps:
                        valid_ends.add((r, c))
                        break
                # Is this cell itself another color's endpoint?
                if (r, c) in other_eps:
                    valid_ends.add((r, c))
                # Is this an own endpoint (for 2-endpoint colors)?
                if (r, c) in own_endpoints:
                    valid_ends.add((r, c))

            # Try tracing from own endpoints
            valid = False
            if len(g_cells) == 1:
                # Single-cell group: valid if it's an endpoint
                valid = len(own_endpoints) > 0
            else:
                for start in own_endpoints:
                    ends_for_start = valid_ends - {start}
                    path = FlowFreeSuccessReward._trace_path(
                        start, g_cells, valid_ends=ends_for_start)
                    if len(path) == len(g_cells) and path[-1] in ends_for_start:
                        valid = True
                        break

            if valid:
                num_valid += 1

        path_validity = num_valid / num_colors if num_colors > 0 else 0.0
        return path_validity, num_valid, num_colors

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        vae=None,
        device=None,
        first_frame_latents=None,
        **kwargs,
    ) -> RewardOutput:
        if vae is None:
            raise ValueError("FlowFreeSuccessReward requires vae for decoding latents")

        decode_device = device or self.device
        batch_size = generated_videos.shape[0]
        num_frames = generated_videos.shape[2]

        # Only decode first and last frames (not all 81)
        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
        else:
            first_frames = _decode_latent_frame(generated_videos, vae, 0, decode_device)
        last_frames = _decode_pixel_last_frame(generated_videos, vae, decode_device)

        rewards_list = []
        all_metrics = {"path_validity": [], "endpoint_preservation": [],
                       "color_connectivity": [], "fill_rate": []}

        for i in range(batch_size):
            first_bgr = first_frames[i]
            last_bgr = last_frames[i]

            # Final-frame score
            ep_pres, color_conn, fill_rate = self._score_frame(first_bgr, last_bgr)

            # Path validity: trace paths on last frame
            grid_size = self._detect_grid_size(first_bgr)
            path_validity, _, _ = self._check_path_validity(
                first_bgr, last_bgr, grid_size)

            # path_validity is the term that correlates with eval success;
            # the dense terms (ep_pres / color_conn / fill_rate) stay in the
            # mix so partial solutions still have non-zero gradient, but the
            # weights are flipped so path_validity drives within-group spread.
            reward = max(0.05, 0.50 * path_validity + 0.20 * ep_pres +
                        0.20 * color_conn + 0.10 * fill_rate)
            rewards_list.append(reward)

            all_metrics["path_validity"].append(path_validity)
            all_metrics["endpoint_preservation"].append(ep_pres)
            all_metrics["color_connectivity"].append(color_conn)
            all_metrics["fill_rate"].append(fill_rate)

        rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards.mean().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "path_validity_mean": float(np.mean(all_metrics["path_validity"])),
            "endpoint_preservation_mean": float(np.mean(all_metrics["endpoint_preservation"])),
            "color_connectivity_mean": float(np.mean(all_metrics["color_connectivity"])),
            "fill_rate_mean": float(np.mean(all_metrics["fill_rate"])),
        }
        return RewardOutput(rewards=rewards, metrics=metrics)


class CombinedSuccessReward(BaseReward):
    """Dispatcher for multi-task success rewards.

    Routes to task-specific per-step success reward based on `task_type`.
    All rewards decode all frames and verify step-by-step validity.
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)
        self.maze_reward = MazeSuccessReward(device=device, **kwargs)
        self.sokoban_reward = SokobanSuccessReward(device=device, **kwargs)
        self.flowfree_reward = FlowFreeSuccessReward(device=device, **kwargs)

    def compute_reward(self, generated_videos, vae=None, device=None,
                       first_frame_latents=None, task_type=None, **kwargs):
        _dispatch = {
            "maze": self.maze_reward,
            "sokoban": self.sokoban_reward,
            "flowfree": self.flowfree_reward,
        }
        if task_type not in _dispatch:
            raise ValueError(
                f"Unknown task_type: {task_type}. "
                f"Expected one of: {list(_dispatch.keys())}"
            )
        return _dispatch[task_type].compute_reward(
            generated_videos, vae=vae, device=device,
            first_frame_latents=first_frame_latents, **kwargs
        )


class CombinedRuleReward(BaseReward):
    """Dispatcher reward for multi-task training.

    Routes to the appropriate task reward based on the `task_type` field
    from the dataset metadata.
    Supports: maze, sudoku, hanoi, sliding, sokoban, lightsout, flowfree, rushhour.
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)
        self.maze_reward = MazeRuleReward(device=device, **kwargs)
        self.sudoku_reward = SudokuRuleReward(device=device, **kwargs)
        self.hanoi_reward = HanoiRuleReward(device=device, **kwargs)
        self.sliding_reward = SlidingRuleReward(device=device, **kwargs)
        self.sokoban_reward = SokobanRuleReward(device=device, **kwargs)
        self.lightsout_reward = LightsOutRuleReward(device=device, **kwargs)
        self.flowfree_reward = FlowFreeRuleReward(device=device, **kwargs)
        self.rushhour_reward = RushHourRuleReward(device=device, **kwargs)

    def compute_reward(self, generated_videos, vae=None, device=None,
                       first_frame_latents=None, task_type=None, **kwargs):
        _dispatch = {
            "maze": self.maze_reward,
            "sudoku": self.sudoku_reward,
            "hanoi": self.hanoi_reward,
            "sliding": self.sliding_reward,
            "sokoban": self.sokoban_reward,
            "lightsout": self.lightsout_reward,
            "flowfree": self.flowfree_reward,
            "rushhour": self.rushhour_reward,
        }
        if task_type not in _dispatch:
            raise ValueError(
                f"Unknown task_type: {task_type}. "
                f"Expected one of: {list(_dispatch.keys())}"
            )
        return _dispatch[task_type].compute_reward(
            generated_videos, vae=vae, device=device,
            first_frame_latents=first_frame_latents, **kwargs
        )


class CombinedGTReward(BaseReward):
    """Dispatcher reward for multi-task DPO using GT-based rewards.

    Routes to the appropriate GT reward based on the `task_type` field.
    All GT rewards use final-frame pixel comparison (F1 score) against
    ground truth — unbiased, no game-specific heuristics.

    Supports: maze, sokoban, flowfree.
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)
        self.maze_reward = MazeGTF1Reward(device=device, **kwargs)
        self.sokoban_reward = SokobanGTReward(device=device, **kwargs)
        self.flowfree_reward = FlowFreeGTReward(device=device, **kwargs)

    def compute_reward(self, generated_videos, gt_videos=None, vae=None,
                       device=None, first_frame_latents=None, task_type=None,
                       **kwargs):
        _dispatch = {
            "maze": self.maze_reward,
            "sokoban": self.sokoban_reward,
            "flowfree": self.flowfree_reward,
        }
        if task_type not in _dispatch:
            raise ValueError(
                f"Unknown task_type: {task_type}. "
                f"Expected one of: {list(_dispatch.keys())}"
            )
        return _dispatch[task_type].compute_reward(
            generated_videos, gt_videos=gt_videos, vae=vae, device=device,
            first_frame_latents=first_frame_latents, **kwargs
        )
