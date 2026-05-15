"""Pure binary success rewards for GRPO.

Reward = 1 iff the generated video passes the exact same success criterion
used by the evaluation script (`src/eval/evaluate_multitask.py` +
`src/eval/evaluate_flowfree.py`); otherwise 0. No partial credit, no floor.

This is deliberately sparse: GRPO groups where every rollout fails get zero
advantage and no gradient. Intended for use on top of a decently-performing
SFT checkpoint where base success rate is already nonzero.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .base import BaseReward, RewardOutput
from .rule_reward import (
    _decode_all_frames,
    _decode_latent_frame,
    _decode_pixel_last_frame,
)

# The eval helpers live under src/eval/. Make sure the project root is on
# sys.path so `src.eval.*` imports resolve whether this module is imported
# from training code or from a test.
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.eval.evaluate_multitask import (  # noqa: E402
    compute_maze_success,
    evaluate_sokoban_process,
)
from src.eval.evaluate_flowfree import compute_flowfree_success  # noqa: E402

logger = logging.getLogger(__name__)


def _prepare_first_last(
    generated_videos: torch.Tensor,
    vae,
    device: str,
    first_frame_latents: torch.Tensor | None,
    batch_size: int,
):
    """Decode first and last pixel frames for each sample.

    Mirrors the decode pattern used by MazeSuccessReward / FlowFreeSuccessReward.
    """
    if first_frame_latents is not None:
        ffl = first_frame_latents
        if ffl.dim() == 4:
            ffl = ffl.unsqueeze(2)
        if ffl.shape[0] < batch_size:
            repeats = batch_size // ffl.shape[0]
            ffl = ffl.repeat(repeats, 1, 1, 1, 1)
        first_frames = _decode_latent_frame(ffl, vae, 0, device)
    else:
        first_frames = _decode_latent_frame(generated_videos, vae, 0, device)
    last_frames = _decode_pixel_last_frame(generated_videos, vae, device)
    return first_frames, last_frames


class MazePureSuccessReward(BaseReward):
    """Binary 1/0 maze reward using `compute_maze_success` from evaluate_multitask."""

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
            raise ValueError("MazePureSuccessReward requires vae for decoding latents")
        decode_device = device or self.device
        batch_size = generated_videos.shape[0]

        first_frames, last_frames = _prepare_first_last(
            generated_videos, vae, decode_device, first_frame_latents, batch_size
        )

        rewards = []
        connected, wall_ok = [], []
        for i in range(batch_size):
            try:
                res = compute_maze_success([first_frames[i], last_frames[i]])
            except Exception as e:
                logger.warning(f"[MazePureSuccess] sample {i} failed: {e}")
                res = {"success": 0, "connected": 0, "wall_preserved": 0}
            rewards.append(float(res["success"]))
            connected.append(res["connected"])
            wall_ok.append(res["wall_preserved"])

        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards_t.mean().item(),
            "success_rate": float(np.mean(rewards)),
            "connectivity_mean": float(np.mean(connected)),
            "wall_preserved_mean": float(np.mean(wall_ok)),
        }
        return RewardOutput(rewards=rewards_t, metrics=metrics)


class SokobanPureSuccessReward(BaseReward):
    """Binary 1/0 sokoban reward using `evaluate_sokoban_process`.

    Requires `sokoban_metadata` kwarg (grid, player_start, boxes_start,
    targets). If missing, returns 0 for every sample and logs a warning —
    the eval-aligned success check cannot run without metadata.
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
            raise ValueError("SokobanPureSuccessReward requires vae for decoding latents")
        decode_device = device or self.device
        batch_size = generated_videos.shape[0]

        all_frames = _decode_all_frames(generated_videos, vae, decode_device)

        # Overwrite frame 0 with the clean conditioning frame when available —
        # the VAE reconstruction of the first latent slot can have artifacts
        # that throw off calibration.
        if first_frame_latents is not None:
            ffl = first_frame_latents
            if ffl.dim() == 4:
                ffl = ffl.unsqueeze(2)
            if ffl.shape[0] < batch_size:
                ffl = ffl.repeat(batch_size // ffl.shape[0], 1, 1, 1, 1)
            first_frames = _decode_latent_frame(ffl, vae, 0, decode_device)
            all_frames[:, 0] = first_frames

        sokoban_metadata = kwargs.get("sokoban_metadata")
        if sokoban_metadata is None:
            logger.warning(
                "[SokobanPureSuccess] sokoban_metadata missing — returning 0 rewards"
            )
            rewards = [0.0] * batch_size
            rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
            return RewardOutput(
                rewards=rewards_t,
                metrics={"reward_mean": 0.0, "success_rate": 0.0,
                         "final_correct_mean": 0.0, "process_validity_mean": 0.0},
            )

        rewards = []
        final_correct, proc_valid = [], []
        for i in range(batch_size):
            try:
                res = evaluate_sokoban_process(list(all_frames[i]), sokoban_metadata)
            except Exception as e:
                logger.warning(f"[SokobanPureSuccess] sample {i} failed: {e}")
                res = {"success": 0, "final_correct": 0, "process_validity": 0.0}
            rewards.append(float(res["success"]))
            final_correct.append(res.get("final_correct", 0))
            proc_valid.append(res.get("process_validity", 0.0))

        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards_t.mean().item(),
            "success_rate": float(np.mean(rewards)),
            "final_correct_mean": float(np.mean(final_correct)),
            "process_validity_mean": float(np.mean(proc_valid)),
        }
        return RewardOutput(rewards=rewards_t, metrics=metrics)


class FlowFreePureSuccessReward(BaseReward):
    """Binary 1/0 flowfree reward using `compute_flowfree_success`."""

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
            raise ValueError("FlowFreePureSuccessReward requires vae for decoding latents")
        decode_device = device or self.device
        batch_size = generated_videos.shape[0]

        first_frames, last_frames = _prepare_first_last(
            generated_videos, vae, decode_device, first_frame_latents, batch_size
        )

        rewards = []
        ep, cc, fr, pv = [], [], [], []
        for i in range(batch_size):
            try:
                res = compute_flowfree_success([first_frames[i], last_frames[i]])
            except Exception as e:
                logger.warning(f"[FlowFreePureSuccess] sample {i} failed: {e}")
                res = {
                    "success": 0, "endpoint_preservation": 0.0,
                    "color_connectivity": 0.0, "fill_rate": 0.0,
                    "path_validity": 0.0,
                }
            rewards.append(float(res["success"]))
            ep.append(res.get("endpoint_preservation", 0.0))
            cc.append(res.get("color_connectivity", 0.0))
            fr.append(res.get("fill_rate", 0.0))
            pv.append(res.get("path_validity", 0.0))

        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        metrics = {
            "reward_mean": rewards_t.mean().item(),
            "success_rate": float(np.mean(rewards)),
            "endpoint_preservation_mean": float(np.mean(ep)),
            "color_connectivity_mean": float(np.mean(cc)),
            "fill_rate_mean": float(np.mean(fr)),
            "path_validity_mean": float(np.mean(pv)),
        }
        return RewardOutput(rewards=rewards_t, metrics=metrics)


class CombinedPureSuccessReward(BaseReward):
    """Dispatcher: routes to the per-task pure-success reward by `task_type`.

    Mirrors the API of `CombinedSuccessReward`, but every underlying reward
    returns a binary {0, 1} matching the eval script's success criterion.
    """

    def __init__(self, device: str = "cuda", **kwargs):
        super().__init__(device)
        self.maze_reward = MazePureSuccessReward(device=device)
        self.sokoban_reward = SokobanPureSuccessReward(device=device)
        self.flowfree_reward = FlowFreePureSuccessReward(device=device)

    def compute_reward(
        self,
        generated_videos,
        vae=None,
        device=None,
        first_frame_latents=None,
        task_type=None,
        **kwargs,
    ) -> RewardOutput:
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
            generated_videos,
            vae=vae,
            device=device,
            first_frame_latents=first_frame_latents,
            **kwargs,
        )
