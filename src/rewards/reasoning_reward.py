"""Reward factory for SDE-GRPO training.

Five reward types are exposed via `create_reward(reward_type, ...)`:

  - combined_success         — soft per-task dispatcher (paper Eq. 13/14/15)
  - combined_pure_success    — binary per-task dispatcher (paper Eq. 9/10/12)
  - maze_success             — maze-only soft reward (Eq. 13)
  - sokoban_pure_success     — sokoban-only binary success (Eq. 10)
  - flowfree_pure_success    — flowfree-only binary success (Eq. 12)
"""

from .base import BaseReward


def create_reward(reward_type: str, device: str = "cuda", **kwargs) -> BaseReward:
    """Factory function to create reward by type name."""
    from .rule_reward import MazeSuccessReward, CombinedSuccessReward
    from .pure_success_reward import (
        SokobanPureSuccessReward, FlowFreePureSuccessReward, CombinedPureSuccessReward,
    )

    reward_map = {
        "combined_success": CombinedSuccessReward,
        "combined_pure_success": CombinedPureSuccessReward,
        "maze_success": MazeSuccessReward,
        "sokoban_pure_success": SokobanPureSuccessReward,
        "flowfree_pure_success": FlowFreePureSuccessReward,
    }
    if reward_type not in reward_map:
        raise ValueError(f"Unknown reward type: {reward_type}. Available: {list(reward_map.keys())}")
    return reward_map[reward_type](device=device, **kwargs)
