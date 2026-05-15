"""Abstract base class for reward functions."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Any
import torch


@dataclass
class RewardOutput:
    """Output from reward computation."""
    rewards: torch.Tensor  # (B,) reward values
    metrics: Dict[str, float]  # Additional metrics for logging
    details: Optional[Dict[str, Any]] = None  # Detailed per-sample info


class BaseReward(ABC):
    """
    Abstract base class for reward functions.

    All reward functions should inherit from this class and implement
    the compute_reward method.
    """

    def __init__(self, device: str = "cuda"):
        """
        Initialize reward function.

        Args:
            device: Device to compute rewards on
        """
        self.device = device

    @abstractmethod
    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        **kwargs,
    ) -> RewardOutput:
        """
        Compute reward for generated videos.

        Args:
            generated_videos: (B, T, C, H, W) generated video tensor
            **kwargs: Additional arguments (ground truth, prompts, etc.)

        Returns:
            RewardOutput with rewards and metrics
        """
        pass

    def to(self, device: str) -> "BaseReward":
        """Move reward function to device."""
        self.device = device
        return self

    def __call__(
        self,
        generated_videos: torch.Tensor,
        **kwargs,
    ) -> RewardOutput:
        """Compute reward (alias for compute_reward)."""
        return self.compute_reward(generated_videos, **kwargs)


class DummyReward(BaseReward):
    """
    Dummy reward for testing.

    Returns random rewards - useful for testing training pipeline.
    """

    def __init__(self, device: str = "cuda", mean: float = 0.0, std: float = 1.0):
        super().__init__(device)
        self.mean = mean
        self.std = std

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        **kwargs,
    ) -> RewardOutput:
        batch_size = generated_videos.shape[0]

        rewards = torch.randn(batch_size, device=self.device) * self.std + self.mean

        return RewardOutput(
            rewards=rewards,
            metrics={
                "reward_mean": rewards.mean().item(),
                "reward_std": rewards.std().item(),
            }
        )


class ConstantReward(BaseReward):
    """
    Constant reward for baseline comparison.

    Returns same reward for all videos.
    """

    def __init__(self, device: str = "cuda", value: float = 1.0):
        super().__init__(device)
        self.value = value

    def compute_reward(
        self,
        generated_videos: torch.Tensor,
        **kwargs,
    ) -> RewardOutput:
        batch_size = generated_videos.shape[0]

        rewards = torch.full((batch_size,), self.value, device=self.device)

        return RewardOutput(
            rewards=rewards,
            metrics={"reward_constant": self.value}
        )
