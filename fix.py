import torch
import torch.nn as nn

class RewardWeighting(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale

    def forward(self, reward_tensor):
        return reward_tensor * self.scale

if __name__ == "__main__":
    model = RewardWeighting(scale=2.0)
    input_tensor = torch.randn(2, 8, 64)
    output = model(input_tensor)
    print(output.mean())