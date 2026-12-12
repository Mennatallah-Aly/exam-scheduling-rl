import torch
from torch import nn


class QNetwork(nn.Module):
    """Score a legal joint action by adding its five state-dependent advantages."""

    def __init__(self, observation_size: int, action_sizes: tuple[int, ...], hidden_size: int):
        super().__init__()
        self.action_sizes = action_sizes
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden_size, 1)
        self.advantages = nn.Linear(hidden_size, sum(action_sizes))

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        # Observations [batch, features], actions [batch, candidates, 5].
        features = self.encoder(observations)
        scores = self.value(features)
        for i, values in enumerate(self.advantages(features).split(self.action_sizes, dim=1)):
            centered = values - values.mean(dim=1, keepdim=True)
            scores = scores + centered.gather(1, actions[:, :, i])
        return scores
