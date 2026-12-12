from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.agent.q_network import QNetwork
from src.agent.replay_buffer import ReplayBuffer, Transition


@dataclass(frozen=True)
class DQNConfig:
    hidden_size: int = 96
    learning_rate: float = 0.0003
    gamma: float = 0.99
    batch_size: int = 32
    replay_capacity: int = 8_000
    target_sync: int = 100


class DQNAgent:
    def __init__(
        self,
        observation_size: int,
        action_sizes: tuple[int, ...],
        config: DQNConfig,
        seed: int,
    ):
        if not 0 < config.batch_size <= config.replay_capacity or config.target_sync <= 0:
            raise ValueError("Invalid batch, replay capacity, or target synchronization interval.")
        self.observation_size = observation_size
        self.action_sizes = action_sizes
        self.config = config
        self.random = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.online = QNetwork(observation_size, action_sizes, config.hidden_size)
        self.target = QNetwork(observation_size, action_sizes, config.hidden_size)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.replay = ReplayBuffer(config.replay_capacity, seed)
        self.updates = 0

    @torch.inference_mode()
    def choose_action(self, observation: np.ndarray, actions: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        if not len(actions):
            raise ValueError("The environment has no legal action.")
        if epsilon > 0 and self.random.random() < epsilon:
            return actions[self.random.integers(len(actions))]
        scores = self.online(
            torch.from_numpy(observation[None, :]),
            torch.as_tensor(actions[None, :, :], dtype=torch.long),
        )
        return actions[int(scores.argmax())]

    def learn(self) -> float | None:
        if len(self.replay) < self.config.batch_size:
            return None
        experiences = self.replay.sample(self.config.batch_size)
        observations = torch.from_numpy(np.stack([item.observation for item in experiences]))
        actions = torch.as_tensor(np.stack([item.action for item in experiences]), dtype=torch.long)
        rewards = torch.tensor([item.reward for item in experiences], dtype=torch.float32)
        predicted = self.online(observations, actions[:, None, :]).squeeze(1)
        targets = rewards + self.config.gamma * self._next_values(experiences)
        loss = F.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())

    @torch.no_grad()
    def _next_values(self, experiences: list[Transition]) -> torch.Tensor:
        # Bootstrapping uses only joint actions legal in the following state.
        # A time-limit truncation can bootstrap. Success and infeasibility cannot.
        values = torch.zeros(len(experiences))
        active = [
            index for index, item in enumerate(experiences)
            if not item.terminated and len(item.following_actions)
        ]
        if not active:
            return values

        following = [experiences[index] for index in active]
        counts = torch.tensor([len(item.following_actions) for item in following])
        width = int(counts.max())
        actions = torch.zeros((len(following), width, len(self.action_sizes)), dtype=torch.long)
        for i, item in enumerate(following):
            actions[i, :counts[i]] = torch.from_numpy(item.following_actions)

        observations = torch.from_numpy(np.stack([item.following_observation for item in following]))
        scores = self.target(observations, actions)
        padding = torch.arange(width) >= counts[:, None]
        values[active] = scores.masked_fill(padding, -torch.inf).max(dim=1).values
        return values

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "observation_size": self.observation_size,
            "action_sizes": list(self.action_sizes),
            "config": asdict(self.config),
            "weights": self.online.state_dict(),
        }, temp)
        temp.replace(path)

    @classmethod
    def load(cls, path: Path, observation_size: int, action_sizes: tuple[int, ...]) -> "DQNAgent":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["observation_size"], tuple(checkpoint["action_sizes"])) != (observation_size, action_sizes):
            raise ValueError("Checkpoint dimensions do not match the environment.")
        agent = cls(observation_size, action_sizes, DQNConfig(**checkpoint["config"]), seed=0)
        agent.online.load_state_dict(checkpoint["weights"])
        agent.target.load_state_dict(checkpoint["weights"])
        agent.online.eval()
        return agent
