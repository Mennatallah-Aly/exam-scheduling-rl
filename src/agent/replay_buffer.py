from dataclasses import dataclass
from random import Random

import numpy as np


@dataclass(frozen=True)
class Transition:
    observation: np.ndarray
    action: np.ndarray
    reward: float
    following_observation: np.ndarray
    following_actions: np.ndarray
    terminated: bool


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive.")
        self.capacity = capacity
        self.data: list[Transition] = []
        self.next_index = 0
        self.random = Random(seed)

    def __len__(self) -> int:
        return len(self.data)

    def add(self, transition: Transition) -> None:
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.next_index] = transition
        self.next_index = (self.next_index + 1) % self.capacity

    def sample(self, size: int) -> list[Transition]:
        return self.random.sample(self.data, size)
