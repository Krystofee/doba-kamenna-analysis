"""
Stone Age ML – Linear Q-learning agent.

Simple baseline: Q(s,a) = w_a · φ(s) for each action a.
Faster to train than DQN, good for comparison.
"""
from __future__ import annotations

import os
import random
from typing import List, Optional

import numpy as np


class LinearQLAgent:
    """
    Linear Q-learning with per-action weight vectors.
    Q(s, a) = w[a] @ features(s)
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 0.01,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 5_000,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Weight matrix: (action_dim, state_dim)
        self.weights = np.zeros((action_dim, state_dim), dtype=np.float32)
        self.bias = np.zeros(action_dim, dtype=np.float32)
        self.steps = 0

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Compute Q-values for all actions."""
        return self.weights @ state + self.bias

    def act(self, state: np.ndarray, mask: List[bool], epsilon: float = 0.0) -> int:
        valid = [i for i, m in enumerate(mask) if m]
        if not valid:
            return 0

        if random.random() < epsilon:
            return random.choice(valid)

        qv = self.q_values(state)
        qv[~np.array(mask)] = -np.inf
        return int(np.argmax(qv))

    def get_epsilon(self) -> float:
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            max(0, 1 - self.steps / self.epsilon_decay)

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_mask: List[bool],
    ) -> float:
        """One-step Q-learning update. Returns TD error."""
        q_current = self.weights[action] @ state + self.bias[action]

        if done:
            q_target = reward
        else:
            next_qv = self.q_values(next_state)
            next_qv[~np.array(next_mask)] = -np.inf
            q_target = reward + self.gamma * np.max(next_qv)

        td_error = q_target - q_current

        # Gradient update
        self.weights[action] += self.lr * td_error * state
        self.bias[action] += self.lr * td_error

        self.steps += 1
        return abs(td_error)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        np.savez(path, weights=self.weights, bias=self.bias, steps=self.steps)

    def load(self, path: str):
        if not path.endswith('.npz'):
            path = path + '.npz'
        data = np.load(path)
        self.weights = data["weights"]
        self.bias = data["bias"]
        self.steps = int(data["steps"])
