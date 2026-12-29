import random
import numpy as np
import torch
from collections import deque
from typing import Tuple


class ReplayBuffer:
    """
    Experience replay memory buffer of capacity M (Lee et al. Section III-D).
    Stores transitions: (state, action_idx, reward, next_state)
    """
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state: torch.Tensor, action: int, reward: float, next_state: torch.Tensor):
        # state and next_state are tensors of shape (1, 32, 32)
        self.buffer.append((state, action, float(reward), next_state))

    def sample(self, batch_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states = zip(*batch)

        b_states = torch.stack(states).float()
        b_actions = torch.tensor(actions, dtype=torch.long)
        b_rewards = torch.tensor(rewards, dtype=torch.float32)
        b_next_states = torch.stack(next_states).float()

        return b_states, b_actions, b_rewards, b_next_states

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Proportional Prioritized Experience Replay (Schaul et al., 2016) with circular overwrite.
    Stores transitions: (state, action_idx, reward, next_state) and samples proportional to |TD error|^alpha.
    """
    def __init__(self, capacity: int = 1000, alpha: float = 0.6, eps: float = 1e-5):
        self.capacity = capacity
        self.alpha = alpha
        self.eps = eps
        self.buffer = [None] * capacity
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.max_priority = 1.0

    def push(self, state: torch.Tensor, action: int, reward: float, next_state: torch.Tensor):
        self.buffer[self.pos] = (state, action, float(reward), next_state)
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int = 32,
        beta: float = 0.4
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor]:
        if self.size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {self.size}")

        valid_priorities = self.priorities[:self.size].astype(np.float64)
        scaled = np.power(np.maximum(valid_priorities, self.eps), self.alpha)
        probs = scaled / np.sum(scaled)

        indices = np.random.choice(self.size, size=batch_size, replace=False, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states = zip(*samples)

        # Importance-sampling weights normalized to [0, 1] for stable gradients
        weights = np.power(self.size * probs[indices], -beta)
        weights = (weights / np.max(weights)).astype(np.float32)

        b_states = torch.stack(states).float()
        b_actions = torch.tensor(actions, dtype=torch.long)
        b_rewards = torch.tensor(rewards, dtype=torch.float32)
        b_next_states = torch.stack(next_states).float()
        b_weights = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)

        return b_states, b_actions, b_rewards, b_next_states, indices, b_weights

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        td_abs = np.abs(np.asarray(td_errors, dtype=np.float32).reshape(-1)) + self.eps
        for idx, priority in zip(indices, td_abs):
            p = float(priority)
            self.priorities[int(idx)] = p
            if p > self.max_priority:
                self.max_priority = p

    def __len__(self):
        return self.size
