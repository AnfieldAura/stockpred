import random
import torch
from collections import deque
from typing import Tuple


class ReplayBuffer:
    """
    Experience replay memory buffer of capacity M (Lee et al. Section III-D).
    Stores transitions: (state, action_idx, reward, next_state)
    """
    def __init__(self, capacity: int = 1000):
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
