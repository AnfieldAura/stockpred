import copy
import random
import torch
import torch.nn as nn
import torch.optim as optim
from models.cnn_dqn import CNNDQNAgent
from agent.replay_buffer import ReplayBuffer


# Action mapping: index -> trading position value
ACTION_VALUES = [1.0, 0.0, -1.0]  # Index 0: Long (+1), 1: Neutral (0), 2: Short (-1)


class DQNAgent:
    """
    DQN Agent managing online network, frozen target network, epsilon-greedy policy,
    and Bellman loss optimization as specified in Lee et al. (2019).
    """
    def __init__(
        self,
        learning_rate: float = 1e-5,
        gamma: float = 0.99,
        epsilon_min: float = 0.1,
        epsilon_decay: float = 0.999999,
        penalty_p: float = 0.05,
        buffer_capacity: int = 1000,
        batch_size: int = 32,
        update_interval_b: int = 10,
        target_sync_c: int = 1000,
        device: str = "cpu"
    ):
        self.gamma = gamma
        self.epsilon = 1.0
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.penalty_p = penalty_p
        self.batch_size = batch_size
        self.update_interval_b = update_interval_b
        self.target_sync_interval = update_interval_b * target_sync_c
        self.device = torch.device(device)

        self.online_net = CNNDQNAgent().to(self.device)
        self.target_net = copy.deepcopy(self.online_net).to(self.device)
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        self.total_steps = 0

    def select_action_idx(self, state: torch.Tensor, use_epsilon: bool = True) -> int:
        """
        Epsilon-greedy selection on state tensor of shape (1, 1, 32, 32) or (1, 32, 32).
        Returns action index (0: Long, 1: Neutral, 2: Short).
        """
        if use_epsilon and random.random() < self.epsilon:
            return random.randint(0, 2)

        if state.dim() == 3:
            state = state.unsqueeze(0)

        self.online_net.eval()
        with torch.no_grad():
            q_values = self.online_net(state.to(self.device))
            action_idx = int(torch.argmax(q_values, dim=1).item())
        return action_idx

    def get_action_value(self, action_idx: int) -> float:
        """Converts action index (0, 1, 2) to scalar position (1.0, 0.0, -1.0)."""
        return ACTION_VALUES[action_idx]

    def compute_reward(self, curr_action_idx: int, prev_action_idx: int, next_return_l: float) -> float:
        """
        Calculates reward r^c_t = a^c_t * L^c_t - P * |a^c_t - a^c_{t-1}| (Equation 3).
        """
        curr_act = self.get_action_value(curr_action_idx)
        prev_act = self.get_action_value(prev_action_idx)
        reward = curr_act * next_return_l - self.penalty_p * abs(curr_act - prev_act)
        return float(reward)

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train_step(self) -> float:
        """
        Performs one gradient descent step if buffer has enough samples and step matches B interval.
        Syncs target network if step matches B * C interval.
        """
        self.total_steps += 1
        self.decay_epsilon()

        # Target network update every B * C steps
        if self.total_steps % self.target_sync_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        # Parameter update every B steps
        if self.total_steps % self.update_interval_b != 0:
            return 0.0

        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states = self.replay_buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device).unsqueeze(1)
        rewards = rewards.to(self.device).unsqueeze(1)
        next_states = next_states.to(self.device)

        self.online_net.train()
        # Q(S, a; theta)
        q_pred = self.online_net(states).gather(1, actions)

        # Target: R + gamma * max_a' Q(S', a'; theta*)
        with torch.no_grad():
            q_next_max = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            q_target = rewards + self.gamma * q_next_max

        loss = self.loss_fn(q_pred, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())
