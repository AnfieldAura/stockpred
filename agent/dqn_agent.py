import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from models.cnn_dqn import CNNDQNAgent
from agent.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


# Action mapping: index -> trading position value
ACTION_VALUES = [1.0, 0.0, -1.0]  # Index 0: Long (+1), 1: Neutral (0), 2: Short (-1)


class DQNAgent:
    """
    DQN Agent managing online network, frozen target network, epsilon-greedy policy,
    and Bellman loss optimization as specified in Lee et al. (2019).
    Optional Member 2 upgrades (all off by default for paper parity):
    - double_dqn: Double DQN target (online selects action, target evaluates)
    - loss_type: "mse" (paper default) or "huber" (SmoothL1Loss)
    - soft_tau: Polyak soft target update factor (> 0 enables soft updates every B steps)
    - use_per: Prioritized Experience Replay buffer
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
        device: str = "cpu",
        double_dqn: bool = False,
        loss_type: str = "mse",
        soft_tau: float = 0.0,
        use_per: bool = False,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        per_beta_frames: int = 10000
    ):
        loss_key = loss_type.lower()
        if loss_key not in ("mse", "huber"):
            raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'mse' or 'huber'.")
        if not (0.0 <= soft_tau <= 1.0):
            raise ValueError(f"soft_tau must be in [0.0, 1.0], got {soft_tau}.")

        self.gamma = gamma
        self.epsilon = 1.0
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.penalty_p = penalty_p
        self.batch_size = batch_size
        self.update_interval_b = update_interval_b
        self.target_sync_interval = update_interval_b * target_sync_c
        self.device = torch.device(device)

        self.double_dqn = double_dqn
        self.loss_type = loss_key
        self.soft_tau = soft_tau
        self.use_per = use_per
        self.per_beta_start = per_beta_start
        self.per_beta_frames = max(1, per_beta_frames)
        self.last_mean_q = 0.0

        self.online_net = CNNDQNAgent().to(self.device)
        self.target_net = copy.deepcopy(self.online_net).to(self.device)
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss() if loss_key == "mse" else nn.SmoothL1Loss()

        if use_per:
            self.replay_buffer = PrioritizedReplayBuffer(capacity=buffer_capacity, alpha=per_alpha)
        else:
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

    def _current_per_beta(self) -> float:
        frac = min(1.0, self.total_steps / self.per_beta_frames)
        return self.per_beta_start + frac * (1.0 - self.per_beta_start)

    def _compute_targets(self, rewards: torch.Tensor, next_states: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: online network selects next action, target network evaluates it
                next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                q_next = self.target_net(next_states).gather(1, next_actions)
            else:
                # Vanilla DQN (Lee et al. Eq. 2)
                q_next = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            return rewards + self.gamma * q_next

    def soft_update_target(self, tau: float = None):
        """Polyak averaging: theta* <- tau * theta + (1 - tau) * theta*."""
        alpha = self.soft_tau if tau is None else tau
        with torch.no_grad():
            for target_param, online_param in zip(self.target_net.parameters(), self.online_net.parameters()):
                target_param.data.copy_(alpha * online_param.data + (1.0 - alpha) * target_param.data)

    def train_step(self) -> float:
        """
        Performs one gradient descent step if buffer has enough samples and step matches B interval.
        Updates target network via hard copy every B * C steps (default) or Polyak soft update when soft_tau > 0.
        """
        self.total_steps += 1
        self.decay_epsilon()

        # Hard target network update every B * C steps (disabled when Polyak soft update is active)
        if self.soft_tau == 0.0 and self.total_steps % self.target_sync_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        # Parameter update every B steps
        if self.total_steps % self.update_interval_b != 0:
            return 0.0

        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        if self.use_per:
            beta = self._current_per_beta()
            states, actions, rewards, next_states, indices, is_weights = self.replay_buffer.sample(
                self.batch_size, beta=beta
            )
            is_weights = is_weights.to(self.device)
        else:
            states, actions, rewards, next_states = self.replay_buffer.sample(self.batch_size)
            indices = None
            is_weights = None

        states = states.to(self.device)
        actions = actions.to(self.device).unsqueeze(1)
        rewards = rewards.to(self.device).unsqueeze(1)
        next_states = next_states.to(self.device)

        self.online_net.train()
        # Q(S, a; theta)
        q_pred = self.online_net(states).gather(1, actions)
        self.last_mean_q = float(q_pred.detach().mean().item())

        # Target: R + gamma * Q_next
        q_target = self._compute_targets(rewards, next_states)

        if self.loss_type == "mse":
            per_sample_loss = F.mse_loss(q_pred, q_target, reduction="none")
        else:
            per_sample_loss = F.smooth_l1_loss(q_pred, q_target, reduction="none")

        if self.use_per and is_weights is not None:
            loss = (per_sample_loss * is_weights).mean()
            td_errors = (q_target - q_pred).detach().cpu().numpy()
            self.replay_buffer.update_priorities(indices, td_errors)
        else:
            loss = per_sample_loss.mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.soft_tau > 0.0:
            self.soft_update_target()

        return float(loss.item())
