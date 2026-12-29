import csv
import os
import tempfile
import unittest
import numpy as np
import torch
import torch.nn as nn

from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from train import init_csv_logger, CSV_LOG_FIELDS


class _FixedQNet(nn.Module):
    """Minimal stub returning predetermined Q-values for exact target math verification."""
    def __init__(self, values):
        super().__init__()
        self._values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self._values.unsqueeze(0).expand(x.size(0), -1)


class TestDQNAgent(unittest.TestCase):
    def test_reward_calculation(self):
        agent = DQNAgent(penalty_p=0.05)
        # Long (idx 0 -> 1.0), prev Neutral (idx 1 -> 0.0), return +5%
        # Reward = 1.0 * 5.0 - 0.05 * |1.0 - 0.0| = 5.0 - 0.05 = 4.95
        r1 = agent.compute_reward(curr_action_idx=0, prev_action_idx=1, next_return_l=5.0)
        self.assertAlmostEqual(r1, 4.95, places=4)

        # Short (idx 2 -> -1.0), prev Long (idx 0 -> 1.0), return -3%
        # Reward = -1.0 * (-3.0) - 0.05 * |-1.0 - 1.0| = 3.0 - 0.10 = 2.90
        r2 = agent.compute_reward(curr_action_idx=2, prev_action_idx=0, next_return_l=-3.0)
        self.assertAlmostEqual(r2, 2.90, places=4)

    def test_vol_scaled_reward(self):
        agent = DQNAgent(penalty_p=0.05, reward_mode="vol_scaled", vol_eps=0.5)
        # Normal volatility (sigma = 2.0): (1.0 * 4.0) / 2.0 - 0.05 * 1.0 = 1.95
        r1 = agent.compute_reward(curr_action_idx=0, prev_action_idx=1, next_return_l=4.0, risk_metric=2.0)
        self.assertAlmostEqual(r1, 1.95, places=5)

        # Very low volatility (sigma = 0.1 < vol_eps=0.5): clamped to 0.5 -> (1.0 * 1.0) / 0.5 - 0.0 = 2.0
        r2 = agent.compute_reward(curr_action_idx=0, prev_action_idx=0, next_return_l=1.0, risk_metric=0.1)
        self.assertAlmostEqual(r2, 2.0, places=5)

        # Missing risk metric should raise ValueError
        with self.assertRaises(ValueError):
            agent.compute_reward(curr_action_idx=0, prev_action_idx=0, next_return_l=1.0, risk_metric=None)

    def test_downside_penalty_reward(self):
        agent = DQNAgent(penalty_p=0.05, reward_mode="downside", risk_lambda=0.5)
        # Active Long position: 1.0 * 3.0 - 0.05 * 1.0 - 0.5 * 1.0 * 2.0 = 3.0 - 0.05 - 1.0 = 1.95
        r_long = agent.compute_reward(curr_action_idx=0, prev_action_idx=1, next_return_l=3.0, risk_metric=2.0)
        self.assertAlmostEqual(r_long, 1.95, places=5)

        # Neutral position (|a_t| = 0): no downside penalty -> 0.0 - 0.05 * 1.0 - 0.0 = -0.05
        r_neu = agent.compute_reward(curr_action_idx=1, prev_action_idx=0, next_return_l=3.0, risk_metric=2.0)
        self.assertAlmostEqual(r_neu, -0.05, places=5)

    def test_step_based_epsilon_schedule(self):
        agent = DQNAgent(epsilon_min=0.1, epsilon_decay_steps=100, update_interval_b=1000)
        self.assertAlmostEqual(agent.epsilon, 1.0, places=6)

        for _ in range(50):
            agent.train_step()
        # Halfway from 1.0 to 0.1 -> 0.55
        self.assertAlmostEqual(agent.epsilon, 0.55, places=6)

        for _ in range(50):
            agent.train_step()
        # Reached epsilon_min at step 100
        self.assertAlmostEqual(agent.epsilon, 0.1, places=6)

        # Stays clamped at epsilon_min beyond decay_steps
        for _ in range(20):
            agent.train_step()
        self.assertAlmostEqual(agent.epsilon, 0.1, places=6)

    def test_training_step(self):
        agent = DQNAgent(batch_size=4, update_interval_b=1)
        # Populate buffer with dummy transitions
        for _ in range(8):
            s = torch.randn(1, 32, 32)
            s_prime = torch.randn(1, 32, 32)
            agent.replay_buffer.push(s, action=0, reward=1.0, next_state=s_prime)

        loss = agent.train_step()
        self.assertGreaterEqual(loss, 0.0)

    def test_replay_buffer_wrap_around(self):
        buf = ReplayBuffer(capacity=5)
        for i in range(9):
            buf.push(torch.zeros(1, 32, 32), action=i % 3, reward=float(i), next_state=torch.zeros(1, 32, 32))

        self.assertEqual(len(buf), 5)
        _, _, rewards, _ = buf.sample(batch_size=5)
        self.assertEqual(sorted(rewards.tolist()), [4.0, 5.0, 6.0, 7.0, 8.0])

    def test_per_wrap_around_and_priority_update(self):
        np.random.seed(7)
        buf = PrioritizedReplayBuffer(capacity=5, alpha=1.0)
        for i in range(8):
            buf.push(torch.zeros(1, 32, 32), action=0, reward=float(i), next_state=torch.zeros(1, 32, 32))

        self.assertEqual(len(buf), 5)
        # Oldest 3 (rewards 0, 1, 2) must be overwritten; remaining rewards are {3, 4, 5, 6, 7}
        stored_rewards = sorted(item[2] for item in buf.buffer)
        self.assertEqual(stored_rewards, [3.0, 4.0, 5.0, 6.0, 7.0])

        _, _, _, _, indices, is_weights = buf.sample(batch_size=3, beta=0.5)
        self.assertEqual(is_weights.shape, (3, 1))
        self.assertAlmostEqual(float(is_weights.max().item()), 1.0, places=5)
        self.assertTrue(bool((is_weights > 0.0).all()))

        buf.update_priorities(indices, np.array([10.0, 0.01, 0.01]))
        self.assertGreater(buf.priorities[int(indices[0])], buf.priorities[int(indices[1])])

    def test_double_dqn_target_math(self):
        rewards = torch.tensor([[2.0]])
        next_states = torch.zeros(1, 1, 32, 32)

        # Online picks index 0 (value 10.0); target evaluates index 0 as 1.0 vs index 2 as 9.0
        online_stub = _FixedQNet([10.0, 0.0, 5.0])
        target_stub = _FixedQNet([1.0, 0.0, 9.0])

        vanilla = DQNAgent(gamma=0.99, double_dqn=False)
        vanilla.online_net = online_stub
        vanilla.target_net = target_stub
        # Vanilla target: 2.0 + 0.99 * max(1.0, 0.0, 9.0) = 10.91
        self.assertAlmostEqual(float(vanilla._compute_targets(rewards, next_states).item()), 10.91, places=5)

        ddqn = DQNAgent(gamma=0.99, double_dqn=True)
        ddqn.online_net = online_stub
        ddqn.target_net = target_stub
        # Double DQN target: 2.0 + 0.99 * target[argmax(online)=0] = 2.0 + 0.99 * 1.0 = 2.99
        self.assertAlmostEqual(float(ddqn._compute_targets(rewards, next_states).item()), 2.99, places=5)

    def test_huber_loss_and_invalid_loss_type(self):
        with self.assertRaises(ValueError):
            DQNAgent(loss_type="invalid")

        torch.manual_seed(0)
        agent_mse = DQNAgent(batch_size=4, update_interval_b=1, loss_type="mse")
        agent_huber = DQNAgent(batch_size=4, update_interval_b=1, loss_type="huber")
        agent_huber.online_net.load_state_dict(agent_mse.online_net.state_dict())
        agent_huber.target_net.load_state_dict(agent_mse.target_net.state_dict())

        for _ in range(4):
            s = torch.randn(1, 32, 32)
            s_next = torch.randn(1, 32, 32)
            # Large outlier reward so Huber < MSE clearly
            agent_mse.replay_buffer.push(s, action=0, reward=20.0, next_state=s_next)
            agent_huber.replay_buffer.push(s, action=0, reward=20.0, next_state=s_next)

        loss_mse = agent_mse.train_step()
        loss_huber = agent_huber.train_step()
        self.assertGreater(loss_mse, loss_huber)
        self.assertGreater(loss_huber, 0.0)

    def test_soft_tau_polyak_update(self):
        agent = DQNAgent(soft_tau=0.25)
        with torch.no_grad():
            for p_on, p_tg in zip(agent.online_net.parameters(), agent.target_net.parameters()):
                p_on.fill_(4.0)
                p_tg.fill_(0.0)

        agent.soft_update_target()
        for p_tg in agent.target_net.parameters():
            self.assertTrue(torch.allclose(p_tg, torch.full_like(p_tg, 1.0), atol=1e-6))

        with self.assertRaises(ValueError):
            DQNAgent(soft_tau=1.5)

    def test_per_training_step(self):
        agent = DQNAgent(batch_size=4, update_interval_b=1, use_per=True, double_dqn=True, loss_type="huber", soft_tau=0.05)
        self.assertIsInstance(agent.replay_buffer, PrioritizedReplayBuffer)
        for i in range(6):
            agent.replay_buffer.push(torch.randn(1, 32, 32), action=i % 3, reward=float(i - 2), next_state=torch.randn(1, 32, 32))

        loss = agent.train_step()
        self.assertGreaterEqual(loss, 0.0)
        self.assertTrue(np.isfinite(agent.last_mean_q))

    def test_csv_logger_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "sub", "metrics.csv")
            f, writer = init_csv_logger(log_path)
            writer.writerow({
                "step": 100,
                "avg_loss": 0.123456,
                "epsilon": 0.99,
                "mean_q": 0.45,
                "buffer_size": 100
            })
            f.close()

            with open(log_path, mode="r", encoding="utf-8") as rf:
                rows = list(csv.DictReader(rf))
            self.assertEqual(list(rows[0].keys()), CSV_LOG_FIELDS)
            self.assertEqual(rows[0]["step"], "100")
            self.assertEqual(rows[0]["buffer_size"], "100")


if __name__ == "__main__":
    unittest.main()
