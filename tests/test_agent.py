import unittest
import torch
from agent.dqn_agent import DQNAgent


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


if __name__ == "__main__":
    unittest.main()
