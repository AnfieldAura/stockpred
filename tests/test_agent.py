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
