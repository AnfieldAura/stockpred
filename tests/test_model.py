import unittest
import torch
from models.cnn_dqn import CNNDQNAgent


class TestCNNDQN(unittest.TestCase):
    def test_forward_pass_and_parameter_count(self):
        model = CNNDQNAgent(in_channels=1, num_actions=3)
        model.eval()

        dummy_batch = torch.randn(4, 1, 32, 32)
        with torch.no_grad():
            output = model(dummy_batch)

        # Check shape
        self.assertEqual(output.shape, (4, 3))

        # Check parameter count (should be lightweight, < 150k params)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertLess(total_params, 150000)
        print(f"\nModel Total Trainable Parameters: {total_params:,}")


if __name__ == "__main__":
    unittest.main()
