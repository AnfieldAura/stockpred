import unittest
import torch
from models.cnn_dqn import (
    ARCHITECTURE_SPECS,
    CNNDQNAgent,
    build_cnn_dqn,
    summarize_model_parameters,
)


class TestCNNDQN(unittest.TestCase):
    def test_forward_pass_and_parameter_count(self):
        model = CNNDQNAgent(in_channels=1, num_actions=3)
        model.eval()

        dummy_batch = torch.randn(4, 1, 32, 32)
        with torch.no_grad():
            output = model(dummy_batch)

        # Check shape
        self.assertEqual(output.shape, (4, 3))

        # Check parameter count (exact L6 16x32 paper architecture)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(total_params, 111219)
        self.assertLess(total_params, 150000)
        print(f"\nModel Total Trainable Parameters: {total_params:,}")

    def test_table10_ablation_variants(self):
        dummy_batch = torch.randn(4, 1, 32, 32)
        for arch_name in ("L6_8x16", "L6_16x32", "L6_32x64", "L4_16x32"):
            self.assertIn(arch_name, ARCHITECTURE_SPECS)
            model = build_cnn_dqn(arch_name=arch_name, in_channels=1, num_actions=3, input_size=32)
            model.eval()
            with torch.no_grad():
                out = model(dummy_batch)
            self.assertEqual(out.shape, (4, 3))

            summary = summarize_model_parameters(model)
            self.assertEqual(summary["total_params"], summary["trainable_params"])
            self.assertEqual(sum(p for _, _, p in summary["layers"]), summary["total_params"])

        # Default factory must return exact baseline CNNDQNAgent
        default_model = build_cnn_dqn("L6_16x32")
        self.assertIsInstance(default_model, CNNDQNAgent)

        # Smaller variant < default < larger variant
        p_small = summarize_model_parameters(build_cnn_dqn("L6_8x16"))["total_params"]
        p_base = summarize_model_parameters(build_cnn_dqn("L6_16x32"))["total_params"]
        p_large = summarize_model_parameters(build_cnn_dqn("L6_32x64"))["total_params"]
        self.assertLess(p_small, p_base)
        self.assertLess(p_base, p_large)

        with self.assertRaises(ValueError):
            build_cnn_dqn("UNKNOWN_ARCH")


if __name__ == "__main__":
    unittest.main()
