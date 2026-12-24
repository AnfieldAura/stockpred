import unittest
import numpy as np
import torch
from representation.chart_builder import build_chart_matrix, build_chart_tensor


class TestChartBuilder(unittest.TestCase):
    def test_matrix_dimensions_and_properties(self):
        prices = np.linspace(100, 200, 32)
        volumes = np.linspace(1000, 5000, 32)
        mat = build_chart_matrix(prices, volumes, window_size=32)

        self.assertEqual(mat.shape, (1, 32, 32))
        unique_vals = np.unique(mat)
        self.assertTrue(all(v in [0.0, 1.0] for v in unique_vals))

        # Middle 2 rows (15 and 16) must be strictly 0
        self.assertEqual(np.sum(mat[0, 15, :]), 0.0)
        self.assertEqual(np.sum(mat[0, 16, :]), 0.0)

        # Top 15 rows (0..14) should have exactly 1 active pixel per column
        price_section = mat[0, 0:15, :]
        self.assertTrue(np.all(np.sum(price_section, axis=0) == 1.0))

        # Bottom 15 rows (17..31) should have exactly 1 active pixel per column
        volume_section = mat[0, 17:32, :]
        self.assertTrue(np.all(np.sum(volume_section, axis=0) == 1.0))

    def test_tensor_conversion(self):
        prices = np.random.uniform(50, 150, 32)
        volumes = np.random.uniform(1000, 10000, 32)
        tensor = build_chart_tensor(prices, volumes, window_size=32)

        self.assertEqual(tensor.shape, (1, 1, 32, 32))
        self.assertEqual(tensor.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
