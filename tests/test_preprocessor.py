import unittest
import numpy as np
import pandas as pd
from data.preprocessor import compute_bounded_returns, neutralize_training_returns


class TestPreprocessor(unittest.TestCase):
    def test_return_computation_and_clipping(self):
        prices = pd.DataFrame({
            "A": [100.0, 110.0, 150.0, 100.0],
            "B": [50.0, 45.0, 20.0, 22.0]
        })
        # Day 0 to 1 for A: +10% -> 10.0
        # Day 1 to 2 for A: +36.36% -> clipped to 20.0
        # Day 2 to 3 for A: -33.33% -> clipped to -20.0
        # Day 3: NaN
        ret = compute_bounded_returns(prices, bound=20.0)

        self.assertAlmostEqual(ret.loc[0, "A"], 10.0, places=4)
        self.assertEqual(ret.loc[1, "A"], 20.0)
        self.assertEqual(ret.loc[2, "A"], -20.0)
        self.assertTrue(pd.isna(ret.loc[3, "A"]))

    def test_return_neutralization(self):
        returns = pd.DataFrame({
            "A": [2.0, 4.0, 6.0],
            "B": [1.0, 3.0, 8.0]
        })
        neutralized, mean_val = neutralize_training_returns(returns)
        expected_mean = np.mean([2.0, 4.0, 6.0, 1.0, 3.0, 8.0])
        self.assertAlmostEqual(mean_val, expected_mean, places=4)
        self.assertAlmostEqual(float(neutralized.values.mean()), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
