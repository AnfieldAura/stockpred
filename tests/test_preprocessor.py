import unittest
import numpy as np
import pandas as pd
from data.preprocessor import (
    compute_bounded_returns,
    neutralize_training_returns,
    rolling_std,
    rolling_downside_std,
)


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

    def test_rolling_std_hand_computed_and_shape(self):
        returns = pd.DataFrame({"A": [-2.0, 3.0, -4.0, 1.0, 2.0]})
        out = rolling_std(returns, window=3)

        self.assertEqual(out.shape, returns.shape)
        # Indices 0, 1, 2 do not have 3 strictly prior returns -> NaN
        self.assertTrue(pd.isna(out.loc[0, "A"]))
        self.assertTrue(pd.isna(out.loc[1, "A"]))
        self.assertTrue(pd.isna(out.loc[2, "A"]))

        # Index 3 uses L_0, L_1, L_2 = [-2.0, 3.0, -4.0]
        expected_3 = float(np.std([-2.0, 3.0, -4.0], ddof=1))
        self.assertAlmostEqual(out.loc[3, "A"], expected_3, places=6)

        # Index 4 uses L_1, L_2, L_3 = [3.0, -4.0, 1.0]
        expected_4 = float(np.std([3.0, -4.0, 1.0], ddof=1))
        self.assertAlmostEqual(out.loc[4, "A"], expected_4, places=6)

    def test_rolling_downside_std_hand_computed_and_all_positive(self):
        returns = pd.DataFrame({"A": [-2.0, 3.0, -4.0, 1.0, 2.0, 5.0]})
        out = rolling_downside_std(returns, window=3)

        self.assertEqual(out.shape, returns.shape)
        self.assertTrue(pd.isna(out.loc[2, "A"]))

        # Index 3 uses [-2.0, 3.0, -4.0] -> downside [-2, 0, -4] -> sqrt((4+0+16)/3)
        expected_3 = float(np.sqrt((4.0 + 0.0 + 16.0) / 3.0))
        self.assertAlmostEqual(out.loc[3, "A"], expected_3, places=6)

        # Index 5 uses [3.0, -4.0, 1.0]? No: index 5 uses L_2, L_3, L_4 = [-4.0, 1.0, 2.0]
        expected_5 = float(np.sqrt((16.0 + 0.0 + 0.0) / 3.0))
        self.assertAlmostEqual(out.loc[5, "A"], expected_5, places=6)

        # All-positive window -> downside std should be exactly 0.0 (not NaN)
        pos_returns = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]})
        pos_out = rolling_downside_std(pos_returns, window=3)
        self.assertAlmostEqual(pos_out.loc[3, "A"], 0.0, places=6)

    def test_no_lookahead_bias(self):
        base = pd.DataFrame({
            "A": [1.0, -2.0, 0.5, -1.5, 2.0, -3.0, 1.0],
            "B": [-1.0, 1.5, -0.5, 2.5, -1.0, 0.5, -2.0],
        })
        std_base = rolling_std(base, window=3)
        down_base = rolling_downside_std(base, window=3)

        # Perturb day t=4 and all future days drastically
        perturbed = base.copy()
        perturbed.loc[4:, "A"] = [-19.0, 19.0, -19.0]
        perturbed.loc[4:, "B"] = [19.0, -19.0, 19.0]

        std_pert = rolling_std(perturbed, window=3)
        down_pert = rolling_downside_std(perturbed, window=3)

        # At day t=4 (and earlier), strictly past returns are L_0..L_3, so outputs MUST be identical
        self.assertAlmostEqual(std_base.loc[3, "A"], std_pert.loc[3, "A"], places=8)
        self.assertAlmostEqual(std_base.loc[4, "A"], std_pert.loc[4, "A"], places=8)
        self.assertAlmostEqual(down_base.loc[3, "A"], down_pert.loc[3, "A"], places=8)
        self.assertAlmostEqual(down_base.loc[4, "A"], down_pert.loc[4, "A"], places=8)
        self.assertAlmostEqual(down_base.loc[4, "B"], down_pert.loc[4, "B"], places=8)


if __name__ == "__main__":
    unittest.main()
