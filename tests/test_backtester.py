import unittest
import numpy as np
from portfolio.backtester import PortfolioBacktester


class TestPortfolioBacktester(unittest.TestCase):
    def test_market_neutral_weights(self):
        # 4 companies: 2 Long (+1), 1 Neutral (0), 1 Short (-1)
        actions = np.array([1.0, 1.0, 0.0, -1.0])
        w = PortfolioBacktester.construct_market_neutral_weights(actions)

        self.assertAlmostEqual(float(np.sum(w)), 0.0, places=6)
        self.assertAlmostEqual(float(np.sum(np.abs(w))), 1.0, places=6)

    def test_top_bottom_k_weights(self):
        scores = np.array([0.9, 0.5, 0.1, -0.2, -0.8])
        # k=20% of 5 -> 1 top, 1 bottom
        w = PortfolioBacktester.construct_top_bottom_k_weights(scores, k_pct=20.0)

        self.assertAlmostEqual(float(np.sum(w)), 0.0, places=6)
        self.assertAlmostEqual(float(np.sum(np.abs(w))), 1.0, places=6)
        self.assertEqual(w[0], 0.5)   # Top stock
        self.assertEqual(w[-1], -0.5) # Bottom stock

    def test_simulation_metrics(self):
        backtester = PortfolioBacktester(transaction_cost_zeta=0.001)
        w_hist = [np.array([0.5, -0.5]), np.array([0.5, -0.5])]
        r_hist = [np.array([1.0, -1.0]), np.array([2.0, -2.0])]

        results = backtester.simulate(w_hist, r_hist)
        self.assertIn("annual_return_pct", results)
        self.assertIn("annual_sharpe", results)
        self.assertIn("max_drawdown_pct", results)
        self.assertIn("avg_daily_turnover", results)
        self.assertIn("annual_turnover", results)
        self.assertGreater(results["annual_return_pct"], 0.0)
        # Day 0 turnover = |0.5 - 0| + |-0.5 - 0| = 1.0, Day 1 turnover = 0.0 -> avg = 0.5
        self.assertAlmostEqual(results["avg_daily_turnover"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
