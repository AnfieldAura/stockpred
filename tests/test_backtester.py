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
        self.assertIn("avg_trades_per_stock_per_year", results)
        self.assertIn("market_correlation", results)
        self.assertGreater(results["annual_return_pct"], 0.0)
        # Day 0 turnover = |0.5 - 0| + |-0.5 - 0| = 1.0, Day 1 turnover = 0.0 -> avg = 0.5
        self.assertAlmostEqual(results["avg_daily_turnover"], 0.5, places=6)

    def test_sharpe_risk_free_rate(self):
        w_hist = [np.array([0.5, -0.5]), np.array([0.5, -0.5]), np.array([0.5, -0.5])]
        r_hist = [np.array([0.5, -0.5]), np.array([1.5, -1.5]), np.array([0.2, -0.2])]

        bt_zero = PortfolioBacktester(transaction_cost_zeta=0.0, risk_free_rate_annual=0.0)
        bt_rf = PortfolioBacktester(transaction_cost_zeta=0.0, risk_free_rate_annual=0.05)

        res_zero = bt_zero.simulate(w_hist, r_hist)
        res_rf = bt_rf.simulate(w_hist, r_hist)
        res_override = bt_zero.simulate(w_hist, r_hist, risk_free_rate_annual=0.05)

        self.assertGreater(res_zero["annual_sharpe"], res_rf["annual_sharpe"])
        self.assertAlmostEqual(res_rf["annual_sharpe"], res_override["annual_sharpe"], places=9)

        # Constant (flat) returns should produce 0.0 Sharpe without NaN/inf
        res_flat = bt_rf.simulate(
            [np.zeros(2), np.zeros(2)],
            [np.array([1.0, -1.0]), np.array([-0.5, 0.5])]
        )
        self.assertEqual(res_flat["annual_sharpe"], 0.0)

    def test_avg_trades_per_stock_per_year(self):
        bt = PortfolioBacktester(transaction_cost_zeta=0.0)
        # 2 stocks, 2 days
        # Day 0: both stocks change from 0 -> (0.5, -0.5) => 2 stock trades
        # Day 1: unchanged => 0 stock trades
        # TR# = (2 / 2) * (252 / 2) = 126.0
        res_hold = bt.simulate(
            [np.array([0.5, -0.5]), np.array([0.5, -0.5])],
            [np.array([1.0, -1.0]), np.array([1.0, -1.0])]
        )
        self.assertAlmostEqual(res_hold["avg_trades_per_stock_per_year"], 126.0, places=6)

        # Flipping positions on Day 1 adds 2 more stock trades => TR# = 252.0
        res_flip = bt.simulate(
            [np.array([0.5, -0.5]), np.array([-0.5, 0.5])],
            [np.array([1.0, -1.0]), np.array([1.0, -1.0])]
        )
        self.assertAlmostEqual(res_flip["avg_trades_per_stock_per_year"], 252.0, places=6)

    def test_market_correlation(self):
        bt = PortfolioBacktester(transaction_cost_zeta=0.0)
        w_hist = [
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
        ]
        r_hist = [
            np.array([1.0, 0.0]),
            np.array([-2.0, 0.0]),
            np.array([3.0, 0.0]),
            np.array([-1.0, 0.0]),
        ]
        mkt_same = np.array([1.0, -2.0, 3.0, -1.0])
        res_pos = bt.simulate(w_hist, r_hist, market_returns=mkt_same)
        self.assertAlmostEqual(res_pos["market_correlation"], 1.0, places=6)

        res_neg = bt.simulate(w_hist, r_hist, market_returns=-mkt_same)
        self.assertAlmostEqual(res_neg["market_correlation"], -1.0, places=6)

        # Default equal-weight universe mean also correlates positively here
        res_default = bt.simulate(w_hist, r_hist)
        self.assertAlmostEqual(res_default["market_correlation"], 1.0, places=6)

        # Zero-variance returns give correlation 0.0
        res_zero = bt.simulate(
            [np.zeros(2), np.zeros(2), np.zeros(2)],
            [np.array([1.0, 2.0]), np.array([-1.0, 0.5]), np.array([0.2, -0.3])]
        )
        self.assertEqual(res_zero["market_correlation"], 0.0)

    def test_min_signal_tau_filtering(self):
        # Market neutral: weak signals (|score| <= 0.2) get zeroed out
        actions = np.array([1.0, 1.0, -1.0, -1.0])
        scores = np.array([0.5, 0.1, -0.2, -0.6])
        w_neu = PortfolioBacktester.construct_market_neutral_weights(
            actions, scores=scores, min_signal_tau=0.2
        )
        self.assertAlmostEqual(float(np.sum(w_neu)), 0.0, places=6)
        self.assertAlmostEqual(float(np.sum(np.abs(w_neu))), 1.0, places=6)
        self.assertAlmostEqual(w_neu[1], 0.0, places=6)
        self.assertAlmostEqual(w_neu[2], 0.0, places=6)

        # All filtered out -> all zeros
        w_neu_flat = PortfolioBacktester.construct_market_neutral_weights(
            actions, scores=scores, min_signal_tau=1.0
        )
        self.assertTrue(np.allclose(w_neu_flat, 0.0))

        # Top/Bottom K: only longs > tau and shorts < -tau qualify
        tb_scores = np.array([0.9, 0.15, 0.05, -0.1, -0.8])
        w_tb = PortfolioBacktester.construct_top_bottom_k_weights(
            tb_scores, k_pct=40.0, min_signal_tau=0.2
        )
        self.assertAlmostEqual(float(np.sum(w_tb)), 0.0, places=6)
        self.assertAlmostEqual(float(np.sum(np.abs(w_tb))), 1.0, places=6)
        self.assertAlmostEqual(w_tb[0], 0.5, places=6)
        self.assertAlmostEqual(w_tb[4], -0.5, places=6)
        self.assertEqual(w_tb[1], 0.0)

        # One-sided scores (no shorts < -tau) -> stay flat
        w_tb_flat = PortfolioBacktester.construct_top_bottom_k_weights(
            np.array([0.9, 0.8, 0.05, -0.05]), k_pct=25.0, min_signal_tau=0.2
        )
        self.assertTrue(np.allclose(w_tb_flat, 0.0))

        # Higher tau reduces TR# on noisy signal series
        noisy_scores = [
            np.array([0.05, -0.05, 0.08, -0.08]),
            np.array([-0.06, 0.06, -0.04, 0.04]),
            np.array([0.4, -0.35, 0.02, -0.01]),
        ]
        rets = [np.array([0.5, -0.5, 0.2, -0.2])] * 3
        bt = PortfolioBacktester(transaction_cost_zeta=0.001)
        tr_no_tau = bt.simulate(
            [PortfolioBacktester.construct_top_bottom_k_weights(s, k_pct=25.0, min_signal_tau=0.0) for s in noisy_scores],
            rets
        )["avg_trades_per_stock_per_year"]
        tr_with_tau = bt.simulate(
            [PortfolioBacktester.construct_top_bottom_k_weights(s, k_pct=25.0, min_signal_tau=0.2) for s in noisy_scores],
            rets
        )["avg_trades_per_stock_per_year"]
        self.assertLess(tr_with_tau, tr_no_tau)

    def test_monte_carlo_zscore(self):
        rng = np.random.default_rng(123)
        t_days, n_stocks = 60, 6
        returns_mat = rng.normal(0.0, 2.0, size=(t_days, n_stocks))
        returns_hist = [returns_mat[t] for t in range(t_days)]

        # Oracle strategy picks positive returns long and negative returns short
        oracle_weights = [
            PortfolioBacktester.construct_market_neutral_weights(np.sign(r))
            for r in returns_hist
        ]
        bt = PortfolioBacktester(transaction_cost_zeta=0.001)
        oracle_res = bt.simulate(oracle_weights, returns_hist)

        z_mn_1 = bt.monte_carlo_zscore(
            oracle_res["annual_return_pct"], returns_hist, num_sims=200, mode="market_neutral", seed=7
        )
        z_mn_2 = bt.monte_carlo_zscore(
            oracle_res["annual_return_pct"], returns_hist, num_sims=200, mode="market_neutral", seed=7
        )
        self.assertAlmostEqual(z_mn_1["z_score"], z_mn_2["z_score"], places=9)
        self.assertGreater(z_mn_1["z_score"], 2.0)
        self.assertLess(z_mn_1["p_value"], 0.05)
        self.assertEqual(z_mn_1["num_sims"], 200)
        self.assertEqual(z_mn_1["mode"], "market_neutral")

        # Top/Bottom K mode
        z_tb = bt.monte_carlo_zscore(
            oracle_res["annual_return_pct"], returns_hist, k_pct=33.3, num_sims=100, mode="top_bottom_k", seed=7
        )
        self.assertIn("z_score", z_tb)
        self.assertGreater(z_tb["z_score"], 2.0)
        self.assertEqual(z_tb["mode"], "top_bottom_k")

        # Zero-variance returns yield Z-score 0.0
        zero_rets = [np.zeros(4) for _ in range(10)]
        z_zero = PortfolioBacktester(transaction_cost_zeta=0.0).monte_carlo_zscore(
            0.0, zero_rets, num_sims=50, mode="market_neutral", seed=1
        )
        self.assertEqual(z_zero["z_score"], 0.0)

        # Validation errors
        with self.assertRaises(ValueError):
            bt.monte_carlo_zscore(10.0, returns_hist, num_sims=0)
        with self.assertRaises(ValueError):
            bt.monte_carlo_zscore(10.0, returns_hist, mode="invalid_mode")


if __name__ == "__main__":
    unittest.main()
