import os
import tempfile
import unittest
import torch

from train import set_seed
from models.cnn_dqn import CNNDQNAgent
from run_experiments import build_experiment_grid, make_run_id, append_result_row, load_completed_runs, CSV_COLUMNS
from aggregate_results import aggregate_csv


class TestM1Pipeline(unittest.TestCase):
    def test_seed_reproducibility(self):
        set_seed(123)
        m1 = CNNDQNAgent()
        w1 = next(m1.parameters()).detach().clone()

        set_seed(123)
        m2 = CNNDQNAgent()
        w2 = next(m2.parameters()).detach().clone()

        self.assertTrue(torch.equal(w1, w2))

    def test_experiment_grid_counts(self):
        grid = build_experiment_grid(["T1", "T2", "T3"], seeds=[42, 43, 44], steps=25000)
        # T1: 3 rewards x 3 seeds = 9
        # T2: 5 penalties x 3 seeds = 15
        # T3: 3 eps schedules x 3 seeds = 9
        self.assertEqual(len(grid), 33)

    def test_resume_and_aggregation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "exp.csv")
            out_md = os.path.join(tmpdir, "tables.md")

            for seed, ret_val in [(42, 10.0), (43, 14.0)]:
                rid = make_run_id("T1_reward", "downside", 0.05, 0.5, 0.6, seed, 1000)
                row = {col: 0.0 for col in CSV_COLUMNS}
                row.update({
                    "experiment": "T1_reward",
                    "run_id": rid,
                    "split": "val",
                    "reward_mode": "downside",
                    "penalty_p": 0.05,
                    "risk_lambda": 0.5,
                    "eps_schedule": 0.6,
                    "seed": seed,
                    "steps": 1000,
                    "device": "cpu",
                    "mn_ret_0pct": ret_val,
                    "mn_ret_01pct": ret_val - 1.0,
                    "mn_sharpe_01pct": 1.2,
                    "mn_mdd_01pct": -5.0,
                    "tb_ret_01pct": ret_val,
                    "tb_sharpe_01pct": 1.5,
                    "avg_trades_per_stock_yr": 40.0,
                    "acc_pct": 53.0,
                })
                append_result_row(csv_path, row)

            completed = load_completed_runs(csv_path)
            self.assertEqual(len(completed), 2)

            md = aggregate_csv(csv_path, out_md)
            self.assertTrue(os.path.exists(out_md))
            self.assertIn("Table T1: Reward Formulation Comparison", md)
            # Mean of 10.0 and 14.0 is 12.00
            self.assertIn("12.00", md)


if __name__ == "__main__":
    unittest.main()
