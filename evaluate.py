import argparse
import numpy as np
import pandas as pd
import torch

from models.cnn_dqn import CNNDQNAgent
from representation.chart_builder import build_chart_tensor
from portfolio.backtester import PortfolioBacktester
from data.fetcher import fetch_stock_data, filter_liquid_stocks
from data.preprocessor import compute_bounded_returns


def evaluate_dqn(
    checkpoint_path="models/dqn_checkpoint.pt",
    test_start="2023-01-01",
    test_end="2023-12-31",
    k_pct=20.0
):
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    tickers = checkpoint.get("valid_tickers", ["AAPL", "MSFT", "GOOGL"])
    window_size = checkpoint.get("window_size", 32)

    model = CNNDQNAgent()
    model.load_state_dict(checkpoint["online_net"])
    model.eval()

    print(f"Fetching out-of-sample test data ({test_start} to {test_end}) for {len(tickers)} stocks...")
    close_raw, vol_raw = fetch_stock_data(tickers, test_start, test_end)
    close_df, vol_df = filter_liquid_stocks(close_raw, vol_raw)
    valid_tickers = list(close_df.columns)
    num_stocks = len(valid_tickers)

    returns_df = compute_bounded_returns(close_df, bound=20.0)

    prices_mat = close_df.values.astype(np.float32)
    vols_mat = vol_df.values.astype(np.float32)
    returns_mat = returns_df.values.astype(np.float32)

    total_days = len(close_df)
    eval_start_day = window_size - 1
    eval_end_day = total_days - 2

    neu_weights_hist = []
    topbot_weights_hist = []
    actual_returns_hist = []
    correct_directional_predictions = 0
    total_active_predictions = 0

    print(f"Evaluating across {eval_end_day - eval_start_day + 1} trading days...")

    with torch.no_grad():
        for t in range(eval_start_day, eval_end_day + 1):
            day_tensors = []
            for c in range(num_stocks):
                p_slice = prices_mat[t - window_size + 1 : t + 1, c]
                v_slice = vols_mat[t - window_size + 1 : t + 1, c]
                tensor = build_chart_tensor(p_slice, v_slice, window_size)
                day_tensors.append(tensor.squeeze(0))

            # Batch evaluate all stocks for day t: (N, 1, 32, 32)
            batch = torch.stack(day_tensors)
            q_values = model(batch).cpu().numpy()  # shape (N, 3): [Long, Neutral, Short]

            # 1. Market Neutral actions: argmax Q
            action_indices = np.argmax(q_values, axis=1)
            # Map index: 0 -> +1 (Long), 1 -> 0 (Neutral), 2 -> -1 (Short)
            action_map = np.array([1.0, 0.0, -1.0])
            actions = action_map[action_indices]

            # 2. Top/Bottom K score: Q_Long - Q_Short
            scores = q_values[:, 0] - q_values[:, 2]

            # Compute portfolio weights
            w_neu = PortfolioBacktester.construct_market_neutral_weights(actions)
            w_topbot = PortfolioBacktester.construct_top_bottom_k_weights(scores, k_pct=k_pct)

            neu_weights_hist.append(w_neu)
            topbot_weights_hist.append(w_topbot)

            actual_ret = returns_mat[t, :]
            actual_returns_hist.append(actual_ret)

            # Directional accuracy (ignoring Neutral actions, paper Section IV-B)
            for c in range(num_stocks):
                act = actions[c]
                ret = actual_ret[c]
                if act != 0 and not np.isnan(ret):
                    total_active_predictions += 1
                    if (act > 0 and ret > 0) or (act < 0 and ret < 0):
                        correct_directional_predictions += 1

    acc = (correct_directional_predictions / max(1, total_active_predictions)) * 100.0

    print("\n" + "=" * 65)
    print(f"OUT-OF-SAMPLE EVALUATION RESULTS ({test_start} to {test_end})")
    print("=" * 65)
    print(f"Directional Prediction Accuracy (Acc): {acc:.2f}% (Total active signals: {total_active_predictions})")

    # Evaluate backtest under different transaction fees
    for zeta_label, zeta in [("0.0% (No Fee)", 0.0), ("0.1%", 0.001), ("0.2%", 0.002)]:
        bt = PortfolioBacktester(transaction_cost_zeta=zeta)
        res_neu = bt.simulate(neu_weights_hist, actual_returns_hist)
        res_tb = bt.simulate(topbot_weights_hist, actual_returns_hist)

        print(f"\n--- Transaction Cost: {zeta_label} ---")
        print(f"  [Market Neutral Portfolio]:")
        print(f"    Annual Return: {res_neu['annual_return_pct']:6.2f}% | Sharpe: {res_neu['annual_sharpe']:5.2f} | MDD: {res_neu['max_drawdown_pct']:6.2f}%")
        print(f"  [Top/Bottom {k_pct:.0f}% Portfolio]:")
        print(f"    Annual Return: {res_tb['annual_return_pct']:6.2f}% | Sharpe: {res_tb['annual_sharpe']:5.2f} | MDD: {res_tb['max_drawdown_pct']:6.2f}%")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DQN Model on Out-of-sample data")
    parser.add_argument("--checkpoint", type=str, default="models/dqn_checkpoint.pt")
    parser.add_argument("--start", type=str, default="2023-01-01")
    parser.add_argument("--end", type=str, default="2023-12-31")
    parser.add_argument("--k", type=float, default=20.0)
    args = parser.parse_args()

    evaluate_dqn(args.checkpoint, args.start, args.end, args.k)
