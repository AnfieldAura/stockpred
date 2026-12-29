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
    k_pct=20.0,
    verbose=True
):
    if verbose:
        print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    tickers = checkpoint.get("valid_tickers", ["AAPL", "MSFT", "GOOGL"])
    window_size = checkpoint.get("window_size", 32)

    model = CNNDQNAgent()
    model.load_state_dict(checkpoint["online_net"])
    model.eval()

    if verbose:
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
    prev_actions = None
    total_position_changes = 0

    num_eval_days = eval_end_day - eval_start_day + 1
    if verbose:
        print(f"Evaluating across {num_eval_days} trading days...")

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

            # Track position changes (proxy for trades per stock per year, paper Table III)
            if prev_actions is not None:
                total_position_changes += int(np.sum(actions != prev_actions))
            prev_actions = actions.copy()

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
    avg_trades_per_stock_yr = (
        (total_position_changes / max(1, num_stocks)) * (252.0 / max(1, num_eval_days))
    )

    if verbose:
        print("\n" + "=" * 65)
        print(f"OUT-OF-SAMPLE EVALUATION RESULTS ({test_start} to {test_end})")
        print("=" * 65)
        print(
            f"Directional Prediction Accuracy (Acc): {acc:.2f}% "
            f"(Total active signals: {total_active_predictions} | "
            f"Avg trades/stock/yr: {avg_trades_per_stock_yr:.1f})"
        )

    results_by_fee = {}
    # Evaluate backtest under different transaction fees
    for zeta_key, zeta_label, zeta in [
        ("0.0%", "0.0% (No Fee)", 0.0),
        ("0.1%", "0.1%", 0.001),
        ("0.2%", "0.2%", 0.002),
    ]:
        bt = PortfolioBacktester(transaction_cost_zeta=zeta)
        res_neu = bt.simulate(neu_weights_hist, actual_returns_hist)
        res_tb = bt.simulate(topbot_weights_hist, actual_returns_hist)
        results_by_fee[zeta_key] = {
            "market_neutral": res_neu,
            "top_bottom_k": res_tb,
        }

        if verbose:
            print(f"\n--- Transaction Cost: {zeta_label} ---")
            print(f"  [Market Neutral Portfolio]:")
            print(
                f"    Annual Return: {res_neu['annual_return_pct']:6.2f}% | "
                f"Sharpe: {res_neu['annual_sharpe']:5.2f} | "
                f"MDD: {res_neu['max_drawdown_pct']:6.2f}% | "
                f"Daily Turnover: {res_neu['avg_daily_turnover']:.3f}"
            )
            print(f"  [Top/Bottom {k_pct:.0f}% Portfolio]:")
            print(
                f"    Annual Return: {res_tb['annual_return_pct']:6.2f}% | "
                f"Sharpe: {res_tb['annual_sharpe']:5.2f} | "
                f"MDD: {res_tb['max_drawdown_pct']:6.2f}% | "
                f"Daily Turnover: {res_tb['avg_daily_turnover']:.3f}"
            )
    if verbose:
        print("=" * 65)

    return {
        "checkpoint_path": checkpoint_path,
        "test_start": test_start,
        "test_end": test_end,
        "k_pct": k_pct,
        "num_eval_days": num_eval_days,
        "directional_acc_pct": acc,
        "total_active_predictions": total_active_predictions,
        "avg_trades_per_stock_yr": avg_trades_per_stock_yr,
        "results_by_fee": results_by_fee,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DQN Model on Out-of-sample data")
    parser.add_argument("--checkpoint", type=str, default="models/dqn_checkpoint.pt")
    parser.add_argument("--start", type=str, default="2023-01-01")
    parser.add_argument("--end", type=str, default="2023-12-31")
    parser.add_argument("--k", type=float, default=20.0)
    args = parser.parse_args()

    evaluate_dqn(args.checkpoint, args.start, args.end, args.k)
