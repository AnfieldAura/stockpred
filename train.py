import csv
import os
import random
import argparse
import numpy as np
import pandas as pd
import torch

from data.fetcher import fetch_stock_data, filter_liquid_stocks
from data.preprocessor import compute_bounded_returns, neutralize_training_returns
from representation.chart_builder import build_chart_tensor
from agent.dqn_agent import DQNAgent


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "JPM", "JNJ", "V", "PG",
    "UNH", "HD", "BAC", "MA", "DIS"
]

CSV_LOG_FIELDS = ["step", "avg_loss", "epsilon", "mean_q", "buffer_size"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def init_csv_logger(log_path: str):
    """Creates parent directories and writes CSV header for training metrics."""
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    log_file = open(log_path, mode="w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=CSV_LOG_FIELDS)
    writer.writeheader()
    return log_file, writer


def prepare_dataset(tickers, start_date="2018-01-01", end_date="2022-12-31", window_size=32):
    print(f"Fetching data for {len(tickers)} tickers from {start_date} to {end_date}...")
    close_raw, vol_raw = fetch_stock_data(tickers, start_date, end_date)
    close_df, vol_df = filter_liquid_stocks(close_raw, vol_raw)
    valid_tickers = list(close_df.columns)
    print(f"Valid liquid stocks after filter: {len(valid_tickers)}")

    # Compute bounded returns and neutralize
    returns_df = compute_bounded_returns(close_df, bound=20.0)
    neutralized_returns, mean_ret = neutralize_training_returns(returns_df)
    print(f"Subtracted training mean return: {mean_ret:.4f}%")

    # Store prices, volumes, returns as float32 matrices (Days x Stocks)
    prices_mat = close_df.values.astype(np.float32)
    vols_mat = vol_df.values.astype(np.float32)
    returns_mat = neutralized_returns.values.astype(np.float32)

    return prices_mat, vols_mat, returns_mat, valid_tickers


def train_dqn(
    tickers=None,
    total_steps=50000,
    window_size=32,
    batch_size=32,
    learning_rate=1e-5,
    gamma=0.99,
    penalty_p=0.05,
    buffer_capacity=1000,
    update_b=10,
    target_c=1000,
    save_path="models/dqn_checkpoint.pt",
    double_dqn=False,
    loss_type="mse",
    soft_tau=0.0,
    use_per=False,
    per_alpha=0.6,
    per_beta_start=0.4,
    log_path="",
    log_interval=2000,
    seed=None,
    start_date="2018-01-01",
    end_date="2022-12-31"
):
    if seed is not None:
        set_seed(seed)

    if tickers is None:
        tickers = DEFAULT_TICKERS

    prices, vols, returns, valid_tickers = prepare_dataset(
        tickers, start_date=start_date, end_date=end_date, window_size=window_size
    )
    total_days, num_stocks = prices.shape

    # Minimum valid t requires window_size days for s_{t-1}, s_t, s_{t+1}
    # t ranges from window_size to total_days - 2
    min_t = window_size
    max_t = total_days - 2

    if max_t <= min_t:
        raise ValueError(f"Insufficient trading days ({total_days}) for window size {window_size}")

    agent = DQNAgent(
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon_min=0.1,
        epsilon_decay=0.99999,
        penalty_p=penalty_p,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        update_interval_b=update_b,
        target_sync_c=target_c,
        double_dqn=double_dqn,
        loss_type=loss_type,
        soft_tau=soft_tau,
        use_per=use_per,
        per_alpha=per_alpha,
        per_beta_start=per_beta_start,
        per_beta_frames=total_steps
    )

    mode_desc = (
        f"DoubleDQN={double_dqn} | Loss={loss_type} | "
        f"SoftTau={soft_tau} | PER={use_per}"
    )
    print(f"\nStarting DQN Training for {total_steps:,} steps ({mode_desc})...")
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    log_file, log_writer = init_csv_logger(log_path) if log_path else (None, None)

    running_loss = 0.0
    running_q = 0.0
    loss_count = 0

    try:
        for step in range(1, total_steps + 1):
            # 1. Random stock c and random time t
            c = random.randint(0, num_stocks - 1)
            t = random.randint(min_t, max_t)

            # 2. Extract states S_{t-1}, S_t, S_{t+1}
            # S_{t-1}: slice [t - window_size : t]
            # S_t:     slice [t - window_size + 1 : t + 1]
            # S_{t+1}: slice [t - window_size + 2 : t + 2]
            s_prev = build_chart_tensor(prices[t - window_size : t, c], vols[t - window_size : t, c], window_size)
            s_curr = build_chart_tensor(prices[t - window_size + 1 : t + 1, c], vols[t - window_size + 1 : t + 1, c], window_size)
            s_next = build_chart_tensor(prices[t - window_size + 2 : t + 2, c], vols[t - window_size + 2 : t + 2, c], window_size)

            # 3. Actions with epsilon-greedy behavior policy (Algorithm 1)
            a_prev = agent.select_action_idx(s_prev, use_epsilon=True)
            a_curr = agent.select_action_idx(s_curr, use_epsilon=True)

            # 4. Next-day return L^c_t and reward r^c_t
            l_return = float(returns[t, c])
            if np.isnan(l_return):
                continue

            reward = agent.compute_reward(a_curr, a_prev, l_return)

            # 5. Push experience (s_curr, a_curr, reward, s_next) into buffer
            agent.replay_buffer.push(s_curr.squeeze(0), a_curr, reward, s_next.squeeze(0))

            # 6. Train step
            loss = agent.train_step()
            if loss > 0.0:
                running_loss += loss
                running_q += agent.last_mean_q
                loss_count += 1

            # Periodic logging
            if step % log_interval == 0 or step == total_steps:
                avg_loss = running_loss / max(1, loss_count)
                mean_q = running_q / max(1, loss_count)
                buf_len = len(agent.replay_buffer)
                print(
                    f"Step {step:6d}/{total_steps} | Loss: {avg_loss:.5f} | "
                    f"MeanQ: {mean_q:.4f} | Epsilon: {agent.epsilon:.4f} | Buffer: {buf_len}"
                )
                if log_writer is not None:
                    log_writer.writerow({
                        "step": step,
                        "avg_loss": round(avg_loss, 6),
                        "epsilon": round(agent.epsilon, 6),
                        "mean_q": round(mean_q, 6),
                        "buffer_size": buf_len
                    })
                    log_file.flush()
                running_loss = 0.0
                running_q = 0.0
                loss_count = 0
    finally:
        if log_file is not None:
            log_file.close()

    # Save trained checkpoint with run configuration metadata
    torch.save({
        "online_net": agent.online_net.state_dict(),
        "valid_tickers": valid_tickers,
        "window_size": window_size,
        "config": {
            "total_steps": total_steps,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "penalty_p": penalty_p,
            "buffer_capacity": buffer_capacity,
            "batch_size": batch_size,
            "update_b": update_b,
            "target_c": target_c,
            "double_dqn": double_dqn,
            "loss_type": loss_type,
            "soft_tau": soft_tau,
            "use_per": use_per,
            "per_alpha": per_alpha,
            "per_beta_start": per_beta_start,
            "seed": seed,
            "start_date": start_date,
            "end_date": end_date
        }
    }, save_path)
    print(f"\nModel saved successfully to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight DQN Stock Predictor")
    parser.add_argument("--steps", type=int, default=10000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--double-dqn", action="store_true", help="Enable Double DQN target calculation")
    parser.add_argument("--loss", type=str, default="mse", choices=["mse", "huber"], help="TD loss function")
    parser.add_argument("--soft-tau", type=float, default=0.0, help="Polyak soft target update factor (>0 enables)")
    parser.add_argument("--per", action="store_true", help="Enable Prioritized Experience Replay")
    parser.add_argument("--per-alpha", type=float, default=0.6, help="PER prioritization exponent alpha")
    parser.add_argument("--per-beta-start", type=float, default=0.4, help="PER initial IS exponent beta")
    parser.add_argument("--log-path", type=str, default="", help="Optional CSV path for training metrics")
    parser.add_argument("--log-interval", type=int, default=2000, help="Steps between console/CSV logs")
    parser.add_argument("--save-path", type=str, default="models/dqn_checkpoint.pt", help="Checkpoint output path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--start", type=str, default="2018-01-01", help="Training start date")
    parser.add_argument("--end", type=str, default="2022-12-31", help="Training end date")
    args = parser.parse_args()

    train_dqn(
        total_steps=args.steps,
        learning_rate=args.lr,
        double_dqn=args.double_dqn,
        loss_type=args.loss,
        soft_tau=args.soft_tau,
        use_per=args.per,
        per_alpha=args.per_alpha,
        per_beta_start=args.per_beta_start,
        log_path=args.log_path,
        log_interval=args.log_interval,
        save_path=args.save_path,
        seed=args.seed,
        start_date=args.start,
        end_date=args.end
    )
