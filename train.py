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
    save_path="models/dqn_checkpoint.pt"
):
    if tickers is None:
        tickers = DEFAULT_TICKERS

    prices, vols, returns, valid_tickers = prepare_dataset(tickers)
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
        target_sync_c=target_c
    )

    print(f"\nStarting DQN Training for {total_steps:,} steps...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    running_loss = 0.0
    loss_count = 0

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
            loss_count += 1

        # Periodic logging
        if step % 2000 == 0:
            avg_loss = running_loss / max(1, loss_count)
            print(f"Step {step:6d}/{total_steps} | Loss: {avg_loss:.5f} | Epsilon: {agent.epsilon:.4f} | Buffer: {len(agent.replay_buffer)}")
            running_loss = 0.0
            loss_count = 0

    # Save trained checkpoint
    torch.save({
        "online_net": agent.online_net.state_dict(),
        "valid_tickers": valid_tickers,
        "window_size": window_size
    }, save_path)
    print(f"\nModel saved successfully to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight DQN Stock Predictor")
    parser.add_argument("--steps", type=int, default=10000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    args = parser.parse_args()

    train_dqn(total_steps=args.steps, learning_rate=args.lr)
