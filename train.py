import csv
import os
import time
import random
import argparse
from typing import Optional
import numpy as np
import pandas as pd
import torch

from data.fetcher import fetch_stock_data, filter_liquid_stocks
from data.preprocessor import (
    compute_bounded_returns,
    neutralize_training_returns,
    rolling_std,
    rolling_downside_std,
)
from representation.chart_builder import build_chart_tensor
from agent.dqn_agent import DQNAgent, VALID_REWARD_MODES


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "JPM", "JNJ", "V", "PG",
    "UNH", "HD", "BAC", "MA", "DIS"
]

CSV_LOG_FIELDS = ["step", "avg_loss", "epsilon", "mean_q", "buffer_size"]


def init_csv_logger(log_path: str):
    """Creates parent directories and writes CSV header for training metrics."""
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    log_file = open(log_path, mode="w", newline="", encoding="utf-8")
    writer = csv.DictWriter(log_file, fieldnames=CSV_LOG_FIELDS)
    writer.writeheader()
    return log_file, writer


def set_seed(seed: int):
    """Sets random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def prepare_dataset(
    tickers,
    start_date="2018-01-01",
    end_date="2022-12-31",
    window_size=32,
    risk_window=20,
    verbose=True
):
    if verbose:
        print(f"Fetching data for {len(tickers)} tickers from {start_date} to {end_date}...")
    close_raw, vol_raw = fetch_stock_data(tickers, start_date, end_date)
    close_df, vol_df = filter_liquid_stocks(close_raw, vol_raw)
    valid_tickers = list(close_df.columns)
    if verbose:
        print(f"Valid liquid stocks after filter: {len(valid_tickers)}")

    # Compute raw bounded returns first
    returns_df = compute_bounded_returns(close_df, bound=20.0)

    # Compute strictly causal (shifted by 1) rolling risk metrics on RAW returns
    # before mean neutralization so 0% represents true financial losses.
    vol_std_df = rolling_std(returns_df, window=risk_window)
    downside_std_df = rolling_downside_std(returns_df, window=risk_window)

    # Neutralize training returns to remove upward market drift (paper Section III-C)
    neutralized_returns, mean_ret = neutralize_training_returns(returns_df)
    if verbose:
        print(f"Subtracted training mean return: {mean_ret:.4f}%")

    # Store matrices as float32 (Days x Stocks)
    prices_mat = close_df.values.astype(np.float32)
    vols_mat = vol_df.values.astype(np.float32)
    returns_mat = neutralized_returns.values.astype(np.float32)
    vol_std_mat = vol_std_df.values.astype(np.float32)
    downside_std_mat = downside_std_df.values.astype(np.float32)

    return prices_mat, vols_mat, returns_mat, vol_std_mat, downside_std_mat, valid_tickers


def train_dqn(
    tickers=None,
    start_date="2018-01-01",
    end_date="2022-12-31",
    total_steps=50000,
    window_size=32,
    risk_window=20,
    batch_size=32,
    learning_rate=1e-5,
    gamma=0.99,
    penalty_p=0.05,
    reward_mode="paper",
    risk_lambda=0.5,
    vol_eps=0.5,
    eps_schedule: Optional[float] = None,
    seed: int = 42,
    buffer_capacity=1000,
    update_b=10,
    target_c=1000,
    device="auto",
    save_path="models/dqn_checkpoint.pt",
    verbose=True,
    double_dqn=False,
    loss_type="mse",
    soft_tau=0.0,
    use_per=False,
    per_alpha=0.6,
    per_beta_start=0.4,
    log_path="",
    log_interval=2000,
):
    if seed is not None:
        set_seed(seed)

    if tickers is None:
        tickers = DEFAULT_TICKERS

    resolved_device = resolve_device(device)

    prices, vols, returns, vol_std, downside_std, valid_tickers = prepare_dataset(
        tickers,
        start_date=start_date,
        end_date=end_date,
        window_size=window_size,
        risk_window=risk_window,
        verbose=verbose
    )
    total_days, num_stocks = prices.shape

    # Minimum valid t requires window_size days for s_{t-1}, s_t, s_{t+1}
    # and risk_window prior returns for causal rolling risk metrics.
    min_t = max(window_size, risk_window)
    max_t = total_days - 2

    if max_t <= min_t:
        raise ValueError(f"Insufficient trading days ({total_days}) for window size {window_size}")

    # Convert eps_schedule fraction (e.g. 0.6 -> reach eps_min at 60% of total_steps)
    epsilon_decay_steps = None
    if eps_schedule is not None:
        if not (0.0 < eps_schedule <= 1.0):
            raise ValueError(f"eps_schedule must be in (0, 1], got {eps_schedule}")
        epsilon_decay_steps = max(1, int(round(total_steps * eps_schedule)))

    agent = DQNAgent(
        learning_rate=learning_rate,
        gamma=gamma,
        epsilon_min=0.1,
        epsilon_decay=0.99999,
        epsilon_decay_steps=epsilon_decay_steps,
        penalty_p=penalty_p,
        reward_mode=reward_mode,
        risk_lambda=risk_lambda,
        vol_eps=vol_eps,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        update_interval_b=update_b,
        target_sync_c=target_c,
        device=resolved_device,
        double_dqn=double_dqn,
        loss_type=loss_type,
        soft_tau=soft_tau,
        use_per=use_per,
        per_alpha=per_alpha,
        per_beta_start=per_beta_start,
        per_beta_frames=total_steps
    )

    if verbose:
        sched_str = f"linear({eps_schedule:.2f} -> {epsilon_decay_steps} steps)" if epsilon_decay_steps else "exp(0.99999)"
        print(
            f"\nStarting DQN Training | steps={total_steps:,} | reward={reward_mode} | "
            f"P={penalty_p} | lam={risk_lambda} | eps={sched_str} | seed={seed} | device={resolved_device} | "
            f"DoubleDQN={double_dqn} | Loss={loss_type} | SoftTau={soft_tau} | PER={use_per}"
        )

    log_file, log_writer = init_csv_logger(log_path) if log_path else (None, None)

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    start_time = time.time()
    running_loss = 0.0
    running_q = 0.0
    loss_count = 0
    last_avg_loss = 0.0

    try:
        for step in range(1, total_steps + 1):
            # 1. Random stock c and random time t
            c = random.randint(0, num_stocks - 1)
            t = random.randint(min_t, max_t)

            # 2. Next-day return L^c_t and strictly causal risk metric
            l_return = float(returns[t, c])
            if np.isnan(l_return):
                continue

            risk_metric = None
            if reward_mode == "vol_scaled":
                risk_metric = float(vol_std[t, c])
                if np.isnan(risk_metric):
                    continue
            elif reward_mode == "downside":
                risk_metric = float(downside_std[t, c])
                if np.isnan(risk_metric):
                    continue

            # 3. Extract states S_{t-1}, S_t, S_{t+1}
            s_prev = build_chart_tensor(prices[t - window_size : t, c], vols[t - window_size : t, c], window_size)
            s_curr = build_chart_tensor(prices[t - window_size + 1 : t + 1, c], vols[t - window_size + 1 : t + 1, c], window_size)
            s_next = build_chart_tensor(prices[t - window_size + 2 : t + 2, c], vols[t - window_size + 2 : t + 2, c], window_size)

            # 4. Actions with epsilon-greedy behavior policy (Algorithm 1)
            a_prev = agent.select_action_idx(s_prev, use_epsilon=True)
            a_curr = agent.select_action_idx(s_curr, use_epsilon=True)

            # 5. Compute reward r^c_t
            reward = agent.compute_reward(a_curr, a_prev, l_return, risk_metric=risk_metric)

            # 6. Push experience (s_curr, a_curr, reward, s_next) into buffer
            agent.replay_buffer.push(s_curr.squeeze(0), a_curr, reward, s_next.squeeze(0))

            # 7. Train step
            loss = agent.train_step()
            if loss > 0.0:
                running_loss += loss
                running_q += agent.last_mean_q
                loss_count += 1

            # Periodic logging
            if step % log_interval == 0 or step == total_steps:
                last_avg_loss = running_loss / max(1, loss_count)
                mean_q = running_q / max(1, loss_count)
                buf_len = len(agent.replay_buffer)
                if verbose:
                    print(
                        f"Step {step:6d}/{total_steps} | Loss: {last_avg_loss:.5f} | "
                        f"MeanQ: {mean_q:.4f} | Epsilon: {agent.epsilon:.4f} | Buffer: {buf_len}"
                    )
                if log_writer is not None:
                    log_writer.writerow({
                        "step": step,
                        "avg_loss": round(last_avg_loss, 6),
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

    elapsed = time.time() - start_time

    # Save trained checkpoint (preserving all keys expected by evaluate.py, export_weights.py, M1, and M2)
    torch.save({
        "online_net": agent.online_net.state_dict(),
        "valid_tickers": valid_tickers,
        "window_size": window_size,
        "reward_mode": reward_mode,
        "penalty_p": penalty_p,
        "risk_lambda": risk_lambda,
        "vol_eps": vol_eps,
        "eps_schedule": eps_schedule,
        "seed": seed,
        "total_steps": total_steps,
        "train_start": start_date,
        "train_end": end_date,
        "config": {
            "total_steps": total_steps,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "penalty_p": penalty_p,
            "reward_mode": reward_mode,
            "risk_lambda": risk_lambda,
            "vol_eps": vol_eps,
            "eps_schedule": eps_schedule,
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

    if verbose:
        print(f"\nModel saved successfully to {save_path} ({elapsed:.1f}s)")

    return {
        "save_path": save_path,
        "elapsed_sec": elapsed,
        "final_loss": last_avg_loss,
        "final_epsilon": agent.epsilon,
        "device": resolved_device,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight DQN Stock Predictor")
    parser.add_argument("--steps", type=int, default=10000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--reward-mode", type=str, default="paper", choices=VALID_REWARD_MODES, help="Reward formulation")
    parser.add_argument("--lam", type=float, default=0.5, help="Downside risk penalty weight lambda")
    parser.add_argument("--vol-eps", type=float, default=0.5, help="Minimum volatility floor (%) for vol_scaled reward")
    parser.add_argument("--penalty", type=float, default=0.05, help="Transaction penalty P during training")
    parser.add_argument("--eps-schedule", type=float, default=None, help="Fraction of steps to linearly decay epsilon to eps_min (e.g. 0.6)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--start", type=str, default="2018-01-01", help="Training start date")
    parser.add_argument("--end", type=str, default="2022-12-31", help="Training end date")
    parser.add_argument("--save-path", type=str, default="models/dqn_checkpoint.pt", help="Output checkpoint path")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda")
    parser.add_argument("--double-dqn", action="store_true", help="Enable Double DQN target calculation")
    parser.add_argument("--loss", type=str, default="mse", choices=["mse", "huber"], help="TD loss function")
    parser.add_argument("--soft-tau", type=float, default=0.0, help="Polyak soft target update factor (>0 enables)")
    parser.add_argument("--per", action="store_true", help="Enable Prioritized Experience Replay")
    parser.add_argument("--per-alpha", type=float, default=0.6, help="PER prioritization exponent alpha")
    parser.add_argument("--per-beta-start", type=float, default=0.4, help="PER initial IS exponent beta")
    parser.add_argument("--log-path", type=str, default="", help="Optional CSV path for training metrics")
    parser.add_argument("--log-interval", type=int, default=2000, help="Steps between console/CSV logs")
    args = parser.parse_args()

    train_dqn(
        start_date=args.start,
        end_date=args.end,
        total_steps=args.steps,
        learning_rate=args.lr,
        penalty_p=args.penalty,
        reward_mode=args.reward_mode,
        risk_lambda=args.lam,
        vol_eps=args.vol_eps,
        eps_schedule=args.eps_schedule,
        seed=args.seed,
        device=args.device,
        save_path=args.save_path,
        double_dqn=args.double_dqn,
        loss_type=args.loss,
        soft_tau=args.soft_tau,
        use_per=args.per,
        per_alpha=args.per_alpha,
        per_beta_start=args.per_beta_start,
        log_path=args.log_path,
        log_interval=args.log_interval,
    )
