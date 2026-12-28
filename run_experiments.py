"""
M1 Experiment Runner: Reward Formulations (T1), Transaction Penalty Sweep (T2),
and Epsilon-Decay Schedule Sweep (T3).

Features:
- Strict chronological split: Train (2018-2021), Val (2022), Test (2023).
- Multi-seed reproducibility (fixed seeds across Python, NumPy, PyTorch).
- Checkpoint saving & automatic resume (skips runs already logged in CSV).
- Hardware timing benchmark (--benchmark) before launching expensive sweeps.
"""

import os
import csv
import time
import argparse
from typing import Dict, List, Tuple, Set
import torch

from train import train_dqn, DEFAULT_TICKERS, resolve_device
from evaluate import evaluate_dqn


CSV_COLUMNS = [
    "experiment",
    "run_id",
    "split",
    "reward_mode",
    "penalty_p",
    "risk_lambda",
    "eps_schedule",
    "seed",
    "steps",
    "device",
    "train_sec",
    "final_loss",
    "final_epsilon",
    "acc_pct",
    "avg_trades_per_stock_yr",
    "mn_ret_0pct",
    "mn_ret_01pct",
    "mn_sharpe_01pct",
    "mn_mdd_01pct",
    "mn_daily_turnover",
    "tb_ret_0pct",
    "tb_ret_01pct",
    "tb_sharpe_01pct",
    "tb_mdd_01pct",
]


def make_run_id(experiment: str, reward_mode: str, penalty_p: float, risk_lambda: float,
                eps_schedule: float, seed: int, steps: int) -> str:
    return (
        f"{experiment}_{reward_mode}_P{penalty_p}_lam{risk_lambda}_"
        f"eps{eps_schedule}_s{seed}_n{steps}"
    )


def load_completed_runs(csv_path: str) -> Set[Tuple[str, str]]:
    """Returns set of (run_id, split) pairs already saved in csv_path."""
    completed: Set[Tuple[str, str]] = set()
    if not os.path.exists(csv_path):
        return completed
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add((row["run_id"], row["split"]))
    return completed


def append_result_row(csv_path: str, row: Dict):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def build_experiment_grid(
    suites: List[str],
    seeds: List[int],
    steps: int,
    t2_reward: str = "downside",
    t3_reward: str = "downside",
    t3_penalty: float = 0.05,
    lam: float = 0.5,
) -> List[Dict]:
    configs: List[Dict] = []

    if "T1" in suites:
        for reward_mode in ["paper", "vol_scaled", "downside"]:
            for seed in seeds:
                configs.append({
                    "experiment": "T1_reward",
                    "reward_mode": reward_mode,
                    "penalty_p": 0.05,
                    "risk_lambda": lam if reward_mode == "downside" else 0.0,
                    "eps_schedule": 0.6,
                    "seed": seed,
                    "steps": steps,
                })

    if "T2" in suites:
        for p_val in [0.0, 0.01, 0.05, 0.1, 0.2]:
            for seed in seeds:
                configs.append({
                    "experiment": "T2_penalty",
                    "reward_mode": t2_reward,
                    "penalty_p": p_val,
                    "risk_lambda": lam if t2_reward == "downside" else 0.0,
                    "eps_schedule": 0.6,
                    "seed": seed,
                    "steps": steps,
                })

    if "T3" in suites:
        for eps_sched in [0.3, 0.6, 0.9]:
            for seed in seeds:
                configs.append({
                    "experiment": "T3_epsilon",
                    "reward_mode": t3_reward,
                    "penalty_p": t3_penalty,
                    "risk_lambda": lam if t3_reward == "downside" else 0.0,
                    "eps_schedule": eps_sched,
                    "seed": seed,
                    "steps": steps,
                })

    return configs


def run_benchmark(device: str = "auto", bench_steps: int = 2000, full_steps: int = 25000, num_runs: int = 33):
    """Times a short training run to estimate total compute budget before launching full sweeps."""
    resolved = resolve_device(device)
    print(f"\n[Benchmark] Timing {bench_steps:,} steps on device='{resolved}'...")
    tmp_ckpt = "results/m1/checkpoints/_benchmark_tmp.pt"
    info = train_dqn(
        tickers=DEFAULT_TICKERS,
        start_date="2018-01-01",
        end_date="2021-12-31",
        total_steps=bench_steps,
        reward_mode="paper",
        penalty_p=0.05,
        eps_schedule=0.6,
        seed=42,
        device=resolved,
        save_path=tmp_ckpt,
        verbose=False,
    )
    sec_per_1k = (info["elapsed_sec"] / bench_steps) * 1000.0
    est_one_run_min = (sec_per_1k * (full_steps / 1000.0)) / 60.0
    est_total_hrs = (est_one_run_min * num_runs) / 60.0

    print(f"[Benchmark] {bench_steps:,} steps took {info['elapsed_sec']:.2f}s ({sec_per_1k:.2f}s per 1,000 steps)")
    print(f"[Benchmark] Estimated time for 1 run of {full_steps:,} steps: {est_one_run_min:.1f} min")
    print(f"[Benchmark] Estimated time for full M1 grid ({num_runs} runs x {full_steps:,} steps): {est_total_hrs:.2f} hrs")
    if resolved == "cpu" and est_total_hrs > 1.0:
        print("[Recommendation] Laptop CPU is slow for the full 25k-50k grid. Use Google Colab GPU for final runs.")
    if os.path.exists(tmp_ckpt):
        os.remove(tmp_ckpt)


def execute_suite(
    suites: List[str],
    seeds: List[int],
    steps: int,
    output_dir: str = "results/m1",
    device: str = "auto",
    train_start: str = "2018-01-01",
    train_end: str = "2021-12-31",
    val_start: str = "2022-01-01",
    val_end: str = "2022-12-31",
    test_start: str = "2023-01-01",
    test_end: str = "2023-12-31",
    k_pct: float = 20.0,
    t2_reward: str = "downside",
    t3_reward: str = "downside",
    t3_penalty: float = 0.05,
    lam: float = 0.5,
    overwrite: bool = False,
):
    csv_path = os.path.join(output_dir, "experiment_results.csv")
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    if overwrite and os.path.exists(csv_path):
        os.remove(csv_path)

    completed = load_completed_runs(csv_path)
    configs = build_experiment_grid(
        suites=suites,
        seeds=seeds,
        steps=steps,
        t2_reward=t2_reward,
        t3_reward=t3_reward,
        t3_penalty=t3_penalty,
        lam=lam,
    )

    print(f"Prepared {len(configs)} configurations across suites {suites} (steps={steps:,}, seeds={seeds}).")

    for idx, cfg in enumerate(configs, start=1):
        run_id = make_run_id(
            cfg["experiment"],
            cfg["reward_mode"],
            cfg["penalty_p"],
            cfg["risk_lambda"],
            cfg["eps_schedule"],
            cfg["seed"],
            cfg["steps"],
        )
        val_done = (run_id, "val") in completed
        test_done = (run_id, "test") in completed

        if val_done and test_done:
            print(f"[{idx}/{len(configs)}] Skipping completed run: {run_id}")
            continue

        ckpt_path = os.path.join(ckpt_dir, f"{run_id}.pt")
        if os.path.exists(ckpt_path) and not overwrite:
            print(f"[{idx}/{len(configs)}] Reusing existing checkpoint: {ckpt_path}")
            train_info = {
                "elapsed_sec": 0.0,
                "final_loss": float("nan"),
                "final_epsilon": float("nan"),
                "device": resolve_device(device),
            }
        else:
            print(f"[{idx}/{len(configs)}] Training: {run_id}")
            train_info = train_dqn(
                tickers=DEFAULT_TICKERS,
                start_date=train_start,
                end_date=train_end,
                total_steps=cfg["steps"],
                penalty_p=cfg["penalty_p"],
                reward_mode=cfg["reward_mode"],
                risk_lambda=cfg["risk_lambda"],
                eps_schedule=cfg["eps_schedule"],
                seed=cfg["seed"],
                device=device,
                save_path=ckpt_path,
                verbose=False,
            )

        for split_name, s_start, s_end in [
            ("val", val_start, val_end),
            ("test", test_start, test_end),
        ]:
            if (run_id, split_name) in completed:
                continue

            ev = evaluate_dqn(
                checkpoint_path=ckpt_path,
                test_start=s_start,
                test_end=s_end,
                k_pct=k_pct,
                verbose=False,
            )
            mn_0 = ev["results_by_fee"]["0.0%"]["market_neutral"]
            mn_01 = ev["results_by_fee"]["0.1%"]["market_neutral"]
            tb_0 = ev["results_by_fee"]["0.0%"]["top_bottom_k"]
            tb_01 = ev["results_by_fee"]["0.1%"]["top_bottom_k"]

            row = {
                "experiment": cfg["experiment"],
                "run_id": run_id,
                "split": split_name,
                "reward_mode": cfg["reward_mode"],
                "penalty_p": cfg["penalty_p"],
                "risk_lambda": cfg["risk_lambda"],
                "eps_schedule": cfg["eps_schedule"],
                "seed": cfg["seed"],
                "steps": cfg["steps"],
                "device": train_info["device"],
                "train_sec": round(train_info["elapsed_sec"], 2),
                "final_loss": round(train_info["final_loss"], 6),
                "final_epsilon": round(train_info["final_epsilon"], 4),
                "acc_pct": round(ev["directional_acc_pct"], 3),
                "avg_trades_per_stock_yr": round(ev["avg_trades_per_stock_yr"], 2),
                "mn_ret_0pct": round(mn_0["annual_return_pct"], 3),
                "mn_ret_01pct": round(mn_01["annual_return_pct"], 3),
                "mn_sharpe_01pct": round(mn_01["annual_sharpe"], 3),
                "mn_mdd_01pct": round(mn_01["max_drawdown_pct"], 3),
                "mn_daily_turnover": round(mn_01["avg_daily_turnover"], 4),
                "tb_ret_0pct": round(tb_0["annual_return_pct"], 3),
                "tb_ret_01pct": round(tb_01["annual_return_pct"], 3),
                "tb_sharpe_01pct": round(tb_01["annual_sharpe"], 3),
                "tb_mdd_01pct": round(tb_01["max_drawdown_pct"], 3),
            }
            append_result_row(csv_path, row)
            completed.add((run_id, split_name))
            print(
                f"   -> [{split_name}] MN Ret(0.1%): {row['mn_ret_01pct']:6.2f}% | "
                f"Sharpe: {row['mn_sharpe_01pct']:5.2f} | Trades/yr: {row['avg_trades_per_stock_yr']:5.1f}"
            )

    print(f"\nAll requested runs saved to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run M1 DQN Experiments (T1, T2, T3)")
    parser.add_argument("--suites", nargs="+", default=["T1", "T2", "T3"], choices=["T1", "T2", "T3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=25000, help="Training steps per run")
    parser.add_argument("--output-dir", type=str, default="results/m1")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--t2-reward", type=str, default="downside", choices=["paper", "vol_scaled", "downside"])
    parser.add_argument("--t3-reward", type=str, default="downside", choices=["paper", "vol_scaled", "downside"])
    parser.add_argument("--t3-penalty", type=float, default=0.05)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Time a 2,000-step run and estimate full grid cost")
    parser.add_argument("--quick", action="store_true", help="Lightweight smoke test (T1 only, 1 seed, 1000 steps)")
    args = parser.parse_args()

    if args.benchmark:
        total_runs = len(build_experiment_grid(args.suites, args.seeds, args.steps))
        run_benchmark(device=args.device, bench_steps=2000, full_steps=args.steps, num_runs=total_runs)
    elif args.quick:
        execute_suite(
            suites=["T1"],
            seeds=[42],
            steps=1000,
            output_dir=os.path.join(args.output_dir, "quick"),
            device=args.device,
            overwrite=args.overwrite,
        )
    else:
        execute_suite(
            suites=args.suites,
            seeds=args.seeds,
            steps=args.steps,
            output_dir=args.output_dir,
            device=args.device,
            t2_reward=args.t2_reward,
            t3_reward=args.t3_reward,
            t3_penalty=args.t3_penalty,
            lam=args.lam,
            overwrite=args.overwrite,
        )
