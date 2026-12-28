"""
Aggregates M1 experiment CSV results across random seeds into Markdown tables (T1, T2, T3)
reporting mean +/- std for all portfolio and trading metrics.
"""

import os
import argparse
import pandas as pd


def fmt_mean_std(series: pd.Series, decimals: int = 2) -> str:
    mean_val = series.mean()
    if len(series) > 1:
        std_val = series.std(ddof=1)
        return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"
    return f"{mean_val:.{decimals}f}"


def build_table_markdown(df: pd.DataFrame, group_col: str, title: str) -> str:
    if df.empty:
        return f"### {title}\n\n*No results available.*\n"

    lines = [
        f"### {title}",
        "",
        f"| {group_col} | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key, grp in df.groupby(group_col, sort=True):
        lines.append(
            f"| {key} | {len(grp)} | "
            f"{fmt_mean_std(grp['mn_ret_0pct'])}% | "
            f"{fmt_mean_std(grp['mn_ret_01pct'])}% | "
            f"{fmt_mean_std(grp['mn_sharpe_01pct'])} | "
            f"{fmt_mean_std(grp['mn_mdd_01pct'])}% | "
            f"{fmt_mean_std(grp['tb_ret_01pct'])}% | "
            f"{fmt_mean_std(grp['tb_sharpe_01pct'])} | "
            f"{fmt_mean_std(grp['avg_trades_per_stock_yr'], 1)} | "
            f"{fmt_mean_std(grp['acc_pct'])}% |"
        )
    lines.append("")
    return "\n".join(lines)


def aggregate_csv(csv_path: str, out_md_path: str = None) -> str:
    df = pd.read_csv(csv_path)
    sections = ["# M1 Experiment Results (Aggregated Mean ± Std)\n"]

    spec = [
        ("T1_reward", "reward_mode", "Table T1: Reward Formulation Comparison"),
        ("T2_penalty", "penalty_p", "Table T2: Transaction Penalty (P) Sweep"),
        ("T3_epsilon", "eps_schedule", "Table T3: Epsilon-Decay Schedule Sweep"),
    ]

    for exp_name, group_col, base_title in spec:
        exp_df = df[df["experiment"] == exp_name]
        if exp_df.empty:
            continue
        for split in ["val", "test"]:
            split_df = exp_df[exp_df["split"] == split]
            if not split_df.empty:
                label = "Validation (2022)" if split == "val" else "Held-Out Test (2023)"
                sections.append(build_table_markdown(split_df, group_col, f"{base_title} — {label}"))

    report = "\n".join(sections)
    if out_md_path:
        os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
        with open(out_md_path, "w", encoding="utf-8") as f:
            f.write(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate M1 experiment CSV into Markdown tables")
    parser.add_argument("--csv", type=str, default="results/m1/experiment_results.csv")
    parser.add_argument("--out", type=str, default="results/m1/tables.md")
    args = parser.parse_args()

    md = aggregate_csv(args.csv, args.out)
    print(md)
    print(f"Saved Markdown tables to {args.out}")
