# Results Comparison: Baseline vs. Upgraded DQN Checkpoints

> **Status:** Pending M2 merge and full out-of-sample evaluation.  
> This repository snapshot only contains `models/dqn_checkpoint.pt` (baseline), and the local Python environment does not have `pandas` or `yfinance` installed, so live Yahoo Finance evaluation could not be executed here. No placeholder/synthetic numbers have been inserted.

## How to Populate This File (After M2 Merges)

Install dev dependencies (`pip install -r requirements-dev.txt`), then run:

```bash
# 1. Baseline checkpoint (tau = 0.0, rf = 0.0, 500 Monte Carlo sims)
python evaluate.py \
  --checkpoint models/dqn_checkpoint.pt \
  --start 2023-01-01 \
  --end 2023-12-31 \
  --k 20 \
  --rf 0.0 \
  --min-signal-tau 0.0 \
  --zscore-sims 500 \
  --zetas 0.0 0.001 0.002 0.003 \
  --output-json docs/eval_baseline.json

# 2. Upgraded M2 checkpoint (replace path with merged M2 checkpoint filename)
python evaluate.py \
  --checkpoint models/dqn_checkpoint_m2.pt \
  --start 2023-01-01 \
  --end 2023-12-31 \
  --k 20 \
  --rf 0.0 \
  --min-signal-tau 0.0 \
  --zscore-sims 500 \
  --zetas 0.0 0.001 0.002 0.003 \
  --output-json docs/eval_upgraded.json
```

Optional turnover-cutting sweep (example `tau = 0.05` / `0.10`):

```bash
python evaluate.py \
  --checkpoint models/dqn_checkpoint_m2.pt \
  --start 2023-01-01 \
  --end 2023-12-31 \
  --k 20 \
  --rf 0.0 \
  --min-signal-tau 0.05 \
  --zscore-sims 500 \
  --zetas 0.0 0.001 0.002 0.003
```

---

## Market Neutral Portfolio (Algorithm 2)

| Checkpoint | `zeta` | `Acc (%)` | `AR (%)` | `SR` (`rf=0.0`) | `MDD (%)` | `TR#` | `Cor` | `Z-score (p-value)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`models/dqn_checkpoint.pt`) | 0.000 | — | — | — | — | — | — | — |
| Baseline (`models/dqn_checkpoint.pt`) | 0.001 | — | — | — | — | — | — | — |
| Baseline (`models/dqn_checkpoint.pt`) | 0.002 | — | — | — | — | — | — | — |
| Baseline (`models/dqn_checkpoint.pt`) | 0.003 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.000 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.001 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.002 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.003 | — | — | — | — | — | — | — |

---

## Top / Bottom 20% Portfolio (Algorithm 3)

| Checkpoint | `zeta` | `Acc (%)` | `AR (%)` | `SR` (`rf=0.0`) | `MDD (%)` | `TR#` | `Cor` | `Z-score (p-value)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`models/dqn_checkpoint.pt`) | 0.000 | — | — | — | — | — | — | — |
| Baseline (`models/dqn_checkpoint.pt`) | 0.001 | — | — | — | — | — | — | — |
| Baseline (`models/dqn_checkpoint.pt`) | 0.002 | — | — | — | — | — | — | — |
| Baseline (`models/dqn_checkpoint.pt`) | 0.003 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.000 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.001 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.002 | — | — | — | — | — | — | — |
| Upgraded (M2 checkpoint) | 0.003 | — | — | — | — | — | — | — |

---

## Metric Definitions

- **`zeta`**: Per-transaction fee (`0.001` = 0.1%).
- **`Acc (%)`**: Directional accuracy on active (non-neutral) predictions.
- **`AR (%)`**: Annualized net return (`mean_daily_net_return * 252`).
- **`SR`**: Annualized Sharpe ratio over optional `risk_free_rate_annual` (default `0.0`).
- **`MDD (%)`**: Maximum peak-to-trough drawdown.
- **`TR#`**: Average stock-level trades per stock per year (`(total_stock_trades / N) * (252 / T)`).
- **`Cor`**: Pearson correlation between daily net portfolio returns and equal-weight universe daily returns (or supplied benchmark series).
- **`Z-score (p-value)`**: Strategy annualized return compared against Monte Carlo random portfolios under identical `zeta` and universe returns.
