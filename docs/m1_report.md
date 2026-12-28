# M1 Research Report: Risk-Adjusted Rewards, Transaction Penalty & Exploration Policy

**Baseline Reference:** Lee, Kim, Koh, and Kang (2019), *"Global Stock Market Prediction Based on Stock Chart Images Using Deep Q-Network"* (`arXiv:1902.10948v1`).

---

## 1. Objective & Paper Limitations Addressed

In Lee et al. (2019), the DQN agent is trained using a fixed reward function (Eq. 3):

$$r_t^c = a_t^c \cdot L_t^c - P \cdot |a_t^c - a_{t-1}^c|, \quad P = 0.05$$

with a hard-coded multiplicative exploration decay ($\epsilon \leftarrow \epsilon \times 0.999999$ per step, Algorithm 1). This introduces three methodological weaknesses investigated by M1:

1. **Risk-blind rewards:** A +2% return on a low-volatility stock and a +2% return on a highly volatile stock receive identical reward, ignoring downside and variance risk.
2. **Fixed transaction penalty ($P = 0.05$):** The paper does not ablate $P$ to measure the trade-off between turnover reduction and out-of-sample net returns after realistic transaction fees.
3. **Run-length-dependent $\epsilon$ decay:** A fixed multiplicative factor (`0.99999` in the lightweight repo) leaves $\epsilon \approx 0.90$ after 10,000 steps, meaning short runs remain ~90% random.

---

## 2. Implemented Formulations (Steps 1–4)

### 2.1 Strictly Causal Rolling Risk Features (`data/preprocessor.py`)
In this codebase, `returns_df.iloc[t, c]` stores $L_t^c = 100 \times (\text{Price}_{t+1}^c - \text{Price}_t^c)/\text{Price}_t^c$ (tomorrow's realized return). To eliminate **lookahead bias**, both risk functions shift `returns_df` by 1 day before rolling, so day $t$ uses only strictly past returns $[L_{t-W}, \dots, L_{t-1}]$ ($W = 20$ trading days), computed on **raw bounded returns** prior to mean neutralization (preserving 0% as true financial loss):

- **Rolling Volatility (`rolling_std`):** Sample standard deviation (`ddof=1`) over the prior $W$ days.
- **Sortino Target Downside Deviation (`rolling_downside_std`):**
  $$\sigma_t^{\text{down}} = \sqrt{\frac{1}{W} \sum_{i=t-W}^{t-1} \min(0, L_i^c)^2}$$
  Unlike sample standard deviation restricted to negative days (which is undefined/`NaN` when 0 or 1 negative days occur), target downside deviation is always well-defined (`0.0` when no losses occurred) and penalizes both loss frequency and loss magnitude.

### 2.2 Reward Modes (`agent/dqn_agent.py`)
All modes preserve `"paper"` as the default for full backward compatibility with M2/M3/M4:

| ID | `reward_mode` | Formula | Design Rationale |
|---|---|---|---|
| **R0** | `paper` | $a_t L_t - P|a_t - a_{t-1}|$ | Original Lee et al. (2019) baseline. |
| **R1** | `vol_scaled` | $\dfrac{a_t L_t}{\max(\sigma_t, \varepsilon)} - P|a_t - a_{t-1}|$ | Normalizes return by recent volatility ($\varepsilon = 0.5\%$ floor prevents division blow-up on calm stocks). |
| **R2** | `downside` | $a_t L_t - P|a_t - a_{t-1}| - \lambda |a_t| \sigma_t^{\text{down}}$ | Exposure-weighted Sortino penalty ($\lambda = 0.5$). Scaling by $|a_t|$ ensures Neutral (`0`, cash) pays zero risk penalty while active Long/Short positions pay the downside risk cost. |

### 2.3 Configurable Exploration Schedule (`agent/dqn_agent.py`, `train.py`)
Added linear step-based annealing (`--eps-schedule f`, $f \in (0, 1]$), decaying $\epsilon$ linearly from $1.0 \to 0.1$ over the first $f \times \text{total\_steps}$ (matching standard DQN practice, Mnih et al. 2015) while retaining the original multiplicative decay when `eps_schedule=None`.

### 2.4 Reproducibility & Evaluation (`train.py`, `evaluate.py`, `portfolio/backtester.py`)
- Fixed seeding across `random`, `numpy`, and `torch` (`set_seed`).
- `PortfolioBacktester.simulate()` now reports `avg_daily_turnover` and `annual_turnover`.
- `evaluate_dqn()` returns a structured metrics dictionary including `avg_trades_per_stock_yr`, directional accuracy, and net returns/Sharpe/MDD across 0.0%, 0.1%, and 0.2% transaction fees.

---

## 3. Experimental Design (`run_experiments.py`, `aggregate_results.py`)

- **Chronological Split (zero temporal leakage):**
  - **Train:** `2018-01-01` to `2021-12-31`
  - **Validation (hyperparameter selection):** `2022-01-01` to `2022-12-31`
  - **Held-Out Test (final reporting):** `2023-01-01` to `2023-12-31`
- **Three Experiment Suites (3 random seeds: `42, 43, 44` -> 33 runs total):**
  - **T1 (Reward Comparison, 9 runs):** `paper` vs `vol_scaled` vs `downside` ($P=0.05$, `eps_schedule=0.6`).
  - **T2 (Penalty Sweep, 15 runs):** $P \in \{0.0, 0.01, 0.05, 0.1, 0.2\}$.
  - **T3 (Epsilon Schedule Sweep, 9 runs):** `eps_schedule` $\in \{0.3, 0.6, 0.9\}$.
- **Checkpointing & Resume:** Completed `(run_id, split)` entries in `results/m1/experiment_results.csv` are automatically skipped on restart.

---

## 4. Measured Computational Budget & Execution Guide

Measured on local laptop CPU (`PyTorch 2.7.0+cpu`, 4 threads, CUDA unavailable):
- **1,000 training steps:** `5.83 seconds`
- **1 run (25,000 steps):** `~2.4 minutes`
- **Full M1 grid (33 runs × 25,000 steps):** `~1.34 hours` on CPU
- **Full M1 grid (33 runs × 50,000 steps):** `~2.67 hours` on CPU

### Running Locally (Prerequisite: install `yfinance` if missing)
```bash
pip install -r requirements-dev.txt

# 1. Verify all 20 unit tests pass
python -m unittest discover -v

# 2. Lightweight smoke test (T1 only, 1 seed, 1,000 steps)
python run_experiments.py --quick

# 3. Run full M1 suites (auto-resumes if interrupted)
python run_experiments.py --suites T1 --seeds 42 43 44 --steps 25000
python run_experiments.py --suites T2 --seeds 42 43 44 --steps 25000 --t2-reward <best_from_T1>
python run_experiments.py --suites T3 --seeds 42 43 44 --steps 25000 --t3-reward <best_from_T1> --t3-penalty <best_from_T2>

# 4. Generate Markdown results tables (T1, T2, T3)
python aggregate_results.py --csv results/m1/experiment_results.csv --out results/m1/tables.md
```

### Running on Google Colab (Free T4 GPU)
```bash
!git clone <your-repo-url> stockpred
%cd stockpred
!pip install -q -r requirements-dev.txt
!python run_experiments.py --suites T1 T2 T3 --seeds 42 43 44 --steps 25000 --device auto
!python aggregate_results.py --csv results/m1/experiment_results.csv --out results/m1/tables.md
```

---

## 5. Limitations & Honest Caveats (For Final Paper)

1. **Small Stock Universe (15 US Large-Caps):** Unlike Lee et al. (2019)'s 1,534 US training stocks and 31 test countries, default experiments use 15 large-cap US tickers, increasing cross-sectional variance.
2. **Reward Scale vs. Learning Rate:** `vol_scaled` (R1) rescales reward magnitude relative to `paper` (R0); keeping `lr=1e-5` fixed across all modes is a controlled comparison, though R1 may benefit from separate learning-rate tuning.
3. **Training-Step Budget:** 25k–50k steps is a practical laptop/Colab budget compared to the paper's 5,000,000 steps.
4. **Pending Experimental Execution:** All code, unit tests (20/20 passing), and aggregation pipelines are verified; final empirical tables (`results/m1/tables.md`) must be populated by executing `run_experiments.py` with live Yahoo Finance access (or cached OHLCV files).
