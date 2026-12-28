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

## 5. Empirical Results (Google Colab T4 GPU — 33 Runs, 25,000 Steps × 3 Seeds)

All 33 runs were executed on Google Colab T4 GPU (`seeds = 42, 43, 44`, `25,000` steps/run, Train `2018–2021`, Val `2022`, Held-Out Test `2023`). Selection of the best reward (for T2) and best penalty (for T3) was performed strictly on **Validation (2022) Market Neutral Sharpe (0.1% fee)**.

### 5.1 Table T1: Reward Formulation Comparison ($P=0.05$, `eps_schedule=0.6`)

**Validation (2022):**

| `reward_mode` | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paper` | 3 | **2.34 ± 6.16%** | **-23.89 ± 6.12%** | **-3.04 ± 0.66** | **-19.62 ± 4.17%** | -25.61 ± 8.18% | -2.30 ± 0.67 | **121.1 ± 4.2** | 50.26 ± 1.76% |
| `downside` | 3 | 1.10 ± 11.41% | -28.39 ± 11.08% | -3.43 ± 1.32 | -22.39 ± 7.98% | **-24.36 ± 9.68%** | **-2.14 ± 0.90** | 121.3 ± 4.3 | **50.54 ± 2.22%** |
| `vol_scaled` | 3 | 0.94 ± 11.02% | -26.14 ± 9.61% | -3.43 ± 1.42 | -21.94 ± 6.64% | -30.07 ± 17.19% | -2.80 ± 1.53 | 122.9 ± 3.8 | 50.43 ± 1.48% |

**Held-Out Test (2023):**

| `reward_mode` | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paper` | 3 | **-0.13 ± 6.66%** | **-26.30 ± 5.54%** | **-4.06 ± 1.03** | **-21.72 ± 2.93%** | -32.58 ± 7.85% | -3.67 ± 0.73 | **121.0 ± 6.0** | 50.29 ± 0.90% |
| `downside` | 3 | -1.21 ± 4.11% | -29.49 ± 2.97% | -4.21 ± 0.73 | -23.20 ± 1.95% | -31.73 ± 3.63% | -3.52 ± 0.35 | 123.1 ± 8.6 | 50.01 ± 0.86% |
| `vol_scaled` | 3 | -2.95 ± 4.85% | -29.60 ± 5.86% | -4.62 ± 0.83 | -23.56 ± 3.50% | **-28.67 ± 4.39%** | **-3.23 ± 0.44** | 122.1 ± 8.5 | **50.87 ± 0.82%** |

### 5.2 Table T2: Transaction Penalty ($P$) Sweep (`reward_mode=paper`, `eps_schedule=0.6`)

**Validation (2022):**

| `penalty_p` | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 3 | 3.40 ± 8.37% | -22.86 ± 7.04% | -2.88 ± 0.92 | -19.56 ± 5.09% | -24.46 ± 7.72% | -2.19 ± 0.59 | 120.8 ± 4.5 | 50.22 ± 1.82% |
| 0.01 | 3 | 1.74 ± 8.74% | -24.68 ± 7.99% | -3.19 ± 0.94 | -20.44 ± 5.79% | -26.73 ± 5.24% | -2.37 ± 0.34 | 121.4 ± 5.0 | 50.31 ± 2.17% |
| 0.05 | 3 | 2.73 ± 7.79% | -23.57 ± 7.37% | -2.98 ± 0.85 | -19.26 ± 5.25% | -25.63 ± 8.54% | -2.29 ± 0.70 | 121.1 ± 5.6 | 50.18 ± 2.15% |
| **0.1** | 3 | **3.54 ± 9.25%** | **-22.55 ± 8.08%** | **-2.85 ± 1.06** | **-18.85 ± 6.05%** | -24.84 ± 9.24% | -2.23 ± 0.73 | 120.4 ± 5.0 | 50.20 ± 2.29% |
| 0.2 | 3 | 2.35 ± 9.50% | -23.48 ± 8.06% | -2.99 ± 1.07 | -19.61 ± 5.96% | **-23.45 ± 9.59%** | **-2.07 ± 0.83** | **119.6 ± 5.0** | **50.34 ± 2.00%** |

**Held-Out Test (2023):**

| `penalty_p` | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 3 | -1.68 ± 5.87% | -27.90 ± 4.85% | -4.20 ± 0.87 | -22.10 ± 2.75% | **-31.04 ± 7.95%** | **-3.52 ± 0.84** | 121.1 ± 6.5 | 50.04 ± 1.05% |
| 0.01 | 3 | -0.65 ± 4.80% | -26.94 ± 3.64% | -4.10 ± 0.70 | -22.07 ± 2.78% | -35.34 ± 6.29% | -3.95 ± 0.52 | 121.7 ± 6.2 | 50.25 ± 1.40% |
| 0.05 | 3 | -1.66 ± 4.74% | -27.85 ± 3.60% | -4.26 ± 0.77 | -22.66 ± 2.29% | -32.58 ± 9.58% | -3.54 ± 0.80 | 121.3 ± 6.4 | 50.43 ± 1.28% |
| **0.1** | 3 | -0.36 ± 3.47% | -26.56 ± 2.96% | **-3.90 ± 0.46** | -22.46 ± 2.31% | -33.61 ± 10.26% | -3.66 ± 0.83 | 121.5 ± 6.2 | 50.16 ± 0.97% |
| 0.2 | 3 | **-0.09 ± 6.44%** | **-25.87 ± 5.14%** | -3.91 ± 0.88 | **-21.18 ± 3.21%** | -35.15 ± 10.17% | -3.79 ± 0.89 | **119.6 ± 7.0** | **50.50 ± 1.15%** |

### 5.3 Table T3: Epsilon-Decay Schedule Sweep (`reward_mode=paper`, `P=0.1`)

**Validation (2022):**

| `eps_schedule` | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 3 | -4.49 ± 11.58% | -30.37 ± 12.02% | -3.83 ± 1.44 | -23.80 ± 8.60% | -28.18 ± 17.07% | -2.57 ± 1.51 | **119.3 ± 4.2** | 49.44 ± 1.26% |
| **0.6** | 3 | **3.50 ± 9.50%** | **-22.67 ± 9.39%** | **-2.81 ± 1.10** | **-18.64 ± 6.74%** | **-27.60 ± 13.81%** | **-2.44 ± 1.14** | 121.4 ± 5.2 | **50.48 ± 1.96%** |
| 0.9 | 3 | 0.73 ± 11.04% | -26.39 ± 10.85% | -3.21 ± 1.17 | -21.34 ± 7.48% | -36.84 ± 3.35% | -3.45 ± 0.57 | 124.4 ± 6.2 | 50.05 ± 1.77% |

**Held-Out Test (2023):**

| `eps_schedule` | Seeds | MN Ret (0%) | MN Ret (0.1%) | MN Sharpe (0.1%) | MN MDD (0.1%) | TB20 Ret (0.1%) | TB20 Sharpe (0.1%) | Trades/Stock/Yr | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 3 | -2.55 ± 7.07% | -28.38 ± 8.87% | -4.10 ± 1.01 | -22.51 ± 5.00% | **-31.09 ± 8.08%** | **-3.25 ± 0.50** | **119.2 ± 4.4** | 50.36 ± 1.07% |
| **0.6** | 3 | **1.36 ± 5.76%** | **-24.82 ± 4.74%** | **-3.77 ± 0.83** | **-21.00 ± 2.54%** | -32.69 ± 7.68% | -3.70 ± 0.75 | 121.1 ± 6.5 | **50.47 ± 1.08%** |
| 0.9 | 3 | -3.07 ± 2.67% | -29.67 ± 2.39% | -4.32 ± 0.31 | -24.68 ± 2.36% | -39.05 ± 5.37% | -4.14 ± 0.56 | 121.9 ± 6.9 | 49.62 ± 0.27% |

---

## 6. Key Research Findings & Recommendations for Team (M2 / M3 / M4)

1. **T1 — Risk-Adjusted Rewards Did Not Outperform `paper` on Market Neutral Sharpe:**
   `paper` achieved the best Market Neutral Sharpe on both Validation (`-3.04`) and Test (`-4.06`) with the lowest cross-seed variance (`±6.16%` vs `±11.41%` for `downside`). Adding rolling risk penalties without re-tuning learning rate or network stability increased Bellman target variance (all T1 differences lie within ±1 standard deviation across seeds).
2. **T2 — Structural Discovery: Training Penalty $P$ Barely Reduces Turnover (`121 → 119.6` trades/yr):**
   Even increasing $P$ by 20× (`0.0 → 0.2`) reduced trading frequency by only ~1.5 trades/stock/year. **Root cause:** Lee et al.'s state $S_t$ contains only the 32×32 chart image and **omits the agent's previous position $a_{t-1}$**. Because the CNN cannot observe its current holding, it cannot deliberately hold a position to avoid paying $P|a_t - a_{t-1}|$. While `P = 0.1` edged out `P = 0.05` on both Val (`-2.85`) and Test (`-3.90`) Sharpe, **true turnover control requires either inference-time trade filtering (M3) or augmenting the state with $a_{t-1}$**.
3. **T3 — Balanced Exploration (`eps_schedule = 0.6`) Consistently Won on Both Val and Test:**
   Linear annealing over 60% of steps (`0.6`) outperformed both fast decay (`0.3`, premature exploitation) and slow decay (`0.9`, insufficient exploitation) on both 2022 Validation (`+3.50%` gross, `-2.81` Sharpe) and 2023 Held-Out Test (`+1.36%` gross — the only positive gross return in 2023 — and `-3.77` Sharpe).
4. **Transaction Costs Dominate Modern US Large-Caps:**
   A `0.1%` per-trade fee subtracted **~26% per year** across all 33 runs due to ~120 trades/stock/year, confirming that Lee et al.'s zero-fee results do not survive realistic costs on 15 liquid US large-caps without turnover filtering (M3) and training stabilization (M2: Double DQN + Huber loss).

### Recommended M1 Configuration to Hand Off to M2
* `reward_mode = "paper"` (most stable; keep `downside` and `vol_scaled` as documented ablations)
* `penalty_p = 0.1` (best Val & Test Sharpe)
* `eps_schedule = 0.6` (clear winner across both splits)

---

## 7. Limitations & Honest Caveats (For Final Paper)

1. **Small Stock Universe (15 US Large-Caps):** High cross-sectional variance and efficient pricing compared to Lee et al.'s 1,534 US stocks and 31 global markets.
2. **Reward Scale vs. Learning Rate:** `vol_scaled` (R1) rescales reward magnitude relative to `paper` (R0); keeping `lr=1e-5` fixed across all modes is controlled, though R1 may benefit from separate learning-rate tuning.
3. **Training-Step Budget:** 25,000 steps (2,500 gradient updates) is practical for Colab T4 GPU but far smaller than the paper's 5,000,000 steps.
4. **State Representation Omission:** Because $a_{t-1}$ is not part of the CNN input, training-time switching penalties cannot directly teach holding behavior.
