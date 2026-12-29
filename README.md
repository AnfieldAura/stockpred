# Lightweight DQN Stock Prediction

**Version:** `v1.1` &nbsp;|&nbsp; **Release Date:** `2026-12-29`

A lightweight Python implementation of the Deep Q-Network (DQN) stock prediction system based on:
> **"Global Stock Market Prediction Based on Stock Chart Images Using Deep Q-Network"**  
> *Jinho Lee, Raehyun Kim, Yookyung Koh, and Jaewoo Kang (IEEE Access, 2019)*

Training uses **PyTorch**, while production inference runs in **pure NumPy (`~413 KB` weights)** with a responsive, customizable web dashboard deployed on **Vercel**.

---

## What's New in `v1.1` (`2026-12-29`)

All four team modules (`M4 → M1 → M2 → M3`) are now integrated into `integration/all-members` with **36 / 36 unit tests passing** and **PyTorch ↔ NumPy parity of `8.46 × 10⁻⁶`**.

### Data & CNN Architecture (`M4`)
- **Ticker Universe Presets (`data/fetcher.py`):** Added `US_15`, `US_TECH_EXTRA`, `INDIA_NIFTY_SAMPLE`, and `get_ticker_preset(name)` with lazy `yfinance` import for offline cached runs.
- **Table-1 Dataset Stats & Leak-Free Split (`data/preprocessor.py`):** Added `compute_dataset_stats()` (`num_stocks`, `num_rows`, `avg_return`, `std_return`, `excess_rate_over_20pct`) and chronological `chronological_train_val_split()` (`80/20`).
- **Table-10 CNN Ablation Variants (`models/cnn_dqn.py`):** Added `L6_8x16` (`28,027`), `L6_16x32` default (`111,219`), `L4_16x32` (`79,075`), and `L6_32x64` (`246,211`), plus `build_cnn_dqn()` and `summarize_model_parameters()`.

### Risk-Adjusted Rewards & Exploration (`M1`)
- **Causal Rolling Risk Metrics (`data/preprocessor.py`):** Added 1-day-shifted `rolling_std()` and Sortino `rolling_downside_std()` (computed on raw bounded returns to prevent look-ahead bias).
- **Reward Modes (`agent/dqn_agent.py`):** Added `--reward-mode paper|vol_scaled|downside` (paper Eq. 3 remains default), `--lam`, `--vol-eps`, and `--penalty`.
- **Linear Epsilon Annealing & Experiment Suite (`train.py`, `run_experiments.py`, `aggregate_results.py`):** Added `--eps-schedule`, multi-seed reproducibility (`--seed`), auto GPU/CPU device selection (`--device auto`), Colab notebook (`notebooks/m1_colab_experiments.ipynb`), and `docs/m1_report.md`.

### DQN Training Stability & Logging (`M2`)
- **Double DQN (`--double-dqn`):** Decouples next-action selection (online network) from evaluation (target network) to reduce Q-value overestimation.
- **Huber / Smooth L1 Loss (`--loss mse|huber`):** Softens large TD-error spikes from sudden price shocks.
- **Polyak Soft Target Updates (`--soft-tau`):** Smoothly blends online weights into the target network every `B` steps.
- **Prioritized Experience Replay (`--per`):** Added `PrioritizedReplayBuffer` in `agent/replay_buffer.py` with circular overwrite, $|TD|^\alpha$ sampling, and normalized importance-sampling weights.
- **CSV Metrics Logging (`--log-path`, `--log-interval`):** Records `step, avg_loss, epsilon, mean_q, buffer_size` and saves run config metadata inside checkpoints.

### Portfolio Analytics, Caching API & UI (`M3`)
- **Enhanced Backtester & Evaluation (`portfolio/backtester.py`, `evaluate.py`):** Added optional annualized risk-free rate for Sharpe (`--rf`), average trades/stock/year (`TR#`), daily/annual turnover, market correlation (`Cor`), weak-signal threshold filter (`--min-signal-tau`), Monte Carlo random-portfolio Z-score (`--zscore-sims`), multi-fee sweep (`0.0%`, `0.1%`, `0.2%`, `0.3%`), and `--output-json`.
- **API TTL Cache (`api/index.py`):** Added thread-safe 10-minute in-memory cache (up to 100 tickers) returning `X-Cache: HIT|MISS` to cut redundant Yahoo Finance requests.
- **Honest UI Signal Labeling & Disclaimer (`public/index.html`):** Renamed `% Confidence` to `Signal Strength` for `(Q_L − Q_S)` and added an educational-use disclaimer footer.

---

## Release History

| Version | Date | Highlights |
| :--- | :--- | :--- |
| **`v1.1`** | `2026-12-29` | Integrated M1–M4 upgrades: risk-adjusted rewards, Double DQN + Huber + PER + soft targets, CSV logging, ticker presets, Table-1 stats, Table-10 CNN variants, risk-free Sharpe, `TR#`, `Cor`, `tau` filter, Z-score test, API TTL cache, UI `Signal Strength` label & disclaimer (`36/36` tests passing). |
| **`v1.0`** | `2026-12-24` | Organized repo, GitHub Actions CI, `.vercelignore`, `run_local.py`, modern indigo/emerald/rose light & dark themes, 70:30 layout, Google Finance-style hero price, mobile-responsive layout, and editable Customize/Edit dashboard (`11/11` tests passing). |

---

## 1. Project Structure

```
stockpred/
├── agent/                  # RL agent & experience memory
│   ├── __init__.py
│   ├── dqn_agent.py        # DQN agent (reward modes, Double DQN, Huber, soft-tau, PER)
│   └── replay_buffer.py    # ReplayBuffer & PrioritizedReplayBuffer
├── api/                    # Vercel serverless backend (production only)
│   ├── index.py            # GET /api?ticker=...&market=auto|in|us (with 10m TTL cache)
│   └── weights.npz         # Synced NumPy model weights (~413 KB)
├── data/                   # Market data ingestion & preprocessing
│   ├── __init__.py
│   ├── fetcher.py          # Yahoo Finance OHLCV fetcher, cache, liquidity filter & presets
│   ├── preprocessor.py     # Eq. 1 returns, Table-1 stats, 80/20 split & causal risk metrics
│   └── cache/              # Local pickled OHLCV cache (gitignored)
├── docs/                   # Diagrams, notes & reports
│   ├── diagrams/           # Module design HTML/PNG/SVG diagrams
│   ├── m1_report.md        # M1 reward, penalty & epsilon study
│   ├── m2_training_notes.md# M2 DQN stability & training notes
│   ├── m4_data_cnn_notes.md# M4 dataset & CNN architecture notes
│   ├── results_comparison.md # Template for baseline vs. upgraded evaluation
│   └── team_schedule.md    # 4-member sprint guide
├── models/                 # Neural network & weight export
│   ├── __init__.py
│   ├── cnn_dqn.py          # L6_16x32 default (111,219 params) + Table-10 ablation variants
│   ├── numpy_cnn.py        # Pure-NumPy inference mirror (8.46e-6 parity with PyTorch)
│   ├── export_weights.py   # Exports checkpoint -> models/weights.npz & syncs api/weights.npz
│   ├── dqn_checkpoint.pt   # Trained PyTorch checkpoint
│   └── weights.npz         # Exported compressed NumPy weights
├── notebooks/              # Colab experiment notebook (M1)
├── portfolio/              # Portfolio construction & backtesting
│   ├── __init__.py
│   └── backtester.py       # Alg. 2 & 3, turnover, TR#, Cor, tau filter & Monte Carlo Z-score
├── public/                 # Vercel static frontend (production only)
│   └── index.html          # Responsive, customizable web dashboard
├── representation/         # Chart image encoding
│   ├── __init__.py
│   └── chart_builder.py    # Vectorized 32x32 binary price/volume chart builder
├── tests/                  # 36 unit tests (agent, M1 pipeline, backtester, CNN, parity)
├── train.py                # Train DQN (baseline or upgraded flags + CSV logging)
├── evaluate.py             # Out-of-sample evaluation (multi-fee, tau, Z-score, JSON)
├── run_experiments.py      # Multi-seed M1 experiment runner
├── aggregate_results.py    # Aggregates M1 experiment outputs
├── run_local.py            # Local dev server (serves public/ + /api)
├── requirements.txt        # Minimal Vercel runtime deps (numpy, yfinance)
├── requirements-dev.txt    # Local training/testing deps (adds torch, pandas)
└── vercel.json             # Rewrites /api/* -> /api/index.py
```

---

## 2. Quick Start

### Install Dependencies
- **Production / API only:**
  ```bash
  pip install -r requirements.txt
  ```
- **Local training, evaluation & tests:**
  ```bash
  pip install -r requirements-dev.txt
  ```

### Run the Web App Locally
```bash
python run_local.py
```
Open `http://127.0.0.1:8000`. Use **Customize** or **Edit** (top-right) to modify watchlist pills, ticker tape, labels, defaults, and chart sizes (saved per device in `localStorage`).

### Run Unit Tests
```bash
python -m unittest discover -v
```
*(Expected: `36 / 36` passed, PyTorch ↔ NumPy parity `< 1e-4`.)*

### Train, Export & Evaluate (`v1.1` Examples)
```bash
# Baseline (Lee et al. 2019 defaults)
python train.py --steps 50000 --seed 42 --save-path models/dqn_baseline.pt --log-path logs/baseline.csv

# Upgraded (M1 + M2 flags)
python train.py --steps 50000 --seed 42 --reward-mode downside --eps-schedule 0.6 --double-dqn --loss huber --soft-tau 0.005 --per --save-path models/dqn_checkpoint.pt --log-path logs/upgraded.csv

# Export weights (auto-syncs api/weights.npz)
python models/export_weights.py

# Evaluate across fees with risk-free rate, tau filter & Monte Carlo Z-score
python evaluate.py --checkpoint models/dqn_checkpoint.pt --start 2023-01-01 --end 2023-12-31 --k 20 --rf 0.0 --min-signal-tau 0.0 --zscore-sims 500 --zetas 0.0 0.001 0.002 0.003
```

---

## 3. Paper Baseline vs. Our Implementation

1. **Reference Paper:** Trains on 1,534 Russell 3000 stocks for 5M steps; evaluates across 31 countries over 12 years using rendered 2D chart images.
2. **Our Implementation:** Vectorized NumPy `32×32` chart builder (no Matplotlib/disk I/O), configurable ticker presets, pure-NumPy serverless inference, modern DQN stability & risk-adjusted upgrades, API TTL caching, and a responsive web UI.
3. **Why:** Keeps production footprint tiny (`~413 KB` weights, no PyTorch on Vercel) for fast, low-cost global demos.

> **Disclaimer:** This project is for **educational and research purposes only** and does not constitute financial or investment advice.
