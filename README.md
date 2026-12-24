# Lightweight DQN Stock Prediction

A lightweight Python implementation of the Deep Q-Network (DQN) stock prediction system based on:
> **"Global Stock Market Prediction Based on Stock Chart Images Using Deep Q-Network"**  
> *Jinho Lee, Raehyun Kim, Yookyung Koh, and Jaewoo Kang (IEEE Access, 2019)*

Training uses **PyTorch**, while production inference runs in **pure NumPy (`~413 KB` weights)** with a responsive, customizable web dashboard deployed on **Vercel**.

---

## 1. Project Structure

```
stockpred/
├── agent/                  # RL agent & experience memory
│   ├── __init__.py
│   ├── dqn_agent.py        # DQN agent (target sync, epsilon decay, Bellman MSE loss)
│   └── replay_buffer.py    # Experience replay buffer (capacity M)
├── api/                    # Vercel serverless backend (production only)
│   ├── index.py            # GET /api?ticker=...&market=auto|in|us
│   └── weights.npz         # Synced NumPy model weights (~413 KB)
├── data/                   # Market data ingestion & preprocessing
│   ├── __init__.py
│   ├── fetcher.py          # Yahoo Finance OHLCV fetcher + cache + liquidity filter
│   ├── preprocessor.py     # Bounded daily returns [-20%, +20%] & mean neutralization
│   └── cache/              # Local pickled OHLCV cache (gitignored)
├── docs/                   # Presentation & architecture assets
│   └── diagrams/           # Module design HTML/PNG/SVG diagrams
├── models/                 # Neural network & weight export
│   ├── __init__.py
│   ├── cnn_dqn.py          # PyTorch 6-layer CNN (4 Conv + 2 FC, 111,219 params)
│   ├── numpy_cnn.py        # Pure-NumPy inference mirror (<1e-5 parity with PyTorch)
│   ├── export_weights.py   # Exports checkpoint -> models/weights.npz & syncs api/weights.npz
│   ├── dqn_checkpoint.pt   # Trained PyTorch checkpoint
│   └── weights.npz         # Exported compressed NumPy weights
├── portfolio/              # Portfolio construction & backtesting
│   ├── __init__.py
│   └── backtester.py       # Market Neutral & Top/Bottom K% daily backtester
├── public/                 # Vercel static frontend (production only)
│   └── index.html          # Responsive, user-editable web dashboard
├── representation/         # Chart image encoding
│   ├── __init__.py
│   └── chart_builder.py    # Vectorized 32x32 binary price/volume chart builder
├── tests/                  # Unit tests (PyTorch, NumPy parity, agent, backtester)
│   ├── __init__.py
│   └── test_*.py
├── train.py                # Train DQN & save checkpoint
├── evaluate.py             # Out-of-sample evaluation & transaction-cost backtest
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
Then open `http://127.0.0.1:8000` in your browser. Click **Customize** or **Edit** in the top-right to modify the watchlist, ticker tape, labels, defaults, and chart sizes (persisted per device in `localStorage`).

### Run Unit Tests
```bash
python -m unittest discover -v
```

### Train, Export & Evaluate
```bash
python train.py --steps 10000 --lr 1e-5
python models/export_weights.py
python evaluate.py --checkpoint models/dqn_checkpoint.pt --start 2023-01-01 --end 2023-12-31 --k 20
```

---

## 3. Paper Baseline vs. Our Implementation

1. **Reference Paper:** Trains on 1,500 Russell 3000 stocks for 5M steps; evaluates across 31 countries over 12 years using rendered 2D chart images.
2. **Our Implementation:** Vectorized NumPy `32×32` chart builder (no Matplotlib/disk I/O), configurable stock universe (default 15 US large-caps), pure-NumPy serverless inference, and a responsive web UI.
3. **Why:** Keeps runtime footprint tiny (`~413 KB` weights, no PyTorch on Vercel) for fast, low-cost serverless deployment.
"# stockpred" 
