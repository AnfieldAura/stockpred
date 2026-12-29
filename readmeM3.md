# Member 3 (M3) Summary of Changes

This file explains in simple terms what Member 3 updated on branch `feat/m3-portfolio-ui`.

## What Was Changed (and What Wasn't)

- **Updated files:**
  - `portfolio/backtester.py`
  - `evaluate.py`
  - `api/index.py`
  - `public/index.html` (only a label and footer disclaimer — the design was not changed)
  - `tests/test_backtester.py`
  - `docs/results_comparison.md`
  - `readmeM3.md`
- **Not touched:** `agent/`, `train.py`, `data/`, `representation/`, and `models/` (these belong to other members).

---

## Plain-English Breakdown of Every Change

### 1. Better Trading & Risk Metrics (`portfolio/backtester.py` & `evaluate.py`)
We upgraded the backtesting and evaluation code so we can judge the AI trading strategy more fairly:
- **Risk-free rate for Sharpe Ratio (`risk_free_rate_annual` / `--rf`):** Defaults to `0.0`. Lets us compare the AI's return against a safe return (like a bank deposit or treasury bill) instead of assuming zero.
- **Average trades per stock per year (`TR#`):** Shows how often the AI buys/sells each stock in a year. Fewer trades usually means lower fees.
- **Market correlation (`Cor`):** Shows whether the AI's profits move together with the overall market or independently.
- **Skip weak signals (`--min-signal-tau`):** Ignores small, uncertain predictions where `|Q_L - Q_S|` is too tiny to be worth trading fees. This helps cut down unnecessary trading.
- **Luck check / Z-score test (`--zscore-sims`):** Compares the AI's return against many random portfolios using the same fees and stocks, to check if the AI is actually better than random guessing.
- **Multiple fee levels:** `evaluate.py` now checks `0.0%`, `0.1%`, `0.2%`, and `0.3%` trading fees automatically (`zeta = 0.0, 0.001, 0.002, 0.003`). It can also save results to a JSON file (`--output-json`).

### 2. Faster, Rate-Limit-Safe API (`api/index.py`)
- Added a **temporary in-memory cache** that saves each stock's result for **10 minutes** (up to **100 stocks** at a time).
- It is **thread-safe** (safe when multiple users ask at the same time).
- If two people search the same stock (even by different names like `AAPL` and `APPLE`), the API reuses the saved answer instead of calling Yahoo Finance again.
- The JSON data sent to the website stays completely the same (no breaking changes). An extra header (`X-Cache: HIT` or `MISS`) shows whether the answer came from cache.

### 3. Clearer Website Wording (`public/index.html`)
- Changed **`% Confidence`** to **`Signal Strength`** next to the AI's `(Q_L - Q_S)` score, because that number is a score difference — not a percentage chance of being right.
- Added a short **Educational Purposes Only** disclaimer at the bottom of the page stating this is not financial advice.
- The layout, colors, charts, and Customize/Edit features were left exactly as they were.

### 4. More Automated Tests (`tests/test_backtester.py`)
- Kept all 3 original tests.
- Added **5 new tests** to check:
  - Sharpe ratio with a risk-free rate
  - Trades per stock per year (`TR#`)
  - Market correlation (`Cor`)
  - Weak-signal filtering (`min_signal_tau`)
  - Random-portfolio Z-score test

### 5. Results Comparison Table (`docs/results_comparison.md`)
- Created ready-to-fill comparison tables for the **baseline model** vs. the **upgraded M2 model** across all 4 fee levels (`0.0`, `0.001`, `0.002`, `0.003`).
- Left the numbers blank on purpose (no fake numbers) because the upgraded M2 model isn't merged here yet and `pandas` / `yfinance` aren't installed on this computer.
- Included the exact commands to run once M2 merges.

---

## Checks That Were Run

- **Unit tests:** `14/14` runnable tests passed (including all **8/8** backtester tests). One unrelated test (`test_preprocessor.py`) couldn't run because `pandas` isn't installed in this environment.
- **Website JavaScript check (`node --check`):** Passed with no errors.
- **Python syntax check:** All edited Python files passed with no errors.
- **API cache test:** Confirmed (with a mock Yahoo Finance function) that repeated requests hit the cache, keep the same JSON format, and stay thread-safe.

---

## What Needs to Happen Next

1. **Push to GitHub:** This folder doesn't contain a `.git` folder, so copy these updated files into your git repository on branch `feat/m3-portfolio-ui`, commit, and push (Vercel will create a preview link automatically).
2. **After M2 merges:** Install `requirements-dev.txt`, run the commands inside `docs/results_comparison.md` for both the baseline and M2 models, paste the real numbers into the table, and re-run `python -m unittest discover -v`.
