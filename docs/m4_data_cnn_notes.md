# Member 4 Notes — Data Pipeline, Chart Representation, CNN Engine & Training Notes

**Branch:** `feat/m4-data-cnn`  
**Paper Reference:** Lee et al. (2019), Sections I, II-A, III-A, III-B, III-C, IV-G, Eq. (1), Table 1 & Table 10.

---

## 1. What Was Added on `feat/m4-data-cnn`

| File | Changes |
| :--- | :--- |
| `data/fetcher.py` | Added named ticker presets (`US_15`, `US_TECH_EXTRA`, `INDIA_NIFTY_SAMPLE`), `TICKER_PRESETS`, and `get_ticker_preset(name)` (returns a defensive copy). Existing `fetch_stock_data` and `filter_liquid_stocks` signatures are untouched. |
| `data/preprocessor.py` | Added `compute_dataset_stats(returns_raw, returns_neutralized, bound=20.0)` for Table-1 metrics and `chronological_train_val_split(close_df, volume_df, train_ratio=0.8)` for leak-free time-ordered splitting. |
| `models/cnn_dqn.py` | Preserved exact default `CNNDQNAgent` (`L6_16x32`, **`111,219`** params). Added `ARCHITECTURE_SPECS`, `CNNVariantDQNAgent`, `build_cnn_dqn(arch_name=...)`, and `summarize_model_parameters(model)`. |
| `tests/test_preprocessor.py` | Added unit tests for ticker presets, Table-1 dataset stats, and chronological 80/20 split validation. |
| `tests/test_model.py` | Added exact parameter count assertion (`111,219`) and tests for all 4 Table-10 CNN variants, factory default compatibility, ordering (`L6_8x16 < L6_16x32 < L6_32x64`), and invalid architecture errors. |

No `.pt` or `.npz` binaries were committed on this branch, and `agent/`, `train.py`, `api/`, `public/`, and `portfolio/` were not modified.

---

## 2. Table-1 Style Dataset Summary (Verified on Local Cache)

| Dataset | Stocks (`N`) | Observations (`Data#`) | Avg Daily Return (`%`) | Std Dev (`%`) | Excess Rate (`\|r\| > 20%`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Paper Train (`US`, 2001–05)** | `1,534` | `1,876,082` | `0.0000` | `2.9313` | `0.0021` | Neutralized train set |
| **Ours Train (`US_15`, 2018–22)** | `15` | `18,870` | `0.0000` | `2.1055` | `0.000106` | Subtracted mean: `0.0664%`; 80/20 = `1,007 / 252` days |
| **Ours Test (`US_15`, 2023)** | `15` | `3,735` | `0.1461` | `1.6660` | `0.000535` | Un-neutralized out-of-sample test |

### Ticker Presets Available
- **`US_15`** (15 large-caps — default): `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `META`, `NVDA`, `JPM`, `JNJ`, `V`, `PG`, `UNH`, `HD`, `BAC`, `MA`, `DIS`
- **`US_TECH_EXTRA`** (10 extra US tech/semis): `TSLA`, `AMD`, `INTC`, `AVGO`, `QCOM`, `CRM`, `ORCL`, `NFLX`, `ADBE`, `CSCO`
- **`INDIA_NIFTY_SAMPLE`** (15 liquid NSE tickers): `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `SBIN.NS`, `BHARTIARTL.NS`, `ITC.NS`, `WIPRO.NS`, `HINDUNILVR.NS`, `MARUTI.NS`, `M&M.NS`, `BAJFINANCE.NS`, `LT.NS`, `SUNPHARMA.NS`

---

## 3. Chart Representation (`32 × 32 × 1` Binary Tensor)

From `representation/chart_builder.py` (Section III-A, Fig. 1):
- **Rows `0–14`:** Min-max normalized Adjusted Close price (`row 0` = max, `row 14` = min) over the last `W = 32` trading days **only** (avoids look-ahead bias vs. normalizing over the entire multi-year period).
- **Rows `15–16`:** Strict zero barrier (2 empty rows) separating price from volume.
- **Rows `17–31`:** Min-max normalized Volume (`row 17` = max, `row 31` = min).
- **Flat window safety:** If `max == min`, normalized values default to `0.5`.
- **Why vectorized NumPy?** Eliminates Matplotlib rendering and disk PNG I/O.

---

## 4. Default CNN Architecture (`L6_16x32`) — Exact Layer Breakdown

| Layer | Type | Output Shape | Trainable Params |
| :--- | :--- | :---: | :---: |
| `features.0` | `Conv2d(1 → 16, 5×5, pad=2)` | `(B, 16, 32, 32)` | `416` |
| `features.1` | `BatchNorm2d(16)` | `(B, 16, 32, 32)` | `32` |
| `features.2` | `ReLU` | `(B, 16, 32, 32)` | `0` |
| `features.3` | `Conv2d(16 → 16, 5×5, pad=2)` | `(B, 16, 32, 32)` | `6,416` |
| `features.4` | `BatchNorm2d(16)` | `(B, 16, 32, 32)` | `32` |
| `features.5` | `ReLU` | `(B, 16, 32, 32)` | `0` |
| `features.6` | `MaxPool2d(2×2, stride=2)` | `(B, 16, 16, 16)` | `0` |
| `features.7` | `Conv2d(16 → 32, 5×5, pad=2)` | `(B, 32, 16, 16)` | `12,832` |
| `features.8` | `BatchNorm2d(32)` | `(B, 32, 16, 16)` | `64` |
| `features.9` | `ReLU` | `(B, 32, 16, 16)` | `0` |
| `features.10` | `Conv2d(32 → 32, 5×5, pad=2)` | `(B, 32, 16, 16)` | `25,632` |
| `features.11` | `BatchNorm2d(32)` | `(B, 32, 16, 16)` | `64` |
| `features.12` | `ReLU` | `(B, 32, 16, 16)` | `0` |
| `features.13` | `MaxPool2d(2×2, stride=2)` | `(B, 32, 8, 8)` → `2,048` | `0` |
| `classifier.0` | `Linear(2048 → 32)` | `(B, 32)` | `65,568` |
| `classifier.1` | `BatchNorm1d(32)` | `(B, 32)` | `64` |
| `classifier.2` | `ReLU` | `(B, 32)` | `0` |
| `classifier.3` | `Linear(32 → 3)` *(linear, no Softmax)* | `(B, 3)` | `99` |
| **Total** | | | **`111,219`** |

### Table-10 Compact CNN Ablation Variants (`W = 32`)

| Variant | Conv Channels | FC Layers | Total Params | Paper US (06–18) Annual Return* |
| :--- | :--- | :--- | :---: | :---: |
| `L6_8x16` | `[8, 8, 16, 16]` | `1024 → 16 → 3` | **`28,027`** | `6.84%` |
| **`L6_16x32` *(default)*** | `[16, 16, 32, 32]` | `2048 → 32 → 3` | **`111,219`** | **`11.38%`** |
| `L6_32x64` | `[32, 32, 64, 64]` | `4096 → 16 → 3` | **`246,211`** | `6.79%` |
| `L4_16x32` | `[16, 32]` | `2048 → 32 → 3` | **`79,075`** | `11.50%` |

*\*Reference values from Lee et al. (2019), Table 10, Market Neutral before transaction costs. Naively doubling to `L6_32x64` drops US returns (`11.38% → 6.79%`) and Emerging returns (`41.18% → 20.36%`) due to overfitting noisy charts.*

---

## 5. Practical Training & Handoff Notes (For M2 & Team)

1. **Always normalize & neutralize strictly on the training split:** Use `chronological_train_val_split(close_df, vol_df, train_ratio=0.8)` *before* calling `neutralize_training_returns()`. Never subtract the test/validation mean — that leaks future market drift.
2. **Cache awareness:** `fetch_stock_data()` caches by `ohlcv_{start}_{end}.pkl` only (it does not include ticker list in the filename). When switching presets (`US_15` → `INDIA_NIFTY_SAMPLE`) over the same date range, pass a separate `cache_dir` (e.g., `data/cache_india`) or clear the old pickle first.
3. **Production parity rule:** Only **`L6_16x32`** (`111,219` params, `413.0 KB` `weights.npz`, PyTorch ↔ NumPy max diff `8.46 × 10⁻⁶`) currently matches `models/numpy_cnn.py` and `api/index.py`. If an ablation winner (`L4_16x32` or `L6_8x16`) is ever promoted to production, notify **M3** to update `predict_q_values()` inside `api/index.py`.
4. **Weight export rule:** After M2 finishes final training on `main`, run `python models/export_weights.py` once — it automatically writes `models/weights.npz` and syncs `api/weights.npz`.

---

## 6. Verification Results

- `python -m unittest discover -v` → **`15 / 15` passed (`3.13s`)**
- `L6_16x32` trainable parameters → **`111,219`**
- Exported weights size → **`413.0 KB`** (`39` layers/arrays)
- PyTorch ↔ NumPy max difference → **`8.46 × 10⁻⁶`**

---

## 7. Likely Viva Questions (Member 4)

1. **Why is there no Softmax at the output of the CNN?**  
   Because the CNN outputs **unbounded action values (Q-values)** representing expected cumulative returns (e.g., `+5.2` or `-1.8`), **not** class probabilities summing to 1. Using Softmax would destroy magnitude information needed for Q-learning and Top/Bottom `K%` ranking.
2. **Why min-max normalize over 32 days instead of the entire 5-year dataset?**  
   Two reasons: (1) it prevents **look-ahead bias** (today's chart cannot know future all-time highs/lows), and (2) it makes chart patterns **scale-invariant** across cheap and expensive stocks and across currencies (`$` and `₹`).
3. **Why keep the CNN small (`111,219` params) instead of using ResNet or a larger CNN?**  
   Financial chart images are very noisy. As Lee et al. Table 10 shows, increasing parameters to `L6_32x64` (`246k` params) actually *degrades* out-of-sample returns due to overfitting, while `L6_16x32` balances pattern capacity and generalization — and deploys cleanly in `413 KB` pure NumPy on Vercel.
