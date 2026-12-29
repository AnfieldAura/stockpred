import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


def compute_bounded_returns(close_df: pd.DataFrame, bound: float = 20.0) -> pd.DataFrame:
    """
    Computes daily return in percentage L^c_t = 100 * (Price_{t+1} - Price_t) / Price_t.
    Bounds returns between -bound% and +bound% (Section III-C Eq. 1).
    """
    # Shift(-1) gives Price_{t+1}
    next_price = close_df.shift(-1)
    returns = 100.0 * (next_price - close_df) / close_df
    # Clip to [-bound, bound]
    bounded_returns = returns.clip(lower=-bound, upper=bound)
    return bounded_returns


def neutralize_training_returns(train_returns: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """
    Subtracts overall average daily return of training set to address market drift imbalance.
    Returns neutralized dataframe and the scalar mean subtracted.
    """
    valid_returns = train_returns.dropna().values.flatten()
    mean_return = float(np.mean(valid_returns)) if len(valid_returns) > 0 else 0.0
    neutralized = train_returns - mean_return
    return neutralized, mean_return


def compute_dataset_stats(
    returns_raw: pd.DataFrame,
    returns_neutralized: Optional[pd.DataFrame] = None,
    bound: float = 20.0,
) -> Dict[str, float]:
    """
    Computes Table-1-style dataset summary metrics from Lee et al. (2019), Section III-C:
    - num_stocks: number of valid tickers (columns)
    - num_rows: total non-NaN daily return observations (Data#)
    - avg_return: mean daily return % (uses neutralized df if supplied, so train avg ~= 0)
    - std_return: standard deviation of daily returns %
    - excess_rate_over_20pct: fraction of raw returns with |return| > bound (default 20%)
    """
    raw_vals = returns_raw.values.astype(np.float64).ravel()
    raw_valid = raw_vals[~np.isnan(raw_vals)]

    target_df = returns_neutralized if returns_neutralized is not None else returns_raw
    target_vals = target_df.values.astype(np.float64).ravel()
    target_valid = target_vals[~np.isnan(target_vals)]

    num_stocks = int(returns_raw.shape[1])
    num_rows = int(len(raw_valid))
    avg_return = float(np.mean(target_valid)) if len(target_valid) > 0 else 0.0
    std_return = float(np.std(target_valid)) if len(target_valid) > 0 else 0.0
    excess_rate = float(np.mean(np.abs(raw_valid) > bound)) if len(raw_valid) > 0 else 0.0

    return {
        "num_stocks": num_stocks,
        "num_rows": num_rows,
        "avg_return": avg_return,
        "std_return": std_return,
        "excess_rate_over_20pct": excess_rate,
    }


def chronological_train_val_split(
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits aligned OHLCV close and volume DataFrames chronologically (no shuffling)
    into training (first train_ratio) and validation (remaining) subsets to avoid look-ahead bias.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be strictly between 0 and 1, got {train_ratio}.")
    if len(close_df) != len(volume_df):
        raise ValueError(
            f"close_df ({len(close_df)}) and volume_df ({len(volume_df)}) must have equal length."
        )
    if len(close_df) < 2:
        raise ValueError(f"Need at least 2 rows to split, got {len(close_df)}.")

    split_idx = int(np.floor(len(close_df) * train_ratio))
    split_idx = min(max(split_idx, 1), len(close_df) - 1)

    train_close = close_df.iloc[:split_idx].copy()
    train_vol = volume_df.iloc[:split_idx].copy()
    val_close = close_df.iloc[split_idx:].copy()
    val_vol = volume_df.iloc[split_idx:].copy()

    return train_close, train_vol, val_close, val_vol
