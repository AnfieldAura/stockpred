import os
import pandas as pd
from typing import List, Tuple


def fetch_stock_data(
    tickers: List[str],
    start_date: str,
    end_date: str,
    cache_dir: str = "data/cache"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetches daily Adjusted Close and Volume data for given tickers.
    Caches results locally to avoid redundant API downloads.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"ohlcv_{start_date}_{end_date}.pkl")

    if os.path.exists(cache_file):
        cached = pd.read_pickle(cache_file)
        return cached["close"], cached["volume"]

    import yfinance as yf
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)

    if isinstance(data.columns, pd.MultiIndex):
        close_df = data["Close"]
        volume_df = data["Volume"]
    else:
        close_df = pd.DataFrame({tickers[0]: data["Close"]})
        volume_df = pd.DataFrame({tickers[0]: data["Volume"]})

    # Save to cache
    pd.to_pickle({"close": close_df, "volume": volume_df}, cache_file)
    return close_df, volume_df


def filter_liquid_stocks(
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    max_zero_vol_ratio: float = 0.25
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Eliminates companies with:
    1. Entirely missing price data.
    2. Zero volume on > 25% of trading days (Section III-C in paper).
    """
    valid_tickers = []
    total_days = len(close_df)

    for col in close_df.columns:
        prices = close_df[col]
        volumes = volume_df[col]

        # Check if price data is completely missing or largely NaN
        if prices.isna().sum() / total_days > 0.1:
            continue

        # Check zero-volume days ratio
        zero_vol_count = (volumes == 0) | volumes.isna()
        if (zero_vol_count.sum() / total_days) > max_zero_vol_ratio:
            continue

        valid_tickers.append(col)

    filtered_close = close_df[valid_tickers].ffill().bfill()
    filtered_volume = volume_df[valid_tickers].fillna(0.0)

    return filtered_close, filtered_volume
