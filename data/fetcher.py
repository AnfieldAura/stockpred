import os
import pandas as pd
from typing import Dict, List, Tuple


# Named ticker universe presets for reproducible experiments
US_15: List[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "JPM", "JNJ", "V", "PG",
    "UNH", "HD", "BAC", "MA", "DIS",
]

US_TECH_EXTRA: List[str] = [
    "TSLA", "AMD", "INTC", "AVGO", "QCOM",
    "CRM", "ORCL", "NFLX", "ADBE", "CSCO",
]

INDIA_NIFTY_SAMPLE: List[str] = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "WIPRO.NS", "HINDUNILVR.NS",
    "MARUTI.NS", "M&M.NS", "BAJFINANCE.NS", "LT.NS", "SUNPHARMA.NS",
]

TICKER_PRESETS: Dict[str, List[str]] = {
    "US_15": US_15,
    "US_TECH_EXTRA": US_TECH_EXTRA,
    "INDIA_NIFTY_SAMPLE": INDIA_NIFTY_SAMPLE,
}


def get_ticker_preset(name: str) -> List[str]:
    """Returns a copy of a named ticker preset list."""
    key = name.strip().upper()
    if key not in TICKER_PRESETS:
        valid = ", ".join(sorted(TICKER_PRESETS.keys()))
        raise ValueError(f"Unknown ticker preset '{name}'. Available presets: {valid}")
    return list(TICKER_PRESETS[key])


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
