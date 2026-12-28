import numpy as np
import pandas as pd
from typing import Tuple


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


def rolling_std(
    returns_df: pd.DataFrame,
    window: int = 20,
    min_periods: int = None
) -> pd.DataFrame:
    """
    Computes rolling sample standard deviation of raw daily returns strictly prior to day t.

    Lookahead prevention:
        returns_df.iloc[t] holds L_t = 100 * (P_{t+1} - P_t) / P_t (tomorrow's return).
        At decision time t, only returns up to L_{t-1} are known. Therefore we apply
        shift(1) before rolling so index t uses [L_{t-window}, ..., L_{t-1}].

    Edge-case handling:
        - Days with fewer than min_periods (defaults to window) prior observations return NaN.
        - Constant price windows produce 0.0 (handled with an epsilon floor at reward time).
    """
    if window < 2:
        raise ValueError(f"window must be >= 2 for sample std, got {window}")
    mp = window if min_periods is None else min_periods
    past_returns = returns_df.shift(1)
    return past_returns.rolling(window=window, min_periods=mp).std(ddof=1)


def rolling_downside_std(
    returns_df: pd.DataFrame,
    window: int = 20,
    min_periods: int = None,
    target_return: float = 0.0
) -> pd.DataFrame:
    """
    Computes Sortino-style rolling target downside deviation strictly prior to day t:
        sigma_down(t) = sqrt( (1 / W) * sum_{i=t-W}^{t-1} min(0, L_i - target_return)^2 )

    Why target downside deviation (Sortino, 1994) instead of sample std of negative days only:
        1. Always well-defined when 0 or 1 negative days occur in the window (returns 0.0
           instead of NaN when no downside occurred).
        2. Captures both frequency and magnitude of negative returns.

    Lookahead prevention:
        Applies shift(1) so index t uses strictly past returns [L_{t-window}, ..., L_{t-1}].
        Should be computed on raw bounded returns (not mean-neutralized returns) so the
        0% threshold corresponds to true financial losses.

    Edge-case handling:
        - Days with fewer than min_periods (defaults to window) prior observations return NaN.
        - Windows with all returns >= target_return return 0.0.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    mp = window if min_periods is None else min_periods
    past_returns = returns_df.shift(1)
    downside = np.minimum(past_returns - target_return, 0.0)
    downside_sq = downside ** 2
    mean_downside_sq = downside_sq.rolling(window=window, min_periods=mp).mean()
    return np.sqrt(mean_downside_sq)
