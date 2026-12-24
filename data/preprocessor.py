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
