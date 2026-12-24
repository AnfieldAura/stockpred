import numpy as np
import torch


def build_chart_matrix(prices: np.ndarray, volumes: np.ndarray, window_size: int = 32) -> np.ndarray:
    """
    Constructs a (1, W, W) binary chart image from W days of price and volume.
    Top 15 rows: Close price (row 0 = highest, row 14 = lowest)
    Middle 2 rows: Empty (rows 15, 16 all zeros)
    Bottom 15 rows: Volume (row 17 = highest, row 31 = lowest)
    """
    assert len(prices) == window_size, f"Expected {window_size} prices, got {len(prices)}"
    assert len(volumes) == window_size, f"Expected {window_size} volumes, got {len(volumes)}"

    matrix = np.zeros((window_size, window_size), dtype=np.float32)

    # Min-Max normalize prices over the W-day window
    p_min, p_max = float(np.min(prices)), float(np.max(prices))
    if p_max > p_min:
        norm_prices = (prices - p_min) / (p_max - p_min)
    else:
        norm_prices = np.full(window_size, 0.5)

    # Min-Max normalize volumes over the W-day window
    v_min, v_max = float(np.min(volumes)), float(np.max(volumes))
    if v_max > v_min:
        norm_volumes = (volumes - v_min) / (v_max - v_min)
    else:
        norm_volumes = np.full(window_size, 0.5)

    # Map prices to rows 0..14 (highest price -> row 0, lowest -> row 14)
    price_rows = np.clip(np.round((1.0 - norm_prices) * 14.0).astype(int), 0, 14)

    # Map volumes to rows 17..31 (highest volume -> row 17, lowest -> row 31)
    volume_rows = np.clip(np.round(31.0 - norm_volumes * 14.0).astype(int), 17, 31)

    cols = np.arange(window_size)
    matrix[price_rows, cols] = 1.0
    matrix[volume_rows, cols] = 1.0

    return np.expand_dims(matrix, axis=0)


def build_chart_tensor(prices: np.ndarray, volumes: np.ndarray, window_size: int = 32) -> torch.Tensor:
    """Returns the chart matrix as a PyTorch FloatTensor of shape (1, 1, W, W)."""
    mat = build_chart_matrix(prices, volumes, window_size)
    return torch.from_numpy(mat).unsqueeze(0).float()
