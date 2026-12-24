import numpy as np


class NumpyCNNDQNAgent:
    """
    Zero-dependency pure-NumPy inference engine for the 6-layer CNN DQN model.
    Matches PyTorch outputs with < 1e-5 numerical difference.
    Avoids heavy PyTorch dependency for ultra-lightweight Vercel serverless deployment.
    """
    def __init__(self, npz_path: str = "models/weights.npz"):
        data = np.load(npz_path)
        self.w = {k: data[k] for k in data.files}

    def _conv2d(self, x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        # x: (B, C_in, H, W)
        # w: (C_out, C_in, K, K)
        # b: (C_out,)
        # Pad with 2 on H and W
        x_pad = np.pad(x, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, (5, 5), axis=(2, 3))
        out = np.einsum("bihwkl,oikl->bohw", windows, w) + b[None, :, None, None]
        return out

    def _bn2d(self, x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        inv_std = 1.0 / np.sqrt(var + eps)
        return (x - mean[None, :, None, None]) * (inv_std * gamma)[None, :, None, None] + beta[None, :, None, None]

    def _bn1d(self, x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        inv_std = 1.0 / np.sqrt(var + eps)
        return (x - mean[None, :]) * (inv_std * gamma)[None, :] + beta[None, :]

    def _maxpool2d(self, x: np.ndarray) -> np.ndarray:
        # (B, C, H, W) -> (B, C, H//2, 2, W//2, 2) -> max over (3, 5)
        B, C, H, W = x.shape
        return x.reshape(B, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))

    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        # x: shape (B, 1, 32, 32)
        # Block 1
        x = self._conv2d(x, self.w["features.0.weight"], self.w["features.0.bias"])
        x = self._bn2d(x, self.w["features.1.weight"], self.w["features.1.bias"], self.w["features.1.running_mean"], self.w["features.1.running_var"])
        x = self._relu(x)

        x = self._conv2d(x, self.w["features.3.weight"], self.w["features.3.bias"])
        x = self._bn2d(x, self.w["features.4.weight"], self.w["features.4.bias"], self.w["features.4.running_mean"], self.w["features.4.running_var"])
        x = self._relu(x)
        x = self._maxpool2d(x)

        # Block 2
        x = self._conv2d(x, self.w["features.7.weight"], self.w["features.7.bias"])
        x = self._bn2d(x, self.w["features.8.weight"], self.w["features.8.bias"], self.w["features.8.running_mean"], self.w["features.8.running_var"])
        x = self._relu(x)

        x = self._conv2d(x, self.w["features.10.weight"], self.w["features.10.bias"])
        x = self._bn2d(x, self.w["features.11.weight"], self.w["features.11.bias"], self.w["features.11.running_mean"], self.w["features.11.running_var"])
        x = self._relu(x)
        x = self._maxpool2d(x)

        # Flatten
        B = x.shape[0]
        x = x.reshape(B, -1)

        # Classifier
        x = x @ self.w["classifier.0.weight"].T + self.w["classifier.0.bias"]
        x = self._bn1d(x, self.w["classifier.1.weight"], self.w["classifier.1.bias"], self.w["classifier.1.running_mean"], self.w["classifier.1.running_var"])
        x = self._relu(x)

        # Final FC (Q-values)
        q_values = x @ self.w["classifier.3.weight"].T + self.w["classifier.3.bias"]
        return q_values
