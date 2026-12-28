import numpy as np
from typing import Dict, List, Optional


class PortfolioBacktester:
    """
    Implements Market Neutral (Algorithm 2) and Top/Bottom K (Algorithm 3)
    portfolio construction and backtesting from Lee et al. (2019).
    """
    def __init__(self, transaction_cost_zeta: float = 0.001):
        """
        transaction_cost_zeta: per-transaction cost (e.g. 0.001 = 0.1%, 0.002 = 0.2%)
        """
        self.zeta = transaction_cost_zeta

    @staticmethod
    def construct_market_neutral_weights(actions: np.ndarray) -> np.ndarray:
        """
        Algorithm 2: Market Neutral Portfolio.
        actions: array of length N with values in {1.0 (Long), 0.0 (Neutral), -1.0 (Short)}.
        Returns alpha_n where sum(alpha_n) = 0 and sum(|alpha_n|) = 1.0.
        """
        n = len(actions)
        alpha = actions.astype(np.float64).copy()

        # Mean subtraction to enforce sum(alpha) = 0
        mu = np.mean(alpha)
        alpha = alpha - mu

        # Scale by sum of absolute values to enforce sum(|alpha|) = 1.0
        sigma = np.sum(np.abs(alpha))
        if sigma > 1e-8:
            alpha = alpha / sigma
        else:
            alpha = np.zeros(n)
        return alpha

    @staticmethod
    def construct_top_bottom_k_weights(q_long_minus_q_short: np.ndarray, k_pct: float = 10.0) -> np.ndarray:
        """
        Algorithm 3: Top/Bottom K Portfolio.
        q_long_minus_q_short: array of score = Q_Long - Q_Short for N companies.
        k_pct: percentage for top/bottom cutoff (e.g. 5.0, 10.0, 20.0).
        Returns alpha_s where sum(|alpha_s|) = 1.0 and Long/Short balanced.
        """
        n = len(q_long_minus_q_short)
        alpha = np.zeros(n, dtype=np.float64)

        k_count = max(1, int(np.round(n * (k_pct / 100.0))))
        sorted_indices = np.argsort(q_long_minus_q_short)

        # Bottom K% get -1.0
        bottom_indices = sorted_indices[:k_count]
        alpha[bottom_indices] = -1.0

        # Top K% get +1.0
        top_indices = sorted_indices[-k_count:]
        alpha[top_indices] = 1.0

        sigma = np.sum(np.abs(alpha))
        if sigma > 1e-8:
            alpha = alpha / sigma
        return alpha

    def simulate(
        self,
        weights_history: List[np.ndarray],
        returns_history: List[np.ndarray]
    ) -> Dict[str, float]:
        """
        Runs portfolio simulation over T days:
        weights_history: list of T vectors of length N (portfolio weights alpha_t).
        returns_history: list of T vectors of length N (actual % return of each stock from t to t+1).
        """
        t_days = len(weights_history)
        assert t_days == len(returns_history), "Mismatch between weights and returns lengths"

        daily_net_returns = []
        daily_turnovers = []
        prev_weights = np.zeros_like(weights_history[0])
        trade_count = 0

        for t in range(t_days):
            w = weights_history[t]
            ret = returns_history[t]  # % returns, e.g. 1.5%

            # Turnover & transaction cost: zeta * sum(|w_t - w_{t-1}|)
            turnover = float(np.sum(np.abs(w - prev_weights)))
            cost = self.zeta * turnover * 100.0  # converted to % points

            # Gross portfolio return (%): sum(w * ret)
            gross_ret = float(np.sum(w * ret))
            net_ret = gross_ret - cost

            daily_net_returns.append(net_ret)
            daily_turnovers.append(turnover)
            trade_count += int(turnover > 1e-6)
            prev_weights = w

        daily_net_returns = np.array(daily_net_returns)
        avg_daily_turnover = float(np.mean(daily_turnovers)) if t_days > 0 else 0.0

        # Performance metrics
        mean_daily = float(np.mean(daily_net_returns))
        std_daily = float(np.std(daily_net_returns)) + 1e-8

        annual_return = mean_daily * 252.0
        annual_sharpe = (mean_daily / std_daily) * np.sqrt(252.0)

        # Maximum Drawdown (MDD) calculation
        cumulative_wealth = np.cumprod(1.0 + daily_net_returns / 100.0)
        peak = np.maximum.accumulate(cumulative_wealth)
        drawdowns = (cumulative_wealth - peak) / peak
        mdd = float(np.min(drawdowns)) * 100.0  # as percentage

        return {
            "annual_return_pct": annual_return,
            "annual_sharpe": annual_sharpe,
            "max_drawdown_pct": mdd,
            "avg_daily_return_pct": mean_daily,
            "avg_daily_turnover": avg_daily_turnover,
            "annual_turnover": avg_daily_turnover * 252.0,
            "total_days": t_days
        }
