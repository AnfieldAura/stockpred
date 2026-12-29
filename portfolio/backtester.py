import numpy as np
from typing import Dict, List, Optional


class PortfolioBacktester:
    """
    Implements Market Neutral (Algorithm 2) and Top/Bottom K (Algorithm 3)
    portfolio construction and backtesting from Lee et al. (2019).
    """
    def __init__(
        self,
        transaction_cost_zeta: float = 0.001,
        risk_free_rate_annual: float = 0.0
    ):
        """
        transaction_cost_zeta: per-transaction cost (e.g. 0.001 = 0.1%, 0.002 = 0.2%)
        risk_free_rate_annual: optional annualized risk-free rate as decimal (e.g. 0.04 = 4%)
        """
        self.zeta = transaction_cost_zeta
        self.risk_free_rate_annual = risk_free_rate_annual

    @staticmethod
    def construct_market_neutral_weights(
        actions: np.ndarray,
        scores: Optional[np.ndarray] = None,
        min_signal_tau: float = 0.0
    ) -> np.ndarray:
        """
        Algorithm 2: Market Neutral Portfolio.
        actions: array of length N with values in {1.0 (Long), 0.0 (Neutral), -1.0 (Short)}.
        scores: optional array of Q_Long - Q_Short used when min_signal_tau > 0.
        min_signal_tau: turnover-cutting threshold; keeps only signals with |Q_L - Q_S| > tau.
        Returns alpha_n where sum(alpha_n) = 0 and sum(|alpha_n|) = 1.0 (or zeros if flat).
        """
        n = len(actions)
        alpha = actions.astype(np.float64).copy()

        if scores is not None and min_signal_tau > 0.0:
            scores_arr = np.asarray(scores, dtype=np.float64)
            alpha = np.where(np.abs(scores_arr) > min_signal_tau, alpha, 0.0)

        # If no active signals survive threshold filtering, remain flat
        if np.all(alpha == 0.0):
            return np.zeros(n, dtype=np.float64)

        # Mean subtraction to enforce sum(alpha) = 0
        mu = np.mean(alpha)
        alpha = alpha - mu

        # Scale by sum of absolute values to enforce sum(|alpha|) = 1.0
        sigma = np.sum(np.abs(alpha))
        if sigma > 1e-8:
            alpha = alpha / sigma
        else:
            alpha = np.zeros(n, dtype=np.float64)
        return alpha

    @staticmethod
    def construct_top_bottom_k_weights(
        q_long_minus_q_short: np.ndarray,
        k_pct: float = 10.0,
        min_signal_tau: float = 0.0
    ) -> np.ndarray:
        """
        Algorithm 3: Top/Bottom K Portfolio.
        q_long_minus_q_short: array of score = Q_Long - Q_Short for N companies.
        k_pct: percentage for top/bottom cutoff (e.g. 5.0, 10.0, 20.0).
        min_signal_tau: turnover-cutting threshold; when > 0, only longs with
            score > tau and shorts with score < -tau are eligible.
        Returns alpha_s where sum(|alpha_s|) = 1.0 and Long/Short balanced (or zeros if flat).
        """
        scores = np.asarray(q_long_minus_q_short, dtype=np.float64)
        n = len(scores)
        alpha = np.zeros(n, dtype=np.float64)

        k_count = max(1, int(np.round(n * (k_pct / 100.0))))

        if min_signal_tau > 0.0:
            pos_indices = np.where(scores > min_signal_tau)[0]
            neg_indices = np.where(scores < -min_signal_tau)[0]
            eff_k = min(k_count, len(pos_indices), len(neg_indices))
            if eff_k == 0:
                return alpha

            # Pick lowest eff_k negative scores and highest eff_k positive scores
            bottom_indices = neg_indices[np.argsort(scores[neg_indices])[:eff_k]]
            top_indices = pos_indices[np.argsort(scores[pos_indices])[-eff_k:]]
        else:
            sorted_indices = np.argsort(scores)
            bottom_indices = sorted_indices[:k_count]
            top_indices = sorted_indices[-k_count:]

        # Bottom K% get -1.0, Top K% get +1.0
        alpha[bottom_indices] = -1.0
        alpha[top_indices] = 1.0

        sigma = np.sum(np.abs(alpha))
        if sigma > 1e-8:
            alpha = alpha / sigma
        return alpha

    def simulate(
        self,
        weights_history: List[np.ndarray],
        returns_history: List[np.ndarray],
        market_returns: Optional[np.ndarray] = None,
        risk_free_rate_annual: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Runs portfolio simulation over T days:
        weights_history: list of T vectors of length N (portfolio weights alpha_t).
        returns_history: list of T vectors of length N (actual % return of each stock from t to t+1).
        market_returns: optional 1D array of length T with benchmark % daily returns.
            If omitted, uses the equal-weighted daily mean return of the stock universe.
        risk_free_rate_annual: optional override for annualized risk-free rate (decimal).
        """
        t_days = len(weights_history)
        assert t_days == len(returns_history), "Mismatch between weights and returns lengths"
        if t_days == 0:
            raise ValueError("weights_history and returns_history must be non-empty")

        rf_annual = self.risk_free_rate_annual if risk_free_rate_annual is None else risk_free_rate_annual
        rf_daily_pct = (rf_annual / 252.0) * 100.0

        num_stocks = len(weights_history[0])
        daily_net_returns = []
        daily_turnovers = []
        prev_weights = np.zeros_like(weights_history[0], dtype=np.float64)
        total_stock_trades = 0

        for t in range(t_days):
            w = np.asarray(weights_history[t], dtype=np.float64)
            ret = np.nan_to_num(np.asarray(returns_history[t], dtype=np.float64), nan=0.0)  # % returns, e.g. 1.5%

            # Turnover & transaction cost: zeta * sum(|w_t - w_{t-1}|)
            delta = np.abs(w - prev_weights)
            turnover = float(np.sum(delta))
            cost = self.zeta * turnover * 100.0  # converted to % points

            # Gross portfolio return (%): sum(w * ret)
            gross_ret = float(np.sum(w * ret))
            net_ret = gross_ret - cost

            daily_net_returns.append(net_ret)
            daily_turnovers.append(turnover)
            total_stock_trades += int(np.sum(delta > 1e-6))
            prev_weights = w

        daily_net_returns = np.array(daily_net_returns, dtype=np.float64)
        avg_daily_turnover = float(np.mean(daily_turnovers)) if t_days > 0 else 0.0

        # Performance metrics
        mean_daily = float(np.mean(daily_net_returns))
        excess_daily = daily_net_returns - rf_daily_pct
        std_excess = float(np.std(excess_daily))

        annual_return = mean_daily * 252.0
        if std_excess < 1e-12:
            annual_sharpe = 0.0
        else:
            annual_sharpe = float((np.mean(excess_daily) / std_excess) * np.sqrt(252.0))

        # Average trades per stock per year (TR#)
        avg_trades_per_stock_per_year = (
            (total_stock_trades / max(1, num_stocks)) * (252.0 / t_days)
        )

        # Market correlation (Cor)
        if market_returns is not None:
            mkt_ret = np.asarray(market_returns, dtype=np.float64)
            assert len(mkt_ret) == t_days, "Mismatch between market_returns and simulation length"
            mkt_ret = np.nan_to_num(mkt_ret, nan=0.0)
        else:
            returns_mat = np.array(
                [np.nan_to_num(np.asarray(r, dtype=np.float64), nan=0.0) for r in returns_history],
                dtype=np.float64
            )
            mkt_ret = np.mean(returns_mat, axis=1)

        if t_days < 2 or np.std(daily_net_returns) < 1e-12 or np.std(mkt_ret) < 1e-12:
            market_correlation = 0.0
        else:
            market_correlation = float(np.corrcoef(daily_net_returns, mkt_ret)[0, 1])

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
            "avg_trades_per_stock_per_year": avg_trades_per_stock_per_year,
            "market_correlation": market_correlation,
            "total_days": t_days
        }

    def monte_carlo_zscore(
        self,
        strategy_annual_return_pct: float,
        returns_history: List[np.ndarray],
        k_pct: float = 20.0,
        num_sims: int = 1000,
        mode: str = "market_neutral",
        seed: Optional[int] = 42
    ) -> Dict[str, float]:
        """
        Compares the strategy's annualized return against random portfolios under the
        same transaction cost (self.zeta) and universe returns.

        mode: "market_neutral" (random actions in {-1, 0, +1}) or
              "top_bottom_k" (random balanced top/bottom K% selection).
        """
        if num_sims <= 0:
            raise ValueError("num_sims must be positive")
        if mode not in ("market_neutral", "top_bottom_k"):
            raise ValueError(f"Unsupported mode: {mode}")

        returns_mat = np.array(
            [np.nan_to_num(np.asarray(r, dtype=np.float64), nan=0.0) for r in returns_history],
            dtype=np.float64
        )
        t_days, num_stocks = returns_mat.shape
        if t_days == 0 or num_stocks == 0:
            raise ValueError("returns_history must be non-empty")

        rng = np.random.default_rng(seed)
        sim_annual_returns = np.empty(num_sims, dtype=np.float64)
        k_count = max(1, int(np.round(num_stocks * (k_pct / 100.0))))

        for s in range(num_sims):
            if mode == "market_neutral":
                raw = rng.integers(-1, 2, size=(t_days, num_stocks)).astype(np.float64)
                centered = raw - np.mean(raw, axis=1, keepdims=True)
                sigma = np.sum(np.abs(centered), axis=1, keepdims=True)
                weights = np.divide(
                    centered,
                    sigma,
                    out=np.zeros_like(centered),
                    where=sigma > 1e-8
                )
            else:
                weights = np.zeros((t_days, num_stocks), dtype=np.float64)
                rand_scores = rng.random((t_days, num_stocks))
                order = np.argsort(rand_scores, axis=1)
                row_idx = np.arange(t_days)[:, None]
                weights[row_idx, order[:, :k_count]] = -1.0
                weights[row_idx, order[:, -k_count:]] = 1.0
                sigma = np.sum(np.abs(weights), axis=1, keepdims=True)
                weights = np.divide(
                    weights,
                    sigma,
                    out=np.zeros_like(weights),
                    where=sigma > 1e-8
                )

            prev_weights = np.vstack([np.zeros((1, num_stocks), dtype=np.float64), weights[:-1]])
            turnover = np.sum(np.abs(weights - prev_weights), axis=1)
            daily_net = np.sum(weights * returns_mat, axis=1) - (self.zeta * turnover * 100.0)
            sim_annual_returns[s] = float(np.mean(daily_net)) * 252.0

        rand_mean = float(np.mean(sim_annual_returns))
        rand_std = float(np.std(sim_annual_returns))
        if rand_std < 1e-12:
            z_score = 0.0
        else:
            z_score = float((strategy_annual_return_pct - rand_mean) / rand_std)

        p_value = float((np.sum(sim_annual_returns >= strategy_annual_return_pct) + 1) / (num_sims + 1))

        return {
            "z_score": z_score,
            "p_value": p_value,
            "random_mean_return_pct": rand_mean,
            "random_std_return_pct": rand_std,
            "num_sims": int(num_sims),
            "mode": mode
        }
