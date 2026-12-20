"""GARCH volatility, rolling tail risk, Kupiec tests, and WTI hedge ratios."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import chi2, norm
import statsmodels.api as sm

from config import END_DATE, MODEL_START_DATE

LOGGER = logging.getLogger(__name__)


def fit_garch_models(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit GARCH, EGARCH, and GJR-GARCH with Student-t innovations."""
    returns = (
        panel.loc[
            (panel.index >= pd.Timestamp(MODEL_START_DATE))
            & (panel.index <= pd.Timestamp(END_DATE)),
            "gas_log_return",
        ].dropna()
        * 100.0
    )
    specs = {
        "GARCH(1,1)": {"vol": "GARCH", "p": 1, "o": 0, "q": 1},
        "EGARCH(1,1)": {"vol": "EGARCH", "p": 1, "o": 0, "q": 1},
        "GJR-GARCH(1,1)": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
    }
    fits: dict[str, Any] = {}
    scores = []
    for name, spec in specs.items():
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                fitted = arch_model(returns, mean="Constant", dist="StudentsT", rescale=False, **spec).fit(
                    disp="off", show_warning=False, options={"maxiter": 2000}
                )
            fits[name] = fitted
            scores.append({"Model": name, "AIC": fitted.aic, "BIC": fitted.bic, "Log-Likelihood": fitted.loglikelihood})
        except Exception as exc:
            LOGGER.warning("%s fit failed: %s", name, exc)
    if not fits:
        raise RuntimeError("All GARCH model fits failed")
    best_name = min(fits, key=lambda name: fits[name].aic)
    volatility_model = "GJR-GARCH(1,1)" if "GJR-GARCH(1,1)" in fits else best_name
    conditional_vol = fits[volatility_model].conditional_volatility / 100.0
    volatility = pd.DataFrame({"return_pct": returns, "conditional_volatility": conditional_vol})
    volatility.index.name = "date"
    return pd.DataFrame(scores).sort_values("AIC"), {
        "fits": fits,
        "best_model": best_name,
        "volatility_model": volatility_model,
        "volatility": volatility,
    }


def kupiec_pof(exceptions: np.ndarray, alpha: float) -> tuple[float, float]:
    """Return Kupiec proportion-of-failures LR statistic and p-value."""
    flags = np.asarray(exceptions, dtype=bool)
    n = len(flags)
    x = int(flags.sum())
    if n == 0:
        return np.nan, np.nan
    observed = np.clip(x / n, 1e-12, 1 - 1e-12)
    tail_probability = float(np.clip(alpha, 1e-12, 1 - 1e-12))
    log_likelihood_null = x * np.log(tail_probability) + (n - x) * np.log1p(-tail_probability)
    log_likelihood_alt = x * np.log(observed) + (n - x) * np.log1p(-observed)
    statistic = float(-2.0 * (log_likelihood_null - log_likelihood_alt))
    return statistic, float(chi2.sf(statistic, 1))


def rolling_var_backtest(panel: pd.DataFrame) -> pd.DataFrame:
    """Create expanding-window 1/4-week historical VaR/ES forecasts and backtests."""
    returns = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE)),
        "gas_log_return",
    ].dropna()
    test_start = max(pd.Timestamp("2022-01-01"), returns.index[-1] - pd.Timedelta(weeks=103))
    rows = []
    dates = returns.index
    for position, origin in enumerate(dates):
        if origin < test_start:
            continue
        for horizon in (1, 4):
            end_pos = position + horizon
            if end_pos >= len(dates):
                continue
            history = returns.iloc[max(0, position - 260):position + 1]
            if len(history) < 52:
                continue
            realized = float(returns.iloc[position + 1:end_pos + 1].sum())
            horizon_history = history if horizon == 1 else history.rolling(horizon).sum().dropna()
            for confidence in (0.95, 0.99):
                alpha = 1.0 - confidence
                quantile = float(horizon_history.quantile(alpha))
                var_loss = -quantile
                es_loss = -float(horizon_history.loc[horizon_history <= quantile].mean())
                rows.append(
                    {
                        "forecast_date": origin,
                        "target_date": dates[end_pos],
                        "horizon_weeks": horizon,
                        "confidence": confidence,
                        "VaR_loss": var_loss,
                        "ES_loss": es_loss,
                        "realized_return": realized,
                        "exception": realized < quantile,
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    for (horizon, confidence), index in result.groupby(["horizon_weeks", "confidence"]).groups.items():
        lr, pvalue = kupiec_pof(result.loc[index, "exception"].to_numpy(), 1.0 - confidence)
        result.loc[index, "kupiec_lr"] = lr
        result.loc[index, "kupiec_pvalue"] = pvalue
    return result


def hedge_ratios(panel: pd.DataFrame, window: int = 52) -> tuple[dict[str, float], pd.DataFrame]:
    """Estimate static OLS and rolling minimum-variance gasoline/WTI hedge ratios."""
    sample = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE)),
        ["d_gas", "d_wti_gal"],
    ].dropna()
    if len(sample) <= window:
        raise ValueError("Not enough weekly observations to estimate hedge ratios")
    fitted = sm.OLS(sample["d_gas"], sm.add_constant(sample["d_wti_gal"])).fit()
    static_beta = float(fitted.params["d_wti_gal"])
    static_hedged = sample["d_gas"] - static_beta * sample["d_wti_gal"]
    static_effectiveness = float(1.0 - static_hedged.var() / sample["d_gas"].var())
    rolling_beta = sample["d_gas"].rolling(window).cov(sample["d_wti_gal"]) / sample["d_wti_gal"].rolling(window).var()
    rolling_hedged = sample["d_gas"] - rolling_beta * sample["d_wti_gal"]
    rolling_effectiveness = 1.0 - rolling_hedged.rolling(window).var() / sample["d_gas"].rolling(window).var()
    frame = pd.DataFrame({"rolling_52w_beta": rolling_beta, "rolling_hedge_effectiveness": rolling_effectiveness})
    summary = {
        "static_ols_beta": static_beta,
        "static_hedge_effectiveness": static_effectiveness,
        "latest_rolling_52w_beta": float(rolling_beta.dropna().iloc[-1]),
        "latest_rolling_hedge_effectiveness": float(rolling_effectiveness.dropna().iloc[-1]),
    }
    return summary, frame


def forecast_gjr_volatility(fits: dict[str, Any], horizon: int = 12) -> pd.Series:
    """Forecast mean-zero GJR-GARCH return volatility from the selected fitted model."""
    model_name = "GJR-GARCH(1,1)" if "GJR-GARCH(1,1)" in fits["fits"] else fits["best_model"]
    fitted = fits["fits"][model_name]
    forecast = fitted.forecast(horizon=horizon, reindex=False)
    variance = forecast.variance.iloc[-1].to_numpy(dtype=float)
    dates = pd.date_range(pd.Timestamp(END_DATE) + pd.Timedelta(days=1), periods=horizon, freq="W-MON")
    return pd.Series(np.sqrt(np.maximum(variance, 0.0)) / 100.0, index=dates, name="forecast_volatility")


def run_risk_analysis(panel: pd.DataFrame) -> dict[str, Any]:
    """Fit volatility models and calculate risk/hedge diagnostics through the cutoff."""
    comparison, garch = fit_garch_models(panel)
    var = rolling_var_backtest(panel)
    hedge_summary, hedge_frame = hedge_ratios(panel)
    return {
        "garch_comparison": comparison,
        "garch": garch,
        "var_backtest": var,
        "hedge_summary": hedge_summary,
        "hedge_series": hedge_frame,
        "forward_volatility": forecast_gjr_volatility(garch),
    }
