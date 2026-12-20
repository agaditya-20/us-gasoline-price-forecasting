"""Time-series decomposition, stationarity, and residual diagnostics."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from arch.unitroot import PhillipsPerron
from statsmodels.graphics.tsaplots import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

from config import END_DATE, MODEL_START_DATE, SEASONAL_PERIOD

LOGGER = logging.getLogger(__name__)


def stl_decomposition(long_panel: pd.DataFrame) -> pd.DataFrame:
    """Return weekly trend, annual seasonal component, and irregular shocks."""
    series = long_panel.loc[
        (long_panel.index >= pd.Timestamp("1990-08-20"))
        & (long_panel.index <= pd.Timestamp(END_DATE)),
        "gasoline",
    ].dropna()
    if len(series) < 2 * SEASONAL_PERIOD:
        raise ValueError("STL needs at least two complete 52-week cycles")
    result = STL(series, period=SEASONAL_PERIOD, robust=True).fit()
    frame = pd.DataFrame(
        {"observed": series, "trend": result.trend, "seasonal": result.seasonal, "residual": result.resid}
    )
    frame.index.name = "date"
    return frame.loc[frame.index <= pd.Timestamp(END_DATE)]


def stationarity_battery(panel: pd.DataFrame) -> pd.DataFrame:
    """Run ADF, KPSS, and Phillips-Perron tests on levels, differences, and returns."""
    work = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE))
    ]
    gasoline = work["gasoline"].dropna()
    candidates = {
        "Gasoline level": gasoline,
        "Gasoline first difference": gasoline.diff().dropna(),
        "Gasoline log return": np.log(gasoline.where(gasoline > 0)).diff().dropna(),
        "WTI per gallon level": work["wti_per_gal"].dropna(),
        "WTI per gallon first difference": work["wti_per_gal"].diff().dropna(),
    }
    records: list[dict[str, Any]] = []
    for label, series in candidates.items():
        values = np.asarray(series, dtype=float)
        if len(values) < 30 or not np.isfinite(values).all():
            continue
        adf_result = adfuller(values, autolag="AIC")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=Warning, message="The test statistic is outside of the range")
            kpss_result = kpss(values, regression="c", nlags="auto")
        pp_result = PhillipsPerron(values, trend="c")
        records.extend(
            [
                {"Series": label, "Test": "ADF", "Statistic": adf_result[0], "P-value": adf_result[1], "Lags": adf_result[2]},
                {"Series": label, "Test": "KPSS", "Statistic": kpss_result[0], "P-value": kpss_result[1], "Lags": kpss_result[2]},
                {"Series": label, "Test": "Phillips-Perron", "Statistic": pp_result.stat, "P-value": pp_result.pvalue, "Lags": pp_result.lags},
            ]
        )
    return pd.DataFrame(records)


def serial_and_arch_tests(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Calculate ACF/PACF, Ljung-Box Q statistics, and Engle ARCH-LM test."""
    returns = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE)),
        "gas_log_return",
    ].dropna()
    lb = acorr_ljungbox(returns, lags=[4, 12, 52], return_df=True)
    lb.index.name = "Lag"
    arch_stat, arch_pvalue, _, _ = het_arch(returns * 100.0, nlags=12)
    max_lag = min(52, max(2, len(returns) // 3))
    acf_frame = pd.DataFrame({"Lag": np.arange(max_lag + 1), "ACF": acf(returns, nlags=max_lag, fft=True)})
    pacf_frame = pd.DataFrame({"Lag": np.arange(max_lag + 1), "PACF": pacf(returns, nlags=max_lag, method="ywm")})
    return (
        pd.concat([acf_frame.set_index("Lag"), pacf_frame.set_index("Lag")], axis=1),
        lb.reset_index(),
        {"ARCH_LM_statistic": float(arch_stat), "ARCH_LM_pvalue": float(arch_pvalue)},
    )


def regime_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Summarize price and return behavior across the three specified regimes."""
    regimes = {
        "Pre-COVID (2006-2019)": ("2006-01-01", "2019-12-31"),
        "COVID shock (2020-2021)": ("2020-01-01", "2021-12-31"),
        "Energy-inflation shock (2022-2023)": ("2022-01-01", END_DATE),
    }
    rows = []
    for label, (start, end) in regimes.items():
        sample = panel.loc[(panel.index >= start) & (panel.index <= end)]
        returns = sample["gas_log_return"].dropna()
        rows.append(
            {
                "Regime": label,
                "Start": sample.index.min() if not sample.empty else pd.NaT,
                "End": sample.index.max() if not sample.empty else pd.NaT,
                "Observations": int(sample["gasoline"].notna().sum()),
                "Mean gasoline ($/gal)": sample["gasoline"].mean(),
                "Gasoline price volatility (weekly log-return std)": returns.std(),
                "Mean weekly price change ($/gal)": sample["d_gas"].mean(),
            }
        )
    return pd.DataFrame(rows)


def run_diagnostics(long_panel: pd.DataFrame, panel: pd.DataFrame) -> dict[str, Any]:
    """Run the diagnostic suite and return tables for Excel and charts."""
    acf_pacf, ljung_box, arch_result = serial_and_arch_tests(panel)
    result = {
        "stl": stl_decomposition(long_panel),
        "stationarity": stationarity_battery(panel),
        "acf_pacf": acf_pacf,
        "ljung_box": ljung_box,
        "arch_test": arch_result,
        "regimes": regime_summary(panel),
    }
    LOGGER.info("Completed stationarity and residual diagnostics through %s", END_DATE)
    return result
