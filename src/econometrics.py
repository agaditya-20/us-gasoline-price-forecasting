"""Classical gasoline forecasts, cointegration, VAR, and asymmetric pass-through."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

from config import END_DATE, FOURIER_HARMONICS, MODEL_START_DATE, SEASONAL_PERIOD

LOGGER = logging.getLogger(__name__)


def fourier_terms(index: pd.DatetimeIndex, harmonics: int = FOURIER_HARMONICS) -> pd.DataFrame:
    """Return known-in-advance weekly Fourier seasonal regressors."""
    week = index.isocalendar().week.to_numpy(dtype=float) - 1.0
    result: dict[str, np.ndarray] = {}
    for k in range(1, harmonics + 1):
        phase = 2.0 * np.pi * k * week / 52.0
        result[f"sin_{k}"] = np.sin(phase)
        result[f"cos_{k}"] = np.cos(phase)
    return pd.DataFrame(result, index=index)


def _bounded_panel(panel: pd.DataFrame) -> pd.DataFrame:
    sample = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE))
    ].sort_index()
    if isinstance(sample.index, pd.DatetimeIndex) and len(sample.index) > 1:
        sample = sample.asfreq("W-MON").ffill(limit=1)
    return sample.dropna(subset=["gasoline"])


def fit_classical_models(train: pd.DataFrame) -> dict[str, Any]:
    """Fit ETS, Fourier-SARIMA, and lagged-exogenous SARIMAX to a training sample."""
    sample = _bounded_panel(train)
    y = sample["gasoline"].astype(float)
    if len(y) < 104:
        raise ValueError("Classical seasonal models require at least 104 weekly observations")
    result: dict[str, Any] = {}
    try:
        result["ETS"] = ExponentialSmoothing(
            y, trend="add", seasonal="add", seasonal_periods=SEASONAL_PERIOD,
            initialization_method="heuristic",
        ).fit(
            optimized=False,
            smoothing_level=0.2,
            smoothing_trend=0.05,
            smoothing_seasonal=0.1,
        )
    except Exception as exc:
        LOGGER.warning("ETS fit failed: %s", exc)
    base_exog = fourier_terms(y.index)
    try:
        result["SARIMA"] = SARIMAX(
            y,
            exog=base_exog,
            order=(1, 1, 1),
            seasonal_order=(0, 0, 0, 0),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=300)
    except Exception as exc:
        LOGGER.warning("Fourier-SARIMA fit failed: %s", exc)
    exog_names = ["wti_per_gal_lag1", "brent_wti_spread_lag1", "dxy_lag1"]
    available = [column for column in exog_names if column in sample]
    if len(available) == len(exog_names):
        exog = pd.concat([base_exog, sample[available]], axis=1).replace([np.inf, -np.inf], np.nan)
        valid = exog.notna().all(axis=1)
        try:
            result["SARIMAX"] = SARIMAX(
                y.loc[valid],
                exog=exog.loc[valid],
                order=(1, 1, 1),
                seasonal_order=(0, 0, 0, 0),
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=300)
        except Exception as exc:
            LOGGER.warning("SARIMAX fit failed: %s", exc)
    return result


def forecast_classical(
    model_name: str,
    fitted: dict[str, Any],
    train: pd.DataFrame,
    steps: int,
) -> float:
    """Forecast a gasoline price at ``steps`` beyond the model refit date."""
    sample = _bounded_panel(train)
    if steps < 1:
        raise ValueError("Forecast steps must be positive")
    if model_name == "Naive":
        return float(sample["gasoline"].iloc[-1])
    if model_name == "VECM":
        model = fitted.get("VECM")
        if model is None:
            return float(sample["gasoline"].iloc[-1])
        prediction = model.predict(steps=steps)
        return float(prediction[-1, 0])
    model = fitted.get(model_name)
    if model is None:
        return float(sample["gasoline"].iloc[-1])
    future_index = pd.date_range(sample.index[-1] + pd.Timedelta(weeks=1), periods=steps, freq="W-MON")
    seasonal = fourier_terms(future_index)
    if model_name == "ETS":
        values = model.forecast(steps)
    elif model_name == "SARIMA":
        values = model.get_forecast(steps=steps, exog=seasonal).predicted_mean
    elif model_name == "SARIMAX":
        exog_names = ["wti_per_gal_lag1", "brent_wti_spread_lag1", "dxy_lag1"]
        last_exog = sample[exog_names].iloc[-1]
        future_exog = pd.concat(
            [seasonal, pd.DataFrame(np.tile(last_exog.to_numpy(), (steps, 1)), index=future_index, columns=exog_names)],
            axis=1,
        )
        values = model.get_forecast(steps=steps, exog=future_exog).predicted_mean
    else:
        raise KeyError(f"Unknown classical model: {model_name}")
    value = float(np.asarray(values)[-1])
    return max(0.01, value) if np.isfinite(value) else float(sample["gasoline"].iloc[-1])


def fit_vecm(train: pd.DataFrame) -> dict[str, Any]:
    """Estimate Johansen cointegration and VECM on gasoline and WTI-per-gallon levels."""
    sample = _bounded_panel(train)[["gasoline", "wti_per_gal"]].dropna()
    result: dict[str, Any] = {"rank": np.nan, "trace_stat": np.nan, "critical_5pct": np.nan, "model": None}
    if len(sample) < 120:
        return result
    johansen = coint_johansen(sample.to_numpy(), det_order=0, k_ar_diff=1)
    rank = int(np.sum(johansen.lr1 > johansen.cvt[:, 1]))
    result.update(
        {
            "rank": rank,
            "trace_stat": float(johansen.lr1[0]),
            "critical_5pct": float(johansen.cvt[0, 1]),
            "beta": johansen.evec[:, 0],
        }
    )
    try:
        model = VECM(sample, k_ar_diff=1, coint_rank=min(rank, 1), deterministic="ci").fit()
        result["model"] = model
        has_cointegration = model.beta.ndim == 2 and model.beta.shape[1] > 0
        result["long_run_beta"] = float(model.beta[1, 0]) if has_cointegration and model.beta.shape[0] > 1 else np.nan
        result["adjustment_speed"] = float(model.alpha[0, 0]) if model.alpha.size else np.nan
    except Exception as exc:
        LOGGER.warning("VECM fit failed: %s", exc)
    return result


def fit_var_dynamics(panel: pd.DataFrame, maxlags: int = 8) -> dict[str, Any]:
    """Fit VAR to stationary weekly changes and return Granger, IRF, and FEVD objects."""
    sample = _bounded_panel(panel)[["d_gas", "d_wti_gal", "d_brent_wti", "d_dxy"]].dropna()
    if len(sample) < 80:
        raise ValueError("Insufficient data for the multivariate VAR")
    fitted = VAR(sample).fit(maxlags=maxlags, ic="aic")
    pvalues = pd.DataFrame(index=sample.columns, columns=sample.columns, dtype=float)
    for causing in sample.columns:
        for caused in sample.columns:
            if causing == caused:
                pvalues.loc[causing, caused] = np.nan
            else:
                pvalues.loc[causing, caused] = fitted.test_causality(caused, [causing], kind="f").pvalue
    irf_obj = fitted.irf(12)
    fevd_obj = fitted.fevd(12)
    irf_rows = []
    for step in range(13):
        for impulse_index, impulse in enumerate(sample.columns):
            irf_rows.append({"step": step, "impulse": impulse, **dict(zip(sample.columns, irf_obj.orth_irfs[step, :, impulse_index]))})
    fevd_rows = []
    for response_index, response in enumerate(sample.columns):
        for step in range(1, 13):
            fevd_rows.append({"response": response, "step": step, **dict(zip(sample.columns, fevd_obj.decomp[response_index, step - 1]))})
    return {
        "model": fitted,
        "granger_pvalues": pvalues,
        "irf": pd.DataFrame(irf_rows),
        "fevd": pd.DataFrame(fevd_rows),
        "selected_lags": int(fitted.k_ar),
    }


def asymmetric_error_correction(panel: pd.DataFrame) -> dict[str, Any]:
    """Estimate asymmetric WTI pass-through with lagged error correction and Wald test."""
    sample = _bounded_panel(panel).copy()
    levels = sample[["gasoline", "wti_per_gal"]].dropna()
    long_run = sm.OLS(levels["gasoline"], sm.add_constant(levels["wti_per_gal"])).fit()
    sample["ect_lag1"] = long_run.resid.shift(1)
    sample["d_wti_pos"] = sample["d_wti_gal"].clip(lower=0)
    sample["d_wti_neg"] = sample["d_wti_gal"].clip(upper=0)
    names = ["ect_lag1"]
    for side in ("d_wti_pos", "d_wti_neg"):
        for lag in range(0, 7):
            column = f"{side}_lag{lag}"
            sample[column] = sample[side].shift(lag)
            names.append(column)
    clean = sample[["d_gas", *names]].dropna()
    fitted = sm.OLS(clean["d_gas"], sm.add_constant(clean[names])).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
    restrictions = np.zeros(len(fitted.params))
    parameter_names = list(fitted.params.index)
    for lag in range(7):
        restrictions[parameter_names.index(f"d_wti_pos_lag{lag}")] = 1.0
        restrictions[parameter_names.index(f"d_wti_neg_lag{lag}")] = -1.0
    f_test = fitted.f_test(restrictions.reshape(1, -1))
    shock = 10.0 / 42.0
    positive = np.cumsum([fitted.params[f"d_wti_pos_lag{lag}"] * shock for lag in range(7)])
    negative = np.cumsum([fitted.params[f"d_wti_neg_lag{lag}"] * -shock for lag in range(7)])
    positive = np.pad(positive, (0, 2), mode="edge")
    negative = np.pad(negative, (0, 2), mode="edge")
    response = pd.DataFrame(
        {"week": np.arange(9), "positive_10usd_bbl": positive, "negative_10usd_bbl": negative}
    )
    return {
        "model": fitted,
        "long_run_ols": long_run,
        "wald_f": float(np.asarray(f_test.fvalue).squeeze()),
        "wald_pvalue": float(np.asarray(f_test.pvalue).squeeze()),
        "pass_through": response,
        "long_run_elasticity": float(long_run.params["wti_per_gal"]),
    }


def run_econometric_analysis(panel: pd.DataFrame) -> dict[str, Any]:
    """Run full-sample (through 2023) cointegration, VAR, and asymmetric ECM analysis."""
    result = {
        "johansen_vecm": fit_vecm(panel),
        "var": fit_var_dynamics(panel),
        "asymmetry": asymmetric_error_correction(panel),
    }
    LOGGER.info("Econometric analysis completed through %s", END_DATE)
    return result
