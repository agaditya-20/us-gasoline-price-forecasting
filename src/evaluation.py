"""Expanding-window walk-forward tournament and forecast uncertainty outputs."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

from config import END_DATE, HORIZONS, MODEL_COLORS, REFIT_CADENCE_WEEKS, WALK_FORWARD_WEEKS
from src.econometrics import fit_classical_models, fit_vecm, forecast_classical
from src.ml_models import fit_tournament_models, fit_direct_forecaster, predict_direct_change
from src.volatility import forecast_gjr_volatility

LOGGER = logging.getLogger(__name__)
Z80 = 1.2815515655446004
Z95 = 1.959963984540054


def _cutoff_frame(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.loc[panel.index <= pd.Timestamp(END_DATE)].copy().sort_index()
    if frame.index.max() > pd.Timestamp(END_DATE):
        raise AssertionError("Evaluation panel exceeds END_DATE")
    return frame


def _hln_dm(first: np.ndarray, second: np.ndarray, horizon: int) -> tuple[float, float, int]:
    """Harvey-Leybourne-Newbold adjusted DM test with horizon-aware HAC variance."""
    loss_difference = np.square(np.asarray(first)) - np.square(np.asarray(second))
    loss_difference = loss_difference[np.isfinite(loss_difference)]
    n = len(loss_difference)
    if n < max(12, horizon + 2):
        return np.nan, np.nan, n
    design = np.ones((n, 1))
    ols = OLS(loss_difference, design).fit()
    variance = float(cov_hac(ols, nlags=max(0, horizon - 1))[0, 0])
    if variance <= 0 or not np.isfinite(variance):
        return np.nan, np.nan, n
    dm = float(ols.params[0] / np.sqrt(variance))
    correction_squared = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    correction = np.sqrt(max(correction_squared, 0.0))
    statistic = dm * correction
    p_value = float(2.0 * student_t.sf(abs(statistic), df=n - 1))
    return statistic, p_value, n


def diebold_mariano_tests(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare each tournament model to Naive and SARIMAX to XGBoost."""
    rows = []
    for horizon, horizon_frame in predictions.groupby("horizon_weeks"):
        pivot = horizon_frame.pivot(index="origin_date", columns="Model", values="error")
        comparisons = [(model, "Naive") for model in pivot.columns if model != "Naive"]
        if "SARIMAX" in pivot and "XGBoost" in pivot:
            comparisons.append(("SARIMAX", "XGBoost"))
        for model, benchmark in comparisons:
            paired = pivot[[model, benchmark]].dropna()
            stat, pvalue, count = _hln_dm(paired[model].to_numpy(), paired[benchmark].to_numpy(), int(horizon))
            rows.append(
                {
                    "Horizon (weeks)": int(horizon),
                    "Model": model,
                    "Benchmark": benchmark,
                    "HLN DM statistic": stat,
                    "P-value": pvalue,
                    "Paired forecasts": count,
                }
            )
    return pd.DataFrame(rows)


def _fit_at_origin(panel: pd.DataFrame, position: int) -> dict[str, Any]:
    train = panel.iloc[:position + 1]
    return {
        "train": train,
        "classical": fit_classical_models(train),
        "vecm": fit_vecm(train),
        "ml": fit_tournament_models(panel, origin_position=position),
        "sigma": max(float(train["d_gas"].dropna().tail(52).std()), 1e-4),
    }


def _walk_forward_origins(panel_length: int, horizon: int) -> range:
    """Return origins whose realized targets span the final 104 sample weeks."""
    target_start = panel_length - WALK_FORWARD_WEEKS
    return range(target_start - horizon, panel_length - horizon)


def walk_forward_tournament(panel: pd.DataFrame) -> dict[str, Any]:
    """Evaluate seven models over the last 104 weeks with a four-week refit cadence."""
    frame = _cutoff_frame(panel)
    if len(frame) < WALK_FORWARD_WEEKS + 156:
        raise ValueError("Insufficient history for a 104-week walk-forward test")
    test_start = len(frame) - WALK_FORWARD_WEEKS
    cached_refit: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        for origin_position in _walk_forward_origins(len(frame), horizon):
            refit_position = test_start + ((origin_position - test_start) // REFIT_CADENCE_WEEKS) * REFIT_CADENCE_WEEKS
            if refit_position not in cached_refit:
                LOGGER.info("Refitting tournament models at %s", frame.index[refit_position].date())
                cached_refit[refit_position] = _fit_at_origin(frame, refit_position)
            bundle = cached_refit[refit_position]
            origin_date = frame.index[origin_position]
            target_position = origin_position + horizon
            target_date = frame.index[target_position]
            if target_date > pd.Timestamp(END_DATE):
                continue
            actual = float(frame["gasoline"].iloc[target_position])
            spot = float(frame["gasoline"].iloc[origin_position])
            offset = origin_position - refit_position
            steps = offset + horizon
            forecasts: dict[str, float] = {"Naive": spot}
            for model_name in ("ETS", "SARIMA", "SARIMAX"):
                try:
                    forecasts[model_name] = forecast_classical(
                        model_name, bundle["classical"], bundle["train"], steps
                    )
                except Exception as exc:
                    LOGGER.warning("%s forecast failed at %s: %s", model_name, origin_date.date(), exc)
                    forecasts[model_name] = spot
            try:
                forecasts["VECM"] = forecast_classical("VECM", {"VECM": bundle["vecm"]["model"]}, bundle["train"], steps)
            except Exception as exc:
                LOGGER.warning("VECM forecast failed at %s: %s", origin_date.date(), exc)
                forecasts["VECM"] = spot
            origin_features = frame.iloc[origin_position]
            for model_name in ("XGBoost", "LightGBM"):
                direct = bundle["ml"].get((model_name, horizon))
                if direct is None:
                    forecasts[model_name] = spot
                else:
                    try:
                        forecasts[model_name] = max(
                            0.01, spot + predict_direct_change(direct, origin_features)
                        )
                    except (ValueError, KeyError) as exc:
                        LOGGER.warning("%s direct forecast failed at %s: %s", model_name, origin_date.date(), exc)
                        forecasts[model_name] = spot
            sigma = bundle["sigma"] * np.sqrt(horizon)
            for model_name, prediction in forecasts.items():
                error = actual - prediction
                rows.append(
                    {
                        "origin_date": origin_date,
                        "target_date": target_date,
                        "horizon_weeks": horizon,
                        "Model": model_name,
                        "origin_price": spot,
                        "Actual": actual,
                        "Forecast": prediction,
                        "error": error,
                        "lower_80": max(0.01, prediction - Z80 * sigma),
                        "upper_80": prediction + Z80 * sigma,
                        "lower_95": max(0.01, prediction - Z95 * sigma),
                        "upper_95": prediction + Z95 * sigma,
                    }
                )
    predictions = pd.DataFrame(rows)
    predictions["DirectionalCorrect"] = np.sign(predictions["Forecast"] - predictions["origin_price"]) == np.sign(
        predictions["Actual"] - predictions["origin_price"]
    )
    predictions["Covered80"] = predictions["Actual"].between(predictions["lower_80"], predictions["upper_80"])
    predictions["Covered95"] = predictions["Actual"].between(predictions["lower_95"], predictions["upper_95"])
    if predictions["target_date"].max() > pd.Timestamp(END_DATE):
        raise AssertionError("Walk-forward targets exceed END_DATE")

    leaderboard_rows = []
    for (horizon, model_name), group in predictions.groupby(["horizon_weeks", "Model"]):
        denominator = ((group["Actual"].abs() + group["Forecast"].abs()) / 2.0).clip(lower=1e-6)
        leaderboard_rows.append(
            {
                "Horizon (weeks)": int(horizon),
                "Model": model_name,
                "Forecasts": len(group),
                "RMSE": float(np.sqrt(np.mean(group["error"] ** 2))),
                "MAE": float(np.mean(np.abs(group["error"]))),
                "sMAPE (%)": float(np.mean(np.abs(group["error"]) / denominator) * 100.0),
                "Directional Accuracy (%)": float(group["DirectionalCorrect"].mean() * 100.0),
                "PI Coverage 80% (%)": float(group["Covered80"].mean() * 100.0),
                "PI Coverage 95% (%)": float(group["Covered95"].mean() * 100.0),
            }
        )
    leaderboard = pd.DataFrame(leaderboard_rows).sort_values(["Horizon (weeks)", "RMSE"]).reset_index(drop=True)
    dm_tests = diebold_mariano_tests(predictions)
    best = leaderboard.loc[leaderboard.groupby("Horizon (weeks)")["RMSE"].idxmin()].sort_values("Horizon (weeks)")
    return {"predictions": predictions, "leaderboard": leaderboard, "dm_tests": dm_tests, "best_by_horizon": best}


def forward_projection(
    panel: pd.DataFrame,
    leaderboard: pd.DataFrame,
    risk: dict[str, Any],
) -> pd.DataFrame:
    """Create a 12-week Q1 2024 forecast using observations only through 2023-12-31."""
    frame = _cutoff_frame(panel)
    final_position = len(frame) - 1
    last_price = float(frame["gasoline"].iloc[-1])
    best_row = leaderboard.loc[leaderboard["Horizon (weeks)"].eq(12)].sort_values("RMSE").iloc[0]
    selected_model = str(best_row["Model"])
    forecasts: dict[int, float] = {}
    if selected_model in ("XGBoost", "LightGBM"):
        family = selected_model
        for horizon in range(1, 13):
            fitted = fit_direct_forecaster(frame, horizon, family, origin_position=final_position)
            forecasts[horizon] = max(0.01, last_price + predict_direct_change(fitted, frame.iloc[-1]))
    else:
        train = frame.iloc[:final_position + 1]
        if selected_model == "VECM":
            vecm = fit_vecm(train)
            fitted_map = {"VECM": vecm.get("model")}
            for horizon in range(1, 13):
                forecasts[horizon] = forecast_classical("VECM", fitted_map, train, horizon)
        elif selected_model in ("ETS", "SARIMA", "SARIMAX"):
            classical = fit_classical_models(train)
            for horizon in range(1, 13):
                forecasts[horizon] = forecast_classical(selected_model, classical, train, horizon)
        else:
            forecasts = {horizon: last_price for horizon in range(1, 13)}

    vol = risk["forward_volatility"].to_numpy(dtype=float)[:12]
    cumulative = np.sqrt(np.cumsum(np.square(vol)))
    q10, q25, q75, q90 = (float(value) for value in (student_t.ppf(0.10, 7), student_t.ppf(0.25, 7), student_t.ppf(0.75, 7), student_t.ppf(0.90, 7)))
    dates = pd.date_range(frame.index[-1] + pd.Timedelta(weeks=1), periods=12, freq="W-MON")
    result = pd.DataFrame(
        {
            "forecast_date": dates,
            "horizon_weeks": np.arange(1, 13),
            "selected_model": selected_model,
            "P10": [forecasts[h] * np.exp(q10 * cumulative[h - 1]) for h in range(1, 13)],
            "P25": [forecasts[h] * np.exp(q25 * cumulative[h - 1]) for h in range(1, 13)],
            "P50": [forecasts[h] for h in range(1, 13)],
            "P75": [forecasts[h] * np.exp(q75 * cumulative[h - 1]) for h in range(1, 13)],
            "P90": [forecasts[h] * np.exp(q90 * cumulative[h - 1]) for h in range(1, 13)],
        }
    )
    result.attrs["information_cutoff"] = END_DATE
    return result


def evaluate_pipeline(panel: pd.DataFrame, risk: dict[str, Any]) -> dict[str, Any]:
    """Run walk-forward metrics, DM tests, and an as-of-cutoff forward projection."""
    tournament = walk_forward_tournament(panel)
    tournament["projection"] = forward_projection(panel, tournament["leaderboard"], risk)
    return tournament
