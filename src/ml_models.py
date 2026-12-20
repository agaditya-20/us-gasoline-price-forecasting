"""Direct multi-step XGBoost and LightGBM gasoline-price change models."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from config import END_DATE, HORIZONS, MODEL_START_DATE

LOGGER = logging.getLogger(__name__)


@dataclass
class DirectForecaster:
    """A fitted direct-horizon regressor and its training diagnostics."""

    model_name: str
    horizon: int
    estimator: Any
    feature_columns: list[str]
    residual_sigma: float
    feature_importance: pd.DataFrame
    training_rows: int


def ml_feature_columns(panel: pd.DataFrame) -> list[str]:
    """Select only lagged numeric predictors and deterministic calendar terms."""
    allowed = []
    for column in panel.columns:
        if "_lag" in column or column.startswith("fourier_") or "realized_vol_" in column:
            allowed.append(column)
    return allowed


def _new_estimator(model_name: str, seed: int) -> Any:
    if model_name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=160,
            max_depth=3,
            learning_rate=0.035,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=2,
            tree_method="hist",
            verbosity=0,
        )
    if model_name == "LightGBM":
        return LGBMRegressor(
            objective="regression",
            n_estimators=160,
            num_leaves=15,
            max_depth=5,
            learning_rate=0.035,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=2,
            verbosity=-1,
            force_col_wise=True,
        )
    raise KeyError(f"Unsupported direct model: {model_name}")


def fit_direct_forecaster(
    panel: pd.DataFrame,
    horizon: int,
    model_name: str,
    origin_position: int | None = None,
    seed: int = 42,
) -> DirectForecaster:
    """Fit a direct ``h``-week price-change model using labels available by origin."""
    if horizon not in range(1, 13):
        raise ValueError("Direct models support horizons from 1 through 12 weeks")
    frame = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE))
    ].copy()
    if origin_position is None:
        origin_position = len(frame) - 1
    if not 0 <= origin_position < len(frame):
        raise IndexError("origin_position is outside the cutoff-filtered panel")
    origin_date = frame.index[origin_position]
    feature_columns = ml_feature_columns(frame)
    if not feature_columns:
        raise ValueError("No lagged model features found in panel")
    target = frame["gasoline"].shift(-horizon) - frame["gasoline"]
    target_date = pd.Series(frame.index, index=frame.index).shift(-horizon)
    available = target_date <= origin_date
    training = frame.loc[available, feature_columns].copy()
    labels = target.loc[available]
    valid = training.notna().all(axis=1) & labels.notna()
    training, labels = training.loc[valid], labels.loc[valid]
    if len(training) < 80:
        raise ValueError(f"Only {len(training)} usable training rows for {model_name} h={horizon}")
    estimator = _new_estimator(model_name, seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
        warnings.filterwarnings("ignore", category=FutureWarning, module="xgboost")
        estimator.fit(training, labels, verbose=False) if model_name == "XGBoost" else estimator.fit(training, labels)
    fitted_values = estimator.predict(training)
    residual_sigma = float(np.sqrt(np.mean(np.square(labels.to_numpy() - fitted_values))))
    importances = np.asarray(estimator.feature_importances_, dtype=float)
    importance = pd.DataFrame({"Feature": feature_columns, "Importance": importances})
    importance = importance.sort_values("Importance", ascending=False).reset_index(drop=True)
    return DirectForecaster(
        model_name=model_name,
        horizon=horizon,
        estimator=estimator,
        feature_columns=feature_columns,
        residual_sigma=max(residual_sigma, 1e-6),
        feature_importance=importance,
        training_rows=len(training),
    )


def predict_direct_change(forecaster: DirectForecaster, features: pd.Series | pd.DataFrame) -> float:
    """Predict the ``h``-week change from the origin level for one origin row."""
    row = features.loc[forecaster.feature_columns]
    if isinstance(row, pd.Series):
        row = row.to_frame().T
    if row.isna().any(axis=None):
        raise ValueError("Forecast origin has missing direct-model features")
    prediction = float(forecaster.estimator.predict(row)[0])
    if not np.isfinite(prediction):
        raise ValueError("Direct model returned a non-finite forecast")
    return prediction


def fit_tournament_models(panel: pd.DataFrame, origin_position: int) -> dict[tuple[str, int], DirectForecaster]:
    """Fit both gradient-boosted models at each tournament horizon."""
    fitted = {}
    for model_name in ("XGBoost", "LightGBM"):
        for horizon in HORIZONS:
            fitted[(model_name, horizon)] = fit_direct_forecaster(
                panel, horizon, model_name, origin_position=origin_position
            )
    LOGGER.info("Fit direct ML tournament models at %s", panel.index[origin_position].date())
    return fitted
