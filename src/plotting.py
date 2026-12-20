"""Publication-grade charts for gasoline, crude pass-through, models, and risk."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import END_DATE, FIGURE_DPI, FIGURE_FACE_COLOR, FIGURES_DIR, FONT_FAMILY, MODEL_COLORS, PALETTE, SHOCK_PERIODS

LOGGER = logging.getLogger(__name__)


def set_plot_style() -> None:
    """Apply the shared institutional finance style."""
    sns.set_theme(style="whitegrid", context="talk", font=FONT_FAMILY, palette="deep")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": PALETTE["navy"],
            "text.color": PALETTE["navy"],
            "figure.facecolor": FIGURE_FACE_COLOR,
            "axes.facecolor": FIGURE_FACE_COLOR,
            "grid.color": "#DCE4E9",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
        }
    )


def _save(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    target = FIGURES_DIR / filename
    fig.savefig(target, dpi=FIGURE_DPI, bbox_inches="tight", facecolor=FIGURE_FACE_COLOR)
    plt.close(fig)
    LOGGER.info("Saved figure %s", target)
    return target


def plot_gasoline_crack(long_panel: pd.DataFrame) -> Path:
    """Plot 1990-2023 retail gasoline, WTI-equivalent, and implied margin."""
    set_plot_style()
    frame = long_panel.loc[long_panel.index <= pd.Timestamp(END_DATE)].copy()
    frame["wti_per_gal"] = frame["wti"] / 42.0
    frame["implied_margin"] = frame["gasoline"] - frame["wti_per_gal"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True, height_ratios=[2, 1], layout="constrained")
    axes[0].plot(frame.index, frame["gasoline"], color=PALETTE["navy"], linewidth=1.5, label="Retail gasoline")
    axes[0].plot(frame.index, frame["wti_per_gal"], color=PALETTE["gold"], linewidth=1.2, label="WTI / 42")
    axes[0].set_ylabel("USD per gallon")
    axes[0].set_title("U.S. Retail Gasoline and Crude-Equivalent Cost | 1990–2023", loc="left")
    axes[0].legend(ncol=2)
    axes[1].plot(frame.index, frame["implied_margin"], color=PALETTE["teal"], linewidth=1.1)
    axes[1].axhline(0, color=PALETTE["gray"], linewidth=0.8)
    axes[1].set_ylabel("USD per gallon")
    axes[1].set_title("Implied Retail Margin (crack proxy)", loc="left", fontsize=12)
    for label, (start, end) in SHOCK_PERIODS.items():
        for axis in axes:
            axis.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=PALETTE["red"], alpha=0.09)
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.01, 0.005, "Source: FRED (GASREGW, DCOILWTICO). Data end: 2023-12-31. Margin includes refining, distribution, taxes, and other components.", fontsize=8, color=PALETTE["gray"])
    return _save(fig, "gasoline_wti_crack_spread.png")


def plot_stl_decomposition(stl: pd.DataFrame) -> Path:
    """Plot STL trend, seasonality, and irregular component through 2023."""
    set_plot_style()
    frame = stl.loc[stl.index <= pd.Timestamp(END_DATE)]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, layout="constrained")
    for axis, column, color, title in zip(
        axes,
        ("observed", "trend", "seasonal"),
        (PALETTE["navy"], PALETTE["blue"], PALETTE["gold"]),
        ("Observed retail gasoline", "STL trend", "52-week seasonal component"),
    ):
        axis.plot(frame.index, frame[column], color=color, linewidth=1.1)
        axis.set_title(title, loc="left", fontsize=12)
        axis.set_ylabel("$/gal")
    axes[2].xaxis.set_major_locator(mdates.YearLocator(3))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Weekly Gasoline Price Decomposition | 1990–2023", x=0.01, ha="left", fontsize=16, weight="bold")
    fig.text(0.01, 0.005, "STL period=52; seasonality is descriptive and reflects driving demand, blend transitions, and supply cycles. Source: FRED GASREGW.", fontsize=8, color=PALETTE["gray"])
    return _save(fig, "stl_seasonality_decomposition.png")


def plot_pass_through(asymmetry: dict[str, Any]) -> Path:
    """Plot cumulative retail-price responses to symmetric $10/bbl crude shocks."""
    set_plot_style()
    frame = asymmetry["pass_through"].copy()
    weeks = np.arange(9)
    positive = np.interp(weeks, frame["week"], frame["positive_10usd_bbl"])
    negative = np.interp(weeks, frame["week"], frame["negative_10usd_bbl"])
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    ax.plot(weeks, positive, marker="o", color=PALETTE["red"], linewidth=2.2, label="+$10/bbl WTI shock")
    ax.plot(weeks, negative, marker="s", color=PALETTE["blue"], linewidth=2.2, label="−$10/bbl WTI shock")
    ax.axhline(0, color=PALETTE["gray"], linewidth=0.8)
    ax.set_xticks(weeks)
    ax.set_xlabel("Weeks after shock")
    ax.set_ylabel("Cumulative gasoline response ($/gal)")
    ax.set_title("Rockets & Feathers | Asymmetric Crude Pass-Through", loc="left")
    ax.legend()
    ax.text(0.02, 0.96, f"Wald F={asymmetry['wald_f']:.2f}  |  p={asymmetry['wald_pvalue']:.4f}", transform=ax.transAxes, va="top", fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    fig.text(0.01, 0.005, "Distributed-lag ECM, 2006–2023. Positive and negative shocks are per $10/bbl WTI; no post-cutoff observations used.", fontsize=8, color=PALETTE["gray"])
    return _save(fig, "rockets_and_feathers_pass_through.png")


def plot_walk_forward(tournament: dict[str, Any]) -> Path:
    """Plot four-week forecast paths and RMSE by horizon."""
    set_plot_style()
    predictions = tournament["predictions"]
    leaderboard = tournament["leaderboard"]
    horizon = 4
    frame = predictions.loc[predictions["horizon_weeks"].eq(horizon)]
    wide = frame.pivot(index="target_date", columns="Model", values="Forecast")
    actual = frame.groupby("target_date")["Actual"].first()
    econ = leaderboard.loc[
        leaderboard["Horizon (weeks)"].eq(horizon)
        & leaderboard["Model"].isin(["ETS", "SARIMA", "SARIMAX", "VECM"])
    ].sort_values("RMSE")
    ml = leaderboard.loc[
        leaderboard["Horizon (weeks)"].eq(horizon)
        & leaderboard["Model"].isin(["XGBoost", "LightGBM"])
    ].sort_values("RMSE")
    top_econ = econ.iloc[0]["Model"] if not econ.empty else "Naive"
    top_ml = ml.iloc[0]["Model"] if not ml.empty else "Naive"
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    axes[0].plot(actual.index, actual, color=PALETTE["navy"], linewidth=1.8, label="Actual")
    for name in (top_econ, top_ml):
        if name in wide:
            axes[0].plot(wide.index, wide[name], color=MODEL_COLORS[name], linewidth=1.3, label=f"{name} forecast")
    axes[0].set_title("Four-week forecasts | 2022–2023", loc="left", fontsize=12)
    axes[0].set_ylabel("USD per gallon")
    axes[0].legend()
    colors = [MODEL_COLORS.get(name, PALETTE["gray"]) for name in leaderboard["Model"].drop_duplicates()]
    for horizon_value, group in leaderboard.groupby("Horizon (weeks)"):
        axes[1].plot(group["Model"], group["RMSE"], marker="o", label=f"{horizon_value}w")
    axes[1].set_title("Walk-forward RMSE leaderboard", loc="left", fontsize=12)
    axes[1].set_ylabel("RMSE ($/gal)")
    axes[1].tick_params(axis="x", rotation=55)
    axes[1].legend(title="Horizon")
    fig.text(0.01, 0.005, "Expanding training window; model parameters refit every 4 weeks, forecasts advanced weekly. Test targets end by 2023-12-31.", fontsize=8, color=PALETTE["gray"])
    return _save(fig, "walk_forward_model_tournament.png")


def plot_volatility_fanchart(risk: dict[str, Any], projection: pd.DataFrame) -> Path:
    """Plot GJR volatility through 2023 with forecast-only Q1 2024 price bands."""
    set_plot_style()
    volatility = risk["garch"]["volatility"]
    volatility = volatility.loc[volatility.index <= pd.Timestamp(END_DATE)]
    test = volatility.loc[volatility.index >= pd.Timestamp("2022-01-01")]
    var = risk["var_backtest"]
    one_week = var.loc[(var["horizon_weeks"] == 1) & (var["confidence"] == 0.95)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    annualized = test["conditional_volatility"] * np.sqrt(52) * 100.0
    volatility_model = risk["garch"].get("volatility_model", "GJR-GARCH(1,1)")
    axes[0].plot(annualized.index, annualized, color=PALETTE["navy"], linewidth=1.3, label=f"{volatility_model} annualized volatility")
    if not one_week.empty:
        breaches = one_week.loc[one_week["exception"]]
        breach_vol = annualized.reindex(pd.to_datetime(breaches["forecast_date"])).dropna()
        if not breach_vol.empty:
            axes[0].scatter(breach_vol.index, breach_vol, marker="x", color=PALETTE["red"], label="95% VaR breach")
    axes[0].set_title("GJR-GARCH conditional volatility | 2022–2023", loc="left", fontsize=12)
    axes[0].set_ylabel("Annualized volatility (%)")
    axes[0].legend(fontsize=8)
    dates = pd.to_datetime(projection["forecast_date"])
    axes[1].fill_between(dates, projection["P10"], projection["P90"], color=PALETTE["blue"], alpha=0.16, label="P10–P90")
    axes[1].fill_between(dates, projection["P25"], projection["P75"], color=PALETTE["teal"], alpha=0.25, label="P25–P75")
    axes[1].plot(dates, projection["P50"], color=PALETTE["navy"], linewidth=2.0, label="P50 forecast")
    axes[1].set_title("Q1 2024 forecast projection (as of Dec 2023)", loc="left", fontsize=12)
    axes[1].set_ylabel("USD per gallon")
    axes[1].legend(fontsize=8)
    fig.text(0.01, 0.005, "All estimation/observed data stop at 2023-12-31. Right panel dates are forecast horizons only; no 2024 actuals are used.", fontsize=8, color=PALETTE["gray"])
    return _save(fig, "garch_volatility_and_fanchart.png")


def generate_all_figures(
    long_panel: pd.DataFrame,
    diagnostics: dict[str, Any],
    econometrics: dict[str, Any],
    tournament: dict[str, Any],
    risk: dict[str, Any],
) -> list[Path]:
    """Create and return all five project figures."""
    projection = tournament["projection"]
    return [
        plot_gasoline_crack(long_panel),
        plot_stl_decomposition(diagnostics["stl"]),
        plot_pass_through(econometrics["asymmetry"]),
        plot_walk_forward(tournament),
        plot_volatility_fanchart(risk, projection),
    ]
