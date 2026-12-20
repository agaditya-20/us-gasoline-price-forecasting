"""Run the cutoff-safe gasoline forecasting and risk analysis pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, END_DATE, FIGURES_DIR, REPORTS_DIR
from src.data_loader import load_all_data
from src.diagnostics import run_diagnostics
from src.econometrics import run_econometric_analysis
from src.evaluation import evaluate_pipeline
from src.plotting import generate_all_figures
from src.reporting import export_forecast_pack
from src.volatility import run_risk_analysis

LOGGER = logging.getLogger(__name__)


def _assert_cutoff(name: str, frame: pd.DataFrame, date_columns: tuple[str, ...] = ()) -> None:
    """Reject any observed/model/evaluation dates beyond the project cutoff."""
    if isinstance(frame.index, pd.DatetimeIndex) and len(frame.index) and frame.index.max() > pd.Timestamp(END_DATE):
        raise AssertionError(f"{name} index exceeds END_DATE")
    for column in date_columns:
        if column in frame and pd.to_datetime(frame[column], errors="coerce").max() > pd.Timestamp(END_DATE):
            raise AssertionError(f"{name}.{column} exceeds END_DATE")


def _save_cutoff_tables(analysis: dict[str, Any]) -> list[Path]:
    """Persist analysis/evaluation tables whose rows are observed through 2023 only."""
    processed = DATA_PROCESSED_DIR
    tables = {
        "stationarity_diagnostics_2006_2023.csv": analysis["diagnostics"]["stationarity"],
        "regime_summary_2006_2023.csv": analysis["diagnostics"]["regimes"],
        "walk_forward_predictions_2022_2023.csv": analysis["tournament"]["predictions"],
        "walk_forward_leaderboard_2022_2023.csv": analysis["tournament"]["leaderboard"],
        "diebold_mariano_tests_2022_2023.csv": analysis["tournament"]["dm_tests"],
        "var_backtest_2022_2023.csv": analysis["risk"]["var_backtest"],
        "stl_decomposition_1990_2023.csv": analysis["diagnostics"]["stl"],
    }
    checks = {
        "walk_forward_predictions_2022_2023.csv": ("target_date",),
        "var_backtest_2022_2023.csv": ("forecast_date", "target_date"),
    }
    paths = []
    for filename, frame in tables.items():
        _assert_cutoff(filename, frame, checks.get(filename, ()))
        safe_frame = frame.replace([np.inf, -np.inf], np.nan)
        path = processed / filename
        safe_frame.to_csv(path, index=True if isinstance(frame.index, pd.DatetimeIndex) else False)
        paths.append(path)
    return paths


def run_pipeline(refresh: bool = False) -> dict[str, Any]:
    """Run data, diagnostics, econometrics, risk, forecasting, plots, and Excel export."""
    for directory in (DATA_PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    long_panel, panel = load_all_data(refresh=refresh)
    _assert_cutoff("long panel", long_panel)
    _assert_cutoff("model panel", panel)

    diagnostics = run_diagnostics(long_panel, panel)
    econometrics = run_econometric_analysis(panel)
    risk = run_risk_analysis(panel)
    tournament = evaluate_pipeline(panel, risk)
    analysis: dict[str, Any] = {
        "long_panel": long_panel,
        "panel": panel,
        "diagnostics": diagnostics,
        "econometrics": econometrics,
        "risk": risk,
        "tournament": tournament,
    }
    table_paths = _save_cutoff_tables(analysis)
    figure_paths = generate_all_figures(long_panel, diagnostics, econometrics, tournament, risk)
    report_path = export_forecast_pack(analysis)
    analysis["figure_paths"] = figure_paths
    analysis["table_paths"] = table_paths
    analysis["report_path"] = report_path

    leaderboard = tournament["leaderboard"]
    best = tournament["best_by_horizon"]
    print("\nBest walk-forward model by horizon (test observations end by 2023-12-31):")
    print(best[["Horizon (weeks)", "Model", "RMSE", "MAE", "sMAPE (%)", "Directional Accuracy (%)"]].to_string(index=False))
    print("\nRockets & Feathers:")
    print(f"Wald F={econometrics['asymmetry']['wald_f']:.4f}; p={econometrics['asymmetry']['wald_pvalue']:.6g}")
    print("\nGARCH model comparison:")
    print(risk["garch_comparison"].to_string(index=False))
    print("\nFiles:")
    for path in [*table_paths, *figure_paths, report_path]:
        LOGGER.info("Created %s", path)
    return analysis


def main() -> None:
    """CLI entry point; use --refresh to replace local source caches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Redownload raw FRED/EIA source data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_pipeline(refresh=args.refresh)


if __name__ == "__main__":
    main()
