"""Styled Excel forecast and risk pack generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config import END_DATE, REPORTS_DIR

LOGGER = logging.getLogger(__name__)
REPORT_PATH = REPORTS_DIR / "us_gasoline_forecast_pack.xlsx"


def _summary_frame(analysis: dict[str, Any]) -> pd.DataFrame:
    panel = analysis["panel"]
    best = analysis["tournament"]["best_by_horizon"]
    risk = analysis["risk"]
    asymmetry = analysis["econometrics"]["asymmetry"]
    rows = [
        {"Metric": "Information cutoff", "Value": END_DATE},
        {"Metric": "Last observed gasoline price ($/gal)", "Value": float(panel["gasoline"].iloc[-1])},
        {"Metric": "Rockets & Feathers Wald F", "Value": asymmetry["wald_f"]},
        {"Metric": "Rockets & Feathers Wald p-value", "Value": asymmetry["wald_pvalue"]},
        {"Metric": "Static WTI hedge ratio", "Value": risk["hedge_summary"]["static_ols_beta"]},
        {"Metric": "Static hedge effectiveness", "Value": risk["hedge_summary"]["static_hedge_effectiveness"]},
        {"Metric": "Selected GARCH model", "Value": risk["garch"]["best_model"]},
    ]
    for _, row in best.iterrows():
        rows.append(
            {
                "Metric": f"Best model h={int(row['Horizon (weeks)'])}w",
                "Value": f"{row['Model']} (RMSE {row['RMSE']:.4f})",
            }
        )
    return pd.DataFrame(rows)


def _risk_frame(analysis: dict[str, Any]) -> pd.DataFrame:
    risk = analysis["risk"]
    garch = risk["garch_comparison"].copy()
    hedge = pd.DataFrame([risk["hedge_summary"]])
    garch.insert(0, "Section", "GARCH model fit")
    hedge.insert(0, "Section", "Hedge ratios")
    var = risk["var_backtest"].copy()
    if not var.empty:
        var.insert(0, "Section", "Rolling historical VaR/ES")
    return pd.concat([garch, hedge, var], ignore_index=True, sort=False)


def export_forecast_pack(analysis: dict[str, Any], output_path: Path = REPORT_PATH) -> Path:
    """Export the specified seven-sheet, formatted Excel forecast and risk pack."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = analysis["diagnostics"]
    tournament = analysis["tournament"]
    econometrics = analysis["econometrics"]
    sheets: dict[str, pd.DataFrame] = {
        "Executive_Summary": _summary_frame(analysis),
        "Stationarity_Diagnostics": diagnostics["stationarity"],
        "Walk_Forward_Leaderboard": tournament["leaderboard"],
        "Diebold_Mariano_Tests": tournament["dm_tests"],
        "Rockets_and_Feathers": econometrics["asymmetry"]["pass_through"],
        "GARCH_VaR_Hedge_Risk": _risk_frame(analysis),
        "Forward_12W_Projection_Q1_2024": tournament["projection"],
    }
    for sheet_name, frame in sheets.items():
        date_columns = [column for column in frame if "date" in str(column).lower()]
        for column in date_columns:
            if pd.api.types.is_datetime64_any_dtype(frame[column]):
                if sheet_name != "Forward_12W_Projection_Q1_2024" and frame[column].max() > pd.Timestamp(END_DATE):
                    raise AssertionError(f"{sheet_name}.{column} exceeds the 2023 cutoff")
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    workbook = load_workbook(output_path)
    navy = "17324D"
    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 30
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=navy)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        for column in sheet.columns:
            column_index = column[0].column
            width = min(max(max(len(str(cell.value or "")) for cell in column) + 2, 12), 42)
            sheet.column_dimensions[get_column_letter(column_index)].width = width
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, (float, np.floating)):
                    cell.number_format = "0.0000"
                if isinstance(cell.value, (pd.Timestamp,)):
                    cell.number_format = "yyyy-mm-dd"
    workbook.save(output_path)
    LOGGER.info("Wrote forecast pack %s", output_path)
    return output_path
