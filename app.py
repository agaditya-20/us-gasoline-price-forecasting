"""Interactive dashboard for the U.S. gasoline forecasting study."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DATA_PROCESSED_DIR, END_DATE, PALETTE, PROJECT_ROOT, REPORTS_DIR

st.set_page_config(page_title="U.S. Gasoline Price Analytics", page_icon="⛽", layout="wide")
st.title("U.S. Gasoline Price Analytics")
st.caption("Historical analysis and out-of-sample forecasts use observations no later than 2023-12-31.")


def _read_csv(name: str, dates: list[str] | None = None) -> pd.DataFrame | None:
    path = DATA_PROCESSED_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=dates or [])


long_panel = _read_csv("gasoline_wti_1990_2023.csv", ["date"])
predictions = _read_csv("walk_forward_predictions_2022_2023.csv", ["origin_date", "target_date"])
leaderboard = _read_csv("walk_forward_leaderboard_2022_2023.csv")
var_backtest = _read_csv("var_backtest_2022_2023.csv", ["forecast_date", "target_date"])
projection_path = REPORTS_DIR / "us_gasoline_forecast_pack.xlsx"
projection = pd.read_excel(projection_path, sheet_name="Forward_12W_Projection_Q1_2024") if projection_path.exists() else None
pass_through = pd.read_excel(projection_path, sheet_name="Rockets_and_Feathers") if projection_path.exists() else None
risk_sheet = pd.read_excel(projection_path, sheet_name="GARCH_VaR_Hedge_Risk") if projection_path.exists() else None

tabs = st.tabs(
    [
        "Market & Crack Spread Monitor",
        "Walk-Forward Forecast Explorer",
        "WTI Shock Pass-Through Simulator",
        "GARCH Tail-Risk & Hedge Lab",
    ]
)

with tabs[0]:
    st.subheader("Retail Gasoline and Crude-Equivalent Cost | 1990–2023")
    if long_panel is None:
        st.info("Run `python main.py` to download/cache FRED data and build the historical panel.")
    else:
        frame = long_panel.copy()
        frame["wti_per_gal"] = frame["wti"] / 42.0
        frame["implied_margin"] = frame["gasoline"] - frame["wti_per_gal"]
        frame = frame.loc[frame["date"] <= END_DATE]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=frame["date"], y=frame["gasoline"], name="Retail gasoline", line={"color": PALETTE["navy"]}))
        fig.add_trace(go.Scatter(x=frame["date"], y=frame["wti_per_gal"], name="WTI / 42", line={"color": PALETTE["gold"]}))
        fig.update_layout(height=440, yaxis_title="USD per gallon", hovermode="x unified", legend={"orientation": "h"})
        st.plotly_chart(fig, use_container_width=True)
        st.line_chart(frame.set_index("date")["implied_margin"], height=230)
        st.caption(f"Latest observed week: {frame['date'].max():%Y-%m-%d}. Source: FRED.")

with tabs[1]:
    st.subheader("Walk-Forward Forecast Explorer | 2022–2023")
    if predictions is None or leaderboard is None:
        st.info("Run `python main.py` to create the walk-forward tournament outputs.")
    else:
        horizon = st.select_slider("Forecast horizon", options=[1, 4, 12], value=4, format_func=lambda value: f"{value} week{'s' if value > 1 else ''}")
        horizon_rows = predictions.loc[predictions["horizon_weeks"] == horizon]
        selected_model = st.selectbox("Model", sorted(horizon_rows["Model"].unique()))
        selected = horizon_rows.loc[horizon_rows["Model"] == selected_model].sort_values("target_date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=selected["target_date"], y=selected["Actual"], name="Actual", line={"color": PALETTE["navy"]}))
        fig.add_trace(go.Scatter(x=selected["target_date"], y=selected["Forecast"], name=selected_model, line={"color": PALETTE["teal"]}))
        fig.add_trace(go.Scatter(x=selected["target_date"], y=selected["upper_95"], line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=selected["target_date"], y=selected["lower_95"], fill="tonexty", fillcolor="rgba(54,166,160,0.14)", line={"width": 0}, name="95% interval", hoverinfo="skip"))
        fig.update_layout(height=430, yaxis_title="USD per gallon", hovermode="x unified", legend={"orientation": "h"})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(leaderboard.loc[leaderboard["Horizon (weeks)"] == horizon].sort_values("RMSE"), use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Interactive WTI Crude Shock Simulator")
    if pass_through is None or long_panel is None:
        st.info("Run `python main.py` to estimate the asymmetric error-correction model.")
    else:
        shock_pct = st.selectbox("WTI shock", options=[0.10, 0.25, -0.15], format_func=lambda value: f"{value:+.0%}")
        latest_wti = float(long_panel.loc[long_panel["date"] <= END_DATE, "wti"].dropna().iloc[-1])
        shock_dollars = latest_wti * shock_pct
        curve = pass_through.copy()
        side = "positive_10usd_bbl" if shock_dollars >= 0 else "negative_10usd_bbl"
        curve["simulated_response"] = curve[side] * abs(shock_dollars) / 10.0
        st.metric("Illustrative WTI shock", f"{shock_dollars:+.2f} USD/bbl", f"{shock_pct:+.0%}")
        fig = px.line(curve, x="week", y="simulated_response", markers=True, labels={"week": "Weeks after shock", "simulated_response": "Cumulative pump-price response ($/gal)"})
        fig.update_traces(line_color=PALETTE["teal"] if shock_dollars > 0 else PALETTE["blue"])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Linear scaling of the fitted +/-$10/bbl distributed-lag responses; this is a model scenario, not a causal guarantee.")

with tabs[3]:
    st.subheader("GARCH Tail-Risk and Hedge Ratio Lab")
    if var_backtest is None or risk_sheet is None:
        st.info("Run `python main.py` to fit volatility models and calculate rolling risk measures.")
    else:
        horizon = st.selectbox("Risk horizon", options=[1, 4], format_func=lambda value: f"{value} week{'s' if value > 1 else ''}")
        confidence = st.selectbox("Confidence level", options=[0.95, 0.99], format_func=lambda value: f"{value:.0%}")
        view = var_backtest.loc[(var_backtest["horizon_weeks"] == horizon) & (var_backtest["confidence"] == confidence)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view["forecast_date"], y=view["VaR_loss"], name="VaR loss threshold"))
        fig.add_trace(go.Scatter(x=view["forecast_date"], y=-view["realized_return"], name="Realized loss"))
        fig.update_layout(height=380, yaxis_title="Return loss", hovermode="x unified", legend={"orientation": "h"})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(risk_sheet, use_container_width=True, hide_index=True)
        st.caption("Risk backtests use expanding historical information with forecast dates through 2023-12-31 only.")

st.divider()
st.caption(f"Repository: {PROJECT_ROOT.name} | Data cutoff: {END_DATE}")
