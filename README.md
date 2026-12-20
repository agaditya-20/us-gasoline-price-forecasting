# Forecasting U.S. Gasoline Prices (2006–2023): Classical Econometrics, Asymmetric Crude Pass-Through, Volatility Modeling & ML Walk-Forward Tournament

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Time Series](https://img.shields.io/badge/Methods-Econometrics%20%7C%20GARCH-17324D)](#methodology)
[![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM-C65353)](#walk-forward-tournament)
[![Sample](https://img.shields.io/badge/Observed%20sample-1990--2023-36A6A0)](#data-and-cutoff)

This project studies weekly U.S. regular gasoline prices using public FRED series. It combines long-run decomposition, classical time-series models, crude-to-retail pass-through, conditional volatility, tail-risk measures, hedge ratios, and a leakage-controlled forecast tournament. The shared input, estimation, evaluation, and reporting cutoff is **2023-12-31**.

## Data and Cutoff

FRED CSV downloads are cached locally and require no paid key. The core series are gasoline retail prices (`GASREGW`), WTI (`DCOILWTICO`), Brent (`DCOILBRENTEU`), and the broad U.S. dollar index (`DTWEXBGS`). Optional EIA weekly gasoline inventories and refinery utilization are enabled only when `EIA_API_KEY` is present in `.env`; otherwise the analysis uses the FRED feature set.

The long-run exploratory sample starts on 1990-08-20. The common model sample starts on 2006-01-02. **No observed data after 2023-12-31 are admitted to features, estimation, walk-forward targets, VaR backtests, or historical charts.** The Q1 2024 panel is a forecast-only projection made using information available at the end of 2023; it contains no 2024 actual prices.

## Empirical Results

Results below were generated from the cached public FRED series through the hard cutoff. The walk-forward test contains 104 target weeks per horizon; 2024 entries are forecasts only.

### Walk-Forward Tournament

| Horizon | Best model | RMSE ($/gal) | MAE ($/gal) | sMAPE | Directional accuracy | 80% interval coverage | 95% interval coverage |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 week | LightGBM | 0.08846 | 0.06285 | 1.66% | 61.54% | 86.54% | 93.27% |
| 4 weeks | LightGBM | 0.27340 | 0.20716 | 5.41% | 64.42% | 60.58% | 78.85% |
| 12 weeks | SARIMA | 0.45702 | 0.35831 | 9.24% | 74.04% | 56.73% | 75.96% |

| HLN-adjusted Diebold–Mariano comparison | Horizon | p-value |
| --- | ---: | ---: |
| Best 1-week model: LightGBM vs. Naive | 1 week | 0.08177 |
| Best 4-week model: LightGBM vs. Naive | 4 weeks | 0.52673 |
| Best 12-week model: SARIMA vs. Naive | 12 weeks | 0.07058 |
| SARIMAX vs. XGBoost | 1 week | 0.000005 |
| SARIMAX vs. XGBoost | 4 weeks | 0.23092 |
| SARIMAX vs. XGBoost | 12 weeks | 0.17747 |

### Pass-Through and Risk

| Result | Estimate |
| --- | ---: |
| Rockets & Feathers asymmetry Wald F-statistic | 0.00665 |
| Asymmetry Wald p-value | 0.93501 |
| Best AIC volatility specification | GARCH(1,1) |
| Static gasoline/WTI hedge ratio | 0.4790 |
| Static hedge effectiveness | 30.00% |

The asymmetric ECM does not reject equal positive/negative cumulative pass-through at conventional significance levels. VaR/ES uses an expanding historical simulation with horizon-matched return windows; Kupiec POF tests report: 1-week 95% coverage 89.32% (p=0.02069), 1-week 99% coverage 100.00% (p=0.15019), 4-week 95% coverage 89.00% (p=0.01665), and 4-week 99% coverage 100.00% (p=0.15626). The 95% VaR coverage deviations are statistically significant at the 5% level and should not be treated as calibrated risk limits.

## Charts

Generated at 300 DPI by the pipeline:

![Gasoline, WTI equivalent, and implied margin](outputs/figures/gasoline_wti_crack_spread.png)

![STL trend and seasonal decomposition](outputs/figures/stl_seasonality_decomposition.png)

![Rockets and feathers pass-through](outputs/figures/rockets_and_feathers_pass_through.png)

![Walk-forward model tournament](outputs/figures/walk_forward_model_tournament.png)

![GARCH volatility and forecast fan chart](outputs/figures/garch_volatility_and_fanchart.png)

## Methodology

- **Diagnostics:** STL with a 52-week period; ADF, KPSS, Phillips–Perron, Ljung–Box, and ARCH-LM tests; regime summaries.
- **Econometrics:** random-walk benchmark, ETS, Fourier-SARIMA, lagged-exogenous SARIMAX, Johansen/VECM, VAR Granger tests, 12-week IRFs/FEVD, and a HAC Wald test for asymmetric error correction.
- **Volatility and risk:** Student-t GARCH, EGARCH, and GJR-GARCH; rolling 1-/4-week 95%/99% VaR and Expected Shortfall with Kupiec POF tests; static and 52-week rolling WTI hedge ratios.
- **Forecast tournament:** expanding-window forecasts for 1, 4, and 12 weeks over the final 104 weeks through 2023, with four-week model refits and weekly forecast origins. Metrics include RMSE, MAE, sMAPE, directional accuracy, prediction-interval coverage, and Harvey–Leybourne–Newbold-adjusted Diebold–Mariano tests.
- **Machine learning:** direct XGBoost and LightGBM price-change models use lagged economic/price features and known-in-advance Fourier terms.

## Repository Layout

```text
.
|-- app.py
|-- config.py
|-- main.py
|-- data/
|   |-- raw/                 # cached FRED/EIA source CSVs
|   `-- processed/           # cutoff-bounded panels and evaluation tables
|-- notebooks/
|   |-- 01_eda_cointegration_and_rockets_feathers.ipynb
|   `-- 02_walk_forward_tournament_and_garch_risk.ipynb
|-- outputs/
|   |-- figures/
|   `-- reports/us_gasoline_forecast_pack.xlsx
|-- src/
|   |-- data_loader.py
|   |-- diagnostics.py
|   |-- econometrics.py
|   |-- evaluation.py
|   |-- ml_models.py
|   |-- plotting.py
|   |-- reporting.py
|   `-- volatility.py
`-- requirements.txt
```

## Local Setup

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env  # optional; add EIA_API_KEY for EIA features
\.venv\Scripts\python.exe main.py
\.venv\Scripts\python.exe -m streamlit run app.py
```

Use `\.venv\Scripts\python.exe main.py --refresh` to replace cached raw FRED/EIA files. The formatted Forecast & Risk Pack is written to [outputs/reports/us_gasoline_forecast_pack.xlsx](outputs/reports/us_gasoline_forecast_pack.xlsx) after a successful run.

## Interactive Dashboard

`app.py` provides four views: the historical market/crack-spread monitor, the walk-forward forecast explorer, a WTI shock simulator, and the GARCH tail-risk/hedge lab. It reads local generated artifacts and does not trigger a data download on dashboard reruns.
