"""Configuration and project-wide constants for the gasoline study."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

LONG_START_DATE = "1990-08-20"
MODEL_START_DATE = "2006-01-02"
END_DATE = "2023-12-31"
HORIZONS = [1, 4, 12]
WALK_FORWARD_WEEKS = 104
REFIT_CADENCE_WEEKS = 4
FOURIER_HARMONICS = 3
SEASONAL_PERIOD = 52

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SERIES = {
    "GASREGW": {
        "name": "US regular gasoline retail price",
        "units": "USD per gallon",
        "frequency": "weekly",
    },
    "DCOILWTICO": {
        "name": "WTI crude oil spot price",
        "units": "USD per barrel",
        "frequency": "daily",
    },
    "DCOILBRENTEU": {
        "name": "Brent crude oil spot price",
        "units": "USD per barrel",
        "frequency": "daily",
    },
    "DTWEXBGS": {
        "name": "Nominal broad US dollar index",
        "units": "Index, Jan 2006=100",
        "frequency": "daily",
    },
}

MODEL_SERIES = ["gasoline", "wti", "brent", "dxy"]
EXOGENOUS_FEATURES = ["wti_per_gal", "brent_wti_spread", "dxy"]
LAG_WEEKS = [1, 2, 3, 4, 8]

PALETTE = {
    "navy": "#17324D",
    "blue": "#2C7FB8",
    "teal": "#36A6A0",
    "gold": "#D79A32",
    "red": "#C65353",
    "gray": "#667785",
    "light": "#EAF0F3",
    "green": "#4E8B67",
}
MODEL_COLORS = {
    "Naive": PALETTE["gray"],
    "ETS": PALETTE["gold"],
    "SARIMA": PALETTE["blue"],
    "SARIMAX": PALETTE["teal"],
    "VECM": PALETTE["green"],
    "XGBoost": PALETTE["red"],
    "LightGBM": PALETTE["navy"],
}
FONT_FAMILY = "DejaVu Sans"
FIGURE_DPI = 300
FIGURE_FACE_COLOR = "white"

SHOCK_PERIODS = {
    "Global Financial Crisis": ("2008-07-01", "2009-06-30"),
    "COVID-19": ("2020-03-01", "2020-06-30"),
    "Russia-Ukraine energy shock": ("2022-02-24", "2022-12-31"),
}

for _directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
