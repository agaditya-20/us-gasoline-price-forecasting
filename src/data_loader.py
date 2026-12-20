"""FRED/EIA ingestion, weekly alignment, and leakage-aware feature engineering."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    END_DATE,
    FOURIER_HARMONICS,
    FRED_CSV_URL,
    FRED_SERIES,
    LAG_WEEKS,
    LONG_START_DATE,
    MODEL_START_DATE,
)

LOGGER = logging.getLogger(__name__)
DAILY_SERIES: Final = {"DCOILWTICO", "DCOILBRENTEU", "DTWEXBGS"}
FRED_HEADERS: Final = {"User-Agent": "us-gasoline-price-study/1.0 (public FRED CSV client)"}
REQUEST_TIMEOUT: Final = (10, 60)
FRED_SESSION = requests.Session()
FRED_SESSION.headers.update(FRED_HEADERS)


def _date_column(frame: pd.DataFrame) -> str:
    """Find the observation-date column used by FRED CSV variants."""
    for candidate in ("observation_date", "DATE", "date", "observation date"):
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"No recognized FRED date column in {list(frame.columns)}")


def _parse_fred_csv(payload: bytes, series_id: str) -> pd.Series:
    """Parse a FRED CSV payload and return a date-indexed numeric series."""
    from io import BytesIO

    frame = pd.read_csv(BytesIO(payload))
    date_col = _date_column(frame)
    value_cols = [column for column in frame.columns if column != date_col]
    if not value_cols:
        raise ValueError(f"FRED CSV for {series_id} has no observation column")
    value_col = series_id if series_id in value_cols else value_cols[0]
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    values = pd.to_numeric(frame[value_col].replace(".", np.nan), errors="coerce")
    series = pd.Series(values.to_numpy(), index=dates, name=series_id).dropna()
    series = series.loc[~series.index.isna()]
    series = series.loc[series.index <= pd.Timestamp(END_DATE)].sort_index()
    series = series[~series.index.duplicated(keep="last")]
    if series.empty:
        raise ValueError(f"FRED CSV for {series_id} contained no dated observations")
    return series


def fetch_fred_series(series_id: str, refresh: bool = False) -> pd.Series:
    """Fetch one FRED series with a local raw CSV cache and a hard end cutoff."""
    if series_id not in FRED_SERIES:
        raise KeyError(f"Unsupported FRED series: {series_id}")
    cache_path = DATA_RAW_DIR / f"{series_id}.csv"
    payload: bytes
    if cache_path.exists() and not refresh:
        payload = cache_path.read_bytes()
        LOGGER.info("Using cached FRED series %s", series_id)
    else:
        try:
            response = None
            for attempt in range(3):
                if attempt:
                    time.sleep(0.75 * attempt)
                else:
                    time.sleep(0.5)
                response = FRED_SESSION.get(
                    FRED_CSV_URL,
                    params={"id": series_id, "cosd": LONG_START_DATE, "coed": END_DATE},
                    timeout=REQUEST_TIMEOUT,
                )
                if response.status_code not in {403, 429, 500, 502, 503, 504} or attempt == 2:
                    break
                LOGGER.warning("FRED %s returned HTTP %s; retrying", series_id, response.status_code)
            if response is None:
                raise RuntimeError(f"No response received for {series_id}")
            response.raise_for_status()
            header = response.content.decode("utf-8-sig", errors="replace").splitlines()[0].strip()
            if not header.lower().startswith(("observation_date", "date")):
                sample = response.text[:160].replace("\n", " ")
                raise ValueError(f"Unexpected response for {series_id}: {sample}")
            payload = response.content
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)
            LOGGER.info("Downloaded FRED series %s (%d bytes)", series_id, len(payload))
        except (requests.RequestException, OSError) as exc:
            raise RuntimeError(
                f"Unable to download {series_id} from FRED. Check connectivity or use a cached "
                f"CSV in {DATA_RAW_DIR}."
            ) from exc
    return _parse_fred_csv(payload, series_id)


def _weekly_monday(series: pd.Series) -> pd.Series:
    """Average daily observations into weeks ending Monday; fill one holiday week only."""
    weekly = series.resample("W-MON").mean()
    return weekly.ffill(limit=1)


def fetch_eia_weekly(refresh: bool = False) -> pd.DataFrame:
    """Fetch optional weekly gasoline inventory and refinery utilization from EIA v2.

    Returns an empty frame when no EIA_API_KEY is configured or a requested EIA
    table is unavailable, allowing the FRED-only model to run without a key.
    """
    load_dotenv()
    api_key = os.getenv("EIA_API_KEY")
    if not api_key:
        LOGGER.info("EIA_API_KEY not configured; using FRED-only features")
        return pd.DataFrame()

    cache_path = DATA_RAW_DIR / "eia_weekly_optional.csv"
    if cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, parse_dates=["date"], index_col="date")
        cached = cached.loc[cached.index <= pd.Timestamp(END_DATE)]
        return cached

    specs = {
        "gasoline_stocks": {
            "route": "petroleum/sum/sndw/data/",
            "facets[product][]": "EPM0",
            "facets[process][]": "SAE",
            "facets[duoarea][]": "NUS",
        },
        "refinery_utilization": {
            "route": "petroleum/pnp/wiup/data/",
            "facets[duoarea][]": "NUS",
            "facets[process][]": "R10",
        },
    }
    frames: list[pd.Series] = []
    for feature, spec in specs.items():
        route = spec.pop("route")
        params = {
            "api_key": api_key,
            "frequency": "weekly",
            "data[0]": "value",
            "start": LONG_START_DATE,
            "end": END_DATE,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": 0,
            "length": 5000,
            **spec,
        }
        try:
            response = requests.get(
                f"https://api.eia.gov/v2/{route}", params=params, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            rows = response.json().get("response", {}).get("data", [])
            frame = pd.DataFrame(rows)
            if not {"period", "value"}.issubset(frame.columns):
                raise ValueError(f"Unexpected EIA schema for {feature}")
            frame["period"] = pd.to_datetime(frame["period"], errors="coerce")
            frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
            values = frame.dropna(subset=["period", "value"]).set_index("period")["value"]
            values = values.loc[values.index <= pd.Timestamp(END_DATE)].rename(feature)
            frames.append(values)
        except (requests.RequestException, ValueError, KeyError) as exc:
            LOGGER.warning("EIA feature %s unavailable; using FRED-only features: %s", feature, exc)
            return pd.DataFrame()
    result = pd.concat(frames, axis=1).sort_index()
    result.index.name = "date"
    result.to_csv(cache_path)
    return result


def engineer_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Create level, return, lag, rolling-volatility, and Fourier features."""
    frame = panel.copy().sort_index()
    frame = frame.loc[frame.index <= pd.Timestamp(END_DATE)]
    frame["wti_per_gal"] = frame["wti"] / 42.0
    frame["implied_margin"] = frame["gasoline"] - frame["wti_per_gal"]
    frame["brent_wti_spread"] = frame["brent"] - frame["wti"]

    safe_wti_gal = frame["wti"].clip(lower=1.0) / 42.0
    frame["gas_log_return"] = np.log(frame["gasoline"].where(frame["gasoline"] > 0)).diff()
    frame["wti_gal_log_return"] = np.log(safe_wti_gal).diff()
    frame["d_gas"] = frame["gasoline"].diff()
    frame["d_wti_gal"] = frame["wti_per_gal"].diff()
    frame["d_brent_wti"] = frame["brent_wti_spread"].diff()
    frame["d_dxy"] = frame["dxy"].diff()

    for column in ("gasoline", "wti_per_gal", "brent_wti_spread", "dxy"):
        for lag in LAG_WEEKS:
            frame[f"{column}_lag{lag}"] = frame[column].shift(lag)
    for column in ("d_gas", "d_wti_gal", "d_brent_wti", "d_dxy"):
        for lag in LAG_WEEKS:
            frame[f"{column}_lag{lag}"] = frame[column].shift(lag)
    for window in (4, 12):
        frame[f"gas_realized_vol_{window}w"] = frame["gas_log_return"].rolling(window).std().shift(1)
        frame[f"wti_realized_vol_{window}w"] = frame["wti_gal_log_return"].rolling(window).std().shift(1)

    week = frame.index.isocalendar().week.to_numpy(dtype=float) - 1.0
    for harmonic in range(1, FOURIER_HARMONICS + 1):
        phase = 2.0 * np.pi * harmonic * week / 52.0
        frame[f"fourier_sin_{harmonic}"] = np.sin(phase)
        frame[f"fourier_cos_{harmonic}"] = np.cos(phase)
    return frame.replace([np.inf, -np.inf], np.nan)


def load_all_data(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load long-run and model panels; persist both with the 2023 cutoff applied."""
    series = {series_id: fetch_fred_series(series_id, refresh) for series_id in FRED_SERIES}
    weekly = {
        series_id: values.resample("W-MON").last() if series_id == "GASREGW" else _weekly_monday(values)
        for series_id, values in series.items()
    }
    long_panel = pd.concat(
        [weekly["GASREGW"].rename("gasoline"), weekly["DCOILWTICO"].rename("wti")], axis=1
    ).sort_index()
    long_panel = long_panel.loc[
        (long_panel.index >= pd.Timestamp(LONG_START_DATE))
        & (long_panel.index <= pd.Timestamp(END_DATE))
    ]
    long_panel = long_panel.asfreq("W-MON").ffill(limit=1)

    panel = pd.concat(
        [
            weekly["GASREGW"].rename("gasoline"),
            weekly["DCOILWTICO"].rename("wti"),
            weekly["DCOILBRENTEU"].rename("brent"),
            weekly["DTWEXBGS"].rename("dxy"),
        ],
        axis=1,
    ).sort_index()
    panel = panel.loc[
        (panel.index >= pd.Timestamp(MODEL_START_DATE))
        & (panel.index <= pd.Timestamp(END_DATE))
    ].asfreq("W-MON").ffill(limit=1)

    eia = fetch_eia_weekly(refresh)
    if not eia.empty:
        eia = eia.loc[eia.index <= pd.Timestamp(END_DATE)]
        panel = panel.join(eia, how="left").ffill(limit=1)
    featured = engineer_features(panel)

    long_path = DATA_PROCESSED_DIR / "gasoline_wti_1990_2023.csv"
    panel_path = DATA_PROCESSED_DIR / "master_panel_2006_2023.csv"
    long_panel.to_csv(long_path, index_label="date")
    featured.to_csv(panel_path, index_label="date")
    LOGGER.info("Saved long panel (%d rows) to %s", len(long_panel), long_path)
    LOGGER.info("Saved model panel (%d rows) to %s", len(featured), panel_path)
    for name, frame_to_check in (("long panel", long_panel), ("model panel", featured)):
        if not frame_to_check.empty and frame_to_check.index.max() > pd.Timestamp(END_DATE):
            raise AssertionError(f"{name} contains observations after {END_DATE}")
    return long_panel, featured
