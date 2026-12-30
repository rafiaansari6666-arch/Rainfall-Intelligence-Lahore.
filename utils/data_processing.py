"""Data standardization, coordinate attachment, and wide/long reshaping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    EXCLUDED_STATIONS,
    MONTH_NAMES,
    SEASON_MAP,
    STATION_ALIAS_MAP,
    VERIFIED_STATION_COORDS,
)


def canonicalize_station_name(raw_name: str) -> str:
    """Map raw station name variants to a consistent canonical station name."""
    cleaned = " ".join(str(raw_name).strip().split())
    key = cleaned.lower()
    return STATION_ALIAS_MAP.get(key, cleaned)


def _resolve_coordinates(row: pd.Series) -> tuple[float | None, float | None, str]:
    """Resolve station coordinates from verified reference table first, then source file."""
    station = row["station"]
    if station in VERIFIED_STATION_COORDS:
        lat, lon = VERIFIED_STATION_COORDS[station]
        return float(lat), float(lon), "Verified Station Table"

    file_lat = row.get("file_latitude")
    file_lon = row.get("file_longitude")
    if pd.notna(file_lat) and pd.notna(file_lon):
        return float(file_lat), float(file_lon), "Source File"

    return np.nan, np.nan, "Unavailable"


def combine_rainfall_datasets(
    datasets: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Combine normalized yearly DataFrames into:
      - wide_df: one row per station-year observation
      - long_df: tidy monthly observations
      - stations_df: unique station inventory with coordinates and coverage
    """
    if not datasets:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    combined = pd.concat([d["df"] for d in datasets], ignore_index=True)
    combined["station"] = combined["raw_station"].apply(canonicalize_station_name)

    if EXCLUDED_STATIONS:
        excl = {s.strip().lower() for s in EXCLUDED_STATIONS}
        keep_mask = ~(
            combined["station"].str.strip().str.lower().isin(excl)
            | combined["raw_station"].str.strip().str.lower().isin(excl)
        )
        combined = combined.loc[keep_mask].reset_index(drop=True)

    coords = combined.apply(_resolve_coordinates, axis=1, result_type="expand")
    coords.columns = ["latitude", "longitude", "coord_source"]
    combined[["latitude", "longitude", "coord_source"]] = coords

    # Ensure monthly columns are float
    for m in MONTH_NAMES:
        combined[m] = pd.to_numeric(combined[m], errors="coerce")

    combined["computed_total"] = combined[MONTH_NAMES].sum(axis=1, min_count=1)
    combined["reported_total"] = pd.to_numeric(combined["reported_total"], errors="coerce")
    combined["missing_months"] = combined[MONTH_NAMES].isna().sum(axis=1)
    combined["total_discrepancy"] = (
        combined["computed_total"] - combined["reported_total"]
    ).abs()

    ordered_cols = [
        "year",
        "station",
        "raw_station",
        "source_file",
        *MONTH_NAMES,
        "computed_total",
        "reported_total",
        "total_discrepancy",
        "missing_months",
        "latitude",
        "longitude",
        "coord_source",
    ]
    wide_df = combined[ordered_cols].sort_values(["year", "station"]).reset_index(drop=True)

    # Build tidy monthly table (preserving NaNs so missingness is transparent)
    long_df = wide_df.melt(
        id_vars=[
            "year",
            "station",
            "raw_station",
            "source_file",
            "latitude",
            "longitude",
            "coord_source",
        ],
        value_vars=MONTH_NAMES,
        var_name="month",
        value_name="rainfall_mm",
    )
    month_to_num = {m: i + 1 for i, m in enumerate(MONTH_NAMES)}
    long_df["month_num"] = long_df["month"].map(month_to_num)
    long_df["season"] = long_df["month"].map(SEASON_MAP)
    long_df["date"] = pd.to_datetime(
        dict(year=long_df["year"], month=long_df["month_num"], day=1)
    )
    long_df = long_df.sort_values(["year", "month_num", "station"]).reset_index(drop=True)

    # Build unique station summary
    stations_df = (
        wide_df.groupby("station", as_index=False)
        .agg(
            years_recorded=("year", "nunique"),
            first_year=("year", "min"),
            last_year=("year", "max"),
            mean_annual_mm=("computed_total", "mean"),
            max_annual_mm=("computed_total", "max"),
            min_annual_mm=("computed_total", "min"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            coord_source=("coord_source", "first"),
        )
        .sort_values("station")
        .reset_index(drop=True)
    )

    return wide_df, long_df, stations_df
