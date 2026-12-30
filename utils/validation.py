"""Data-quality validation without silently dropping records."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import MONTH_NAMES


def validate_rainfall_data(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    file_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute transparent data-quality diagnostics for the imported datasets."""
    if wide_df.empty:
        return {
            "files_total": len(file_reports),
            "files_loaded": sum(1 for r in file_reports if r["status"] == "OK"),
            "files_failed": sum(1 for r in file_reports if r["status"] != "OK"),
            "missing_monthly_cells": 0,
            "duplicate_station_years": 0,
            "negative_rainfall_values": 0,
            "stations_missing_coords": 0,
            "invalid_coord_rows": 0,
            "total_discrepancy_rows": 0,
            "duplicate_df": pd.DataFrame(),
            "missing_coords_df": pd.DataFrame(),
            "discrepancy_df": pd.DataFrame(),
        }

    missing_monthly_cells = int(wide_df[MONTH_NAMES].isna().sum().sum())

    dup_mask = wide_df.duplicated(subset=["year", "station"], keep=False)
    duplicate_df = wide_df.loc[dup_mask, ["year", "station", "raw_station", "source_file"]]

    neg_mask = long_df["rainfall_mm"].notna() & (long_df["rainfall_mm"] < 0)
    negative_count = int(neg_mask.sum())

    missing_coords_df = stations_df.loc[
        stations_df["latitude"].isna() | stations_df["longitude"].isna(),
        ["station", "years_recorded", "first_year", "last_year"],
    ]

    valid_coords = stations_df.dropna(subset=["latitude", "longitude"])
    invalid_coord_mask = (
        (valid_coords["latitude"] < -90)
        | (valid_coords["latitude"] > 90)
        | (valid_coords["longitude"] < -180)
        | (valid_coords["longitude"] > 180)
    )

    discrepancy_df = wide_df.loc[
        wide_df["total_discrepancy"].notna() & (wide_df["total_discrepancy"] > 1.0),
        ["year", "station", "source_file", "computed_total", "reported_total", "total_discrepancy"],
    ]

    return {
        "files_total": len(file_reports),
        "files_loaded": sum(1 for r in file_reports if r["status"] == "OK"),
        "files_failed": sum(1 for r in file_reports if r["status"] != "OK"),
        "missing_monthly_cells": missing_monthly_cells,
        "duplicate_station_years": int(dup_mask.sum()),
        "negative_rainfall_values": negative_count,
        "stations_missing_coords": len(missing_coords_df),
        "invalid_coord_rows": int(invalid_coord_mask.sum()),
        "total_discrepancy_rows": len(discrepancy_df),
        "duplicate_df": duplicate_df,
        "missing_coords_df": missing_coords_df,
        "discrepancy_df": discrepancy_df,
    }
