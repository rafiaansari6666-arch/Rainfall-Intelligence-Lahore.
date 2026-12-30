"""Automatic rainfall file discovery and reading."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    MONTH_COLUMN_ALIASES,
    MONTH_NAMES,
    SUPPORTED_EXTENSIONS,
)

SUMMARY_STATION_LABELS = {
    "average",
    "avg",
    "mean",
    "total",
    "sum",
    "sum=",
    "grand total",
}

STATION_COLUMN_CANDIDATES = (
    "station",
    "station name",
    "station_name",
    "months",
    "site",
    "location",
)

LAT_COLUMN_CANDIDATES = ("latitude", "lattitude", "lat", "y")
LON_COLUMN_CANDIDATES = ("longitude", "long", "lon", "lng", "x")
TOTAL_COLUMN_CANDIDATES = ("total", "annual", "annual total", "annual_total")


def extract_year_from_filename(filename: str) -> int | None:
    """Extract a 4-digit year (1900–2099) from a filename if present."""
    match = re.search(r"(19\d{2}|20\d{2})", filename)
    return int(match.group(1)) if match else None


def _find_matching_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {str(col).strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in normalized:
            return str(normalized[cand])
    return None


def _detect_month_columns(columns: list[str]) -> dict[str, str]:
    """Return mapping of {raw_col_name: canonical_month_name}."""
    mapping: dict[str, str] = {}
    for col in columns:
        key = str(col).strip().lower()
        if key in MONTH_COLUMN_ALIASES:
            mapping[str(col)] = MONTH_COLUMN_ALIASES[key]
    return mapping


def _is_summary_row(row: pd.Series, station_col: str) -> bool:
    """Detect footer/summary rows such as 'Average', 'Total', 'Sum=', or blank station rows."""
    raw_val = row.get(station_col)
    if pd.isna(raw_val) or str(raw_val).strip() == "":
        return True
    label = str(raw_val).strip().lower()
    if label in SUMMARY_STATION_LABELS:
        return True
    # Also check if any cell in the row contains 'sum='
    for val in row.values:
        if isinstance(val, str) and val.strip().lower().startswith("sum="):
            return True
    return False


def _read_raw_table(filepath: Path) -> pd.DataFrame:
    ext = filepath.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(filepath)
    if ext == ".xls":
        return pd.read_excel(filepath, engine="xlrd")
    if ext == ".xlsx":
        return pd.read_excel(filepath, engine="openpyxl")
    raise ValueError(f"Unsupported file format: {ext}")


def discover_rainfall_files(data_folder: str | Path) -> list[Path]:
    """Discover supported rainfall files in data_folder without touching subdirectories."""
    folder = Path(data_folder)
    if not folder.exists() or not folder.is_dir():
        return []
    files = [
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith("~$")
    ]
    files.sort(key=lambda p: (extract_year_from_filename(p.name) or 9999, p.name.lower()))
    return files


def read_all_rainfall_files(data_folder: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Read all supported rainfall files in data_folder.

    Returns:
        datasets: list of dicts with keys ('year', 'filename', 'df', 'column_map')
        file_reports: list of metadata dicts for Data Management & diagnostics
    """
    files = discover_rainfall_files(data_folder)
    datasets: list[dict[str, Any]] = []
    file_reports: list[dict[str, Any]] = []

    for filepath in files:
        ext = filepath.suffix.lower()
        year = extract_year_from_filename(filepath.name)
        report: dict[str, Any] = {
            "filename": filepath.name,
            "filepath": str(filepath),
            "format": ext.lstrip(".").upper(),
            "year": year,
            "status": "OK",
            "error": "",
            "raw_rows": 0,
            "station_rows": 0,
            "summary_rows_skipped": 0,
            "columns": [],
            "detected_months": 0,
            "has_file_coords": False,
            "missing_values": 0,
        }

        try:
            raw_df = _read_raw_table(filepath)
            raw_df.columns = [str(c).strip() for c in raw_df.columns]
            report["raw_rows"] = len(raw_df)
            report["columns"] = list(raw_df.columns)

            if raw_df.empty:
                raise ValueError("File contains no rows.")

            station_col = _find_matching_column(list(raw_df.columns), STATION_COLUMN_CANDIDATES)
            if station_col is None:
                raise ValueError("Could not detect a Station column.")

            month_map = _detect_month_columns(list(raw_df.columns))
            if not month_map:
                raise ValueError("Could not detect any monthly rainfall columns.")
            report["detected_months"] = len(month_map)

            lat_col = _find_matching_column(list(raw_df.columns), LAT_COLUMN_CANDIDATES)
            lon_col = _find_matching_column(list(raw_df.columns), LON_COLUMN_CANDIDATES)
            total_col = _find_matching_column(list(raw_df.columns), TOTAL_COLUMN_CANDIDATES)
            year_col = _find_matching_column(list(raw_df.columns), ("year",))

            report["has_file_coords"] = bool(lat_col and lon_col)

            # Separate summary/footer rows from station rows
            summary_mask = raw_df.apply(lambda r: _is_summary_row(r, station_col), axis=1)
            clean_df = raw_df.loc[~summary_mask].copy()
            report["summary_rows_skipped"] = int(summary_mask.sum())
            report["station_rows"] = len(clean_df)

            if clean_df.empty:
                raise ValueError("No valid station rows found after filtering summary rows.")

            # Count missing values in monthly columns before coercion
            month_raw_cols = list(month_map.keys())
            report["missing_values"] = int(clean_df[month_raw_cols].isna().sum().sum())

            # Determine year if missing from filename
            if year is None and year_col is not None:
                valid_years = pd.to_numeric(clean_df[year_col], errors="coerce").dropna()
                if not valid_years.empty:
                    year = int(valid_years.mode().iloc[0])
                    report["year"] = year

            if year is None:
                raise ValueError("Could not determine dataset year from filename or Year column.")

            clean_df = clean_df.reset_index(drop=True)

            # Build normalized per-file DataFrame
            norm_df = pd.DataFrame(index=clean_df.index)
            norm_df["year"] = (
                pd.to_numeric(clean_df[year_col], errors="coerce").fillna(year).astype(int)
                if year_col is not None
                else int(year)
            )
            norm_df["source_file"] = filepath.name
            norm_df["raw_station"] = clean_df[station_col].astype(str).str.strip()

            for raw_m, canon_m in month_map.items():
                norm_df[canon_m] = pd.to_numeric(clean_df[raw_m], errors="coerce")

            for m in MONTH_NAMES:
                if m not in norm_df.columns:
                    norm_df[m] = pd.NA

            norm_df["reported_total"] = (
                pd.to_numeric(clean_df[total_col], errors="coerce")
                if total_col is not None
                else pd.NA
            )
            norm_df["file_latitude"] = (
                pd.to_numeric(clean_df[lat_col], errors="coerce")
                if lat_col is not None
                else pd.NA
            )
            norm_df["file_longitude"] = (
                pd.to_numeric(clean_df[lon_col], errors="coerce")
                if lon_col is not None
                else pd.NA
            )

            datasets.append(
                {
                    "year": year,
                    "filename": filepath.name,
                    "df": norm_df,
                    "column_map": {
                        "station": station_col,
                        "months": month_map,
                        "total": total_col,
                        "latitude": lat_col,
                        "longitude": lon_col,
                    },
                }
            )
        except Exception as exc:
            report["status"] = "Error"
            report["error"] = str(exc)

        file_reports.append(report)

    return datasets, file_reports
