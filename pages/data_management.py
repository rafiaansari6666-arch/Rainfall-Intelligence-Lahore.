"""Data Management page for inspecting automatically imported rainfall datasets."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import config


def render_data_management(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    file_reports: list[dict[str, Any]],
    quality_report: dict[str, Any],
    on_refresh: Any,
) -> None:
    """Render automatic dataset inspection and data-quality diagnostics."""
    st.header("Data Management")
    st.caption(f"Connected Data Folder: `{config.DATA_FOLDER}` (original files are never modified)")

    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        st.info(
            "Datasets are discovered and combined automatically from the configured local folder. "
            "No manual file upload is required."
        )
    with top_col2:
        if st.button("Refresh Data", type="primary", width="stretch"):
            on_refresh()

    # Data-Quality Summary Cards
    st.subheader("Data-Quality Summary")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Files Loaded", f"{quality_report['files_loaded']}/{quality_report['files_total']}")
    q2.metric("Missing Monthly Cells", f"{quality_report['missing_monthly_cells']}")
    q3.metric("Duplicate Records", f"{quality_report['duplicate_station_years']}")
    q4.metric("Negative Values", f"{quality_report['negative_rainfall_values']}")
    q5.metric("Invalid Coordinates", f"{quality_report['invalid_coord_rows']}")

    if quality_report["files_failed"] > 0:
        st.error(
            f"{quality_report['files_failed']} file(s) encountered errors while reading. "
            "See the file inventory below."
        )

    # File Inventory Table
    st.subheader("Imported Files Inventory")
    if file_reports:
        inv_df = pd.DataFrame(file_reports)
        inv_display = inv_df[
            [
                "filename",
                "format",
                "year",
                "status",
                "station_rows",
                "summary_rows_skipped",
                "detected_months",
                "missing_values",
                "has_file_coords",
                "error",
            ]
        ].copy()
        inv_display["columns"] = inv_df["columns"].apply(lambda cols: ", ".join(cols))
        st.dataframe(inv_display, width="stretch", hide_index=True)
    else:
        st.warning("No supported (.xls, .xlsx, .csv) files found in the configured folder.")
        return

    # Quality Alerts / Details
    with st.expander("Detailed Data-Quality Checks", expanded=False):
        st.markdown("**Stations Without Coordinates**")
        if quality_report["missing_coords_df"].empty:
            st.success("All stations have valid coordinates.")
        else:
            st.warning(
                f"{len(quality_report['missing_coords_df'])} station(s) do not have coordinates "
                "in the source files or station reference table."
            )
            st.dataframe(quality_report["missing_coords_df"], width="stretch", hide_index=True)

        st.markdown("**Duplicate (Year, Station) Records**")
        if quality_report["duplicate_df"].empty:
            st.success("No duplicate station-year records detected.")
        else:
            st.dataframe(quality_report["duplicate_df"], width="stretch", hide_index=True)

        st.markdown("**Reported Total vs. Monthly Sum Discrepancies (> 1.0 mm)**")
        if quality_report["discrepancy_df"].empty:
            st.success("All reported totals match the sum of monthly values.")
        else:
            st.info(
                "Some source files contain a `Total` column that differs from the sum of the 12 months "
                "(for example, `2017.xls` lists September values in `Total`). "
                "The application computes `computed_total` directly from the monthly columns."
            )
            st.dataframe(quality_report["discrepancy_df"], width="stretch", hide_index=True)

    # Station Inventory
    st.subheader("Station Inventory & Coordinate Sources")
    st.dataframe(stations_df, width="stretch", hide_index=True)

    # Combined Dataset Preview & Export
    st.subheader("Combined Processed Dataset Preview")
    years_available = sorted(wide_df["year"].unique().tolist())
    selected_years = st.multiselect(
        "Filter by Year",
        options=years_available,
        default=years_available,
    )
    preview_df = wide_df[wide_df["year"].isin(selected_years)] if selected_years else wide_df
    st.dataframe(preview_df, width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Processed Wide Dataset (CSV)",
            data=wide_df.to_csv(index=False).encode("utf-8"),
            file_name="lahore_rainfall_processed_wide.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Download Processed Monthly Dataset (CSV)",
            data=long_df.to_csv(index=False).encode("utf-8"),
            file_name="lahore_rainfall_processed_monthly.csv",
            mime="text/csv",
            width="stretch",
        )
