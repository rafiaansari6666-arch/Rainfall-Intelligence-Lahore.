"""Home Dashboard page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.rainfall_statistics import (
    compute_annual_summary,
    compute_dashboard_summary,
    compute_monthly_distribution,
    compute_seasonal_comparison,
    compute_station_comparison,
)

PRIMARY_BLUE = "#1E40AF"
ACCENT_BLUE = "#3B82F6"
LIGHT_BLUE = "#93C5FD"
TEAL_BLUE = "#0284C7"


def render_dashboard(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    quality_report: dict[str, Any],
) -> None:
    """Render the main scientific dashboard."""
    st.markdown(
        """
        <div class="hero-banner">
            <h2>Lahore Rainfall Overview</h2>
            <p>Automated multi-year synthesis of meteorological station records across Lahore.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if wide_df.empty or long_df.empty:
        st.warning(
            "No valid rainfall records were loaded from the configured data folder. "
            "Open **Data Management** to inspect file loading diagnostics."
        )
        return

    summary = compute_dashboard_summary(wide_df, long_df)

    # Summary KPI cards (Row 1)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Study Period",
        f"{summary['study_start']} – {summary['study_end']}",
        f"{wide_df['year'].nunique()} years loaded",
    )
    c2.metric(
        "Monitoring Stations",
        f"{summary['num_stations']}",
        f"{stations_df['latitude'].notna().sum()} with coordinates",
    )
    c3.metric(
        "Total Monthly Observations",
        f"{summary['total_monthly_observations']:,}",
        f"{summary['total_station_year_records']} station-year records",
    )
    c4.metric(
        "Average Annual Rainfall",
        f"{summary['avg_annual_rainfall_mm']:.1f} mm",
        "Mean per station-year",
    )

    # Summary KPI cards (Row 2)
    c5, c6, c7, c8 = st.columns(4)
    c5.metric(
        "Maximum Annual Rainfall",
        f"{summary['max_annual_rainfall_mm']:.1f} mm",
        summary["max_annual_context"],
    )
    c6.metric(
        "Minimum Annual Rainfall",
        f"{summary['min_annual_rainfall_mm']:.1f} mm",
        summary["min_annual_context"],
    )
    c7.metric(
        "Peak Monthly Rainfall",
        f"{summary['max_monthly_rainfall_mm']:.1f} mm",
        summary["max_monthly_context"],
    )
    c8.metric(
        "Files Loaded",
        f"{quality_report['files_loaded']} / {quality_report['files_total']}",
        f"{quality_report['missing_monthly_cells']} missing monthly cells",
    )

    st.markdown("---")

    annual_df = compute_annual_summary(wide_df)
    monthly_df = compute_monthly_distribution(long_df)
    seasonal_df = compute_seasonal_comparison(long_df)
    station_comp_df = compute_station_comparison(wide_df)

    # Row 1 Charts: Annual Comparison + Trend Graph
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Annual Rainfall Comparison")
        fig_annual = px.bar(
            annual_df,
            x="year",
            y="mean_station_rainfall_mm",
            text=annual_df["mean_station_rainfall_mm"].round(1),
            labels={
                "year": "Year",
                "mean_station_rainfall_mm": "Mean Station Rainfall (mm)",
            },
            color="mean_station_rainfall_mm",
            color_continuous_scale="Blues",
        )
        fig_annual.update_traces(textposition="outside")
        fig_annual.update_layout(
            coloraxis_showscale=False,
            xaxis=dict(dtick=1),
            margin=dict(t=20, b=20, l=20, r=20),
            height=380,
        )
        st.plotly_chart(fig_annual, width="stretch")

    with col_right:
        st.subheader("Annual Rainfall Trend (Mean & Range)")
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=annual_df["year"],
                y=annual_df["max_station_rainfall_mm"],
                mode="lines",
                name="Station Max",
                line=dict(color=LIGHT_BLUE, dash="dot"),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=annual_df["year"],
                y=annual_df["min_station_rainfall_mm"],
                mode="lines",
                name="Station Min",
                line=dict(color=LIGHT_BLUE, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(59, 130, 246, 0.12)",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=annual_df["year"],
                y=annual_df["mean_station_rainfall_mm"],
                mode="lines+markers",
                name="Station Mean",
                line=dict(color=PRIMARY_BLUE, width=3),
                marker=dict(size=7),
            )
        )
        if len(annual_df) >= 2:
            coeffs = np.polyfit(annual_df["year"], annual_df["mean_station_rainfall_mm"], 1)
            trend_vals = np.polyval(coeffs, annual_df["year"])
            fig_trend.add_trace(
                go.Scatter(
                    x=annual_df["year"],
                    y=trend_vals,
                    mode="lines",
                    name=f"Linear Fit ({coeffs[0]:+.1f} mm/yr)",
                    line=dict(color="#DC2626", width=2, dash="dash"),
                )
            )
        fig_trend.update_layout(
            xaxis_title="Year",
            yaxis_title="Annual Rainfall (mm)",
            xaxis=dict(dtick=1),
            margin=dict(t=20, b=20, l=20, r=20),
            height=380,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_trend, width="stretch")

    # Row 2 Charts: Monthly Distribution + Seasonal Comparison
    col_m, col_s = st.columns(2)

    with col_m:
        st.subheader("Monthly Rainfall Distribution")
        fig_month = px.bar(
            monthly_df,
            x="month",
            y="mean_rainfall_mm",
            text=monthly_df["mean_rainfall_mm"].round(1),
            labels={"month": "Month", "mean_rainfall_mm": "Mean Monthly Rainfall (mm)"},
            color_discrete_sequence=[ACCENT_BLUE],
        )
        fig_month.update_traces(textposition="outside")
        fig_month.update_layout(
            xaxis_tickangle=-35,
            margin=dict(t=20, b=20, l=20, r=20),
            height=380,
        )
        st.plotly_chart(fig_month, width="stretch")

    with col_s:
        st.subheader("Seasonal Rainfall Comparison")
        fig_season = px.bar(
            seasonal_df,
            x="season",
            y="mean_seasonal_total_mm",
            text=seasonal_df["mean_seasonal_total_mm"].round(1),
            labels={
                "season": "Season",
                "mean_seasonal_total_mm": "Mean Seasonal Total (mm)",
            },
            color="season",
            color_discrete_sequence=["#60A5FA", "#38BDF8", PRIMARY_BLUE, "#1D4ED8"],
        )
        fig_season.update_traces(textposition="outside")
        fig_season.update_layout(
            showlegend=False,
            margin=dict(t=20, b=20, l=20, r=20),
            height=380,
        )
        st.plotly_chart(fig_season, width="stretch")

    # Row 3: Station-wise Rainfall Comparison
    st.subheader("Station-Wise Mean Annual Rainfall")
    fig_station = px.bar(
        station_comp_df,
        x="station",
        y="mean_annual_mm",
        text=station_comp_df["mean_annual_mm"].round(1),
        hover_data=["years_count", "min_annual_mm", "max_annual_mm"],
        labels={
            "station": "Station",
            "mean_annual_mm": "Mean Annual Rainfall (mm)",
            "years_count": "Years Recorded",
        },
        color="mean_annual_mm",
        color_continuous_scale="Blues",
    )
    fig_station.update_traces(textposition="outside")
    fig_station.update_layout(
        coloraxis_showscale=False,
        xaxis_tickangle=-30,
        margin=dict(t=20, b=40, l=20, r=20),
        height=420,
    )
    st.plotly_chart(fig_station, width="stretch")
