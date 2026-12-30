"""Historical Rainfall Analysis page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import MONTH_NAMES, SEASON_ORDER
from utils.rainfall_statistics import (
    compute_annual_anomalies,
    compute_detailed_statistics,
)

PRIMARY_BLUE = "#1E40AF"
ACCENT_BLUE = "#3B82F6"


def render_historical_analysis(wide_df: pd.DataFrame, long_df: pd.DataFrame) -> None:
    """Render the Historical Rainfall Analysis page with interactive filters and metrics."""
    st.header("Historical Rainfall Analysis")
    st.caption(
        "Filter imported Lahore station records by time period, year, month, and station. "
        "Totals and averages are reported separately for scientific clarity."
    )

    if wide_df.empty or long_df.empty:
        st.warning("No rainfall records available. Check **Data Management** to verify your data folder.")
        return

    all_years = sorted(wide_df["year"].unique().tolist())
    all_stations = sorted(wide_df["station"].unique().tolist())
    min_yr, max_yr = int(min(all_years)), int(max(all_years))

    # Filter Panel
    with st.expander("Filter Dataset", expanded=True):
        f1, f2 = st.columns(2)
        with f1:
            if min_yr < max_yr:
                year_range = st.slider(
                    "Study Time Period (Year Range)",
                    min_value=min_yr,
                    max_value=max_yr,
                    value=(min_yr, max_yr),
                )
            else:
                year_range = (min_yr, max_yr)
                st.info(f"Only one year available: {min_yr}")

            selected_years = st.multiselect(
                "Specific Years",
                options=all_years,
                default=[y for y in all_years if year_range[0] <= y <= year_range[1]],
            )

        with f2:
            selected_months = st.multiselect(
                "Months",
                options=MONTH_NAMES,
                default=MONTH_NAMES,
            )
            selected_stations = st.multiselect(
                "Monitoring Stations",
                options=all_stations,
                default=all_stations,
            )

    if not selected_years or not selected_months or not selected_stations:
        st.info("Select at least one year, month, and station to compute historical statistics.")
        return

    filtered_long = long_df[
        long_df["year"].isin(selected_years)
        & long_df["month"].isin(selected_months)
        & long_df["station"].isin(selected_stations)
    ].copy()

    if filtered_long.empty or filtered_long["rainfall_mm"].dropna().empty:
        st.warning("No non-missing rainfall observations match the selected filters.")
        return

    # Aggregate station-year totals over the selected months
    station_year_totals = (
        filtered_long.groupby(["year", "station"], as_index=False)
        .agg(
            station_period_total_mm=("rainfall_mm", "sum"),
            valid_months=("rainfall_mm", "count"),
        )
    )
    annual_agg = (
        station_year_totals.groupby("year", as_index=False)
        .agg(
            cumulative_network_total_mm=("station_period_total_mm", "sum"),
            mean_station_total_mm=("station_period_total_mm", "mean"),
            max_station_total_mm=("station_period_total_mm", "max"),
            min_station_total_mm=("station_period_total_mm", "min"),
            station_count=("station", "nunique"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )

    obs_stats = compute_detailed_statistics(filtered_long)
    ann_mean = float(annual_agg["mean_station_total_mm"].mean())
    ann_std = float(annual_agg["mean_station_total_mm"].std(ddof=1)) if len(annual_agg) > 1 else 0.0
    ann_cv = (ann_std / ann_mean * 100.0) if ann_mean > 0 else 0.0

    # Summary Metrics (distinguishing Totals vs Averages)
    st.subheader("Statistical Summary (Filtered Selection)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Mean Station Period Total",
        f"{ann_mean:.1f} mm",
        "Average across selected station-years",
    )
    m2.metric(
        "Cumulative Network Total",
        f"{obs_stats['total_mm']:,.1f} mm",
        f"Sum of {obs_stats['count']:,} monthly observations",
    )
    m3.metric(
        "Mean Monthly Observation",
        f"{obs_stats['mean_mm']:.1f} mm",
        f"Median: {obs_stats['median_mm']:.1f} mm",
    )
    m4.metric(
        "Inter-Annual Variability (CV)",
        f"{ann_cv:.1f}%",
        f"Std Dev: {ann_std:.1f} mm/yr",
    )

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Max Monthly Observation", f"{obs_stats['max_mm']:.1f} mm")
    m6.metric("Min Monthly Observation", f"{obs_stats['min_mm']:.1f} mm")
    m7.metric("Monthly Std Deviation", f"{obs_stats['std_mm']:.1f} mm")
    m8.metric("Monthly CV", f"{obs_stats['cv_pct']:.1f}%")

    st.markdown("---")

    # 1. Annual Rainfall Line Chart (Mean Station Total vs Cumulative Network Total toggle)
    st.subheader("Annual Rainfall Time Series")
    metric_mode = st.radio(
        "Display Annual Metric",
        options=["Mean Station Total (mm)", "Cumulative Network Total Across Selected Stations (mm)"],
        horizontal=True,
    )
    y_col = (
        "mean_station_total_mm"
        if metric_mode.startswith("Mean")
        else "cumulative_network_total_mm"
    )

    fig_ann = px.line(
        annual_agg,
        x="year",
        y=y_col,
        markers=True,
        labels={"year": "Year", y_col: metric_mode},
        color_discrete_sequence=[PRIMARY_BLUE],
    )
    fig_ann.update_traces(line=dict(width=3), marker=dict(size=8))
    fig_ann.update_layout(xaxis=dict(dtick=1), height=360, margin=dict(t=20, b=20))
    st.plotly_chart(fig_ann, width="stretch")

    # 2. Monthly & Seasonal Charts
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Monthly Rainfall (Average vs Total)")
        monthly_agg = (
            filtered_long.groupby(["month_num", "month"], as_index=False)
            .agg(
                mean_mm=("rainfall_mm", "mean"),
                total_mm=("rainfall_mm", "sum"),
                max_mm=("rainfall_mm", "max"),
            )
            .sort_values("month_num")
        )
        m_metric = st.selectbox(
            "Monthly Metric",
            options=["Mean per Station-Year (mm)", "Cumulative Total Across Selection (mm)"],
            key="hist_monthly_metric",
        )
        m_y = "mean_mm" if m_metric.startswith("Mean") else "total_mm"
        fig_m = px.bar(
            monthly_agg,
            x="month",
            y=m_y,
            text=monthly_agg[m_y].round(1),
            labels={"month": "Month", m_y: m_metric},
            color_discrete_sequence=[ACCENT_BLUE],
        )
        fig_m.update_traces(textposition="outside")
        fig_m.update_layout(xaxis_tickangle=-35, height=380, margin=dict(t=20, b=20))
        st.plotly_chart(fig_m, width="stretch")

    with c_right:
        st.subheader("Seasonal Rainfall Comparison")
        sy_season = (
            filtered_long.groupby(["year", "station", "season"], as_index=False)
            .agg(seasonal_total_mm=("rainfall_mm", "sum"))
        )
        season_agg = (
            sy_season.groupby("season", as_index=False)
            .agg(
                mean_seasonal_total_mm=("seasonal_total_mm", "mean"),
                cumulative_seasonal_total_mm=("seasonal_total_mm", "sum"),
            )
        )
        season_agg["season"] = pd.Categorical(
            season_agg["season"], categories=SEASON_ORDER, ordered=True
        )
        season_agg = season_agg.sort_values("season")
        s_metric = st.selectbox(
            "Seasonal Metric",
            options=["Mean Seasonal Total per Station-Year (mm)", "Cumulative Seasonal Total (mm)"],
            key="hist_seasonal_metric",
        )
        s_y = "mean_seasonal_total_mm" if s_metric.startswith("Mean") else "cumulative_seasonal_total_mm"
        fig_s = px.bar(
            season_agg,
            x="season",
            y=s_y,
            text=season_agg[s_y].round(1),
            labels={"season": "Season", s_y: s_metric},
            color="season",
            color_discrete_sequence=["#60A5FA", "#38BDF8", PRIMARY_BLUE, "#1D4ED8"],
        )
        fig_s.update_traces(textposition="outside")
        fig_s.update_layout(showlegend=False, height=380, margin=dict(t=20, b=20))
        st.plotly_chart(fig_s, width="stretch")

    # 3. Rainfall Heatmap (Year x Month)
    st.subheader("Monthly Rainfall Heatmap (Year × Month Mean)")
    heatmap_pivot = (
        filtered_long.groupby(["year", "month"], as_index=False)
        .agg(mean_mm=("rainfall_mm", "mean"))
        .pivot(index="year", columns="month", values="mean_mm")
    )
    ordered_cols = [m for m in MONTH_NAMES if m in heatmap_pivot.columns]
    heatmap_pivot = heatmap_pivot[ordered_cols].sort_index()
    fig_heat = px.imshow(
        heatmap_pivot,
        labels=dict(x="Month", y="Year", color="Mean Rainfall (mm)"),
        color_continuous_scale="Blues",
        aspect="auto",
        text_auto=".0f",
    )
    fig_heat.update_layout(height=420, margin=dict(t=20, b=20))
    st.plotly_chart(fig_heat, width="stretch")

    # 4. Station Comparison + Annual Anomalies
    c_st, c_anom = st.columns(2)
    with c_st:
        st.subheader("Station Comparison (Mean vs Total)")
        st_agg = (
            station_year_totals.groupby("station", as_index=False)
            .agg(
                mean_period_mm=("station_period_total_mm", "mean"),
                total_period_mm=("station_period_total_mm", "sum"),
                max_period_mm=("station_period_total_mm", "max"),
                min_period_mm=("station_period_total_mm", "min"),
                years=("year", "nunique"),
            )
            .sort_values("mean_period_mm", ascending=False)
        )
        fig_st = px.bar(
            st_agg,
            x="station",
            y="mean_period_mm",
            text=st_agg["mean_period_mm"].round(1),
            hover_data=["total_period_mm", "min_period_mm", "max_period_mm", "years"],
            labels={"station": "Station", "mean_period_mm": "Mean Period Total (mm)"},
            color="mean_period_mm",
            color_continuous_scale="Blues",
        )
        fig_st.update_traces(textposition="outside")
        fig_st.update_layout(
            coloraxis_showscale=False, xaxis_tickangle=-35, height=400, margin=dict(t=20, b=20)
        )
        st.plotly_chart(fig_st, width="stretch")

    with c_anom:
        st.subheader("Annual Rainfall Anomalies")
        anom_df = compute_annual_anomalies(annual_agg, value_col="mean_station_total_mm")
        fig_anom = px.bar(
            anom_df,
            x="year",
            y="anomaly_mm",
            color="anomaly_type",
            color_discrete_map={
                "Above Average (Wet)": PRIMARY_BLUE,
                "Below Average (Dry)": "#DC2626",
            },
            labels={"year": "Year", "anomaly_mm": "Anomaly from Period Mean (mm)", "anomaly_type": "Condition"},
        )
        fig_anom.add_hline(y=0, line_dash="dash", line_color="#475569")
        fig_anom.update_layout(xaxis=dict(dtick=1), height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig_anom, width="stretch")

    # Summary Tables
    with st.expander("View Detailed Statistical Tables", expanded=False):
        t1, t2 = st.tabs(["Annual Summary & Anomalies", "Station Summary"])
        with t1:
            st.dataframe(anom_df.round(2), width="stretch", hide_index=True)
        with t2:
            st.dataframe(st_agg.round(2), width="stretch", hide_index=True)
