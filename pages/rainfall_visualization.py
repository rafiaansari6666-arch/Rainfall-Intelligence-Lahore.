"""Rainfall Visualization page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import MONTH_NAMES, SEASON_ORDER

PRIMARY_BLUE = "#1E40AF"


def render_rainfall_visualization(wide_df: pd.DataFrame, long_df: pd.DataFrame) -> None:
    """Render interactive multi-year heatmaps, boxplots, and seasonal distributions."""
    st.header("Rainfall Visualization")
    st.caption(
        "Interactive visual exploration of multi-year station patterns, monthly distributions, "
        "and seasonal contributions across Lahore."
    )

    if wide_df.empty or long_df.empty:
        st.warning("No rainfall records available. Check **Data Management** to verify your data folder.")
        return

    # 1. Station x Year Heatmap
    st.subheader("Station × Year Annual Rainfall Matrix (mm)")
    st_yr_pivot = wide_df.pivot_table(
        index="station", columns="year", values="computed_total", aggfunc="mean"
    )
    fig_matrix = px.imshow(
        st_yr_pivot,
        labels=dict(x="Year", y="Station", color="Annual Total (mm)"),
        color_continuous_scale="Blues",
        aspect="auto",
        text_auto=".0f",
    )
    fig_matrix.update_layout(height=520, margin=dict(t=20, b=20))
    st.plotly_chart(fig_matrix, width="stretch")

    # 2. Monthly Boxplot + Seasonal Stacked Bar
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Monthly Rainfall Distribution (Boxplot)")
        valid_long = long_df.dropna(subset=["rainfall_mm"]).copy()
        valid_long["month"] = pd.Categorical(valid_long["month"], categories=MONTH_NAMES, ordered=True)
        fig_box = px.box(
            valid_long.sort_values("month"),
            x="month",
            y="rainfall_mm",
            labels={"month": "Month", "rainfall_mm": "Monthly Rainfall (mm)"},
            color_discrete_sequence=[PRIMARY_BLUE],
        )
        fig_box.update_layout(xaxis_tickangle=-35, height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig_box, width="stretch")

    with col2:
        st.subheader("Annual Rainfall by Season (Mean Station-Year)")
        sy_season = (
            long_df.groupby(["year", "station", "season"], as_index=False)
            .agg(seasonal_total_mm=("rainfall_mm", "sum"))
        )
        yr_season_mean = (
            sy_season.groupby(["year", "season"], as_index=False)
            .agg(mean_seasonal_mm=("seasonal_total_mm", "mean"))
        )
        yr_season_mean["season"] = pd.Categorical(
            yr_season_mean["season"], categories=SEASON_ORDER, ordered=True
        )
        fig_stack = px.bar(
            yr_season_mean.sort_values(["year", "season"]),
            x="year",
            y="mean_seasonal_mm",
            color="season",
            labels={
                "year": "Year",
                "mean_seasonal_mm": "Mean Seasonal Rainfall (mm)",
                "season": "Season",
            },
            color_discrete_map={
                "Winter": "#93C5FD",
                "Pre-Monsoon": "#38BDF8",
                "Monsoon": "#1E40AF",
                "Post-Monsoon": "#60A5FA",
            },
        )
        fig_stack.update_layout(xaxis=dict(dtick=1), height=400, margin=dict(t=20, b=20))
        st.plotly_chart(fig_stack, width="stretch")

    # 3. Station Mean vs Variability (CV %)
    st.subheader("Station Mean Annual Rainfall vs. Inter-Annual Variability (CV %)")
    st_var = (
        wide_df.groupby("station", as_index=False)
        .agg(
            mean_annual_mm=("computed_total", "mean"),
            std_annual_mm=("computed_total", "std"),
            years=("year", "nunique"),
        )
    )
    st_var["cv_pct"] = (st_var["std_annual_mm"] / st_var["mean_annual_mm"]) * 100.0
    st_var = st_var.dropna(subset=["cv_pct"])
    if not st_var.empty:
        fig_scatter = px.scatter(
            st_var,
            x="mean_annual_mm",
            y="cv_pct",
            size="years",
            text="station",
            labels={
                "mean_annual_mm": "Mean Annual Rainfall (mm)",
                "cv_pct": "Coefficient of Variation (%)",
                "years": "Years Recorded",
            },
            color_discrete_sequence=[PRIMARY_BLUE],
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=420, margin=dict(t=20, b=20))
        st.plotly_chart(fig_scatter, width="stretch")
