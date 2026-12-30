"""Rainfall Trend Analysis page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.rainfall_statistics import (
    analyze_series_trend,
    compute_annual_anomalies,
    compute_annual_summary,
    compute_monthly_trends,
    compute_seasonal_trends,
    compute_station_trends,
    explain_trend_plain_english,
)

PRIMARY_BLUE = "#1E40AF"


def render_trend_analysis(wide_df: pd.DataFrame, long_df: pd.DataFrame) -> None:
    """Render Linear Regression, Mann-Kendall, Sen's Slope, and Anomaly Detection."""
    st.header("Rainfall Trend Analysis")
    st.caption(
        "Statistical trend evaluation using Ordinary Least Squares Linear Regression, "
        "non-parametric Mann-Kendall test, and Sen's slope estimator (alpha = 0.05)."
    )

    if wide_df.empty or long_df.empty:
        st.warning("No rainfall records available. Check **Data Management** to verify your data folder.")
        return

    all_stations = ["All Stations (Lahore Network Mean)"] + sorted(wide_df["station"].unique().tolist())
    selected_target = st.selectbox("Select Series for Annual Trend Analysis", options=all_stations)

    if selected_target.startswith("All Stations"):
        annual_df = compute_annual_summary(wide_df)
        series_df = annual_df.rename(columns={"mean_station_rainfall_mm": "rainfall_mm"})
        series_label = "Lahore Network Mean Annual Rainfall"
    else:
        st_sub = wide_df[wide_df["station"] == selected_target].dropna(subset=["computed_total"])
        series_df = (
            st_sub[["year", "computed_total"]]
            .rename(columns={"computed_total": "rainfall_mm"})
            .sort_values("year")
            .reset_index(drop=True)
        )
        series_label = f"{selected_target} Annual Rainfall"

    if len(series_df) < 3:
        st.warning(f"At least 3 years of data are required for trend analysis of {series_label}.")
        return

    res = analyze_series_trend(series_df["year"].values, series_df["rainfall_mm"].values, alpha=0.05)

    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sen's Slope", f"{res['sen_slope']:+.2f} mm/yr", "Non-parametric median slope")
    c2.metric(
        "Linear Regression Slope",
        f"{res['lr_slope']:+.2f} mm/yr",
        f"R² = {res['lr_r2']:.3f} | p = {res['lr_p_value']:.4f}",
    )
    c3.metric(
        "Mann-Kendall Z",
        f"{res['mk_z']:+.3f}",
        f"p = {res['mk_p_value']:.4f}",
    )
    c4.metric(
        "Trend Verdict (alpha = 0.05)",
        res["mk_trend"],
        "Statistically Significant" if res["mk_significant"] else "Not Statistically Significant",
    )

    # Plain-English Interpretation
    explanation = explain_trend_plain_english(res, series_label)
    if res["mk_significant"]:
        st.success(explanation)
    else:
        st.info(explanation)

    # Trend Plot: Observed + Linear Regression + Sen's Slope
    st.subheader(f"Observed Annual Series & Fitted Trend Lines — {series_label}")
    years = series_df["year"].values
    lr_line = res["lr_slope"] * years + res["lr_intercept"]
    sen_line = res["sen_slope"] * years + res["sen_intercept"]

    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=years,
            y=series_df["rainfall_mm"],
            mode="lines+markers",
            name="Observed Rainfall",
            line=dict(color=PRIMARY_BLUE, width=3),
            marker=dict(size=8),
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=years,
            y=lr_line,
            mode="lines",
            name=f"Linear Regression ({res['lr_slope']:+.2f} mm/yr, p={res['lr_p_value']:.3f})",
            line=dict(color="#DC2626", width=2, dash="dash"),
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=years,
            y=sen_line,
            mode="lines",
            name=f"Sen's Slope ({res['sen_slope']:+.2f} mm/yr)",
            line=dict(color="#059669", width=2, dash="dot"),
        )
    )
    fig_trend.update_layout(
        xaxis_title="Year",
        yaxis_title="Annual Rainfall (mm)",
        xaxis=dict(dtick=1),
        height=400,
        margin=dict(t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_trend, width="stretch")

    st.markdown("---")

    # Anomaly Detection
    st.subheader("Rainfall Anomaly Detection (Standardized Z-Score)")
    anom_df = compute_annual_anomalies(series_df, value_col="rainfall_mm")
    col_a1, col_a2 = st.columns([2, 1])
    with col_a1:
        fig_z = px.bar(
            anom_df,
            x="year",
            y="z_score",
            color="anomaly_type",
            color_discrete_map={
                "Above Average (Wet)": PRIMARY_BLUE,
                "Below Average (Dry)": "#DC2626",
            },
            labels={"year": "Year", "z_score": "Standardized Anomaly (Z-Score)", "anomaly_type": "Condition"},
        )
        fig_z.add_hline(y=0, line_color="#475569")
        fig_z.add_hline(y=1.5, line_dash="dot", line_color="#1D4ED8", annotation_text="Wet Anomaly (+1.5σ)")
        fig_z.add_hline(y=-1.5, line_dash="dot", line_color="#DC2626", annotation_text="Dry Anomaly (-1.5σ)")
        fig_z.update_layout(xaxis=dict(dtick=1), height=360, margin=dict(t=20, b=20))
        st.plotly_chart(fig_z, width="stretch")

    with col_a2:
        wettest = anom_df.loc[anom_df["rainfall_mm"].idxmax()]
        driest = anom_df.loc[anom_df["rainfall_mm"].idxmin()]
        st.markdown("**Anomaly Highlights**")
        st.write(f"- **Period Baseline Mean:** {anom_df['baseline_mean_mm'].iloc[0]:.1f} mm")
        st.write(
            f"- **Wettest Year:** {int(wettest['year'])} ({wettest['rainfall_mm']:.1f} mm, "
            f"{wettest['anomaly_pct']:+.1f}%)"
        )
        st.write(
            f"- **Driest Year:** {int(driest['year'])} ({driest['rainfall_mm']:.1f} mm, "
            f"{driest['anomaly_pct']:+.1f}%)"
        )
        extreme_rows = anom_df[anom_df["z_score"].abs() >= 1.5]
        if extreme_rows.empty:
            st.caption("No extreme years exceeding ±1.5 standard deviations.")
        else:
            for _, r in extreme_rows.iterrows():
                st.caption(f"Extreme year: {int(r['year'])} (Z = {r['z_score']:+.2f})")

    st.markdown("---")

    # Monthly & Seasonal Trends
    t_month, t_season, t_station = st.tabs(
        ["Monthly Trend Analysis", "Seasonal Trend Analysis", "Station-Wise Trends"]
    )

    with t_month:
        m_trends = compute_monthly_trends(long_df)
        if not m_trends.empty:
            fig_mt = px.bar(
                m_trends,
                x="month",
                y="sen_slope_mm_yr",
                color="trend_status",
                color_discrete_map={
                    "Increasing": "#059669",
                    "Decreasing": "#DC2626",
                    "No Significant Trend": "#60A5FA",
                },
                labels={
                    "month": "Month",
                    "sen_slope_mm_yr": "Sen's Slope (mm/year)",
                    "trend_status": "Mann-Kendall (alpha=0.05)",
                },
            )
            fig_mt.add_hline(y=0, line_dash="dash", line_color="#475569")
            fig_mt.update_layout(xaxis_tickangle=-35, height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_mt, width="stretch")
            st.dataframe(m_trends, width="stretch", hide_index=True)

    with t_season:
        s_trends = compute_seasonal_trends(long_df)
        if not s_trends.empty:
            fig_st = px.bar(
                s_trends,
                x="season",
                y="sen_slope_mm_yr",
                color="trend_status",
                color_discrete_map={
                    "Increasing": "#059669",
                    "Decreasing": "#DC2626",
                    "No Significant Trend": "#60A5FA",
                },
                labels={
                    "season": "Season",
                    "sen_slope_mm_yr": "Sen's Slope (mm/year)",
                    "trend_status": "Mann-Kendall (alpha=0.05)",
                },
            )
            fig_st.add_hline(y=0, line_dash="dash", line_color="#475569")
            fig_st.update_layout(height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_st, width="stretch")
            st.dataframe(s_trends, width="stretch", hide_index=True)

    with t_station:
        st_trends = compute_station_trends(wide_df)
        if not st_trends.empty:
            fig_stt = px.bar(
                st_trends,
                x="station",
                y="sen_slope_mm_yr",
                color="trend_status",
                color_discrete_map={
                    "Increasing": "#059669",
                    "Decreasing": "#DC2626",
                    "No Significant Trend": "#60A5FA",
                },
                labels={
                    "station": "Station",
                    "sen_slope_mm_yr": "Sen's Slope (mm/year)",
                    "trend_status": "Mann-Kendall (alpha=0.05)",
                },
            )
            fig_stt.add_hline(y=0, line_dash="dash", line_color="#475569")
            fig_stt.update_layout(xaxis_tickangle=-35, height=380, margin=dict(t=20, b=20))
            st.plotly_chart(fig_stt, width="stretch")
            st.dataframe(st_trends, width="stretch", hide_index=True)
