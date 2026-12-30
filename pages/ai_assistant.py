"""AI Rainfall Assistant page grounded strictly in imported Lahore rainfall data."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from utils.interpolation_methods import (
    leave_one_out_cv,
    ordinary_kriging_predict,
    prepare_interpolation_points,
)
from utils.mapping import prepare_station_map_data
from utils.prediction_models import prepare_monthly_series, train_and_evaluate_models
from utils.rainfall_statistics import (
    analyze_series_trend,
    compute_annual_summary,
    compute_dashboard_summary,
    compute_monthly_distribution,
    compute_station_comparison,
    explain_trend_plain_english,
)

SAMPLE_QUESTIONS = [
    "What was the average rainfall in 2020?",
    "Which year had the highest rainfall?",
    "Which station recorded the maximum rainfall?",
    "Which month had the highest rainfall?",
    "Compare rainfall in 2015 and 2025.",
    "Is rainfall increasing or decreasing?",
    "Explain the IDW interpolation map.",
    "Explain the Kriging results.",
    "Explain future rainfall predictions.",
]


def answer_rainfall_question(
    question: str,
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> str:
    """Answer user questions using actual calculated statistics without inventing values."""
    if wide_df.empty or long_df.empty:
        return "No rainfall datasets are currently loaded. Please check **Data Management**."

    q = question.strip().lower()
    annual_df = compute_annual_summary(wide_df)
    monthly_df = compute_monthly_distribution(long_df)
    station_comp = compute_station_comparison(wide_df)
    summary = compute_dashboard_summary(wide_df, long_df)
    years_found = [int(y) for y in re.findall(r"\b(20\d{2}|19\d{2})\b", q)]

    # 1. Compare two years
    if len(years_found) >= 2 and ("compare" in q or "vs" in q or "between" in q or "and" in q):
        y1, y2 = years_found[0], years_found[1]
        r1 = annual_df[annual_df["year"] == y1]
        r2 = annual_df[annual_df["year"] == y2]
        if r1.empty or r2.empty:
            return f"Data is unavailable for one or both requested years ({y1}, {y2})."
        v1 = float(r1["mean_station_rainfall_mm"].iloc[0])
        v2 = float(r2["mean_station_rainfall_mm"].iloc[0])
        diff = v2 - v1
        pct = (diff / v1 * 100.0) if v1 > 0 else 0.0
        return (
            f"Comparing **{y1}** and **{y2}** (Lahore network mean annual rainfall per station):\n"
            f"- **{y1}:** {v1:.1f} mm ({int(r1['station_count'].iloc[0])} stations)\n"
            f"- **{y2}:** {v2:.1f} mm ({int(r2['station_count'].iloc[0])} stations)\n"
            f"- **Change ({y1} → {y2}):** {diff:+.1f} mm ({pct:+.1f}%)"
        )

    # 2. Specific year average
    if len(years_found) == 1 and ("average" in q or "mean" in q or "rainfall in" in q or "total" in q):
        yr = years_found[0]
        row = annual_df[annual_df["year"] == yr]
        if row.empty:
            return f"No rainfall records were found for the year **{yr}**."
        return (
            f"In **{yr}** across **{int(row['station_count'].iloc[0])} stations**:\n"
            f"- **Mean annual station rainfall:** {float(row['mean_station_rainfall_mm'].iloc[0]):.1f} mm\n"
            f"- **Station range:** {float(row['min_station_rainfall_mm'].iloc[0]):.1f} mm to "
            f"{float(row['max_station_rainfall_mm'].iloc[0]):.1f} mm"
        )

    # 3. Highest / lowest year
    if "year" in q and ("highest" in q or "wettest" in q or "maximum" in q or "most" in q):
        top = annual_df.loc[annual_df["mean_station_rainfall_mm"].idxmax()]
        return (
            f"The wettest year in the Lahore network mean was **{int(top['year'])}**, "
            f"averaging **{float(top['mean_station_rainfall_mm']):.1f} mm** across "
            f"{int(top['station_count'])} stations."
        )
    if "year" in q and ("lowest" in q or "driest" in q or "minimum" in q or "least" in q):
        low = annual_df.loc[annual_df["mean_station_rainfall_mm"].idxmin()]
        return (
            f"The driest year in the Lahore network mean was **{int(low['year'])}**, "
            f"averaging **{float(low['mean_station_rainfall_mm']):.1f} mm** across "
            f"{int(low['station_count'])} stations."
        )

    # 4. Station maximum / highest
    if "station" in q and ("maximum" in q or "highest" in q or "wettest" in q or "most" in q):
        top_st = station_comp.iloc[0]
        return (
            f"- **Highest single-year station total:** {summary['max_annual_rainfall_mm']:.1f} mm "
            f"recorded at **{summary['max_annual_context']}**.\n"
            f"- **Highest single-month observation:** {summary['max_monthly_rainfall_mm']:.1f} mm "
            f"recorded at **{summary['max_monthly_context']}**.\n"
            f"- **Highest multi-year mean annual rainfall:** **{top_st['station']}** "
            f"({float(top_st['mean_annual_mm']):.1f} mm/year over {int(top_st['years_count'])} years)."
        )

    # 5. Month highest
    if "month" in q and ("highest" in q or "wettest" in q or "maximum" in q or "most" in q):
        top_m = monthly_df.loc[monthly_df["mean_rainfall_mm"].idxmax()]
        return (
            f"- **Wettest month on average:** **{top_m['month']}** with a mean of "
            f"**{float(top_m['mean_rainfall_mm']):.1f} mm**.\n"
            f"- **Highest single-month observation:** **{summary['max_monthly_rainfall_mm']:.1f} mm** "
            f"({summary['max_monthly_context']})."
        )

    # 6. Trend question
    if any(k in q for k in ("trend", "increasing", "decreasing", "increase", "decrease")):
        res = analyze_series_trend(annual_df["year"].values, annual_df["mean_station_rainfall_mm"].values)
        return explain_trend_plain_english(res, "Lahore Network Mean Annual Rainfall")

    # 7. IDW explanation
    if "idw" in q:
        mapped_df, _, _ = prepare_station_map_data(wide_df, long_df, stations_df)
        x, y, z, _ = prepare_interpolation_points(mapped_df)
        if len(z) < 4:
            return "At least 4 mapped stations are required to run IDW cross-validation."
        cv = leave_one_out_cv(x, y, z, "IDW", power=2.0)
        return (
            "**IDW (Inverse Distance Weighting)** estimates rainfall at unmeasured locations by taking a "
            "weighted average of nearby stations in **UTM Zone 43N (EPSG:32643)** meters, where closer stations "
            "receive higher weight (`1 / distance^p`).\n\n"
            f"On the current {len(z)} mapped stations (mean annual rainfall), Leave-One-Out Cross-Validation "
            f"gives **RMSE = {cv['rmse']:.2f} mm** and **MAE = {cv['mae']:.2f} mm**."
        )

    # 8. Kriging explanation
    if "kriging" in q:
        mapped_df, _, _ = prepare_station_map_data(wide_df, long_df, stations_df)
        x, y, z, _ = prepare_interpolation_points(mapped_df)
        if len(z) < 4:
            return "At least 4 mapped stations are required to fit Ordinary Kriging."
        _, _, vp = ordinary_kriging_predict(x, y, z, x[:1], y[:1], variogram_model="spherical")
        cv = leave_one_out_cv(x, y, z, "Ordinary Kriging", variogram_model="spherical")
        return (
            "**Ordinary Kriging** is a geostatistical method that models spatial correlation using a "
            "semivariogram (here Spherical) in **EPSG:32643** meters. Unlike IDW, it also outputs a "
            "**Kriging variance map** showing lower uncertainty near stations and higher uncertainty in data gaps.\n\n"
            f"- **Fitted Spherical Variogram:** Nugget = {vp['nugget']:.1f}, Sill = {vp['sill']:.1f}, "
            f"Range = {vp['range_m'] / 1000:.2f} km\n"
            f"- **LOOCV Accuracy:** RMSE = {cv['rmse']:.2f} mm, MAE = {cv['mae']:.2f} mm"
        )

    # 9. Predictions explanation
    if any(k in q for k in ("predict", "prediction", "forecast", "future", "model")):
        monthly_series, diag = prepare_monthly_series(long_df, "All Stations (Lahore Network Mean)")
        res = train_and_evaluate_models(monthly_series, train_ratio=0.8, forecast_horizon_months=12)
        if not res["ok"]:
            return res["error"]
        best = res["metrics_df"].iloc[0]
        lines = [
            f"The AI Prediction module evaluates **Random Forest**, **Gradient Boosting**, and a "
            f"**Seasonal Climatology Baseline** chronologically (80% train / 20% test across {diag['valid_months']} months):",
        ]
        for _, r in res["metrics_df"].iterrows():
            lines.append(f"- **{r['Model']}:** RMSE = {r['RMSE']:.2f} mm, MAE = {r['MAE']:.2f} mm, R² = {r['R2']:.3f}")
        lines.append(
            f"\nCurrently, **{best['Model']}** has the lowest test RMSE. Future values are statistical "
            "model estimates from historical monthly patterns, **not guaranteed weather forecasts**."
        )
        return "\n".join(lines)

    # 10. Specific station lookup
    for st_name in sorted(wide_df["station"].unique().tolist()):
        if st_name.lower() in q:
            sub = station_comp[station_comp["station"] == st_name].iloc[0]
            return (
                f"**{st_name}** ({int(sub['years_count'])} years recorded):\n"
                f"- **Mean annual rainfall:** {float(sub['mean_annual_mm']):.1f} mm\n"
                f"- **Max annual rainfall:** {float(sub['max_annual_mm']):.1f} mm\n"
                f"- **Min annual rainfall:** {float(sub['min_annual_mm']):.1f} mm"
            )

    # Fallback summary
    return (
        f"I currently have **{summary['study_start']}–{summary['study_end']}** rainfall data for "
        f"**{summary['num_stations']} Lahore stations** (mean annual rainfall: **{summary['avg_annual_rainfall_mm']:.1f} mm**). "
        "Try asking about a specific year, station, month, year-to-year comparison, trend test, IDW, Kriging, or predictions."
    )


def render_ai_assistant(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> None:
    """Render the data-grounded Rainfall AI Assistant chat interface."""
    st.header("Rainfall AI Assistant")
    st.caption(
        "Ask questions about your 2015–2025 Lahore rainfall datasets, trends, interpolation maps, "
        "and prediction models. All answers are computed directly from your imported records."
    )

    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am the **Rainfall AI Assistant**. Ask me about annual/monthly rainfall, "
                    "station comparisons, Mann-Kendall trends, IDW/Kriging interpolation, or ML predictions."
                ),
            }
        ]

    st.markdown("**Quick Example Questions:**")
    cols = st.columns(3)
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if cols[idx % 3].button(sample_q, key=f"sample_q_{idx}", width="stretch"):
            st.session_state["assistant_messages"].append({"role": "user", "content": sample_q})
            reply = answer_rainfall_question(sample_q, wide_df, long_df, stations_df)
            st.session_state["assistant_messages"].append({"role": "assistant", "content": reply})

    st.markdown("---")
    for msg in st.session_state["assistant_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a question about Lahore rainfall (2015–2025)...")
    if user_prompt:
        st.session_state["assistant_messages"].append({"role": "user", "content": user_prompt})
        reply = answer_rainfall_question(user_prompt, wide_df, long_df, stations_df)
        st.session_state["assistant_messages"].append({"role": "assistant", "content": reply})
        st.rerun()
