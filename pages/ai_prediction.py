"""AI Rainfall Prediction page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.prediction_models import prepare_monthly_series, train_and_evaluate_models

PRIMARY_BLUE = "#1E40AF"


def render_ai_prediction(wide_df: pd.DataFrame, long_df: pd.DataFrame) -> None:
    """Render chronological ML forecasting (Random Forest, Gradient Boosting, Baseline)."""
    st.header("AI Rainfall Prediction")
    st.caption(
        "Chronological monthly rainfall modeling using Random Forest Regression, "
        "Gradient Boosting Regression, and a Seasonal Climatology Baseline. "
        "Outputs are statistical model estimates, not guaranteed weather forecasts."
    )

    if wide_df.empty or long_df.empty:
        st.warning("No rainfall records available. Check **Data Management** to verify your data folder.")
        return

    target_options = ["All Stations (Lahore Network Mean)"] + sorted(wide_df["station"].unique().tolist())

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_target = st.selectbox("Target Rainfall Series", options=target_options)
    with c2:
        train_pct = st.slider("Chronological Train Split (%)", min_value=65, max_value=85, value=80, step=5)
    with c3:
        horizon = st.slider("Future Estimate Horizon (Months)", min_value=6, max_value=24, value=12, step=6)

    monthly_df, diag = prepare_monthly_series(long_df, target_name=selected_target)

    # Data sufficiency & continuity check
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Valid Monthly Observations", f"{diag['valid_months']}")
    d2.metric("Missing Months", f"{diag['missing_months']}")
    d3.metric("Series Continuity", f"{diag['continuity_pct']:.1f}%")
    d4.metric(
        "Data Readiness",
        "Suitable" if diag["sufficient"] else "Limited",
    )

    if not diag["sufficient"]:
        st.warning(
            f"Only **{diag['valid_months']}** valid monthly observations are available for "
            f"**{selected_target}**. Complex machine-learning forecasting is unreliable with short "
            "or sparse series (e.g., ~11 annual points or <36 monthly points). Interpret any estimates cautiously."
        )

    result = train_and_evaluate_models(
        monthly_df,
        train_ratio=train_pct / 100.0,
        forecast_horizon_months=horizon,
    )
    if not result["ok"]:
        st.error(result["error"])
        return

    metrics_df = result["metrics_df"]
    test_results = result["test_results"]
    future_df = result["future_df"]
    train_df = result["train_df"]

    st.warning(
        "**Scientific Disclaimer:** All future values shown below are **model predictions** derived "
        "strictly from historical 2015–2025 monthly patterns (no atmospheric or synoptic weather inputs) "
        "and are **not guaranteed weather forecasts**."
    )

    # Model Evaluation Metrics
    st.subheader("Chronological Test-Set Evaluation")
    st.caption(
        f"Training period: **{train_df['date'].min().strftime('%Y-%m')}** to "
        f"**{train_df['date'].max().strftime('%Y-%m')}** ({len(train_df)} months) | "
        f"Test period: **{test_results['date'].min().strftime('%Y-%m')}** to "
        f"**{test_results['date'].max().strftime('%Y-%m')}** ({len(test_results)} months)"
    )

    col_m1, col_m2 = st.columns([1.1, 1])
    with col_m1:
        st.dataframe(metrics_df.round(3), width="stretch", hide_index=True)
    with col_m2:
        fig_comp = px.bar(
            metrics_df,
            x="Model",
            y=["RMSE", "MAE"],
            barmode="group",
            title="Test-Set Error Comparison (mm)",
            color_discrete_sequence=[PRIMARY_BLUE, "#60A5FA"],
        )
        fig_comp.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig_comp, width="stretch")

    # Actual vs Predicted + Future Estimates Plot
    st.subheader("Actual vs. Predicted Monthly Rainfall & Future Model Estimates")
    fig_pred = go.Figure()
    fig_pred.add_trace(
        go.Scatter(
            x=train_df["date"],
            y=train_df["rainfall_mm"],
            mode="lines",
            name="Historical Train (Actual)",
            line=dict(color="#94A3B8", width=1.8),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=test_results["date"],
            y=test_results["Actual"],
            mode="lines+markers",
            name="Test Actual",
            line=dict(color="#0F172A", width=2.5),
            marker=dict(size=6),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=test_results["date"],
            y=test_results["Random Forest"],
            mode="lines",
            name="Test: Random Forest",
            line=dict(color=PRIMARY_BLUE, width=2, dash="dash"),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=test_results["date"],
            y=test_results["Gradient Boosting"],
            mode="lines",
            name="Test: Gradient Boosting",
            line=dict(color="#059669", width=2, dash="dot"),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=future_df["date"],
            y=future_df["Random Forest"],
            mode="lines+markers",
            name="Future Estimate: Random Forest",
            line=dict(color="#2563EB", width=2.5),
            marker=dict(size=5),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=future_df["date"],
            y=future_df["Gradient Boosting"],
            mode="lines+markers",
            name="Future Estimate: Gradient Boosting",
            line=dict(color="#10B981", width=2.5),
            marker=dict(size=5),
        )
    )
    fig_pred.update_layout(
        xaxis_title="Date",
        yaxis_title="Monthly Rainfall (mm)",
        height=440,
        margin=dict(t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pred, width="stretch")

    # Future Estimates Table & Feature Importance
    t1, t2 = st.tabs(["Future Model Estimates Table", "Random Forest Feature Importance"])
    with t1:
        disp_future = future_df.copy()
        disp_future["date"] = disp_future["date"].dt.strftime("%Y-%m")
        st.dataframe(disp_future.round(1), width="stretch", hide_index=True)
        st.download_button(
            "Download Future Model Estimates (CSV)",
            data=disp_future.to_csv(index=False).encode("utf-8"),
            file_name="lahore_rainfall_model_estimates.csv",
            mime="text/csv",
        )
    with t2:
        fig_imp = px.bar(
            result["feature_importance"],
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=[PRIMARY_BLUE],
        )
        fig_imp.update_layout(height=320, margin=dict(t=20, b=20), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_imp, width="stretch")
