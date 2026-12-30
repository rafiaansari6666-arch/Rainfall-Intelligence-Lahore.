"""Research Reports page for generating downloadable PDF reports."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.report_generator import generate_pdf_report


def render_reports(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    quality_report: dict[str, Any],
) -> None:
    """Render the automated PDF Research Report generator."""
    st.header("Research Reports")
    st.caption(
        "Generate a downloadable PDF research report summarizing data quality, historical statistics, "
        "Mann-Kendall & Sen's slope trends, spatial interpolation (IDW & Kriging), and AI model evaluation."
    )

    if wide_df.empty or long_df.empty:
        st.warning("No rainfall records available. Check **Data Management** to verify your data folder.")
        return

    st.markdown(
        """
        **Included Report Sections:**
        1. Study Period, Station Coverage & Data-Quality Summary
        2. Historical Rainfall Analysis (with Annual & Monthly Charts)
        3. Rainfall Trend Analysis (Sen's Slope, Mann-Kendall, Linear Regression)
        4. Spatial Interpolation Maps & LOOCV Comparison (EPSG:32643)
        5. AI Rainfall Prediction & Chronological Model Evaluation
        6. Data-Derived Research Findings
        """
    )

    if st.button("Generate PDF Research Report", type="primary"):
        with st.spinner("Building PDF research report with charts and interpolation maps..."):
            pdf_bytes = generate_pdf_report(wide_df, long_df, stations_df, quality_report)
            st.session_state["generated_pdf_bytes"] = pdf_bytes
        st.success(f"PDF report generated successfully ({len(pdf_bytes):,} bytes).")

    if "generated_pdf_bytes" in st.session_state:
        st.download_button(
            label="Download Research Report (PDF)",
            data=st.session_state["generated_pdf_bytes"],
            file_name="Rainfall_Intelligence_Lahore_Report.pdf",
            mime="application/pdf",
            type="primary",
        )
