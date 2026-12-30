"""Main Streamlit application for Rainfall Intelligence – Lahore."""

from __future__ import annotations

import streamlit as st

import config
from pages.ai_assistant import render_ai_assistant
from pages.ai_prediction import render_ai_prediction
from pages.dashboard import render_dashboard
from pages.data_management import render_data_management
from pages.gis_mapping import render_gis_mapping
from pages.historical_analysis import render_historical_analysis
from pages.interpolation import render_interpolation
from pages.rainfall_visualization import render_rainfall_visualization
from pages.reports import render_reports
from pages.settings import render_settings
from pages.trend_analysis import render_trend_analysis
from utils.data_processing import combine_rainfall_datasets
from utils.data_reader import read_all_rainfall_files
from utils.validation import validate_rainfall_data

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean blue-and-white scientific dashboard styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .hero-banner {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.15);
        }
        .hero-banner h2 {
            margin: 0 0 0.35rem 0;
            font-size: 1.6rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.98rem;
            color: #DBEAFE;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .app-brand {
            padding: 0.25rem 0 0.75rem 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.75rem;
        }
        .app-brand h1 {
            font-size: 1.15rem;
            font-weight: 700;
            color: #1E3A8A;
            margin: 0;
        }
        .app-brand p {
            font-size: 0.78rem;
            color: #475569;
            margin: 0.2rem 0 0 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Reading rainfall datasets from local folder...")
def load_all_data(data_folder: str):
    """Load, combine, and validate all rainfall files from data_folder."""
    datasets, file_reports = read_all_rainfall_files(data_folder)
    wide_df, long_df, stations_df = combine_rainfall_datasets(datasets)
    quality_report = validate_rainfall_data(wide_df, long_df, stations_df, file_reports)
    return wide_df, long_df, stations_df, file_reports, quality_report


def refresh_data() -> None:
    """Clear cached datasets and rerun the app to detect updated files."""
    load_all_data.clear()
    st.rerun()


NAVIGATION_PAGES = [
    "Dashboard",
    "Data Management",
    "Historical Rainfall Analysis",
    "Rainfall Trend Analysis",
    "Rainfall Visualization",
    "GIS Rainfall Mapping",
    "Spatial Interpolation",
    "AI Rainfall Prediction",
    "AI Rainfall Assistant",
    "Research Reports",
    "Settings",
]


def main() -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="app-brand">
                <h1>{config.APP_TITLE}</h1>
                <p>{config.APP_SUBTITLE}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation", NAVIGATION_PAGES, label_visibility="collapsed", key="nav_page"
        )

        st.markdown("---")
        if st.button("Refresh Rainfall Data", width="stretch"):
            refresh_data()

    wide_df, long_df, stations_df, file_reports, quality_report = load_all_data(config.DATA_FOLDER)

    with st.sidebar:
        if not wide_df.empty:
            st.caption(
                f"Loaded: **{quality_report['files_loaded']}** files | "
                f"**{wide_df['station'].nunique()}** stations | "
                f"**{int(wide_df['year'].min())}–{int(wide_df['year'].max())}**"
            )
        else:
            st.caption("No rainfall records loaded.")

    if selected_page == "Dashboard":
        render_dashboard(wide_df, long_df, stations_df, quality_report)
    elif selected_page == "Data Management":
        render_data_management(
            wide_df, long_df, stations_df, file_reports, quality_report, refresh_data
        )
    elif selected_page == "Historical Rainfall Analysis":
        render_historical_analysis(wide_df, long_df)
    elif selected_page == "Rainfall Trend Analysis":
        render_trend_analysis(wide_df, long_df)
    elif selected_page == "Rainfall Visualization":
        render_rainfall_visualization(wide_df, long_df)
    elif selected_page == "GIS Rainfall Mapping":
        render_gis_mapping(wide_df, long_df, stations_df)
    elif selected_page == "Spatial Interpolation":
        render_interpolation(wide_df, long_df, stations_df)
    elif selected_page == "AI Rainfall Prediction":
        render_ai_prediction(wide_df, long_df)
    elif selected_page == "AI Rainfall Assistant":
        render_ai_assistant(wide_df, long_df, stations_df)
    elif selected_page == "Research Reports":
        render_reports(wide_df, long_df, stations_df, quality_report)
    elif selected_page == "Settings":
        render_settings(stations_df, refresh_data)
        st.info("To change the data folder path, update `DATA_FOLDER` in `config.py`.")


if __name__ == "__main__":
    main()
