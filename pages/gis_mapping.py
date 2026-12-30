"""Interactive GIS Rainfall Mapping page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

from config import MONTH_NAMES
from utils.mapping import (
    build_folium_station_map,
    build_google_maps_html,
    get_google_maps_api_key,
    prepare_station_map_data,
)


def render_gis_mapping(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> None:
    """Render the interactive GIS station map using actual station coordinates."""
    st.header("GIS Rainfall Mapping")
    st.caption(
        "Interactive station map centered on Lahore (31.5204° N, 74.3587° E) using actual station "
        "coordinates without administrative boundary clipping."
    )

    if wide_df.empty or long_df.empty or stations_df.empty:
        st.warning("No rainfall datasets loaded. Open **Data Management** to verify your data folder.")
        return

    # Filter Controls
    years_available = sorted(wide_df["year"].unique().tolist())
    year_options: list[Any] = ["All Years (Mean)"] + years_available
    month_options = ["All Months (Annual)"] + MONTH_NAMES

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_year = st.selectbox("Year Filter", options=year_options, index=0)
    with c2:
        selected_month = st.selectbox("Month Filter", options=month_options, index=0)

    mapped_df, unmapped_df, metric_label = prepare_station_map_data(
        wide_df, long_df, stations_df, selected_year=selected_year, selected_month=selected_month
    )

    if mapped_df.empty:
        st.error(
            "Station mapping is unavailable because no stations have valid latitude and longitude coordinates."
        )
        return

    station_options = ["All Stations"] + sorted(mapped_df["station"].tolist())
    with c3:
        focus_station = st.selectbox("Focus Station", options=station_options, index=0)

    # Optional Google Maps provider toggle (Folium/OpenStreetMap is default)
    gmaps_key = get_google_maps_api_key()
    map_provider = "Folium / OpenStreetMap (Default)"
    if gmaps_key:
        map_provider = st.radio(
            "Map Provider",
            options=["Folium / OpenStreetMap (Default)", "Google Maps JavaScript API"],
            horizontal=True,
        )
    else:
        st.info(
            "Using **Folium / OpenStreetMap** (default). To enable optional Google Maps JavaScript API, "
            "set `GOOGLE_MAPS_API_KEY` in your environment or Streamlit secrets."
        )

    # Summary strip
    s1, s2, s3 = st.columns(3)
    s1.metric("Mapped Stations", f"{len(mapped_df)}")
    s2.metric("Unmapped Stations", f"{len(unmapped_df)}")
    valid_vals = mapped_df["rainfall_mm"].dropna()
    s3.metric(
        f"Mapped Mean ({metric_label.split('(')[0].strip()})",
        f"{valid_vals.mean():.1f} mm" if not valid_vals.empty else "N/A",
    )

    # Render Map
    if map_provider == "Google Maps JavaScript API" and gmaps_key:
        html_str = build_google_maps_html(
            mapped_df, metric_label, gmaps_key, focus_station=focus_station
        )
        components.html(html_str, height=560)
    else:
        fmap = build_folium_station_map(mapped_df, metric_label, focus_station=focus_station)
        st_folium(fmap, width="stretch", height=560, returned_objects=[])

    # Unmapped Stations Notice
    if not unmapped_df.empty:
        st.warning(
            f"**{len(unmapped_df)} station(s) are currently unmapped** because no verified coordinates "
            "are present in the source files or `VERIFIED_STATION_COORDS`: "
            + ", ".join(unmapped_df["station"].tolist())
        )

    # Station Coordinates & Rainfall Table
    with st.expander("Mapped Station Coordinates & Values", expanded=False):
        display_cols = [
            "station",
            "latitude",
            "longitude",
            "rainfall_mm",
            "mean_annual_mm",
            "years_recorded",
            "coord_source",
        ]
        st.dataframe(mapped_df[display_cols].round(4), width="stretch", hide_index=True)
