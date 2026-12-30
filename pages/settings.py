"""Settings page for Rainfall Intelligence – Lahore."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import config
from utils.mapping import get_google_maps_api_key


def render_settings(stations_df: pd.DataFrame, on_refresh: Any) -> None:
    """Render application configuration and environment status."""
    st.header("Settings")
    st.caption("Local configuration for data discovery, coordinate systems, and optional integrations.")

    st.subheader("Data Folder Connection")
    st.code(f'DATA_FOLDER = "{config.DATA_FOLDER}"', language="python")
    st.caption("To change the rainfall data folder, edit `DATA_FOLDER` in `config.py` and click Refresh.")

    if st.button("Refresh Rainfall Data Cache", type="primary"):
        on_refresh()

    st.subheader("Spatial & Coordinate Settings")
    st.write(f"- **Projected CRS for Distances & Interpolation:** `{config.TARGET_CRS}` (WGS 84 / UTM Zone 43N)")
    st.write(f"- **Initial Map Center (Lahore):** `{config.LAHORE_CENTER_LAT}, {config.LAHORE_CENTER_LON}`")

    gmaps_key = get_google_maps_api_key()
    st.subheader("Optional Google Maps Integration")
    if gmaps_key:
        st.success("`GOOGLE_MAPS_API_KEY` is configured (key hidden for security).")
    else:
        st.info(
            "`GOOGLE_MAPS_API_KEY` is not set. Folium / OpenStreetMap is active as the default map provider."
        )

    if not stations_df.empty:
        st.subheader("Station Coordinate Status")
        st.dataframe(
            stations_df[["station", "latitude", "longitude", "coord_source"]],
            width="stretch",
            hide_index=True,
        )
