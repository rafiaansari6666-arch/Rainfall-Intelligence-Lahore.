"""Interactive GIS mapping helpers for Rainfall Intelligence – Lahore."""

from __future__ import annotations

import json
import os
from typing import Any

import branca.colormap as cm
import folium
import pandas as pd

import config


def get_google_maps_api_key() -> str | None:
    """Read optional Google Maps API key from environment or Streamlit secrets."""
    env_key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        secret_key = str(st.secrets.get("GOOGLE_MAPS_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return None


def prepare_station_map_data(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    selected_year: int | str = "All Years (Mean)",
    selected_month: str = "All Months (Annual)",
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Prepare station-level rainfall values and coordinates for mapping.

    Returns:
        mapped_df: stations with valid latitude/longitude and rainfall_mm
        unmapped_df: stations without coordinates
        metric_label: human-readable description of the plotted rainfall metric
    """
    if stations_df.empty or wide_df.empty or long_df.empty:
        return pd.DataFrame(), pd.DataFrame(), ""

    if selected_year == "All Years (Mean)" and selected_month == "All Months (Annual)":
        agg = (
            wide_df.groupby("station", as_index=False)
            .agg(
                rainfall_mm=("computed_total", "mean"),
                years_count=("year", "nunique"),
            )
        )
        metric_label = "Mean Annual Rainfall (mm)"
    elif selected_year == "All Years (Mean)" and selected_month != "All Months (Annual)":
        sub = long_df[long_df["month"] == selected_month]
        agg = (
            sub.groupby("station", as_index=False)
            .agg(
                rainfall_mm=("rainfall_mm", "mean"),
                years_count=("year", "nunique"),
            )
        )
        metric_label = f"Mean {selected_month} Rainfall (mm)"
    elif selected_year != "All Years (Mean)" and selected_month == "All Months (Annual)":
        sub = wide_df[wide_df["year"] == int(selected_year)]
        agg = (
            sub.groupby("station", as_index=False)
            .agg(
                rainfall_mm=("computed_total", "mean"),
                years_count=("year", "nunique"),
            )
        )
        metric_label = f"{selected_year} Annual Rainfall (mm)"
    else:
        sub = long_df[
            (long_df["year"] == int(selected_year)) & (long_df["month"] == selected_month)
        ]
        agg = (
            sub.groupby("station", as_index=False)
            .agg(
                rainfall_mm=("rainfall_mm", "mean"),
                years_count=("year", "nunique"),
            )
        )
        metric_label = f"{selected_month} {selected_year} Rainfall (mm)"

    merged = stations_df.merge(agg, on="station", how="left")
    has_coords = merged["latitude"].notna() & merged["longitude"].notna()
    mapped_df = merged.loc[has_coords].copy().reset_index(drop=True)
    unmapped_df = merged.loc[~has_coords].copy().reset_index(drop=True)
    return mapped_df, unmapped_df, metric_label


def build_folium_station_map(
    mapped_df: pd.DataFrame,
    metric_label: str,
    focus_station: str = "All Stations",
) -> folium.Map:
    """Create an interactive Folium/OpenStreetMap station map without administrative boundaries."""
    center_lat = config.LAHORE_CENTER_LAT
    center_lon = config.LAHORE_CENTER_LON
    zoom_start = 11

    if focus_station != "All Stations":
        match = mapped_df[mapped_df["station"] == focus_station]
        if not match.empty:
            center_lat = float(match["latitude"].iloc[0])
            center_lon = float(match["longitude"].iloc[0])
            zoom_start = 13

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    valid_vals = mapped_df["rainfall_mm"].dropna()
    if not valid_vals.empty:
        vmin = float(valid_vals.min())
        vmax = float(valid_vals.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        colormap = cm.LinearColormap(
            colors=["#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"],
            vmin=vmin,
            vmax=vmax,
            caption=metric_label,
        )
        colormap.add_to(m)
    else:
        colormap = None

    for _, row in mapped_df.iterrows():
        station = str(row["station"])
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        val = row.get("rainfall_mm")
        has_val = pd.notna(val)
        is_focused = focus_station != "All Stations" and station == focus_station

        if has_val and colormap is not None:
            fill_color = colormap(float(val))
            val_text = f"{float(val):.1f} mm"
        else:
            fill_color = "#94A3B8"
            val_text = "No observation for selection"

        mean_ann = (
            f"{float(row['mean_annual_mm']):.1f} mm"
            if pd.notna(row.get("mean_annual_mm"))
            else "N/A"
        )
        popup_html = f"""
        <div style="font-family: Arial, sans-serif; min-width: 210px;">
            <h4 style="margin: 0 0 6px 0; color: #1E3A8A;">{station}</h4>
            <table style="font-size: 12px; width: 100%; border-collapse: collapse;">
                <tr><td><b>Selected Value:</b></td><td>{val_text}</td></tr>
                <tr><td><b>Latitude:</b></td><td>{lat:.6f}</td></tr>
                <tr><td><b>Longitude:</b></td><td>{lon:.6f}</td></tr>
                <tr><td><b>Long-Term Mean:</b></td><td>{mean_ann}</td></tr>
                <tr><td><b>Coverage:</b></td><td>{int(row['first_year'])}–{int(row['last_year'])} ({int(row['years_recorded'])} yrs)</td></tr>
                <tr><td><b>Coord Source:</b></td><td>{row['coord_source']}</td></tr>
            </table>
        </div>
        """

        folium.CircleMarker(
            location=[lat, lon],
            radius=13 if is_focused else 9,
            color="#DC2626" if is_focused else "#0F172A",
            weight=3 if is_focused else 1.5,
            fill=True,
            fill_color=fill_color,
            fill_opacity=0.9,
            tooltip=f"{station}: {val_text}",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(m)

    return m


def build_google_maps_html(
    mapped_df: pd.DataFrame,
    metric_label: str,
    api_key: str,
    focus_station: str = "All Stations",
) -> str:
    """Build a self-contained Google Maps JS API HTML snippet with station markers and info windows."""
    center_lat = config.LAHORE_CENTER_LAT
    center_lon = config.LAHORE_CENTER_LON
    zoom = 11

    if focus_station != "All Stations":
        match = mapped_df[mapped_df["station"] == focus_station]
        if not match.empty:
            center_lat = float(match["latitude"].iloc[0])
            center_lon = float(match["longitude"].iloc[0])
            zoom = 13

    markers = []
    for _, row in mapped_df.iterrows():
        val = row.get("rainfall_mm")
        val_text = f"{float(val):.1f} mm" if pd.notna(val) else "No observation"
        markers.append(
            {
                "station": str(row["station"]),
                "lat": float(row["latitude"]),
                "lng": float(row["longitude"]),
                "valueText": val_text,
                "metricLabel": metric_label,
                "coverage": f"{int(row['first_year'])}–{int(row['last_year'])}",
            }
        )

    markers_json = json.dumps(markers)
    return f"""
    <!DOCTYPE html>
    <html>
      <head>
        <style>
          #map {{ height: 540px; width: 100%; border-radius: 10px; }}
        </style>
      </head>
      <body>
        <div id="map"></div>
        <script>
          function initMap() {{
            const map = new google.maps.Map(document.getElementById("map"), {{
              zoom: {zoom},
              center: {{ lat: {center_lat}, lng: {center_lon} }},
            }});
            const markers = {markers_json};
            const infoWindow = new google.maps.InfoWindow();
            markers.forEach((m) => {{
              const marker = new google.maps.Marker({{
                position: {{ lat: m.lat, lng: m.lng }},
                map: map,
                title: m.station + " (" + m.valueText + ")",
              }});
              marker.addListener("click", () => {{
                infoWindow.setContent(
                  `<div style="font-family:Arial,sans-serif;min-width:190px;">
                    <h4 style="margin:0 0 6px 0;color:#1E3A8A;">${{m.station}}</h4>
                    <div><b>${{m.metricLabel}}:</b> ${{m.valueText}}</div>
                    <div><b>Lat / Lon:</b> ${{m.lat.toFixed(5)}}, ${{m.lng.toFixed(5)}}</div>
                    <div><b>Coverage:</b> ${{m.coverage}}</div>
                  </div>`
                );
                infoWindow.open(map, marker);
              }});
            }});
          }}
        </script>
        <script async defer
          src="https://maps.googleapis.com/maps/api/js?key={api_key}&callback=initMap">
        </script>
      </body>
    </html>
    """
