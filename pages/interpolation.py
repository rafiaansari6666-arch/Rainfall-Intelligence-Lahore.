"""Spatial Interpolation page (IDW, Spline, Ordinary Kriging) for Rainfall Intelligence – Lahore."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import MONTH_NAMES
from utils.interpolation_methods import (
    build_utm_grid,
    export_geotiff_if_supported,
    grid_to_png_bytes,
    idw_predict,
    leave_one_out_cv,
    ordinary_kriging_predict,
    prepare_interpolation_points,
    spline_predict,
)
from utils.mapping import prepare_station_map_data


def _plot_surface(
    gx: np.ndarray,
    gy: np.ndarray,
    surface: np.ndarray,
    dedup_df: pd.DataFrame,
    title: str,
    colorbar_title: str,
    colorscale: str = "Blues",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=gx,
            y=gy,
            z=surface,
            colorscale=colorscale,
            colorbar=dict(title=colorbar_title),
            hovertemplate="Easting: %{x:.0f} m<br>Northing: %{y:.0f} m<br>Value: %{z:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dedup_df["easting_m"],
            y=dedup_df["northing_m"],
            mode="markers+text",
            text=dedup_df["station"],
            textposition="top center",
            marker=dict(size=9, color="#DC2626", line=dict(width=1.5, color="#FFFFFF")),
            name="Stations",
            hovertemplate="%{text}<br>Observed: %{customdata:.1f} mm<extra></extra>",
            customdata=dedup_df["rainfall_mm"],
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="UTM Zone 43N Easting (m)",
        yaxis_title="UTM Zone 43N Northing (m)",
        yaxis_scaleanchor="x",
        height=500,
        margin=dict(t=45, b=30, l=20, r=20),
    )
    return fig


def render_interpolation(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    stations_df: pd.DataFrame,
) -> None:
    """Render IDW, Spline, and Ordinary Kriging spatial interpolation and LOOCV comparison."""
    st.header("Spatial Interpolation")
    st.caption(
        "Continuous rainfall surfaces interpolated in **WGS 84 / UTM Zone 43N (EPSG:32643)** "
        "over a rectangular extent derived from actual station coordinates (no administrative boundary)."
    )

    if wide_df.empty or long_df.empty or stations_df.empty:
        st.warning("No rainfall records available. Check **Data Management** to verify your data folder.")
        return

    years_available = sorted(wide_df["year"].unique().tolist())
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_year: Any = st.selectbox(
            "Year", options=["All Years (Mean)"] + years_available, index=0, key="interp_year"
        )
    with c2:
        selected_month = st.selectbox(
            "Month", options=["All Months (Annual)"] + MONTH_NAMES, index=0, key="interp_month"
        )
    with c3:
        grid_res = st.slider("Grid Resolution (cells per axis)", min_value=40, max_value=140, value=80, step=10)

    mapped_df, unmapped_df, metric_label = prepare_station_map_data(
        wide_df, long_df, stations_df, selected_year=selected_year, selected_month=selected_month
    )

    x_obs, y_obs, z_obs, dedup_df = prepare_interpolation_points(mapped_df)
    if len(z_obs) < 4:
        st.error(
            f"At least 4 mapped stations with valid rainfall observations are required for spatial "
            f"interpolation and cross-validation (currently {len(z_obs)} available)."
        )
        return

    if not unmapped_df.empty:
        st.caption(
            f"Using **{len(dedup_df)}** mapped station locations. Unmapped stations excluded: "
            + ", ".join(unmapped_df["station"].tolist())
        )

    # Method Parameters
    with st.expander("Interpolation Parameters", expanded=True):
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown("**A. IDW**")
            idw_power = st.slider("Power Parameter (p)", min_value=1.0, max_value=5.0, value=2.0, step=0.5)
            idw_k = st.slider(
                "Neighboring Stations (k)",
                min_value=3,
                max_value=len(z_obs),
                value=min(8, len(z_obs)),
                step=1,
            )
        with p2:
            st.markdown("**B. Spline (SciPy RBF)**")
            spline_smoothing = st.slider(
                "Smoothing Factor", min_value=0.0, max_value=5.0, value=0.2, step=0.1
            )
            spline_kernel = st.selectbox(
                "RBF Kernel", options=["thin_plate_spline", "cubic", "quintic"], index=0
            )
        with p3:
            st.markdown("**C. Ordinary Kriging**")
            variogram_model = st.selectbox(
                "Variogram Model", options=["spherical", "exponential", "gaussian"], index=0
            )

    gx, gy, grid_x, grid_y = build_utm_grid(x_obs, y_obs, grid_size=grid_res)

    idw_grid = idw_predict(x_obs, y_obs, z_obs, grid_x, grid_y, power=idw_power, n_neighbors=idw_k)
    spline_grid = spline_predict(
        x_obs, y_obs, z_obs, grid_x, grid_y, smoothing=spline_smoothing, kernel=spline_kernel
    )
    krig_grid, krig_var_grid, v_params = ordinary_kriging_predict(
        x_obs, y_obs, z_obs, grid_x, grid_y, variogram_model=variogram_model
    )

    tab_idw, tab_spline, tab_krig, tab_eval = st.tabs(
        ["IDW Surface", "Spline Surface", "Ordinary Kriging & Variance", "Cross-Validation & Comparison"]
    )

    with tab_idw:
        st.plotly_chart(
            _plot_surface(gx, gy, idw_grid, dedup_df, f"IDW Interpolation — {metric_label}", "Rainfall (mm)"),
            width="stretch",
        )
        png_bytes = grid_to_png_bytes(idw_grid, title=f"IDW - {metric_label}")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download IDW Surface (PNG)", data=png_bytes, file_name="idw_rainfall.png", mime="image/png"
        )
        tiff_bytes, tiff_msg = export_geotiff_if_supported(idw_grid, gx, gy)
        if tiff_bytes:
            d2.download_button(
                "Download IDW GeoTIFF (EPSG:32643)",
                data=tiff_bytes,
                file_name="idw_rainfall_utm43n.tif",
                mime="image/tiff",
            )
        else:
            d2.caption(tiff_msg)

    with tab_spline:
        st.plotly_chart(
            _plot_surface(
                gx, gy, spline_grid, dedup_df, f"Spline Interpolation ({spline_kernel}) — {metric_label}", "Rainfall (mm)"
            ),
            width="stretch",
        )
        png_bytes = grid_to_png_bytes(spline_grid, title=f"Spline - {metric_label}")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Spline Surface (PNG)",
            data=png_bytes,
            file_name="spline_rainfall.png",
            mime="image/png",
        )
        tiff_bytes, tiff_msg = export_geotiff_if_supported(spline_grid, gx, gy)
        if tiff_bytes:
            d2.download_button(
                "Download Spline GeoTIFF (EPSG:32643)",
                data=tiff_bytes,
                file_name="spline_rainfall_utm43n.tif",
                mime="image/tiff",
            )
        else:
            d2.caption(tiff_msg)

    with tab_krig:
        k_col1, k_col2 = st.columns(2)
        with k_col1:
            st.plotly_chart(
                _plot_surface(
                    gx,
                    gy,
                    krig_grid,
                    dedup_df,
                    f"Ordinary Kriging ({variogram_model.title()}) — {metric_label}",
                    "Predicted (mm)",
                ),
                width="stretch",
            )
        with k_col2:
            st.plotly_chart(
                _plot_surface(
                    gx,
                    gy,
                    krig_var_grid,
                    dedup_df,
                    f"Kriging Estimation Variance ({variogram_model.title()})",
                    "Variance (mm²)",
                    colorscale="YlOrRd",
                ),
                width="stretch",
            )
        st.caption(
            f"Fitted {variogram_model} variogram — Nugget: **{v_params['nugget']:.1f}**, "
            f"Sill: **{v_params['sill']:.1f}**, Range: **{v_params['range_m'] / 1000:.2f} km**."
        )
        png_bytes = grid_to_png_bytes(krig_grid, title=f"Kriging ({variogram_model}) - {metric_label}")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Kriging Surface (PNG)",
            data=png_bytes,
            file_name="kriging_rainfall.png",
            mime="image/png",
        )
        tiff_bytes, tiff_msg = export_geotiff_if_supported(krig_grid, gx, gy)
        if tiff_bytes:
            d2.download_button(
                "Download Kriging GeoTIFF (EPSG:32643)",
                data=tiff_bytes,
                file_name="kriging_rainfall_utm43n.tif",
                mime="image/tiff",
            )
        else:
            d2.caption(tiff_msg)

    with tab_eval:
        st.subheader("Leave-One-Out Cross-Validation (LOOCV)")
        cv_idw = leave_one_out_cv(x_obs, y_obs, z_obs, "IDW", power=idw_power, n_neighbors=idw_k)
        cv_spl = leave_one_out_cv(x_obs, y_obs, z_obs, "Spline", smoothing=spline_smoothing)
        cv_krg = leave_one_out_cv(
            x_obs, y_obs, z_obs, "Ordinary Kriging", variogram_model=variogram_model
        )

        eval_df = pd.DataFrame(
            [
                {"Method": "IDW", "RMSE (mm)": cv_idw["rmse"], "MAE (mm)": cv_idw["mae"], "Mean Error (mm)": cv_idw["me"]},
                {"Method": "Spline", "RMSE (mm)": cv_spl["rmse"], "MAE (mm)": cv_spl["mae"], "Mean Error (mm)": cv_spl["me"]},
                {
                    "Method": f"Ordinary Kriging ({variogram_model})",
                    "RMSE (mm)": cv_krg["rmse"],
                    "MAE (mm)": cv_krg["mae"],
                    "Mean Error (mm)": cv_krg["me"],
                },
            ]
        ).sort_values("RMSE (mm)")

        st.dataframe(eval_df.round(2), width="stretch", hide_index=True)

        best_row = eval_df.iloc[0]
        st.info(
            f"Based on Leave-One-Out Cross-Validation across the {len(z_obs)} mapped stations for "
            f"**{metric_label}**, **{best_row['Method']}** achieved the lowest RMSE "
            f"(**{best_row['RMSE (mm)']:.2f} mm**, MAE **{best_row['MAE (mm)']:.2f} mm**)."
        )

        fig_cv = px.bar(
            eval_df,
            x="Method",
            y=["RMSE (mm)", "MAE (mm)"],
            barmode="group",
            title="Cross-Validation Error Comparison",
            color_discrete_sequence=["#1E40AF", "#60A5FA"],
        )
        fig_cv.update_layout(height=360, margin=dict(t=40, b=20))
        st.plotly_chart(fig_cv, width="stretch")
