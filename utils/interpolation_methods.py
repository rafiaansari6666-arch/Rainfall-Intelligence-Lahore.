"""Spatial interpolation methods in WGS 84 / UTM Zone 43N (EPSG:32643)."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist


def latlon_to_utm43n(lat: np.ndarray | float, lon: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert WGS 84 latitude/longitude (degrees) to UTM Zone 43N (EPSG:32643) Easting/Northing (meters).

    Uses exact Snyder/Karney WGS 84 Transverse Mercator series expansion (central meridian 75° E).
    """
    lat_arr = np.asarray(lat, dtype=float)
    lon_arr = np.asarray(lon, dtype=float)

    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(75.0)  # Central meridian for UTM Zone 43N

    phi = np.radians(lat_arr)
    lam = np.radians(lon_arr) - lon0

    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    tan_phi = np.tan(phi)

    n = a / np.sqrt(1.0 - e2 * sin_phi**2)
    t = tan_phi**2
    c = ep2 * cos_phi**2
    a_term = lam * cos_phi

    e4 = e2**2
    e6 = e2**3
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * phi)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * phi)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * phi)
    )

    easting = 500000.0 + k0 * n * (
        a_term
        + (1.0 - t + c) * (a_term**3) / 6.0
        + (5.0 - 18.0 * t + t**2 + 72.0 * c - 58.0 * ep2) * (a_term**5) / 120.0
    )
    northing = k0 * (
        m
        + n
        * tan_phi
        * (
            (a_term**2) / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c**2) * (a_term**4) / 24.0
            + (61.0 - 58.0 * t + t**2 + 600.0 * c - 330.0 * ep2) * (a_term**6) / 720.0
        )
    )
    return easting, northing


def prepare_interpolation_points(
    mapped_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract unique station coordinates in EPSG:32643 and rainfall values.

    Duplicate coordinates (within 1 meter) are safely averaged to avoid singular matrices.
    """
    valid = mapped_df.dropna(subset=["latitude", "longitude", "rainfall_mm"]).copy()
    if valid.empty:
        return np.array([]), np.array([]), np.array([]), pd.DataFrame()

    easting, northing = latlon_to_utm43n(valid["latitude"].values, valid["longitude"].values)
    valid["easting_m"] = easting
    valid["northing_m"] = northing
    valid["coord_key"] = (
        valid["easting_m"].round(0).astype(int).astype(str)
        + "_"
        + valid["northing_m"].round(0).astype(int).astype(str)
    )

    dedup = (
        valid.groupby("coord_key", as_index=False)
        .agg(
            station=("station", lambda s: " / ".join(sorted(set(s)))),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            easting_m=("easting_m", "mean"),
            northing_m=("northing_m", "mean"),
            rainfall_mm=("rainfall_mm", "mean"),
        )
        .reset_index(drop=True)
    )
    return (
        dedup["easting_m"].values,
        dedup["northing_m"].values,
        dedup["rainfall_mm"].values,
        dedup,
    )


def build_utm_grid(
    x: np.ndarray,
    y: np.ndarray,
    grid_size: int = 80,
    margin_ratio: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a rectangular study-area grid in EPSG:32643 meters with margin."""
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    dx = max(x_max - x_min, 1000.0)
    dy = max(y_max - y_min, 1000.0)

    gx = np.linspace(x_min - dx * margin_ratio, x_max + dx * margin_ratio, grid_size)
    gy = np.linspace(y_min - dy * margin_ratio, y_max + dy * margin_ratio, grid_size)
    grid_x, grid_y = np.meshgrid(gx, gy)
    return gx, gy, grid_x, grid_y


def idw_predict(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    z_obs: np.ndarray,
    x_target: np.ndarray,
    y_target: np.ndarray,
    power: float = 2.0,
    n_neighbors: int | None = None,
) -> np.ndarray:
    """Inverse Distance Weighting interpolation in projected meter coordinates."""
    obs_pts = np.column_stack([x_obs, y_obs])
    tgt_pts = np.column_stack([x_target.ravel(), y_target.ravel()])
    dists = cdist(tgt_pts, obs_pts, metric="euclidean")

    k = min(len(z_obs), n_neighbors) if n_neighbors is not None else len(z_obs)
    preds = np.empty(len(tgt_pts), dtype=float)

    for i in range(len(tgt_pts)):
        d = dists[i]
        if k < len(z_obs):
            idx = np.argpartition(d, k - 1)[:k]
            d_sub = d[idx]
            z_sub = z_obs[idx]
        else:
            d_sub = d
            z_sub = z_obs

        zero_mask = d_sub < 1e-9
        if np.any(zero_mask):
            preds[i] = float(np.mean(z_sub[zero_mask]))
        else:
            weights = 1.0 / (d_sub**power)
            preds[i] = float(np.sum(weights * z_sub) / np.sum(weights))

    return preds.reshape(x_target.shape)


def spline_predict(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    z_obs: np.ndarray,
    x_target: np.ndarray,
    y_target: np.ndarray,
    smoothing: float = 0.0,
    kernel: str = "thin_plate_spline",
) -> np.ndarray:
    """Radial Basis Function (Thin-Plate / Cubic Spline) interpolation via SciPy."""
    obs_pts = np.column_stack([x_obs, y_obs])
    # Scale coordinates to km for numerical conditioning of RBF matrix
    scale = 1000.0
    rbf = RBFInterpolator(
        obs_pts / scale,
        z_obs,
        smoothing=float(smoothing),
        kernel=kernel,
    )
    tgt_pts = np.column_stack([x_target.ravel(), y_target.ravel()]) / scale
    preds = rbf(tgt_pts)
    return np.clip(preds, 0.0, None).reshape(x_target.shape)


def _variogram_model(h: np.ndarray, nugget: float, sill: float, rng: float, model: str) -> np.ndarray:
    """Evaluate semivariogram gamma(h) for spherical, exponential, or gaussian models."""
    h = np.asarray(h, dtype=float)
    c = max(sill - nugget, 1e-6)
    r = max(rng, 1e-3)
    gamma = np.zeros_like(h, dtype=float)
    pos = h > 0

    if model == "spherical":
        hr = np.minimum(h[pos] / r, 1.0)
        gamma[pos] = nugget + c * (1.5 * hr - 0.5 * (hr**3))
    elif model == "exponential":
        gamma[pos] = nugget + c * (1.0 - np.exp(-3.0 * h[pos] / r))
    elif model == "gaussian":
        gamma[pos] = nugget + c * (1.0 - np.exp(-3.0 * (h[pos] / r) ** 2))
    else:
        raise ValueError(f"Unsupported variogram model: {model}")
    return gamma


def fit_variogram(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    z_obs: np.ndarray,
    model: str = "spherical",
    n_lags: int = 8,
) -> dict[str, Any]:
    """Fit an empirical semivariogram and parametric model (spherical/exponential/gaussian)."""
    pts = np.column_stack([x_obs, y_obs])
    d_mat = cdist(pts, pts, metric="euclidean")
    n = len(z_obs)
    triu_i, triu_j = np.triu_indices(n, k=1)
    dists = d_mat[triu_i, triu_j]
    semivars = 0.5 * (z_obs[triu_i] - z_obs[triu_j]) ** 2

    max_dist = float(np.max(dists)) if len(dists) else 1000.0
    bins = np.linspace(0.0, max_dist, n_lags + 1)
    lag_h, lag_g = [], []
    for b in range(n_lags):
        mask = (dists >= bins[b]) & (dists <= bins[b + 1])
        if np.any(mask):
            lag_h.append(float(np.mean(dists[mask])))
            lag_g.append(float(np.mean(semivars[mask])))

    lag_h_arr = np.asarray(lag_h, dtype=float)
    lag_g_arr = np.asarray(lag_g, dtype=float)

    var_z = max(float(np.var(z_obs)), 1.0)
    p0 = [0.05 * var_z, var_z, max_dist * 0.6]
    bounds = ([0.0, 1e-6, max_dist * 0.05], [var_z * 0.9, var_z * 5.0 + 10.0, max_dist * 3.0])

    if len(lag_h_arr) >= 3:
        try:
            popt, _ = curve_fit(
                lambda h, nug, sil, rng: _variogram_model(h, nug, sil, rng, model),
                lag_h_arr,
                lag_g_arr,
                p0=p0,
                bounds=bounds,
                maxfev=3000,
            )
            nugget, sill, rng = float(popt[0]), float(popt[1]), float(popt[2])
        except Exception:
            nugget, sill, rng = p0
    else:
        nugget, sill, rng = p0

    return {
        "model": model,
        "nugget": nugget,
        "sill": max(sill, nugget + 1e-3),
        "range_m": rng,
        "lag_h": lag_h_arr,
        "lag_gamma": lag_g_arr,
    }


def ordinary_kriging_predict(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    z_obs: np.ndarray,
    x_target: np.ndarray,
    y_target: np.ndarray,
    variogram_model: str = "spherical",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Ordinary Kriging prediction and Kriging variance in EPSG:32643.

    Returns (predicted_grid, variance_grid, variogram_params).
    """
    v_params = fit_variogram(x_obs, y_obs, z_obs, model=variogram_model)
    nugget = v_params["nugget"]
    sill = v_params["sill"]
    rng = v_params["range_m"]

    obs_pts = np.column_stack([x_obs, y_obs])
    n = len(z_obs)
    d_obs = cdist(obs_pts, obs_pts, metric="euclidean")
    gamma_obs = _variogram_model(d_obs, nugget, sill, rng, variogram_model)
    np.fill_diagonal(gamma_obs, 0.0)

    # Augmented Ordinary Kriging matrix [Gamma, 1; 1^T, 0]
    k_mat = np.zeros((n + 1, n + 1), dtype=float)
    k_mat[:n, :n] = gamma_obs
    k_mat[:n, n] = 1.0
    k_mat[n, :n] = 1.0
    k_mat[n, n] = 0.0
    # Small ridge for numerical stability
    k_mat[:n, :n] += np.eye(n) * 1e-6

    k_inv = np.linalg.pinv(k_mat)

    tgt_pts = np.column_stack([x_target.ravel(), y_target.ravel()])
    d_tgt = cdist(tgt_pts, obs_pts, metric="euclidean")
    gamma_tgt = _variogram_model(d_tgt, nugget, sill, rng, variogram_model)

    rhs = np.ones((len(tgt_pts), n + 1), dtype=float)
    rhs[:, :n] = gamma_tgt

    weights_all = rhs @ k_inv.T
    w = weights_all[:, :n]
    mu = weights_all[:, n]

    preds = w @ z_obs
    krig_var = np.sum(w * gamma_tgt, axis=1) + mu
    krig_var = np.clip(krig_var, 0.0, None)
    preds = np.clip(preds, 0.0, None)

    return preds.reshape(x_target.shape), krig_var.reshape(x_target.shape), v_params


def leave_one_out_cv(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    z_obs: np.ndarray,
    method: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run Leave-One-Out Cross-Validation and compute RMSE, MAE, and Mean Error."""
    n = len(z_obs)
    if n < 4:
        return {"rmse": np.nan, "mae": np.nan, "me": np.nan, "actual": z_obs, "predicted": z_obs}

    preds = np.empty(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        xt = np.array([x_obs[i]])
        yt = np.array([y_obs[i]])
        if method == "IDW":
            p = idw_predict(
                x_obs[mask],
                y_obs[mask],
                z_obs[mask],
                xt,
                yt,
                power=kwargs.get("power", 2.0),
                n_neighbors=kwargs.get("n_neighbors"),
            )
        elif method == "Spline":
            p = spline_predict(
                x_obs[mask],
                y_obs[mask],
                z_obs[mask],
                xt,
                yt,
                smoothing=kwargs.get("smoothing", 0.0),
            )
        elif method == "Ordinary Kriging":
            p, _, _ = ordinary_kriging_predict(
                x_obs[mask],
                y_obs[mask],
                z_obs[mask],
                xt,
                yt,
                variogram_model=kwargs.get("variogram_model", "spherical"),
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        preds[i] = float(p[0])

    errors = preds - z_obs
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    me = float(np.mean(errors))
    return {"rmse": rmse, "mae": mae, "me": me, "actual": z_obs, "predicted": preds}


def grid_to_png_bytes(grid_values: np.ndarray, title: str = "Interpolated Rainfall (mm)") -> bytes:
    """Render a 2D numpy rainfall grid to a blue-scale PNG image with a simple header."""
    arr = np.flipud(grid_values)  # North up
    vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
    norm = (arr - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(arr)
    norm = np.clip(norm, 0.0, 1.0)

    # Blue colormap from #EFF6FF (239,246,255) to #1E3A8A (30,58,138)
    r = (239 - norm * (239 - 30)).astype(np.uint8)
    g = (246 - norm * (246 - 58)).astype(np.uint8)
    b = (255 - norm * (255 - 138)).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)

    img = Image.fromarray(rgb, mode="RGB").resize((640, 480), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (640, 520), color=(255, 255, 255))
    canvas.paste(img, (0, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), f"{title} | Min: {vmin:.1f} mm | Max: {vmax:.1f} mm", fill=(15, 23, 42))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def export_geotiff_if_supported(
    grid_values: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> tuple[bytes | None, str]:
    """Export interpolated grid as EPSG:32643 GeoTIFF if rasterio is installed."""
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        return None, "Optional `rasterio` package is not installed; PNG and CSV grid exports are available."

    dx = float(abs(gx[1] - gx[0])) if len(gx) > 1 else 100.0
    dy = float(abs(gy[1] - gy[0])) if len(gy) > 1 else 100.0
    transform = from_origin(float(gx[0]), float(gy[-1]), dx, dy)
    arr = np.flipud(grid_values.astype(np.float32))

    buf = io.BytesIO()
    with rasterio.MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=arr.shape[0],
            width=arr.shape[1],
            count=1,
            dtype=arr.dtype,
            crs="EPSG:32643",
            transform=transform,
        ) as dst:
            dst.write(arr, 1)
        buf.write(memfile.read())
    return buf.getvalue(), ""
