"""Core rainfall statistics and trend tests computed strictly from imported records."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import SEASON_ORDER


def compute_dashboard_summary(wide_df: pd.DataFrame, long_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary KPIs for the home dashboard."""
    if wide_df.empty or long_df.empty:
        return {}

    valid_monthly = long_df.dropna(subset=["rainfall_mm"])
    valid_annual = wide_df.dropna(subset=["computed_total"])

    max_annual_row = valid_annual.loc[valid_annual["computed_total"].idxmax()]
    min_annual_row = valid_annual.loc[valid_annual["computed_total"].idxmin()]
    max_month_row = valid_monthly.loc[valid_monthly["rainfall_mm"].idxmax()]

    return {
        "total_monthly_observations": int(len(valid_monthly)),
        "total_station_year_records": int(len(wide_df)),
        "num_stations": int(wide_df["station"].nunique()),
        "study_start": int(wide_df["year"].min()),
        "study_end": int(wide_df["year"].max()),
        "avg_annual_rainfall_mm": float(valid_annual["computed_total"].mean()),
        "max_annual_rainfall_mm": float(max_annual_row["computed_total"]),
        "max_annual_context": f"{max_annual_row['station']} ({int(max_annual_row['year'])})",
        "min_annual_rainfall_mm": float(min_annual_row["computed_total"]),
        "min_annual_context": f"{min_annual_row['station']} ({int(min_annual_row['year'])})",
        "max_monthly_rainfall_mm": float(max_month_row["rainfall_mm"]),
        "max_monthly_context": (
            f"{max_month_row['station']} – {max_month_row['month']} {int(max_month_row['year'])}"
        ),
    }


def compute_annual_summary(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Return annual station-mean and station-count summary."""
    if wide_df.empty:
        return pd.DataFrame()
    return (
        wide_df.groupby("year", as_index=False)
        .agg(
            mean_station_rainfall_mm=("computed_total", "mean"),
            median_station_rainfall_mm=("computed_total", "median"),
            max_station_rainfall_mm=("computed_total", "max"),
            min_station_rainfall_mm=("computed_total", "min"),
            station_count=("station", "nunique"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )


def compute_monthly_distribution(long_df: pd.DataFrame) -> pd.DataFrame:
    """Return mean and max monthly rainfall across all stations and years."""
    if long_df.empty:
        return pd.DataFrame()
    return (
        long_df.groupby(["month_num", "month"], as_index=False)
        .agg(
            mean_rainfall_mm=("rainfall_mm", "mean"),
            max_rainfall_mm=("rainfall_mm", "max"),
            observations=("rainfall_mm", "count"),
        )
        .sort_values("month_num")
        .reset_index(drop=True)
    )


def compute_seasonal_comparison(long_df: pd.DataFrame) -> pd.DataFrame:
    """Return mean seasonal total per station-year across Lahore stations."""
    if long_df.empty:
        return pd.DataFrame()
    station_year_season = (
        long_df.groupby(["year", "station", "season"], as_index=False)
        .agg(seasonal_total_mm=("rainfall_mm", "sum"))
    )
    summary = (
        station_year_season.groupby("season", as_index=False)
        .agg(
            mean_seasonal_total_mm=("seasonal_total_mm", "mean"),
            max_seasonal_total_mm=("seasonal_total_mm", "max"),
        )
    )
    summary["season"] = pd.Categorical(summary["season"], categories=SEASON_ORDER, ordered=True)
    return summary.sort_values("season").reset_index(drop=True)


def compute_station_comparison(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Return station-wise mean annual rainfall."""
    if wide_df.empty:
        return pd.DataFrame()
    return (
        wide_df.groupby("station", as_index=False)
        .agg(
            mean_annual_mm=("computed_total", "mean"),
            max_annual_mm=("computed_total", "max"),
            min_annual_mm=("computed_total", "min"),
            years_count=("year", "nunique"),
        )
        .sort_values("mean_annual_mm", ascending=False)
        .reset_index(drop=True)
    )


def compute_detailed_statistics(long_df: pd.DataFrame) -> dict[str, float]:
    """Compute descriptive statistics over filtered monthly rainfall observations."""
    valid = long_df["rainfall_mm"].dropna()
    if valid.empty:
        return {
            "count": 0,
            "total_mm": 0.0,
            "mean_mm": 0.0,
            "median_mm": 0.0,
            "max_mm": 0.0,
            "min_mm": 0.0,
            "std_mm": 0.0,
            "cv_pct": 0.0,
        }
    mean_val = float(valid.mean())
    std_val = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    cv_pct = (std_val / mean_val * 100.0) if mean_val > 0 else 0.0
    return {
        "count": int(len(valid)),
        "total_mm": float(valid.sum()),
        "mean_mm": mean_val,
        "median_mm": float(valid.median()),
        "max_mm": float(valid.max()),
        "min_mm": float(valid.min()),
        "std_mm": std_val,
        "cv_pct": float(cv_pct),
    }


def compute_annual_anomalies(annual_df: pd.DataFrame, value_col: str = "mean_station_rainfall_mm") -> pd.DataFrame:
    """Compute annual rainfall anomalies (mm, %, and standardized Z-score) relative to period mean."""
    if annual_df.empty or value_col not in annual_df.columns:
        return pd.DataFrame()
    df = annual_df.copy()
    baseline_mean = float(df[value_col].mean())
    baseline_std = float(df[value_col].std(ddof=1)) if len(df) > 1 else 0.0
    df["baseline_mean_mm"] = baseline_mean
    df["anomaly_mm"] = df[value_col] - baseline_mean
    df["anomaly_pct"] = np.where(baseline_mean > 0, (df["anomaly_mm"] / baseline_mean) * 100.0, 0.0)
    df["z_score"] = np.where(baseline_std > 0, df["anomaly_mm"] / baseline_std, 0.0)
    df["anomaly_type"] = np.where(df["anomaly_mm"] >= 0, "Above Average (Wet)", "Below Average (Dry)")
    return df


def mann_kendall_test(values: np.ndarray | list[float], alpha: float = 0.05) -> dict[str, Any]:
    """
    Two-sided Mann-Kendall non-parametric trend test with tie correction.

    Returns S, Var(S), Z, p_value, significant (bool), and trend_direction.
    """
    y = np.asarray(values, dtype=float)
    y = y[~np.isnan(y)]
    n = len(y)
    if n < 3:
        return {
            "n": n,
            "s": 0.0,
            "var_s": 0.0,
            "z": 0.0,
            "p_value": 1.0,
            "significant": False,
            "trend": "Insufficient Data",
        }

    s = 0
    for i in range(n - 1):
        diffs = y[i + 1 :] - y[i]
        s += int(np.sum(diffs > 0) - np.sum(diffs < 0))

    # Tie correction for variance
    _, counts = np.unique(y, return_counts=True)
    tie_term = sum(int(t) * (int(t) - 1) * (2 * int(t) + 5) for t in counts if t > 1)
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0

    if var_s <= 0:
        z = 0.0
    elif s > 0:
        z = (s - 1.0) / math.sqrt(var_s)
    elif s < 0:
        z = (s + 1.0) / math.sqrt(var_s)
    else:
        z = 0.0

    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    significant = p_value < alpha

    if significant:
        trend = "Increasing" if s > 0 else "Decreasing"
    else:
        trend = "No Significant Trend"

    return {
        "n": int(n),
        "s": float(s),
        "var_s": float(var_s),
        "z": float(z),
        "p_value": p_value,
        "significant": bool(significant),
        "trend": trend,
    }


def sens_slope_estimator(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> dict[str, float]:
    """Compute Sen's non-parametric slope and intercept."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    n = len(x_arr)
    if n < 2:
        return {"slope": 0.0, "intercept": 0.0}

    slopes = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x_arr[j] - x_arr[i]
            if dx != 0:
                slopes.append((y_arr[j] - y_arr[i]) / dx)

    if not slopes:
        return {"slope": 0.0, "intercept": float(np.median(y_arr))}

    sen_slope = float(np.median(slopes))
    sen_intercept = float(np.median(y_arr - sen_slope * x_arr))
    return {"slope": sen_slope, "intercept": sen_intercept}


def analyze_series_trend(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run Linear Regression, Mann-Kendall, and Sen's Slope on a time series."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]

    mk = mann_kendall_test(y_arr, alpha=alpha)
    sen = sens_slope_estimator(x_arr, y_arr)

    if len(x_arr) >= 3 and np.ptp(x_arr) > 0:
        lr = stats.linregress(x_arr, y_arr)
        lr_slope = float(lr.slope)
        lr_intercept = float(lr.intercept)
        lr_r2 = float(lr.rvalue ** 2)
        lr_p = float(lr.pvalue)
        lr_stderr = float(lr.stderr) if lr.stderr is not None else 0.0
        lr_sig = lr_p < alpha
    else:
        lr_slope = 0.0
        lr_intercept = float(np.mean(y_arr)) if len(y_arr) else 0.0
        lr_r2 = 0.0
        lr_p = 1.0
        lr_stderr = 0.0
        lr_sig = False

    return {
        "n": int(len(x_arr)),
        "lr_slope": lr_slope,
        "lr_intercept": lr_intercept,
        "lr_r2": lr_r2,
        "lr_p_value": lr_p,
        "lr_std_err": lr_stderr,
        "lr_significant": bool(lr_sig),
        "mk_s": mk["s"],
        "mk_z": mk["z"],
        "mk_p_value": mk["p_value"],
        "mk_significant": mk["significant"],
        "mk_trend": mk["trend"],
        "sen_slope": sen["slope"],
        "sen_intercept": sen["intercept"],
    }


def explain_trend_plain_english(result: dict[str, Any], series_name: str, unit: str = "mm/year") -> str:
    """Generate a scientifically accurate plain-English summary of trend test results."""
    n = result["n"]
    if n < 3:
        return f"{series_name}: Only {n} observation(s) available; at least 3 are required for trend testing."

    direction = "upward (increasing)" if result["sen_slope"] > 0 else (
        "downward (decreasing)" if result["sen_slope"] < 0 else "flat"
    )
    mk_p = result["mk_p_value"]
    lr_p = result["lr_p_value"]

    if result["mk_significant"] and result["lr_significant"]:
        sig_text = (
            f"Both the Mann-Kendall test (p = {mk_p:.4f}) and linear regression (p = {lr_p:.4f}) "
            f"indicate a **statistically significant** {result['mk_trend'].lower()} trend at the 95% confidence level (alpha = 0.05)."
        )
    elif result["mk_significant"] or result["lr_significant"]:
        which = "Mann-Kendall" if result["mk_significant"] else "Linear regression"
        sig_text = (
            f"Only {which} shows statistical significance at alpha = 0.05 "
            f"(Mann-Kendall p = {mk_p:.4f}, Linear regression p = {lr_p:.4f}); interpret with caution."
        )
    else:
        sig_text = (
            f"Neither the Mann-Kendall test (p = {mk_p:.4f}) nor linear regression (p = {lr_p:.4f}) "
            f"is statistically significant at alpha = 0.05. The apparent {direction} slope may reflect "
            f"natural year-to-year variability rather than a confirmed long-term shift."
        )

    return (
        f"**{series_name}** ({n} years): Sen's slope estimates **{result['sen_slope']:+.2f} {unit}** "
        f"(linear regression slope: **{result['lr_slope']:+.2f} {unit}**, R² = {result['lr_r2']:.3f}). "
        f"{sig_text}"
    )


def compute_monthly_trends(long_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Compute Mann-Kendall, Sen's slope, and linear regression for each calendar month."""
    if long_df.empty:
        return pd.DataFrame()
    monthly_yr = (
        long_df.groupby(["month_num", "month", "year"], as_index=False)
        .agg(mean_rainfall_mm=("rainfall_mm", "mean"))
        .sort_values(["month_num", "year"])
    )
    rows = []
    for (m_num, m_name), grp in monthly_yr.groupby(["month_num", "month"]):
        res = analyze_series_trend(grp["year"].values, grp["mean_rainfall_mm"].values, alpha=alpha)
        rows.append(
            {
                "month_num": int(m_num),
                "month": m_name,
                "years": res["n"],
                "mean_mm": float(grp["mean_rainfall_mm"].mean()),
                "sen_slope_mm_yr": round(res["sen_slope"], 3),
                "lr_slope_mm_yr": round(res["lr_slope"], 3),
                "lr_r2": round(res["lr_r2"], 3),
                "lr_p_value": round(res["lr_p_value"], 4),
                "mk_z": round(res["mk_z"], 3),
                "mk_p_value": round(res["mk_p_value"], 4),
                "mk_significant": res["mk_significant"],
                "trend_status": res["mk_trend"],
            }
        )
    return pd.DataFrame(rows).sort_values("month_num").reset_index(drop=True)


def compute_seasonal_trends(long_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Compute trend tests for each season's mean station total across years."""
    if long_df.empty:
        return pd.DataFrame()
    station_yr_season = (
        long_df.groupby(["year", "station", "season"], as_index=False)
        .agg(seasonal_total_mm=("rainfall_mm", "sum"))
    )
    yr_season = (
        station_yr_season.groupby(["season", "year"], as_index=False)
        .agg(mean_seasonal_mm=("seasonal_total_mm", "mean"))
        .sort_values("year")
    )
    rows = []
    for season in SEASON_ORDER:
        grp = yr_season[yr_season["season"] == season]
        if grp.empty:
            continue
        res = analyze_series_trend(grp["year"].values, grp["mean_seasonal_mm"].values, alpha=alpha)
        rows.append(
            {
                "season": season,
                "years": res["n"],
                "mean_mm": float(grp["mean_seasonal_mm"].mean()),
                "sen_slope_mm_yr": round(res["sen_slope"], 3),
                "lr_slope_mm_yr": round(res["lr_slope"], 3),
                "lr_r2": round(res["lr_r2"], 3),
                "lr_p_value": round(res["lr_p_value"], 4),
                "mk_z": round(res["mk_z"], 3),
                "mk_p_value": round(res["mk_p_value"], 4),
                "mk_significant": res["mk_significant"],
                "trend_status": res["mk_trend"],
            }
        )
    return pd.DataFrame(rows)


def compute_station_trends(wide_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Compute annual rainfall trend tests for each monitoring station."""
    if wide_df.empty:
        return pd.DataFrame()
    rows = []
    for station, grp in wide_df.groupby("station"):
        grp_clean = grp.dropna(subset=["computed_total"]).sort_values("year")
        if len(grp_clean) < 3:
            continue
        res = analyze_series_trend(
            grp_clean["year"].values, grp_clean["computed_total"].values, alpha=alpha
        )
        rows.append(
            {
                "station": station,
                "years": res["n"],
                "mean_annual_mm": round(float(grp_clean["computed_total"].mean()), 1),
                "sen_slope_mm_yr": round(res["sen_slope"], 2),
                "lr_slope_mm_yr": round(res["lr_slope"], 2),
                "lr_r2": round(res["lr_r2"], 3),
                "lr_p_value": round(res["lr_p_value"], 4),
                "mk_z": round(res["mk_z"], 3),
                "mk_p_value": round(res["mk_p_value"], 4),
                "mk_significant": res["mk_significant"],
                "trend_status": res["mk_trend"],
            }
        )
    return pd.DataFrame(rows).sort_values("sen_slope_mm_yr", ascending=False).reset_index(drop=True)
