"""Chronological machine-learning and baseline rainfall forecasting models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


FEATURE_COLS = [
    "year_idx",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_3",
]


def prepare_monthly_series(
    long_df: pd.DataFrame,
    target_name: str = "All Stations (Lahore Network Mean)",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build a chronologically ordered monthly rainfall series for a station or the Lahore network.

    Returns (series_df, diagnostics).
    """
    if long_df.empty:
        return pd.DataFrame(), {"valid_months": 0, "missing_months": 0, "sufficient": False}

    if target_name.startswith("All Stations"):
        monthly = (
            long_df.groupby(["year", "month_num", "date"], as_index=False)
            .agg(rainfall_mm=("rainfall_mm", "mean"))
            .sort_values("date")
            .reset_index(drop=True)
        )
    else:
        sub = long_df[long_df["station"] == target_name]
        monthly = (
            sub.groupby(["year", "month_num", "date"], as_index=False)
            .agg(rainfall_mm=("rainfall_mm", "mean"))
            .sort_values("date")
            .reset_index(drop=True)
        )

    valid_count = int(monthly["rainfall_mm"].notna().sum())
    missing_count = int(monthly["rainfall_mm"].isna().sum())

    # Check continuity (gaps in monthly sequence)
    if not monthly.empty:
        full_dates = pd.date_range(monthly["date"].min(), monthly["date"].max(), freq="MS")
        expected_months = len(full_dates)
    else:
        expected_months = 0

    sufficient = valid_count >= 36  # At least 3 full years of monthly observations
    diagnostics = {
        "valid_months": valid_count,
        "missing_months": missing_count,
        "expected_months": expected_months,
        "continuity_pct": (valid_count / expected_months * 100.0) if expected_months > 0 else 0.0,
        "sufficient": sufficient,
        "start_date": monthly["date"].min() if not monthly.empty else None,
        "end_date": monthly["date"].max() if not monthly.empty else None,
    }
    return monthly, diagnostics


def _build_supervised_features(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Create lag and cyclical calendar features strictly from past observations."""
    df = monthly_df.sort_values("date").reset_index(drop=True).copy()
    df["rainfall_filled"] = df["rainfall_mm"].interpolate(method="linear", limit=2)
    base_year = int(df["year"].min())

    df["year_idx"] = df["year"] - base_year
    df["month_sin"] = np.sin(2.0 * math.pi * df["month_num"] / 12.0)
    df["month_cos"] = np.cos(2.0 * math.pi * df["month_num"] / 12.0)
    df["lag_1"] = df["rainfall_filled"].shift(1)
    df["lag_2"] = df["rainfall_filled"].shift(2)
    df["lag_3"] = df["rainfall_filled"].shift(3)
    df["lag_12"] = df["rainfall_filled"].shift(12)
    df["rolling_3"] = df["rainfall_filled"].shift(1).rolling(3).mean()

    sup = df.dropna(subset=FEATURE_COLS + ["rainfall_mm"]).reset_index(drop=True)
    return sup


def train_and_evaluate_models(
    monthly_df: pd.DataFrame,
    train_ratio: float = 0.8,
    forecast_horizon_months: int = 12,
) -> dict[str, Any]:
    """
    Train Random Forest, Gradient Boosting, and Seasonal Climatology Baseline
    using a strict chronological train/test split (no future leakage).
    """
    sup = _build_supervised_features(monthly_df)
    if len(sup) < 24:
        return {
            "ok": False,
            "error": (
                f"Only {len(sup)} complete lagged monthly observations are available after creating "
                "12-month lag features. At least 24 observations are required for reliable chronological evaluation."
            ),
        }

    split_idx = max(12, min(len(sup) - 4, int(len(sup) * train_ratio)))
    train_df = sup.iloc[:split_idx].copy()
    test_df = sup.iloc[split_idx:].copy()

    x_train = train_df[FEATURE_COLS].values
    y_train = train_df["rainfall_mm"].values
    x_test = test_df[FEATURE_COLS].values
    y_test = test_df["rainfall_mm"].values

    # 1. Baseline: Seasonal Monthly Climatology from training set only
    month_means = train_df.groupby("month_num")["rainfall_mm"].mean().to_dict()
    global_mean = float(np.mean(y_train))
    baseline_pred = np.array([month_means.get(int(m), global_mean) for m in test_df["month_num"]])

    # 2. Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(x_train, y_train)
    rf_pred = np.clip(rf.predict(x_test), 0.0, None)

    # 3. Gradient Boosting Regressor
    gbr = GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
    )
    gbr.fit(x_train, y_train)
    gbr_pred = np.clip(gbr.predict(x_test), 0.0, None)

    def _metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
        rmse = float(root_mean_squared_error(y_true, y_hat))
        mae = float(mean_absolute_error(y_true, y_hat))
        r2 = float(r2_score(y_true, y_hat)) if len(y_true) >= 2 and np.var(y_true) > 0 else float("nan")
        return {"RMSE": rmse, "MAE": mae, "R2": r2}

    metrics_df = pd.DataFrame(
        [
            {"Model": "Random Forest", **_metrics(y_test, rf_pred)},
            {"Model": "Gradient Boosting", **_metrics(y_test, gbr_pred)},
            {"Model": "Seasonal Baseline", **_metrics(y_test, baseline_pred)},
        ]
    ).sort_values("RMSE").reset_index(drop=True)

    test_results = test_df[["date", "year", "month_num", "rainfall_mm"]].copy()
    test_results = test_results.rename(columns={"rainfall_mm": "Actual"})
    test_results["Random Forest"] = rf_pred
    test_results["Gradient Boosting"] = gbr_pred
    test_results["Seasonal Baseline"] = baseline_pred

    # Refit on full available supervised series for recursive future estimates
    x_all = sup[FEATURE_COLS].values
    y_all = sup["rainfall_mm"].values
    rf_full = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42).fit(x_all, y_all)
    gbr_full = GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
    ).fit(x_all, y_all)
    full_month_means = sup.groupby("month_num")["rainfall_mm"].mean().to_dict()

    future_df = _recursive_forecast(
        monthly_df,
        rf_full,
        gbr_full,
        full_month_means,
        horizon=forecast_horizon_months,
    )

    return {
        "ok": True,
        "train_df": train_df,
        "test_results": test_results,
        "metrics_df": metrics_df,
        "future_df": future_df,
        "feature_importance": pd.DataFrame(
            {"Feature": FEATURE_COLS, "Importance": rf_full.feature_importances_}
        ).sort_values("Importance", ascending=False),
    }


def _recursive_forecast(
    monthly_df: pd.DataFrame,
    rf_model: RandomForestRegressor,
    gbr_model: GradientBoostingRegressor,
    month_means: dict[int, float],
    horizon: int = 12,
) -> pd.DataFrame:
    """Generate recursive multi-step monthly model predictions."""
    clean = monthly_df.dropna(subset=["rainfall_mm"]).sort_values("date").reset_index(drop=True)
    base_year = int(clean["year"].min())
    history_rf = list(clean["rainfall_mm"].astype(float).values)
    history_gbr = list(clean["rainfall_mm"].astype(float).values)
    last_date = pd.Timestamp(clean["date"].iloc[-1])

    rows = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.DateOffset(months=step)
        yr = int(next_date.year)
        m_num = int(next_date.month)
        yr_idx = yr - base_year
        m_sin = math.sin(2.0 * math.pi * m_num / 12.0)
        m_cos = math.cos(2.0 * math.pi * m_num / 12.0)

        def _make_x(hist: list[float]) -> np.ndarray:
            lag1 = hist[-1]
            lag2 = hist[-2]
            lag3 = hist[-3]
            lag12 = hist[-12] if len(hist) >= 12 else month_means.get(m_num, float(np.mean(hist)))
            roll3 = float(np.mean(hist[-3:]))
            return np.array([[yr_idx, m_sin, m_cos, lag1, lag2, lag3, lag12, roll3]])

        pred_rf = float(max(0.0, rf_model.predict(_make_x(history_rf))[0]))
        pred_gbr = float(max(0.0, gbr_model.predict(_make_x(history_gbr))[0]))
        pred_base = float(month_means.get(m_num, float(np.mean(history_rf))))

        history_rf.append(pred_rf)
        history_gbr.append(pred_gbr)

        rows.append(
            {
                "date": next_date,
                "year": yr,
                "month_num": m_num,
                "Random Forest": pred_rf,
                "Gradient Boosting": pred_gbr,
                "Seasonal Baseline": pred_base,
            }
        )

    return pd.DataFrame(rows)
