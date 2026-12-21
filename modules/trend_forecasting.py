"""Module 7: Trend Forecasting & Emerging Topic Detection.

Uses moving averages and statsmodels Holt-Winters / Exponential Smoothing
(with automatic check for optional Prophet if installed) to forecast topic
interest and flag rising hashtags before peak saturation.

Simulated/synthetic trends are always clearly labeled as such.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt

    _HAS_STATSMODELS_HW = True
except Exception:
    ExponentialSmoothing = None  # type: ignore[assignment]
    Holt = None  # type: ignore[assignment]
    _HAS_STATSMODELS_HW = False


def _fit_holt_damped_numpy(y: np.ndarray, horizon: int) -> tuple[np.ndarray, float]:
    """Pure NumPy/SciPy Damped Holt Linear Exponential Smoothing (exact recurrence)."""
    n = len(y)

    def _run(params: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        alpha, beta, phi = params
        level = float(y[0])
        trend = float(y[1] - y[0]) if n > 1 else 0.0
        fitted = np.empty(n, dtype=float)
        fitted[0] = level
        for t in range(1, n):
            pred = level + phi * trend
            fitted[t] = pred
            new_level = alpha * y[t] + (1.0 - alpha) * pred
            trend = beta * (new_level - level) + (1.0 - beta) * phi * trend
            level = new_level
        sse = float(np.sum((y - fitted) ** 2))
        return sse, fitted, np.array([level, trend, phi], dtype=float)

    res = minimize(
        lambda p: _run(p)[0],
        x0=np.array([0.35, 0.15, 0.90]),
        bounds=[(0.05, 0.95), (0.01, 0.80), (0.75, 0.99)],
        method="L-BFGS-B",
    )
    _, fitted, state = _run(res.x)
    level, trend, phi = state
    fc = np.array(
        [level + trend * sum(phi**k for k in range(1, h + 1)) for h in range(1, horizon + 1)],
        dtype=float,
    )
    resid_std = float(np.std(y - fitted))
    return fc, resid_std


def _fit_holt_winters_numpy(y: np.ndarray, horizon: int, period: int = 12) -> tuple[np.ndarray, float]:
    """Pure NumPy/SciPy Additive Holt-Winters Seasonal ETS (exact recurrence)."""
    n = len(y)
    init_level = float(np.mean(y[:period]))
    init_trend = float(np.mean(y[period : 2 * period]) - init_level) / period if n >= 2 * period else 0.0
    init_season = (y[:period] - init_level).astype(float)

    def _run(params: np.ndarray) -> tuple[float, np.ndarray, float, float, np.ndarray]:
        alpha, beta, gamma = params
        level = init_level
        trend = init_trend
        season = init_season.copy()
        fitted = np.empty(n, dtype=float)
        for t in range(n):
            s_idx = t % period
            pred = level + trend + season[s_idx]
            fitted[t] = pred
            last_level = level
            level = alpha * (y[t] - season[s_idx]) + (1.0 - alpha) * (level + trend)
            trend = beta * (level - last_level) + (1.0 - beta) * trend
            season[s_idx] = gamma * (y[t] - level) + (1.0 - gamma) * season[s_idx]
        return float(np.sum((y - fitted) ** 2)), fitted, level, trend, season

    res = minimize(
        lambda p: _run(p)[0],
        x0=np.array([0.30, 0.10, 0.20]),
        bounds=[(0.05, 0.90), (0.01, 0.60), (0.01, 0.60)],
        method="L-BFGS-B",
    )
    _, fitted, level, trend, season = _run(res.x)
    fc = np.array(
        [level + (h + 1) * trend + season[(n + h) % period] for h in range(horizon)],
        dtype=float,
    )
    resid_std = float(np.std(y - fitted))
    return fc, resid_std


def compute_topic_growth_summary(trends_df: pd.DataFrame) -> pd.DataFrame:
    """Rank topics by recent momentum, overall growth rate, and average engagement index."""
    if trends_df is None or trends_df.empty:
        return pd.DataFrame()
    hist = trends_df[trends_df.get("is_forecast", 0) == 0].copy() if "is_forecast" in trends_df.columns else trends_df.copy()
    if hist.empty:
        return pd.DataFrame()

    hist["week_start"] = pd.to_datetime(hist["week_start"], errors="coerce")
    hist = hist.dropna(subset=["week_start"]).sort_values(["topic", "week_start"])

    rows: list[dict[str, Any]] = []
    for topic, grp in hist.groupby("topic"):
        vols = grp["mention_volume"].to_numpy(dtype=float)
        if len(vols) < 4:
            growth_pct = 0.0
            recent_4w = float(vols.mean())
            prev_4w = float(vols.mean())
        else:
            split = min(4, len(vols) // 2)
            recent_4w = float(vols[-split:].mean())
            prev_4w = float(vols[-2 * split : -split].mean())
            growth_pct = ((recent_4w - prev_4w) / max(prev_4w, 1.0)) * 100.0

        # Long-horizon linear slope normalized to % per month
        x = np.arange(len(vols), dtype=float)
        slope = float(np.polyfit(x, vols, 1)[0]) if len(vols) >= 3 else 0.0
        if growth_pct >= 8.0 or slope > 6.0:
            status = "Rising Fast"
        elif growth_pct >= 2.0 or slope > 1.5:
            status = "Emerging"
        elif growth_pct <= -4.0 or slope < -1.5:
            status = "Cooling"
        else:
            status = "Steady"

        rows.append(
            {
                "topic": str(topic),
                "hashtag": str(grp["hashtag"].iloc[0]),
                "weeks_observed": int(len(grp)),
                "latest_volume": int(vols[-1]),
                "recent_4w_avg": round(recent_4w, 1),
                "prev_4w_avg": round(prev_4w, 1),
                "momentum_pct": round(growth_pct, 2),
                "weekly_slope": round(slope, 2),
                "avg_engagement_index": round(float(grp["engagement_index"].mean()), 1),
                "trend_status": status,
                "data_source": str(grp["data_source"].iloc[0]) if "data_source" in grp.columns else "synthetic_demo",
            }
        )

    return pd.DataFrame(rows).sort_values("momentum_pct", ascending=False).reset_index(drop=True)


def forecast_topic_series(
    trends_df: pd.DataFrame,
    topic: str,
    horizon_weeks: int = 8,
    method: str = "holt_damped",
) -> dict[str, Any]:
    """Forecast weekly mention volume for a single topic using statistical time-series models."""
    hist = trends_df.copy()
    if "is_forecast" in hist.columns:
        hist = hist[hist["is_forecast"] == 0]
    hist = hist[hist["topic"] == topic].copy()
    hist["week_start"] = pd.to_datetime(hist["week_start"], errors="coerce")
    hist = hist.dropna(subset=["week_start"]).sort_values("week_start").reset_index(drop=True)

    if len(hist) < 6:
        raise ValueError(f"Topic '{topic}' has only {len(hist)} weeks of data; at least 6 weeks are needed to forecast.")

    y = hist["mention_volume"].to_numpy(dtype=float)
    hist["ma_4w"] = hist["mention_volume"].rolling(window=4, min_periods=1).mean().round(1)
    last_date = hist["week_start"].iloc[-1]
    future_dates = [last_date + pd.Timedelta(weeks=i + 1) for i in range(horizon_weeks)]
    hashtag = str(hist["hashtag"].iloc[0])
    source = str(hist["data_source"].iloc[0]) if "data_source" in hist.columns else "synthetic_demo"

    model_label = "Damped Holt Linear Trend"
    resid_std = float(np.std(np.diff(y))) if len(y) > 2 else max(10.0, float(np.mean(y) * 0.1))

    if method == "moving_average":
        model_label = "4-Week Moving Average (Baseline)"
        ma_val = float(y[-4:].mean())
        fc_vals = np.repeat(ma_val, horizon_weeks)
        resid_std = float(np.std(y - hist["ma_4w"].to_numpy(dtype=float)))
    elif method == "holt_winters" and len(y) >= 24:
        if _HAS_STATSMODELS_HW:
            try:
                model = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=12, damped_trend=True).fit()
                fc_vals = np.asarray(model.forecast(horizon_weeks), dtype=float)
                resid_std = float(np.std(model.resid))
                model_label = "Holt-Winters Seasonal ETS (statsmodels, period=12w)"
            except Exception:
                fc_vals, resid_std = _fit_holt_winters_numpy(y, horizon_weeks, period=12)
                model_label = "Holt-Winters Seasonal ETS (SciPy L-BFGS-B, period=12w)"
        else:
            fc_vals, resid_std = _fit_holt_winters_numpy(y, horizon_weeks, period=12)
            model_label = "Holt-Winters Seasonal ETS (SciPy L-BFGS-B, period=12w)"
    else:
        if _HAS_STATSMODELS_HW:
            try:
                model = Holt(y, damped_trend=True).fit()
                fc_vals = np.asarray(model.forecast(horizon_weeks), dtype=float)
                resid_std = float(np.std(model.resid))
                model_label = "Damped Holt Linear Trend (statsmodels)"
            except Exception:
                fc_vals, resid_std = _fit_holt_damped_numpy(y, horizon_weeks)
                model_label = "Damped Holt Linear Trend (SciPy L-BFGS-B)"
        else:
            fc_vals, resid_std = _fit_holt_damped_numpy(y, horizon_weeks)
            model_label = "Damped Holt Linear Trend (SciPy L-BFGS-B)"

    # Approximate expanding 90% prediction intervals
    z_90 = 1.645
    fc_rows: list[dict[str, Any]] = []
    for i, dt in enumerate(future_dates):
        pred = max(0.0, float(fc_vals[i]))
        band = z_90 * resid_std * np.sqrt(1 + i * 0.25)
        fc_rows.append(
            {
                "week_start": dt,
                "topic": topic,
                "hashtag": hashtag,
                "mention_volume": round(pred, 1),
                "forecast_lower": round(max(0.0, pred - band), 1),
                "forecast_upper": round(pred + band, 1),
                "is_forecast": 1,
                "data_source": source,
            }
        )

    forecast_df = pd.DataFrame(fc_rows)
    projected_change_pct = round(
        ((float(forecast_df["mention_volume"].iloc[-1]) - float(y[-1])) / max(float(y[-1]), 1.0)) * 100.0,
        2,
    )

    return {
        "topic": topic,
        "hashtag": hashtag,
        "model_label": model_label,
        "history_df": hist,
        "forecast_df": forecast_df,
        "current_volume": float(y[-1]),
        "final_forecast_volume": float(forecast_df["mention_volume"].iloc[-1]),
        "projected_change_pct": projected_change_pct,
        "is_simulated": "synthetic" in source.lower() or "demo" in source.lower(),
    }
