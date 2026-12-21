"""ML Forecasting (backtested time-series), K-Means Store Segmentation & Prescriptive Insights."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler


def _aggregate_time_series(df: pd.DataFrame, freq: str = "W") -> pd.Series:
    """Aggregate Revenue into a continuous, gap-free time series (D, W, or MS).

    Drops incomplete leading/trailing partial weeks or months (when enough full
    periods exist) so edge calendar truncation does not distort MAPE or lag models.
    """
    rule = {"D": "D", "W": "W-MON", "M": "MS", "ME": "MS"}.get(freq, "W-MON")
    indexed = df.set_index("Date").sort_index()
    s = indexed["Revenue"].resample(rule).sum().astype(float)

    if rule == "W-MON" and len(s) > 2:
        day_counts = indexed.index.normalize().to_series(index=indexed.index).resample(rule).nunique()
        full_mask = day_counts >= 7
        if int(full_mask.sum()) >= 10:
            s = s[full_mask]
    elif rule == "MS" and len(s) > 2:
        day_counts = indexed.index.normalize().to_series(index=indexed.index).resample(rule).nunique()
        expected_days = s.index.days_in_month
        # Only trim incomplete leading/trailing months if at least 10 full months remain
        edge_trim = pd.Series(True, index=s.index)
        if day_counts.iloc[0] < expected_days[0]:
            edge_trim.iloc[0] = False
        if day_counts.iloc[-1] < expected_days[-1]:
            edge_trim.iloc[-1] = False
        if int(edge_trim.sum()) >= 10:
            s = s[edge_trim]

    return s


def _damped_holt_fit_forecast(y: np.ndarray, horizon: int) -> np.ndarray:
    """Pure-NumPy/SciPy L-BFGS-B Damped Holt exponential smoothing (OS-DLL safe)."""
    n = len(y)
    if n < 3:
        return np.repeat(float(np.mean(y)), horizon)

    def sse(params: np.ndarray) -> float:
        alpha, beta, phi = params
        level = y[0]
        trend = y[1] - y[0]
        err = 0.0
        for t in range(1, n):
            pred = level + phi * trend
            err += (y[t] - pred) ** 2
            prev_level = level
            level = alpha * y[t] + (1.0 - alpha) * pred
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
        return float(err)

    res = minimize(
        sse,
        x0=np.array([0.35, 0.1, 0.90]),
        bounds=[(0.02, 0.98), (0.01, 0.8), (0.5, 0.99)],
        method="L-BFGS-B",
    )
    alpha, beta, phi = res.x
    level = y[0]
    trend = y[1] - y[0]
    for t in range(1, n):
        pred = level + phi * trend
        prev_level = level
        level = alpha * y[t] + (1.0 - alpha) * pred
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend

    fc = np.zeros(horizon)
    damp = 0.0
    for h in range(1, horizon + 1):
        damp += phi**h
        fc[h - 1] = level + damp * trend
    return np.clip(fc, 0.0, None)


def _moving_average_forecast(y: np.ndarray, horizon: int, window: int = 4) -> np.ndarray:
    w = max(2, min(window, len(y)))
    val = float(np.mean(y[-w:]))
    return np.repeat(max(0.0, val), horizon)


def _build_lag_features(series_vals: np.ndarray, idx: pd.DatetimeIndex, n_lags: int = 4) -> tuple[np.ndarray, np.ndarray]:
    X_rows, y_rows = [], []
    for t in range(n_lags, len(series_vals)):
        lags = series_vals[t - n_lags : t][::-1]
        ts = idx[t]
        feats = list(lags) + [
            float(np.mean(lags)),
            float(ts.month),
            float(ts.dayofweek),
            float(t),
        ]
        X_rows.append(feats)
        y_rows.append(series_vals[t])
    return np.array(X_rows, dtype=float), np.array(y_rows, dtype=float)


def _gbr_recursive_forecast(y: np.ndarray, idx: pd.DatetimeIndex, horizon: int, freq_rule: str) -> np.ndarray:
    n_lags = min(4, max(2, len(y) // 4))
    if len(y) < n_lags + 8:
        return _moving_average_forecast(y, horizon, window=4)

    X_tr, y_tr = _build_lag_features(y, idx, n_lags=n_lags)
    model = GradientBoostingRegressor(
        n_estimators=90, max_depth=3, learning_rate=0.06, random_state=42
    )
    model.fit(X_tr, y_tr)

    history = list(y.astype(float))
    future_idx = pd.date_range(start=idx[-1], periods=horizon + 1, freq=freq_rule)[1:]
    preds = []
    for step, ts in enumerate(future_idx):
        t = len(y) + step
        lags = history[-n_lags:][::-1]
        feat = np.array([list(lags) + [float(np.mean(lags)), float(ts.month), float(ts.dayofweek), float(t)]])
        p = float(max(0.0, model.predict(feat)[0]))
        preds.append(p)
        history.append(p)
    return np.array(preds)


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.abs(y_true) > 1e-6
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def forecast_retail_revenue(
    df: pd.DataFrame,
    freq: str = "W",
    horizon: int = 12,
    selected_model: str = "auto",
) -> dict[str, Any]:
    """Backtest & forecast retail revenue with confidence intervals across 3 models."""
    freq_rule = {"D": "D", "W": "W-MON", "M": "MS"}.get(freq, "W-MON")
    series = _aggregate_time_series(df, freq=freq)
    if len(series) < 8:
        raise ValueError(f"Need at least 8 historical {freq}-periods to forecast (found {len(series)}).")

    y_all = series.values
    idx_all = series.index
    test_len = max(3, min(12 if freq == "D" else (8 if freq == "W" else 4), len(series) // 4))
    y_train, y_test = y_all[:-test_len], y_all[-test_len:]
    idx_train = idx_all[:-test_len]

    models_bt = {
        "Moving Average": _moving_average_forecast(y_train, test_len, window=4),
        "Damped Holt ETS": _damped_holt_fit_forecast(y_train, test_len),
        "Gradient Boosting (Lag)": _gbr_recursive_forecast(y_train, idx_train, test_len, freq_rule),
    }

    metrics_rows = []
    for name, pred in models_bt.items():
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        mape = _safe_mape(y_test, pred)
        metrics_rows.append(
            {
                "Model": name,
                "MAPE (%)": round(mape, 2),
                "RMSE (₹ Cr)": round(rmse / 1e7, 2),
                "MAE (₹ Cr)": round(mae / 1e7, 2),
                "_rmse_raw": rmse,
            }
        )
    metrics_df = pd.DataFrame(metrics_rows).sort_values("MAPE (%)").reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["Model"])
    chosen = best_model_name if selected_model == "auto" else selected_model
    if chosen not in models_bt:
        chosen = best_model_name

    # Refit chosen model on full history
    if chosen == "Moving Average":
        fc_vals = _moving_average_forecast(y_all, horizon, window=4)
    elif chosen == "Damped Holt ETS":
        fc_vals = _damped_holt_fit_forecast(y_all, horizon)
    else:
        fc_vals = _gbr_recursive_forecast(y_all, idx_all, horizon, freq_rule)

    rmse_raw = float(metrics_df.loc[metrics_df["Model"] == chosen, "_rmse_raw"].iloc[0])
    # Widening prediction band (sqrt horizon scaling)
    horizon_steps = np.sqrt(np.arange(1, horizon + 1))
    margin = 1.96 * rmse_raw * (0.75 + 0.25 * horizon_steps)
    future_dates = pd.date_range(start=idx_all[-1], periods=horizon + 1, freq=freq_rule)[1:]

    hist_df = pd.DataFrame(
        {
            "Date": idx_all,
            "Revenue": y_all,
            "Revenue_Cr": y_all / 1e7,
            "Type": "Actual",
        }
    )
    fc_df = pd.DataFrame(
        {
            "Date": future_dates,
            "Forecast_Revenue": fc_vals,
            "Forecast_Cr": fc_vals / 1e7,
            "Lower_Cr": np.clip(fc_vals - margin, 0.0, None) / 1e7,
            "Upper_Cr": (fc_vals + margin) / 1e7,
        }
    )
    return {
        "chosen_model": chosen,
        "best_model": best_model_name,
        "history_df": hist_df,
        "forecast_df": fc_df,
        "metrics_df": metrics_df.drop(columns=["_rmse_raw"]),
        "test_periods": test_len,
        "projected_total_cr": float(fc_vals.sum() / 1e7),
        "avg_actual_cr": float(np.mean(y_all[-min(len(y_all), horizon) :]) / 1e7),
    }


def run_store_segmentation(store_df: pd.DataFrame, n_clusters: int = 3) -> dict[str, Any]:
    """Segment retail stores using standardized K-Means clustering + PCA projection."""
    if store_df is None or len(store_df) < 3:
        raise ValueError("At least 3 stores are required for clustering (clear store filter if narrowed).")

    k = max(2, min(int(n_clusters), len(store_df) - 1))
    feature_cols = [
        "Revenue",
        "Units_Sold",
        "Avg_Store_Rating",
        "Avg_Discount_Pct",
        "Promo_Rate_Pct",
        "Returning_Pct",
    ]
    X = store_df[feature_cols].fillna(0.0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 and k < len(store_df) else 0.0

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    out = store_df.copy()
    out["Cluster_ID"] = labels
    out["PCA_1"] = coords[:, 0]
    out["PCA_2"] = coords[:, 1]

    # Rank cluster names sensibly by average Revenue
    cluster_rev = out.groupby("Cluster_ID")["Revenue"].mean().sort_values(ascending=False)
    tier_names = ["Flagship Leaders", "Balanced Performers", "Growth Opportunities", "Watchlist / Turnaround"]
    name_map = {
        cid: tier_names[idx] if idx < len(tier_names) else f"Segment {idx + 1}"
        for idx, cid in enumerate(cluster_rev.index)
    }
    out["Segment"] = out["Cluster_ID"].map(name_map)

    profile = (
        out.groupby("Segment", as_index=False)
        .agg(
            Stores=("Store_Location", "count"),
            Avg_Revenue_Cr=("Revenue_Cr", "mean"),
            Avg_Units=("Units_Sold", "mean"),
            Avg_Rating=("Avg_Store_Rating", "mean"),
            Avg_Discount_Pct=("Avg_Discount_Pct", "mean"),
            Avg_Promo_Pct=("Promo_Rate_Pct", "mean"),
            Avg_Returning_Pct=("Returning_Pct", "mean"),
        )
        .sort_values("Avg_Revenue_Cr", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "clustered_df": out,
        "profile_df": profile,
        "silhouette_score": round(sil, 3),
        "pca_var_explained": round(float(pca.explained_variance_ratio_.sum() * 100.0), 1),
        "feature_cols": feature_cols,
    }


def generate_business_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Generate strictly data-backed executive business recommendations."""
    if df.empty:
        return []
    insights: list[dict[str, str]] = []

    # 1. Top & Bottom Store benchmark
    st_rev = df.groupby("Store_Location")["Revenue"].sum().sort_values(ascending=False)
    if len(st_rev) >= 2:
        top_s, bot_s = st_rev.index[0], st_rev.index[-1]
        gap_pct = (st_rev.iloc[0] - st_rev.iloc[-1]) / st_rev.iloc[-1] * 100.0
        insights.append(
            {
                "type": "info",
                "title": f"Top Store Outperforms Lowest by {gap_pct:.1f}%",
                "body": f"**{top_s}** leads with **₹{st_rev.iloc[0]/1e7:,.2f} Cr** in net revenue versus **{bot_s}** (**₹{st_rev.iloc[-1]/1e7:,.2f} Cr**). Replicate {top_s}'s category mix and promo timing in underperforming locations.",
            }
        )

    # 2. Discount leakage & elasticity check
    disc_loss = float(df["Discount_Amount"].sum()) / 1e7
    avg_disc = float(df["Discount_Percentage"].mean())
    d0 = df.loc[df["Discount_Percentage"] == 0, "Revenue"].mean()
    d20 = df.loc[df["Discount_Percentage"] >= 15, "Revenue"].mean()
    if pd.notna(d0) and pd.notna(d20) and d0 > 0:
        drop_pct = (d0 - d20) / d0 * 100.0
        insights.append(
            {
                "type": "warn",
                "title": f"Discount Leakage Totals ₹{disc_loss:,.2f} Cr (Avg {avg_disc:.1f}% Off)",
                "body": f"Transactions with ≥15% discount average **{drop_pct:.1f}% lower net revenue** per line item than full-price sales. Test capping steep discounts on high-demand SKUs to protect margin.",
            }
        )

    # 3. Promotion impact check
    promo_y = df.loc[df["Promo_Flag"] == 1, "Units_Sold"].mean()
    promo_n = df.loc[df["Promo_Flag"] == 0, "Units_Sold"].mean()
    if pd.notna(promo_y) and pd.notna(promo_n) and promo_n > 0:
        u_diff = (promo_y - promo_n) / promo_n * 100.0
        insights.append(
            {
                "type": "info",
                "title": f"Promotions Drive {u_diff:+.2f}% Difference in Avg Units/Transaction",
                "body": f"Promotional orders move **{promo_y:.2f}** units on average vs **{promo_n:.2f}** non-promo units. Pair promotions strictly with slower-moving inventory instead of applying them blanket-wide.",
            }
        )

    # 4. Holiday surge check
    if df["Holiday_Flag"].nunique() == 2:
        hol_rev = df.loc[df["Holiday_Flag"] == 1, "Revenue"].mean()
        reg_rev = df.loc[df["Holiday_Flag"] == 0, "Revenue"].mean()
        h_diff = (hol_rev - reg_rev) / reg_rev * 100.0 if reg_rev > 0 else 0.0
        insights.append(
            {
                "type": "info",
                "title": f"Holiday Transaction Avg Value: {h_diff:+.1f}% vs Regular Days",
                "body": f"Holiday orders average **₹{hol_rev/1e5:,.2f} L** vs **₹{reg_rev/1e5:,.2f} L** on regular days across **{(df['Holiday_Flag']==1).sum():,}** holiday transactions. Plan stock replenishment 3–4 weeks ahead of peak dates.",
            }
        )

    # 5. Low-stock revenue risk
    low_stock_df = df[df["Stock_On_Hand"] < 100]
    if not low_stock_df.empty:
        ls_cats = low_stock_df.groupby("Product_Category")["Revenue"].sum().sort_values(ascending=False)
        top_ls_cat = ls_cats.index[0]
        insights.append(
            {
                "type": "warn",
                "title": f"Low-Stock Alert: {len(low_stock_df):,} Records Below 100 Units On Hand",
                "body": f"**{top_ls_cat}** carries the highest revenue exposure (**₹{ls_cats.iloc[0]/1e7:,.2f} Cr**) in low-stock rows (`Stock_On_Hand < 100`). Prioritize automated reorder triggers for top-selling SKUs.",
            }
        )

    # 6. Payment mode leader
    pm = df.groupby("Payment_Mode")["Revenue"].sum().sort_values(ascending=False)
    if not pm.empty:
        share = pm.iloc[0] / (pm.sum() or 1.0) * 100.0
        insights.append(
            {
                "type": "info",
                "title": f"Leading Payment Mode: {pm.index[0]} ({share:.1f}% Share)",
                "body": f"**{pm.index[0]}** processes **₹{pm.iloc[0]/1e7:,.2f} Cr** in total net revenue. Ensure seamless checkout reliability and targeted cashback tie-ups for top digital modes.",
            }
        )

    # 7. Monthly revenue anomaly detection (z-score)
    monthly = df.groupby("Month")["Revenue"].sum()
    if len(monthly) >= 6:
        z = (monthly - monthly.mean()) / (monthly.std() or 1.0)
        peak_m = z.idxmax()
        low_m = z.idxmin()
        insights.append(
            {
                "type": "info",
                "title": f"Peak Month: {peak_m.strftime('%b %Y')} | Slowest Month: {low_m.strftime('%b %Y')}",
                "body": f"**{peak_m.strftime('%b %Y')}** reached **₹{monthly.loc[peak_m]/1e7:,.2f} Cr** (z={z.loc[peak_m]:+.2f}), while **{low_m.strftime('%b %Y')}** dipped to **₹{monthly.loc[low_m]/1e7:,.2f} Cr** (z={z.loc[low_m]:+.2f}).",
            }
        )

    return insights
