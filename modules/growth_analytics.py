"""Module 6: Growth Analytics & Topic-to-Follower Correlation Helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def compute_topic_growth_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each struggle topic's relationship with follower growth and Save-to-Share ratio."""
    if df is None or df.empty:
        return pd.DataFrame()
    agg = (
        df.groupby("topic", as_index=False)
        .agg(
            posts=("content_id", "count"),
            avg_follower_growth=("follower_growth", "mean"),
            total_follower_growth=("follower_growth", "sum"),
            avg_viral_score=("viral_score", "mean"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_save_to_share=("save_to_share_ratio", "mean"),
            avg_retention=("retention_rate", "mean"),
        )
        .sort_values("total_follower_growth", ascending=False)
        .round(3)
        .reset_index(drop=True)
    )
    return agg


def compute_metric_correlations_with_target(
    df: pd.DataFrame,
    target_col: str = "follower_growth",
) -> pd.DataFrame:
    """Compute Pearson correlation r and p-value of engagement drivers against follower growth."""
    if df is None or df.empty or target_col not in df.columns:
        return pd.DataFrame()
    candidates = [
        "shares",
        "saves",
        "comments",
        "likes",
        "impressions",
        "reach",
        "retention_rate",
        "engagement_rate",
        "viral_score",
    ]
    rows: list[dict[str, Any]] = []
    for col in candidates:
        if col not in df.columns or col == target_col:
            continue
        pair = df[[col, target_col]].dropna()
        if len(pair) < 5 or pair[col].std() == 0 or pair[target_col].std() == 0:
            continue
        r, p = stats.pearsonr(pair[col], pair[target_col])
        rows.append(
            {
                "metric": col,
                "pearson_r": round(float(r), 4),
                "p_value": round(float(p), 6),
                "significant_0_05": bool(p < 0.05),
                "strength": (
                    "Strong" if abs(r) >= 0.7 else ("Moderate" if abs(r) >= 0.4 else "Weak")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("pearson_r", ascending=False).reset_index(drop=True)
