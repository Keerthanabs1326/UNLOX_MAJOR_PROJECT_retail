"""Module 1: Content Performance Tracker & KPI Aggregation."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from modules.data_preprocessing import compute_derived_metrics, compute_viral_coefficient


def filter_content(
    df: pd.DataFrame,
    date_range: tuple[date, date] | None = None,
    platforms: list[str] | None = None,
    topics: list[str] | None = None,
    content_types: list[str] | None = None,
) -> pd.DataFrame:
    """Apply interactive dashboard filters safely."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    out = df.copy()
    if date_range and len(date_range) == 2:
        start_ts = pd.Timestamp(date_range[0])
        end_ts = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        out = out[(out["posting_date"] >= start_ts) & (out["posting_date"] <= end_ts)]

    if platforms:
        out = out[out["platform"].isin(platforms)]
    if topics:
        out = out[out["topic"].isin(topics)]
    if content_types:
        out = out[out["content_type"].isin(content_types)]

    return out.reset_index(drop=True)


def compute_kpi_summary(
    df: pd.DataFrame,
    comments_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute core dashboard KPIs from active filtered content & comments."""
    if df is None or df.empty:
        return {
            "total_posts": 0,
            "total_impressions": 0,
            "total_reach": 0,
            "total_likes": 0,
            "total_comments": 0,
            "total_shares": 0,
            "total_saves": 0,
            "avg_engagement_rate": 0.0,
            "avg_retention_rate": 0.0,
            "follower_growth": 0,
            "avg_save_to_share": 0.0,
            "avg_viral_score": 0.0,
            "relatability_pct": 0.0,
        }

    rel_pct = 0.0
    if comments_df is not None and not comments_df.empty and "predicted_relatability" in comments_df.columns:
        valid_ids = set(df["content_id"].astype(str))
        sub_cmt = comments_df[comments_df["content_id"].astype(str).isin(valid_ids)]
        if sub_cmt.empty:
            sub_cmt = comments_df
        rel_pct = float((sub_cmt["predicted_relatability"] == "Relatable").mean() * 100.0)

    return {
        "total_posts": int(len(df)),
        "total_impressions": int(df["impressions"].sum()),
        "total_reach": int(df["reach"].sum()),
        "total_likes": int(df["likes"].sum()),
        "total_comments": int(df["comments"].sum()),
        "total_shares": int(df["shares"].sum()),
        "total_saves": int(df["saves"].sum()),
        "avg_engagement_rate": round(float(df["engagement_rate"].mean()), 2),
        "avg_retention_rate": round(float(df["retention_rate"].mean()), 2),
        "follower_growth": int(df["follower_growth"].sum()),
        "avg_save_to_share": round(float(df["save_to_share_ratio"].mean()), 2),
        "avg_viral_score": round(float(df["viral_score"].mean()), 3),
        "relatability_pct": round(rel_pct, 1),
    }


def get_performance_rankings(
    df: pd.DataFrame,
    sort_by: str = "viral_score",
    top_n: int = 20,
    ascending: bool = False,
) -> pd.DataFrame:
    """Return top- or bottom-ranked content items sorted by selected metric."""
    if df.empty:
        return df.copy()
    valid_sort = sort_by if sort_by in df.columns else "viral_score"
    cols = [
        "content_id",
        "posting_date",
        "platform",
        "topic",
        "content_type",
        "hook_type",
        "likes",
        "comments",
        "shares",
        "saves",
        "impressions",
        "reach",
        "retention_rate",
        "engagement_rate",
        "save_to_share_ratio",
        "viral_score",
        "viral_tier",
    ]
    present = [c for c in cols if c in df.columns]
    return df.sort_values(valid_sort, ascending=ascending).head(top_n)[present].reset_index(drop=True)


def get_grouped_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate performance metrics by topic, platform, content_type, or hook_type."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby(group_col, as_index=False)
        .agg(
            posts=("content_id", "count"),
            avg_engagement_rate=("engagement_rate", "mean"),
            avg_viral_score=("viral_score", "mean"),
            avg_retention_rate=("retention_rate", "mean"),
            avg_save_to_share=("save_to_share_ratio", "mean"),
            total_shares=("shares", "sum"),
            total_saves=("saves", "sum"),
            total_follower_growth=("follower_growth", "sum"),
        )
        .sort_values("avg_viral_score", ascending=False)
        .round(3)
        .reset_index(drop=True)
    )


def recompute_metrics(df: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Recalculate engagement rate, save-to-share ratio, and viral coefficient."""
    out = compute_derived_metrics(df)
    return compute_viral_coefficient(out, weights=weights)
