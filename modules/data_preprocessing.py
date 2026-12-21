"""Data preprocessing, derived metrics, caption feature engineering, and Viral Coefficient computation."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

RELATABLE_CAPTION_KEYWORDS = {
    "pov",
    "literally",
    "relatable",
    "save this",
    "send this",
    "2am",
    "2 am",
    "burnout",
    "anxiety",
    "imposter",
    "overthinking",
    "tired",
    "lonely",
    "felt",
    "nobody warns",
    "nobody talks",
    "universal",
}


def clean_social_content(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types, deduplicate, standardize dates, and handle missing values safely."""
    out = df.copy()
    out["content_id"] = out["content_id"].astype(str).str.strip()
    out = out.drop_duplicates(subset=["content_id"], keep="first")

    out["posting_date"] = pd.to_datetime(out["posting_date"], errors="coerce")
    out = out.dropna(subset=["posting_date"])

    for col in ["likes", "comments", "shares", "saves", "impressions", "reach", "views"]:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).clip(lower=0).round().astype(int)

    for col, default in [
        ("retention_rate", 0.0),
        ("follower_count", 0),
        ("follower_growth", 0),
        ("posting_hour", 18),
        ("duration_seconds", 45),
    ]:
        if col not in out.columns:
            out[col] = default
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(default)

    out["retention_rate"] = out["retention_rate"].clip(0.0, 100.0).round(2)
    out["posting_hour"] = out["posting_hour"].clip(0, 23).round().astype(int)
    out["duration_seconds"] = out["duration_seconds"].clip(0, 7200).round().astype(int)

    for col, default in [
        ("platform", "Instagram"),
        ("topic", "General"),
        ("content_type", "Reel"),
        ("caption", ""),
        ("hashtags", ""),
        ("hook_type", "Visual Hook"),
        ("caption_style", "Empathetic Story"),
        ("data_source", "uploaded_user_data"),
    ]:
        if col not in out.columns:
            out[col] = default
        out[col] = out[col].fillna(default).astype(str).str.strip()

    return out.sort_values("posting_date").reset_index(drop=True)


def compute_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Engagement Rate (%) and Save-to-Share Ratio cleanly."""
    out = df.copy()
    total_eng = (
        out["likes"].astype(float)
        + out["comments"].astype(float)
        + out["shares"].astype(float)
        + out["saves"].astype(float)
    )
    # Denominator prefers Reach; falls back to Impressions, then Views, then 1
    denom = np.where(
        out["reach"] > 0,
        out["reach"].astype(float),
        np.where(out["impressions"] > 0, out["impressions"].astype(float), np.where(out["views"] > 0, out["views"].astype(float), 1.0)),
    )
    out["engagement_rate"] = np.round((total_eng / denom) * 100.0, 2)
    out["save_to_share_ratio"] = np.round(
        out["saves"].astype(float) / np.where(out["shares"] > 0, out["shares"].astype(float), 1.0),
        2,
    )
    return out


def _minmax_normalize(series: pd.Series) -> pd.Series:
    """Safe Min-Max normalization to [0, 1] handling constant series."""
    s = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    # Log1p compression prevents a single extreme outlier post from crushing all other scores near 0
    s_log = np.log1p(np.clip(s, a_min=0.0, a_max=None))
    min_v = float(s_log.min())
    max_v = float(s_log.max())
    if max_v - min_v <= 1e-12:
        return pd.Series(np.zeros(len(s)), index=series.index, dtype=float)
    return (s_log - min_v) / (max_v - min_v)


def compute_viral_coefficient(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    low_quantile: float = 0.33,
    high_quantile: float = 0.67,
) -> pd.DataFrame:
    """Compute configurable Viral Coefficient Score and tier labels.

    Normalization Method:
        log1p-transformed Min-Max scaling to [0, 1] across the active dataset.
        log1p dampens heavy-tailed social media outliers so typical posts remain
        differentiated instead of collapsing near zero.

    Default Formula:
        Viral Score = 0.35 * Norm(Shares) + 0.30 * Norm(Saves)
                    + 0.20 * Norm(Comments) + 0.15 * Norm(Likes)
    """
    out = df.copy()
    w = dict(config.DEFAULT_VIRAL_WEIGHTS)
    if weights:
        w.update(weights)
    w_sum = sum(max(0.0, float(v)) for v in w.values())
    if w_sum <= 0:
        w = dict(config.DEFAULT_VIRAL_WEIGHTS)
        w_sum = 1.0
    w_norm = {k: max(0.0, float(v)) / w_sum for k, v in w.items()}

    n_shares = _minmax_normalize(out["shares"])
    n_saves = _minmax_normalize(out["saves"])
    n_comments = _minmax_normalize(out["comments"])
    n_likes = _minmax_normalize(out["likes"])

    score = (
        w_norm["shares"] * n_shares
        + w_norm["saves"] * n_saves
        + w_norm["comments"] * n_comments
        + w_norm["likes"] * n_likes
    )
    out["viral_score"] = np.round(np.clip(score, 0.0, 1.0), 4)

    q_low = float(out["viral_score"].quantile(low_quantile)) if len(out) >= 3 else 0.33
    q_high = float(out["viral_score"].quantile(high_quantile)) if len(out) >= 3 else 0.67
    if q_high <= q_low:
        q_low, q_high = 0.33, 0.67

    out["viral_tier"] = np.where(
        out["viral_score"] >= q_high,
        "High",
        np.where(out["viral_score"] >= q_low, "Medium", "Low"),
    )
    return out


def engineer_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free pre-publish and exposure features for ML prediction.

    NOTE: Does NOT include raw likes/comments/shares/saves or engagement_rate/
    save_to_share_ratio because those directly enter the Viral Score formula.
    """
    out = df.copy()
    dt = pd.to_datetime(out["posting_date"], errors="coerce")
    out["day_of_week"] = dt.dt.dayofweek.fillna(0).astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = dt.dt.month.fillna(1).astype(int)
    out["is_prime_time"] = out["posting_hour"].isin([18, 19, 20, 21]).astype(int)

    caption_str = out["caption"].fillna("").astype(str)
    out["caption_length"] = caption_str.str.len()
    out["caption_word_count"] = caption_str.str.split().str.len()
    out["has_question"] = caption_str.str.contains(r"\?", regex=True).astype(int)
    out["relatable_keyword_count"] = caption_str.str.lower().apply(
        lambda txt: sum(1 for kw in RELATABLE_CAPTION_KEYWORDS if kw in txt)
    )
    out["hashtag_count"] = out["hashtags"].fillna("").astype(str).apply(lambda s: s.count("#"))
    out["log_impressions"] = np.log1p(np.clip(pd.to_numeric(out["impressions"], errors="coerce").fillna(0), 0, None))
    out["log_followers"] = np.log1p(np.clip(pd.to_numeric(out["follower_count"], errors="coerce").fillna(0), 0, None))
    out["is_short_form"] = out["content_type"].isin(["Reel", "Short"]).astype(int)
    return out
