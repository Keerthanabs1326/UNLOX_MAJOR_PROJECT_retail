"""Dataset validation helpers for social content, comments, and trend uploads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

import config

# Aliases mapped to canonical schema names (case-insensitive)
CONTENT_COLUMN_ALIASES: dict[str, str] = {
    "id": "content_id",
    "post_id": "content_id",
    "video_id": "content_id",
    "date": "posting_date",
    "post_date": "posting_date",
    "published_at": "posting_date",
    "timestamp": "posting_date",
    "format": "content_type",
    "type": "content_type",
    "post_type": "content_type",
    "category": "topic",
    "theme": "topic",
    "struggle_topic": "topic",
    "like": "likes",
    "like_count": "likes",
    "comment": "comments",
    "comment_count": "comments",
    "share": "shares",
    "share_count": "shares",
    "save": "saves",
    "save_count": "saves",
    "bookmarks": "saves",
    "view": "views",
    "view_count": "views",
    "retention": "retention_rate",
    "avg_retention": "retention_rate",
    "followers": "follower_count",
    "net_followers": "follower_growth",
    "duration": "duration_seconds",
    "hook": "hook_type",
    "caption_type": "caption_style",
    "hour": "posting_hour",
    "posting_time": "posting_hour",
}

COMMENT_COLUMN_ALIASES: dict[str, str] = {
    "id": "comment_id",
    "post_id": "content_id",
    "video_id": "content_id",
    "text": "comment_text",
    "comment": "comment_text",
    "body": "comment_text",
    "message": "comment_text",
    "date": "comment_date",
    "sentiment": "true_sentiment",
    "relatability": "true_relatability",
}

RETAIL_COLUMN_SIGNATURES = {
    "store_id",
    "store_location",
    "product_id",
    "product_category",
    "unit_price",
    "units_sold",
    "total_sales",
    "discount_percentage",
    "stock_on_hand",
    "payment_mode",
}


@dataclass
class ValidationResult:
    """Structured outcome returned by dataset validators."""

    is_valid: bool
    dataset_type: str
    cleaned_df: pd.DataFrame | None = None
    rows_input: int = 0
    rows_valid: int = 0
    rows_rejected: int = 0
    duplicates_found: int = 0
    missing_values_filled: int = 0
    missing_columns: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_retail_mismatch: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "dataset_type": self.dataset_type,
            "rows_input": self.rows_input,
            "rows_valid": self.rows_valid,
            "rows_rejected": self.rows_rejected,
            "duplicates_found": self.duplicates_found,
            "missing_values_filled": self.missing_values_filled,
            "missing_columns": self.missing_columns,
            "errors": self.errors,
            "warnings": self.warnings,
            "is_retail_mismatch": self.is_retail_mismatch,
        }


def normalize_column_names(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    """Standardize header whitespace/casing and apply common alias mappings."""
    out = df.copy()
    renamed: dict[str, str] = {}
    for col in out.columns:
        clean = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        renamed[col] = aliases.get(clean, clean)
    out.columns = [renamed[c] for c in out.columns]
    return out


def detect_retail_schema(df: pd.DataFrame) -> bool:
    """Detect if an uploaded file appears to be retail sales data instead of social media data."""
    return detect_retail_schema_from_columns(list(df.columns))


def detect_retail_schema_from_columns(columns: list[Any]) -> bool:
    """Detect retail sales schema from header names alone (zero full-file parsing)."""
    lower_cols = {str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in columns}
    overlap = lower_cols.intersection(RETAIL_COLUMN_SIGNATURES)
    return len(overlap) >= 3


TREND_COLUMN_ALIASES: dict[str, str] = {
    "date": "week_start",
    "week": "week_start",
    "volume": "mention_volume",
    "mentions": "mention_volume",
    "engagement": "engagement_index",
    "tag": "hashtag",
}


def detect_dataset_type_from_columns(columns: list[Any]) -> str:
    """Infer dataset type from column headers alone.

    Returns one of: 'retail_mismatch', 'content', 'comments', 'trends', 'unknown'.
    """
    if not columns:
        return "unknown"
    if detect_retail_schema_from_columns(columns):
        return "retail_mismatch"

    clean_cols = {str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in columns}
    content_mapped = {CONTENT_COLUMN_ALIASES.get(c, c) for c in clean_cols}
    comment_mapped = {COMMENT_COLUMN_ALIASES.get(c, c) for c in clean_cols}
    trend_mapped = {TREND_COLUMN_ALIASES.get(c, c) for c in clean_cols}

    # Check strong signature signals first
    if "comment_text" in comment_mapped and not {"likes", "shares", "saves", "impressions"}.issubset(content_mapped):
        return "comments"
    if {"week_start", "hashtag", "mention_volume"}.issubset(trend_mapped):
        return "trends"
    content_score = len(content_mapped.intersection(set(config.REQUIRED_CONTENT_COLUMNS)))
    comment_score = len(comment_mapped.intersection({"comment_id", "content_id", "comment_text", "comment_date", "true_sentiment", "true_relatability"}))
    trend_score = len(trend_mapped.intersection({"week_start", "topic", "hashtag", "mention_volume", "engagement_index"}))

    scores = {"content": content_score, "comments": comment_score, "trends": trend_score}
    best = max(scores, key=lambda k: scores[k])
    if best == "content" and content_score >= 4:
        return "content"
    if best == "comments" and comment_score >= 2:
        return "comments"
    if best == "trends" and trend_score >= 3:
        return "trends"
    return "unknown"


def validate_content_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Validate and flag issues in a social media content performance table."""
    if df is None or df.empty:
        return ValidationResult(
            is_valid=False,
            dataset_type="content",
            errors=["The uploaded dataset is empty. Please provide a file with at least one content row."],
        )

    if detect_retail_schema(df):
        return ValidationResult(
            is_valid=False,
            dataset_type="content",
            rows_input=len(df),
            is_retail_mismatch=True,
            errors=[
                "Schema mismatch detected: this file looks like a retail sales dataset "
                "(columns such as Store_ID, Product_ID, Unit_Price, Units_Sold, Total_Sales). "
                "Retail sales columns cannot be used as social media engagement metrics."
            ],
        )

    work = normalize_column_names(df, CONTENT_COLUMN_ALIASES)
    missing_cols = [c for c in config.REQUIRED_CONTENT_COLUMNS if c not in work.columns]
    if missing_cols:
        return ValidationResult(
            is_valid=False,
            dataset_type="content",
            rows_input=len(df),
            missing_columns=missing_cols,
            errors=[
                f"Missing required column(s): {', '.join(missing_cols)}. "
                f"Download the sample CSV template to match the expected schema."
            ],
        )

    warnings: list[str] = []
    rows_input = len(work)

    # Deduplicate by content_id
    dup_mask = work["content_id"].astype(str).str.strip().duplicated(keep="first")
    duplicates_found = int(dup_mask.sum())
    if duplicates_found > 0:
        warnings.append(f"Removed {duplicates_found} duplicate content_id row(s) (kept first occurrence).")
        work = work.loc[~dup_mask].copy()

    # Validate posting_date
    parsed_dates = pd.to_datetime(work["posting_date"], errors="coerce", dayfirst=False)
    invalid_date_mask = parsed_dates.isna()
    rejected_dates = int(invalid_date_mask.sum())
    if rejected_dates > 0:
        warnings.append(f"Rejected {rejected_dates} row(s) with unparseable posting_date values.")
        work = work.loc[~invalid_date_mask].copy()
        parsed_dates = parsed_dates.loc[~invalid_date_mask]
    work["posting_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    if work.empty:
        return ValidationResult(
            is_valid=False,
            dataset_type="content",
            rows_input=rows_input,
            rows_rejected=rows_input,
            errors=["No valid rows remain after date validation."],
            warnings=warnings,
        )

    # Numeric coercion and non-negative enforcement
    numeric_cols = ["likes", "comments", "shares", "saves", "impressions", "reach", "views"]
    missing_filled = 0
    for col in numeric_cols:
        coerced = pd.to_numeric(work[col], errors="coerce")
        na_count = int(coerced.isna().sum())
        if na_count > 0:
            missing_filled += na_count
            warnings.append(f"Filled {na_count} missing/non-numeric value(s) in '{col}' with 0.")
        neg_count = int((coerced.fillna(0) < 0).sum())
        if neg_count > 0:
            warnings.append(f"Clamped {neg_count} negative value(s) in '{col}' to 0.")
        work[col] = coerced.fillna(0).clip(lower=0).round().astype(int)

    # Optional columns with sensible defaults
    defaults: dict[str, Any] = {
        "caption": "",
        "hashtags": "",
        "posting_hour": 18,
        "duration_seconds": 45,
        "hook_type": "Visual Hook",
        "caption_style": "Empathetic Story",
        "retention_rate": 0.0,
        "follower_count": 0,
        "follower_growth": 0,
        "data_source": "uploaded_user_data",
    }
    for col, val in defaults.items():
        if col not in work.columns:
            work[col] = val
        elif col in {"posting_hour", "duration_seconds", "retention_rate", "follower_count", "follower_growth"}:
            coerced = pd.to_numeric(work[col], errors="coerce")
            missing_filled += int(coerced.isna().sum())
            work[col] = coerced.fillna(val)

    # Clamp retention_rate to [0, 100] and posting_hour to [0, 23]
    work["retention_rate"] = work["retention_rate"].clip(0.0, 100.0).round(2)
    work["posting_hour"] = work["posting_hour"].clip(0, 23).round().astype(int)
    work["duration_seconds"] = work["duration_seconds"].clip(5, 3600).round().astype(int)

    return ValidationResult(
        is_valid=True,
        dataset_type="content",
        cleaned_df=work.reset_index(drop=True),
        rows_input=rows_input,
        rows_valid=len(work),
        rows_rejected=rejected_dates,
        duplicates_found=duplicates_found,
        missing_values_filled=missing_filled,
        warnings=warnings,
    )


def validate_comments_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Validate an uploaded audience comments dataset."""
    if df is None or df.empty:
        return ValidationResult(
            is_valid=False,
            dataset_type="comments",
            errors=["The uploaded comments file is empty."],
        )

    if detect_retail_schema(df):
        return ValidationResult(
            is_valid=False,
            dataset_type="comments",
            rows_input=len(df),
            is_retail_mismatch=True,
            errors=["Schema mismatch: uploaded file appears to be retail sales data, not audience comments."],
        )

    work = normalize_column_names(df, COMMENT_COLUMN_ALIASES)
    if "comment_id" not in work.columns:
        work["comment_id"] = [f"UP_CMT_{i+1:05d}" for i in range(len(work))]
    if "content_id" not in work.columns:
        work["content_id"] = "GENERAL"

    missing_cols = [c for c in config.REQUIRED_COMMENT_COLUMNS if c not in work.columns]
    if missing_cols:
        return ValidationResult(
            is_valid=False,
            dataset_type="comments",
            rows_input=len(df),
            missing_columns=missing_cols,
            errors=[f"Missing required comment column(s): {', '.join(missing_cols)}."],
        )

    rows_input = len(work)
    warnings: list[str] = []

    work["comment_text"] = work["comment_text"].fillna("").astype(str).str.strip()
    empty_mask = work["comment_text"] == ""
    empty_count = int(empty_mask.sum())
    if empty_count > 0:
        warnings.append(f"Dropped {empty_count} blank comment row(s).")
        work = work.loc[~empty_mask].copy()

    dup_mask = work["comment_id"].astype(str).str.strip().duplicated(keep="first")
    duplicates = int(dup_mask.sum())
    if duplicates > 0:
        warnings.append(f"Removed {duplicates} duplicate comment_id row(s).")
        work = work.loc[~dup_mask].copy()

    if "platform" not in work.columns:
        work["platform"] = "Instagram"
    if "topic" not in work.columns:
        work["topic"] = "General"
    if "comment_date" not in work.columns:
        work["comment_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    else:
        dt = pd.to_datetime(work["comment_date"], errors="coerce")
        work["comment_date"] = dt.fillna(pd.Timestamp.today()).dt.strftime("%Y-%m-%d")
    if "data_source" not in work.columns:
        work["data_source"] = "uploaded_user_data"

    if work.empty:
        return ValidationResult(
            is_valid=False,
            dataset_type="comments",
            rows_input=rows_input,
            rows_rejected=rows_input,
            errors=["No valid non-empty comments remained after validation."],
            warnings=warnings,
        )

    return ValidationResult(
        is_valid=True,
        dataset_type="comments",
        cleaned_df=work.reset_index(drop=True),
        rows_input=rows_input,
        rows_valid=len(work),
        rows_rejected=rows_input - len(work),
        duplicates_found=duplicates,
        warnings=warnings,
    )


def validate_trends_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Validate an uploaded historical hashtag/topic trend table."""
    if df is None or df.empty:
        return ValidationResult(
            is_valid=False,
            dataset_type="trends",
            errors=["The uploaded trends dataset is empty."],
        )

    work = normalize_column_names(df, TREND_COLUMN_ALIASES)
    required = ["week_start", "topic", "hashtag", "mention_volume"]
    missing = [c for c in required if c not in work.columns]
    if missing:
        return ValidationResult(
            is_valid=False,
            dataset_type="trends",
            rows_input=len(df),
            missing_columns=missing,
            errors=[f"Missing required trend column(s): {', '.join(missing)}."],
        )

    rows_input = len(work)
    dt = pd.to_datetime(work["week_start"], errors="coerce")
    bad_dates = int(dt.isna().sum())
    work = work.loc[~dt.isna()].copy()
    work["week_start"] = dt.loc[~dt.isna()].dt.strftime("%Y-%m-%d")
    work["mention_volume"] = pd.to_numeric(work["mention_volume"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
    if "engagement_index" not in work.columns:
        work["engagement_index"] = work["mention_volume"].astype(float) * 1.15
    else:
        work["engagement_index"] = pd.to_numeric(work["engagement_index"], errors="coerce").fillna(0.0)
    if "growth_rate_pct" not in work.columns:
        work["growth_rate_pct"] = 0.0
    else:
        work["growth_rate_pct"] = pd.to_numeric(work["growth_rate_pct"], errors="coerce").fillna(0.0)
    work["is_forecast"] = 0
    work["data_source"] = work.get("data_source", "uploaded_user_data")

    warnings = [f"Dropped {bad_dates} row(s) with invalid dates."] if bad_dates else []
    if work.empty:
        return ValidationResult(
            is_valid=False,
            dataset_type="trends",
            rows_input=rows_input,
            rows_rejected=rows_input,
            errors=["No valid rows remain after date parsing."],
        )

    return ValidationResult(
        is_valid=True,
        dataset_type="trends",
        cleaned_df=work.reset_index(drop=True),
        rows_input=rows_input,
        rows_valid=len(work),
        rows_rejected=rows_input - len(work),
        warnings=warnings,
    )
