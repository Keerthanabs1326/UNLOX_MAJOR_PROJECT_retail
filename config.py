"""Central configuration for The Data-Driven Social Engagement Initiative."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR: Path = DATA_DIR / "synthetic"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"
DATABASE_DIR: Path = BASE_DIR / "database"
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
DOCS_DIR: Path = BASE_DIR / "docs"
REFERENCE_DIR: Path = DOCS_DIR / "reference"

for _directory in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    EXTERNAL_DATA_DIR,
    DATABASE_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    DOCS_DIR,
    REFERENCE_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# Reference file paths (Retail dataset kept strictly separate from social analytics)
PROJECT_SPEC_PDF: Path = REFERENCE_DIR / "Data_Science_Major_Project_December.pdf"
RETAIL_REFERENCE_XLSX: Path = EXTERNAL_DATA_DIR / "4877028-Retail_Sales_Data.xlsx"

# Database configuration (SQLite default; PostgreSQL-compatible URL supported via env)
DEFAULT_SQLITE_PATH: Path = DATABASE_DIR / "social_engagement.db"
DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}")

# Synthetic dataset file paths
SYNTHETIC_CONTENT_CSV: Path = SYNTHETIC_DATA_DIR / "synthetic_social_content.csv"
SYNTHETIC_COMMENTS_CSV: Path = SYNTHETIC_DATA_DIR / "synthetic_audience_comments.csv"
SYNTHETIC_TRENDS_CSV: Path = SYNTHETIC_DATA_DIR / "synthetic_hashtag_trends.csv"
SYNTHETIC_AB_EXPERIMENTS_CSV: Path = SYNTHETIC_DATA_DIR / "synthetic_ab_experiments.csv"
SYNTHETIC_CONTENT_SERIES_CSV: Path = SYNTHETIC_DATA_DIR / "example_content_series.csv"

# Model artifact paths
VIRALITY_MODEL_PATH: Path = MODELS_DIR / "virality_best_model.joblib"
VIRALITY_METADATA_PATH: Path = MODELS_DIR / "virality_model_metadata.json"
SENTIMENT_MODEL_PATH: Path = MODELS_DIR / "sentiment_tfidf_model.joblib"
RELATABILITY_MODEL_PATH: Path = MODELS_DIR / "relatability_tfidf_model.joblib"
NLP_METADATA_PATH: Path = MODELS_DIR / "nlp_model_metadata.json"

# Optional external API credentials (read strictly from environment variables)
INSTAGRAM_ACCESS_TOKEN: str = os.getenv("INSTAGRAM_ACCESS_TOKEN", "")
INSTAGRAM_BUSINESS_ACCOUNT_ID: str = os.getenv("INSTAGRAM_BUSINESS_ACCOUNT_ID", "")
YOUTUBE_API_KEY: str = os.getenv("YOUTUBE_API_KEY", "")
YOUTUBE_CHANNEL_ID: str = os.getenv("YOUTUBE_CHANNEL_ID", "")

# Application metadata
APP_TITLE: str = "The Data-Driven Social Engagement Initiative"
APP_SUBTITLE: str = "Evidence-Based Content Analytics, Virality Modeling, NLP Relatability & Trend Forecasting"
APP_VERSION: str = "1.0.0"

# Default Viral Coefficient weights (must sum to 1.0)
DEFAULT_VIRAL_WEIGHTS: dict[str, float] = {
    "shares": 0.35,
    "saves": 0.30,
    "comments": 0.20,
    "likes": 0.15,
}

# Domain vocabularies
PLATFORMS: list[str] = ["Instagram", "YouTube"]
CONTENT_TYPES: list[str] = ["Reel", "Short", "Carousel", "Long-Form Video", "Static Post"]
TOPICS: list[str] = [
    "Social Anxiety",
    "Burnout & Work-Life Balance",
    "Dating & Relationships",
    "Imposter Syndrome",
    "Financial Stress",
    "Friendship & Loneliness",
    "Overthinking & Self-Doubt",
    "Productivity & Procrastination",
]
HOOK_TYPES: list[str] = ["Visual Hook", "Text Hook", "Question Hook", "Story Hook"]
CAPTION_STYLES: list[str] = [
    "Empathetic Story",
    "Relatable One-Liner",
    "Listicle / Tips",
    "Direct Question CTA",
    "Myth-Busting",
]

# Design palette (consistent across Streamlit CSS, Plotly & Matplotlib)
PALETTE: dict[str, str] = {
    "primary": "#4F46E5",
    "primary_light": "#818CF8",
    "secondary": "#0D9488",
    "accent": "#F59E0B",
    "danger": "#E11D48",
    "success": "#10B981",
    "info": "#0284C7",
    "slate": "#475569",
    "ink": "#0F172A",
    "muted": "#64748B",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
}

COLORWAY: list[str] = [
    "#4F46E5",
    "#0D9488",
    "#F59E0B",
    "#E11D48",
    "#0284C7",
    "#7C3AED",
    "#10B981",
    "#EA580C",
]

# Required canonical columns for uploaded content CSV/Excel files
REQUIRED_CONTENT_COLUMNS: list[str] = [
    "content_id",
    "platform",
    "topic",
    "content_type",
    "posting_date",
    "likes",
    "comments",
    "shares",
    "saves",
    "impressions",
    "reach",
    "views",
]

OPTIONAL_CONTENT_COLUMNS: list[str] = [
    "caption",
    "posting_hour",
    "duration_seconds",
    "hook_type",
    "caption_style",
    "retention_rate",
    "follower_count",
    "follower_growth",
    "hashtags",
    "data_source",
]

REQUIRED_COMMENT_COLUMNS: list[str] = ["comment_id", "content_id", "comment_text"]
