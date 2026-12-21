"""Automated pytest suite verifying validation, database, ML, NLP, A/B testing, forecasting, and reports."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from database.db_connection import DatabaseManager
from modules.ab_testing import run_ab_test, run_chi_square_test, run_preset_experiments
from modules.data_collection import (
    InstagramGraphAPIClient,
    YouTubeDataAPIClient,
    generate_synthetic_comments,
    generate_synthetic_social_content,
    generate_synthetic_trends,
)
from modules.data_preprocessing import (
    clean_social_content,
    compute_derived_metrics,
    compute_viral_coefficient,
    engineer_ml_features,
)
from modules.performance_tracker import compute_kpi_summary, filter_content, get_performance_rankings
from modules.recommendation_engine import generate_7day_content_calendar, generate_strategy_insights
from modules.relatability_analysis import (
    analyze_comments_batch,
    detect_linguistic_triggers,
    train_relatability_model,
)
from modules.sentiment_analysis import preprocess_text, train_sentiment_model
from modules.trend_forecasting import compute_topic_growth_summary, forecast_topic_series
from modules.virality_prediction import predict_virality_single, train_and_evaluate_virality_models
from utils.validation import (
    detect_retail_schema,
    validate_comments_dataframe,
    validate_content_dataframe,
    validate_trends_dataframe,
)


@pytest.fixture(scope="module")
def sample_content_df() -> pd.DataFrame:
    return generate_synthetic_social_content(n_posts=120, seed=123)


@pytest.fixture(scope="module")
def sample_comments_df(sample_content_df: pd.DataFrame) -> pd.DataFrame:
    return generate_synthetic_comments(sample_content_df, comments_per_post=2, seed=123)


@pytest.fixture(scope="module")
def sample_trends_df() -> pd.DataFrame:
    return generate_synthetic_trends(n_weeks=30, seed=123)


# --- Validation Tests ---

def test_retail_mismatch_rejected() -> None:
    retail_df = pd.DataFrame(
        {
            "Store_ID": ["STR_101"],
            "Product_ID": ["PRD_001"],
            "Unit_Price": [500.0],
            "Units_Sold": [10],
            "Total_Sales": [5000.0],
        }
    )
    assert detect_retail_schema(retail_df) is True
    res = validate_content_dataframe(retail_df)
    assert res.is_valid is False
    assert res.is_retail_mismatch is True


def test_empty_and_missing_column_validation() -> None:
    assert validate_content_dataframe(pd.DataFrame()).is_valid is False
    partial = pd.DataFrame({"content_id": ["P1"], "platform": ["Instagram"]})
    res = validate_content_dataframe(partial)
    assert res.is_valid is False
    assert len(res.missing_columns) > 0


def test_content_cleaning_dedup_and_bad_dates() -> None:
    df = pd.DataFrame(
        {
            "content_id": ["P1", "P1", "P2"],
            "platform": ["Instagram", "Instagram", "YouTube"],
            "topic": ["Social Anxiety"] * 3,
            "content_type": ["Reel", "Reel", "Short"],
            "posting_date": ["2026-01-10", "2026-01-10", "not-a-date"],
            "likes": [100, 100, -5],
            "comments": [10, 10, 2],
            "shares": [20, 20, 1],
            "saves": [30, 30, 1],
            "impressions": [1000, 1000, 100],
            "reach": [800, 800, 90],
            "views": [900, 900, 95],
        }
    )
    res = validate_content_dataframe(df)
    assert res.is_valid is True
    assert res.rows_valid == 1
    assert res.duplicates_found == 1
    assert res.rows_rejected == 1


def test_comments_and_trends_validation() -> None:
    c_df = pd.DataFrame({"comment_id": ["C1", "C2"], "content_id": ["P1", "P1"], "comment_text": ["Literally me!", "   "]})
    c_res = validate_comments_dataframe(c_df)
    assert c_res.is_valid is True
    assert c_res.rows_valid == 1

    t_df = pd.DataFrame({"week_start": ["2026-01-01"], "topic": ["Burnout"], "hashtag": ["#Burnout"], "mention_volume": [300]})
    t_res = validate_trends_dataframe(t_df)
    assert t_res.is_valid is True


# --- Preprocessing & Metrics ---

def test_derived_metrics_and_viral_weights(sample_content_df: pd.DataFrame) -> None:
    cleaned = clean_social_content(sample_content_df)
    derived = compute_derived_metrics(cleaned)
    assert (derived["engagement_rate"] >= 0).all()
    assert (derived["save_to_share_ratio"] >= 0).all()
    scored = compute_viral_coefficient(derived, weights={"shares": 0.5, "saves": 0.3, "comments": 0.1, "likes": 0.1})
    assert scored["viral_score"].between(0.0, 1.0).all()
    assert set(scored["viral_tier"].unique()).issubset({"Low", "Medium", "High"})


# --- Database Tests ---

def test_sqlite_database_roundtrip(tmp_path: Path, sample_content_df: pd.DataFrame, sample_comments_df: pd.DataFrame) -> None:
    db_file = tmp_path / "test_social.db"
    db = DatabaseManager(db_path=db_file)
    db.initialize_schema()

    r1 = db.upsert_content_dataframe(sample_content_df.head(15), upload_batch_id="t1")
    assert r1["inserted"] == 15
    # Duplicate protection
    r2 = db.upsert_content_dataframe(sample_content_df.head(15), upload_batch_id="t2", replace_existing=False)
    assert r2["skipped_duplicates"] == 15

    fetched = db.fetch_content_dataframe()
    assert len(fetched) == 15

    cm_res = db.upsert_comments_dataframe(sample_comments_df.head(10))
    assert cm_res["inserted"] == 10
    preds = analyze_comments_batch(sample_comments_df.head(10))
    saved_p = db.upsert_sentiment_predictions(preds)
    assert saved_p == 10


# --- Performance Tracker Tests ---

def test_performance_tracker_filters_and_kpis(sample_content_df: pd.DataFrame) -> None:
    filt = filter_content(sample_content_df, platforms=["Instagram"])
    assert (filt["platform"] == "Instagram").all()
    kpis = compute_kpi_summary(filt)
    assert kpis["total_posts"] == len(filt)
    ranked = get_performance_rankings(filt, sort_by="viral_score", top_n=5)
    assert len(ranked) == min(5, len(filt))
    assert ranked["viral_score"].is_monotonic_decreasing


# --- Virality ML (Leakage-Free) Tests ---

def test_ml_pipeline_no_leakage_and_prediction(sample_content_df: pd.DataFrame) -> None:
    res = train_and_evaluate_virality_models(sample_content_df, feature_mode="early_window", persist=False)
    meta = res["metadata"]
    forbidden = {"likes", "comments", "shares", "saves", "engagement_rate", "save_to_share_ratio", "viral_score"}
    used_feats = set(meta["categorical_features"] + meta["numeric_features"])
    assert forbidden.isdisjoint(used_feats), f"Data leakage detected: {forbidden & used_feats}"
    assert len(res["comparison_df"]) == 3

    bundle = {"pipeline": res["best_pipeline"], "all_pipelines": {res["best_model_name"]: res["best_pipeline"]}, "metadata": meta}
    pred = predict_virality_single(
        {"platform": "Instagram", "topic": "Social Anxiety", "content_type": "Reel", "hook_type": "Visual Hook"},
        artifacts=bundle,
    )
    assert pred["predicted_tier"] in {"Low", "Medium", "High"}
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.02


def test_ml_insufficient_data_raises() -> None:
    tiny = generate_synthetic_social_content(n_posts=10, seed=1)
    with pytest.raises(ValueError, match="Insufficient data"):
        train_and_evaluate_virality_models(tiny, persist=False)


# --- NLP Tests ---

def test_nlp_preprocessing_and_triggers() -> None:
    raw = "OMG check https://example.com @user #Burnout literally me felt seen!!"
    cleaned = preprocess_text(raw)
    assert "https" not in cleaned
    assert "@user" not in cleaned
    assert "literally" in cleaned
    triggers = detect_linguistic_triggers(raw)
    assert "literally me" in triggers
    assert "felt seen" in triggers


def test_nlp_sentiment_and_relatability_models(sample_comments_df: pd.DataFrame) -> None:
    s_res = train_sentiment_model(sample_comments_df, persist=False)
    r_res = train_relatability_model(sample_comments_df, persist=False)
    assert 0.5 <= s_res["metrics"]["accuracy"] <= 1.0
    assert 0.5 <= r_res["metrics"]["accuracy"] <= 1.0


# --- A/B Testing Tests ---

def test_ab_testing_and_low_sample_guard(sample_content_df: pd.DataFrame) -> None:
    res = run_ab_test([10, 12, 11, 13, 12, 14, 15, 11, 13, 12], [2, 3, 2, 4, 3, 1, 2, 3, 4, 2], "A", "B", "ER")
    assert res["is_significant"] is True
    assert res["winner"] == "A"

    tiny_res = run_ab_test([10], [2], "A", "B", "ER")
    assert tiny_res["is_significant"] is False
    assert "Inconclusive" in tiny_res["winner"]

    chi = run_chi_square_test(40, 100, 15, 100, "Visual", "Text")
    assert chi["is_significant"] is True

    presets = run_preset_experiments(sample_content_df)
    assert len(presets) == 5


# --- Recommender & Forecasting Tests ---

def test_recommendations_and_calendar(sample_content_df: pd.DataFrame) -> None:
    insights = generate_strategy_insights(sample_content_df)
    assert insights["has_data"] is True
    cal = generate_7day_content_calendar(sample_content_df)
    assert len(cal) == 7
    assert "reason" in cal.columns


def test_trend_forecasting(sample_trends_df: pd.DataFrame) -> None:
    summary = compute_topic_growth_summary(sample_trends_df)
    assert not summary.empty
    top_topic = str(summary.iloc[0]["topic"])
    fc = forecast_topic_series(sample_trends_df, top_topic, horizon_weeks=8, method="holt_winters")
    assert len(fc["forecast_df"]) == 8
    assert (fc["forecast_df"]["forecast_upper"] >= fc["forecast_df"]["forecast_lower"]).all()


# --- API Guardrails ---

def test_api_clients_fail_gracefully_without_keys() -> None:
    ig = InstagramGraphAPIClient(access_token="", business_account_id="")
    yt = YouTubeDataAPIClient(api_key="", channel_id="")
    assert ig.is_configured is False
    assert yt.is_configured is False
    with pytest.raises(RuntimeError):
        ig.fetch_media_insights()
    with pytest.raises(RuntimeError):
        yt.fetch_channel_videos()


def test_beautifulsoup_permitted_html_parser() -> None:
    from modules.data_collection import PermittedHTMLMetadataParser

    html = (
        "<html><head><title>Burnout Check</title>"
        '<meta property="og:description" content="Feeling drained #BurnoutRecovery #WorkLifeBalance">'
        '<meta property="og:type" content="video.other"></head><body></body></html>'
    )
    parsed = PermittedHTMLMetadataParser.extract_opengraph_metadata(html)
    assert parsed["title"] == "Burnout Check"
    assert "#BurnoutRecovery" in parsed["hashtags"]
    assert "#WorkLifeBalance" in parsed["hashtags"]


def test_standalone_cli_comment_tagger(tmp_path: Path, sample_comments_df: pd.DataFrame) -> None:
    from scripts.tag_comments import tag_comments_file, tag_single_comment

    single = tag_single_comment("Literally me at 2am overthinking everything, felt seen!")
    assert single["predicted_relatability"] in {"Relatable", "Neutral", "Not Relatable"}
    assert single["predicted_sentiment"] in {"Positive", "Neutral", "Negative"}
    assert "literally me" in single["linguistic_triggers"]

    in_csv = tmp_path / "comments_in.csv"
    out_csv = tmp_path / "comments_out.csv"
    sample_comments_df.head(12).to_csv(in_csv, index=False)
    summary = tag_comments_file(in_csv, out_csv)
    assert out_csv.exists()
    assert summary["rows_tagged"] == 12


def test_auto_detect_and_fast_header_peek(tmp_path: Path) -> None:
    import io
    import time

    from utils.helpers import peek_uploaded_columns
    from utils.validation import detect_dataset_type_from_columns, detect_retail_schema_from_columns

    assert detect_dataset_type_from_columns(
        ["content_id", "platform", "topic", "content_type", "posting_date", "likes", "shares"]
    ) == "content"
    assert detect_dataset_type_from_columns(["comment_id", "comment_text", "platform"]) == "comments"
    assert detect_dataset_type_from_columns(["week_start", "topic", "hashtag", "mention_volume"]) == "trends"
    assert detect_dataset_type_from_columns(
        ["Store_ID", "Product_ID", "Unit_Price", "Units_Sold", "Total_Sales"]
    ) == "retail_mismatch"
    assert detect_retail_schema_from_columns(["Store_ID", "Unit_Price", "Total_Sales"]) is True
    assert detect_dataset_type_from_columns(["foo", "bar"]) == "unknown"

    # CSV peek works on file-like object
    class _FakeUpload:
        def __init__(self, name: str, data: bytes) -> None:
            self.name = name
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    csv_upload = _FakeUpload("comments.csv", b"comment_id,comment_text\n1,Literally me!\n")
    assert peek_uploaded_columns(csv_upload) == ["comment_id", "comment_text"]

    # XLSX peek works cleanly and rejects retail xlsx swiftly
    xlsx_path = tmp_path / "retail_sample.xlsx"
    pd.DataFrame(
        {"Store_ID": ["S1"], "Product_ID": ["P1"], "Unit_Price": [10], "Total_Sales": [100]}
    ).to_excel(xlsx_path, index=False)
    xlsx_upload = _FakeUpload("retail_sample.xlsx", xlsx_path.read_bytes())
    cols = peek_uploaded_columns(xlsx_upload)
    assert detect_dataset_type_from_columns(cols) == "retail_mismatch"

    if config.RETAIL_REFERENCE_XLSX.exists():
        t0 = time.perf_counter()
        real_retail_upload = _FakeUpload(
            config.RETAIL_REFERENCE_XLSX.name, config.RETAIL_REFERENCE_XLSX.read_bytes()
        )
        real_cols = peek_uploaded_columns(real_retail_upload)
        elapsed = time.perf_counter() - t0
        assert detect_dataset_type_from_columns(real_cols) == "retail_mismatch"
        assert elapsed < 10.0  # Much faster than full pd.read_excel() parsing of 73,000 rows


def test_db_lightweight_data_source_mode(tmp_path: Path, sample_content_df: pd.DataFrame) -> None:
    db = DatabaseManager(db_path=tmp_path / "mode_test.db")
    db.initialize_schema()
    assert db.get_data_source_mode() == "synthetic"

    synth = sample_content_df.head(3).copy()
    synth["data_source"] = "synthetic_demo"
    db.upsert_content_dataframe(synth, upload_batch_id="seed")
    assert db.get_data_source_mode() == "synthetic"

    real = sample_content_df.iloc[3:5].copy()
    real["data_source"] = "uploaded_user_data"
    db.upsert_content_dataframe(real, upload_batch_id="up1")
    assert db.get_data_source_mode() == "mixed"

    db.reset_demo_data()
    assert db.get_data_source_mode() == "real"

