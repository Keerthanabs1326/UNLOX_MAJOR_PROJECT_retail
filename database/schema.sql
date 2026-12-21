-- The Data-Driven Social Engagement Initiative
-- PostgreSQL-compatible SQLite Database Schema
-- Keeps social engagement analytics strictly isolated from external retail reference files.

CREATE TABLE IF NOT EXISTS social_content (
    content_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    topic TEXT NOT NULL,
    content_type TEXT NOT NULL,
    caption TEXT DEFAULT '',
    hashtags TEXT DEFAULT '',
    posting_date TEXT NOT NULL,
    posting_hour INTEGER DEFAULT 18,
    duration_seconds INTEGER DEFAULT 45,
    hook_type TEXT DEFAULT 'Visual Hook',
    caption_style TEXT DEFAULT 'Empathetic Story',
    data_source TEXT NOT NULL DEFAULT 'synthetic_demo',
    upload_batch_id TEXT DEFAULT 'seed_v1',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS content_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_id TEXT NOT NULL UNIQUE,
    likes INTEGER NOT NULL DEFAULT 0,
    comments INTEGER NOT NULL DEFAULT 0,
    shares INTEGER NOT NULL DEFAULT 0,
    saves INTEGER NOT NULL DEFAULT 0,
    impressions INTEGER NOT NULL DEFAULT 0,
    reach INTEGER NOT NULL DEFAULT 0,
    views INTEGER NOT NULL DEFAULT 0,
    retention_rate REAL DEFAULT 0.0,
    follower_count INTEGER DEFAULT 0,
    follower_growth INTEGER DEFAULT 0,
    engagement_rate REAL DEFAULT 0.0,
    save_to_share_ratio REAL DEFAULT 0.0,
    viral_score REAL DEFAULT 0.0,
    viral_tier TEXT DEFAULT 'Medium',
    recorded_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (content_id) REFERENCES social_content (content_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audience_comments (
    comment_id TEXT PRIMARY KEY,
    content_id TEXT,
    platform TEXT DEFAULT 'Instagram',
    topic TEXT DEFAULT 'Unknown',
    comment_text TEXT NOT NULL,
    comment_date TEXT,
    true_sentiment TEXT,
    true_relatability TEXT,
    data_source TEXT NOT NULL DEFAULT 'synthetic_demo',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sentiment_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    comment_id TEXT NOT NULL UNIQUE,
    cleaned_text TEXT NOT NULL,
    predicted_sentiment TEXT NOT NULL,
    sentiment_polarity REAL DEFAULT 0.0,
    sentiment_confidence REAL DEFAULT 0.0,
    predicted_relatability TEXT NOT NULL,
    relatability_score REAL DEFAULT 0.0,
    relatability_confidence REAL DEFAULT 0.0,
    linguistic_triggers TEXT DEFAULT '',
    emotion_tag TEXT DEFAULT 'Neutral',
    model_version TEXT DEFAULT 'tfidf_v1',
    predicted_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (comment_id) REFERENCES audience_comments (comment_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS virality_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_id TEXT,
    model_name TEXT NOT NULL,
    predicted_tier TEXT NOT NULL,
    prob_low REAL DEFAULT 0.0,
    prob_medium REAL DEFAULT 0.0,
    prob_high REAL DEFAULT 0.0,
    viral_score_estimate REAL DEFAULT 0.0,
    input_snapshot_json TEXT DEFAULT '{}',
    predicted_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ab_experiments (
    experiment_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    variable_tested TEXT NOT NULL,
    variant_a_label TEXT NOT NULL,
    variant_b_label TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    sample_size_a INTEGER NOT NULL DEFAULT 0,
    sample_size_b INTEGER NOT NULL DEFAULT 0,
    mean_a REAL DEFAULT 0.0,
    mean_b REAL DEFAULT 0.0,
    test_used TEXT NOT NULL,
    statistic REAL DEFAULT 0.0,
    p_value REAL DEFAULT 1.0,
    effect_size REAL DEFAULT 0.0,
    alpha REAL DEFAULT 0.05,
    is_significant INTEGER DEFAULT 0,
    winner TEXT DEFAULT 'Inconclusive',
    notes TEXT DEFAULT '',
    data_source TEXT NOT NULL DEFAULT 'synthetic_demo',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_date TEXT NOT NULL,
    day_number INTEGER DEFAULT 1,
    scheduled_date TEXT,
    suggested_topic TEXT NOT NULL,
    content_format TEXT NOT NULL,
    suggested_hook TEXT NOT NULL,
    caption_style TEXT NOT NULL,
    recommended_posting_time TEXT NOT NULL,
    suggested_duration_sec INTEGER DEFAULT 45,
    reason TEXT NOT NULL,
    evidence_metric TEXT DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS trend_records (
    trend_id INTEGER PRIMARY KEY AUTOINCREMENT,
    week_start TEXT NOT NULL,
    topic TEXT NOT NULL,
    hashtag TEXT NOT NULL,
    mention_volume INTEGER NOT NULL DEFAULT 0,
    engagement_index REAL DEFAULT 0.0,
    growth_rate_pct REAL DEFAULT 0.0,
    is_forecast INTEGER DEFAULT 0,
    forecast_lower REAL,
    forecast_upper REAL,
    data_source TEXT NOT NULL DEFAULT 'synthetic_demo',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(week_start, topic, hashtag, is_forecast)
);

CREATE TABLE IF NOT EXISTS upload_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    dataset_type TEXT NOT NULL,
    rows_uploaded INTEGER DEFAULT 0,
    rows_accepted INTEGER DEFAULT 0,
    rows_rejected INTEGER DEFAULT 0,
    duplicates_skipped INTEGER DEFAULT 0,
    validation_summary TEXT DEFAULT '',
    uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_social_content_date ON social_content (posting_date);
CREATE INDEX IF NOT EXISTS idx_social_content_topic ON social_content (topic);
CREATE INDEX IF NOT EXISTS idx_social_content_platform ON social_content (platform);
CREATE INDEX IF NOT EXISTS idx_comments_content_id ON audience_comments (content_id);
CREATE INDEX IF NOT EXISTS idx_trend_week_topic ON trend_records (week_start, topic);
