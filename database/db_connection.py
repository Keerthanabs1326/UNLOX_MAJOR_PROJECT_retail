"""Database connection, schema management, and CRUD operations.

Uses SQLite by default with SQLAlchemy Core so switching to PostgreSQL only
requires setting the DATABASE_URL environment variable (e.g.
postgresql+psycopg2://user:pass@host:5432/dbname).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import config


class DatabaseManager:
    """Manages connections, schema setup, and typed table operations."""

    def __init__(self, database_url: str | None = None, db_path: Path | None = None) -> None:
        if db_path is not None:
            self.database_url = f"sqlite:///{Path(db_path).as_posix()}"
            self.sqlite_path: Path | None = Path(db_path)
        else:
            self.database_url = database_url or config.DATABASE_URL
            if self.database_url.startswith("sqlite:///"):
                self.sqlite_path = Path(self.database_url.replace("sqlite:///", "", 1))
            else:
                self.sqlite_path = None

        if self.sqlite_path is not None:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )

    @contextmanager
    def connect(self) -> Generator[Any, None, None]:
        """Yield a transactional SQLAlchemy connection with safe rollback."""
        with self.engine.begin() as conn:
            if self.database_url.startswith("sqlite"):
                conn.execute(text("PRAGMA foreign_keys = ON;"))
            yield conn

    def initialize_schema(self, schema_path: Path | None = None) -> None:
        """Create all tables and indexes defined in schema.sql idempotently."""
        path = schema_path or (config.DATABASE_DIR / "schema.sql")
        sql_script = path.read_text(encoding="utf-8")

        if self.sqlite_path is not None:
            with sqlite3.connect(self.sqlite_path) as raw_conn:
                raw_conn.execute("PRAGMA foreign_keys = ON;")
                raw_conn.executescript(sql_script)
                raw_conn.commit()
        else:
            # PostgreSQL-compatible statement-by-statement execution
            pg_script = sql_script.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
            statements = [s.strip() for s in pg_script.split(";") if s.strip()]
            with self.connect() as conn:
                for stmt in statements:
                    conn.execute(text(stmt))

    def get_table_counts(self) -> dict[str, int]:
        """Return row counts for every application table."""
        tables = [
            "social_content",
            "content_metrics",
            "audience_comments",
            "sentiment_predictions",
            "virality_predictions",
            "ab_experiments",
            "recommendations",
            "trend_records",
            "upload_logs",
        ]
        counts: dict[str, int] = {}
        with self.connect() as conn:
            for tbl in tables:
                try:
                    val = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar()
                    counts[tbl] = int(val or 0)
                except Exception:
                    counts[tbl] = 0
        return counts

    def get_data_source_mode(self) -> str:
        """Lightweight DISTINCT query to determine active data provenance without loading all rows."""
        try:
            with self.connect() as conn:
                rows = conn.execute(text("SELECT DISTINCT data_source FROM social_content")).fetchall()
        except Exception:
            return "synthetic"
        sources = {str(r[0]).lower() for r in rows if r and r[0] is not None}
        if not sources:
            return "synthetic"
        has_synth = any("synthetic" in s or "demo" in s for s in sources)
        has_real = any("upload" in s or "api" in s or "real" in s for s in sources)
        if has_synth and has_real:
            return "mixed"
        if has_real:
            return "real"
        return "synthetic"

    def upsert_content_dataframe(
        self,
        df: pd.DataFrame,
        upload_batch_id: str = "manual_upload",
        replace_existing: bool = False,
    ) -> dict[str, int]:
        """Insert or update social content and paired metrics without silently duplicating."""
        if df is None or df.empty:
            return {"inserted": 0, "updated": 0, "skipped_duplicates": 0}

        inserted = 0
        updated = 0
        skipped = 0

        with self.connect() as conn:
            existing_ids = {
                row[0]
                for row in conn.execute(text("SELECT content_id FROM social_content")).fetchall()
            }

            for _, row in df.iterrows():
                cid = str(row["content_id"]).strip()
                if not cid:
                    continue

                is_existing = cid in existing_ids
                if is_existing and not replace_existing:
                    skipped += 1
                    continue

                posting_date = str(row["posting_date"])[:10]
                content_payload = {
                    "content_id": cid,
                    "platform": str(row.get("platform", "Instagram")),
                    "topic": str(row.get("topic", "General")),
                    "content_type": str(row.get("content_type", "Reel")),
                    "caption": str(row.get("caption", "") or ""),
                    "hashtags": str(row.get("hashtags", "") or ""),
                    "posting_date": posting_date,
                    "posting_hour": int(pd.to_numeric(row.get("posting_hour", 18), errors="coerce") or 18),
                    "duration_seconds": int(pd.to_numeric(row.get("duration_seconds", 45), errors="coerce") or 45),
                    "hook_type": str(row.get("hook_type", "Visual Hook") or "Visual Hook"),
                    "caption_style": str(row.get("caption_style", "Empathetic Story") or "Empathetic Story"),
                    "data_source": str(row.get("data_source", "uploaded_user_data") or "uploaded_user_data"),
                    "upload_batch_id": upload_batch_id,
                }
                metrics_payload = {
                    "content_id": cid,
                    "likes": int(max(0, round(float(row.get("likes", 0) or 0)))),
                    "comments": int(max(0, round(float(row.get("comments", 0) or 0)))),
                    "shares": int(max(0, round(float(row.get("shares", 0) or 0)))),
                    "saves": int(max(0, round(float(row.get("saves", 0) or 0)))),
                    "impressions": int(max(0, round(float(row.get("impressions", 0) or 0)))),
                    "reach": int(max(0, round(float(row.get("reach", 0) or 0)))),
                    "views": int(max(0, round(float(row.get("views", 0) or 0)))),
                    "retention_rate": float(row.get("retention_rate", 0.0) or 0.0),
                    "follower_count": int(max(0, round(float(row.get("follower_count", 0) or 0)))),
                    "follower_growth": int(round(float(row.get("follower_growth", 0) or 0))),
                    "engagement_rate": float(row.get("engagement_rate", 0.0) or 0.0),
                    "save_to_share_ratio": float(row.get("save_to_share_ratio", 0.0) or 0.0),
                    "viral_score": float(row.get("viral_score", 0.0) or 0.0),
                    "viral_tier": str(row.get("viral_tier", "Medium") or "Medium"),
                }

                if is_existing:
                    conn.execute(
                        text(
                            """
                            UPDATE social_content SET
                                platform=:platform, topic=:topic, content_type=:content_type,
                                caption=:caption, hashtags=:hashtags, posting_date=:posting_date,
                                posting_hour=:posting_hour, duration_seconds=:duration_seconds,
                                hook_type=:hook_type, caption_style=:caption_style,
                                data_source=:data_source, upload_batch_id=:upload_batch_id
                            WHERE content_id=:content_id
                            """
                        ),
                        content_payload,
                    )
                    conn.execute(
                        text(
                            """
                            UPDATE content_metrics SET
                                likes=:likes, comments=:comments, shares=:shares, saves=:saves,
                                impressions=:impressions, reach=:reach, views=:views,
                                retention_rate=:retention_rate, follower_count=:follower_count,
                                follower_growth=:follower_growth, engagement_rate=:engagement_rate,
                                save_to_share_ratio=:save_to_share_ratio,
                                viral_score=:viral_score, viral_tier=:viral_tier
                            WHERE content_id=:content_id
                            """
                        ),
                        metrics_payload,
                    )
                    updated += 1
                else:
                    conn.execute(
                        text(
                            """
                            INSERT INTO social_content (
                                content_id, platform, topic, content_type, caption, hashtags,
                                posting_date, posting_hour, duration_seconds, hook_type,
                                caption_style, data_source, upload_batch_id
                            ) VALUES (
                                :content_id, :platform, :topic, :content_type, :caption, :hashtags,
                                :posting_date, :posting_hour, :duration_seconds, :hook_type,
                                :caption_style, :data_source, :upload_batch_id
                            )
                            """
                        ),
                        content_payload,
                    )
                    conn.execute(
                        text(
                            """
                            INSERT INTO content_metrics (
                                content_id, likes, comments, shares, saves, impressions, reach,
                                views, retention_rate, follower_count, follower_growth,
                                engagement_rate, save_to_share_ratio, viral_score, viral_tier
                            ) VALUES (
                                :content_id, :likes, :comments, :shares, :saves, :impressions, :reach,
                                :views, :retention_rate, :follower_count, :follower_growth,
                                :engagement_rate, :save_to_share_ratio, :viral_score, :viral_tier
                            )
                            """
                        ),
                        metrics_payload,
                    )
                    existing_ids.add(cid)
                    inserted += 1

        return {"inserted": inserted, "updated": updated, "skipped_duplicates": skipped}

    def fetch_content_dataframe(self) -> pd.DataFrame:
        """Return joined content metadata + metrics dataframe ordered by posting_date."""
        query = """
            SELECT
                c.content_id, c.platform, c.topic, c.content_type, c.caption, c.hashtags,
                c.posting_date, c.posting_hour, c.duration_seconds, c.hook_type,
                c.caption_style, c.data_source, c.upload_batch_id,
                m.likes, m.comments, m.shares, m.saves, m.impressions, m.reach,
                m.views, m.retention_rate, m.follower_count, m.follower_growth,
                m.engagement_rate, m.save_to_share_ratio, m.viral_score, m.viral_tier
            FROM social_content c
            LEFT JOIN content_metrics m ON c.content_id = m.content_id
            ORDER BY c.posting_date ASC, c.content_id ASC
        """
        with self.engine.connect() as conn:
            df = pd.read_sql_query(text(query), conn)
        if not df.empty:
            df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")
        return df

    def upsert_comments_dataframe(self, df: pd.DataFrame, replace_existing: bool = False) -> dict[str, int]:
        """Store audience comments with duplicate protection."""
        if df is None or df.empty:
            return {"inserted": 0, "skipped_duplicates": 0}

        inserted = 0
        skipped = 0
        with self.connect() as conn:
            existing_ids = {
                row[0]
                for row in conn.execute(text("SELECT comment_id FROM audience_comments")).fetchall()
            }
            for _, row in df.iterrows():
                cid = str(row["comment_id"]).strip()
                if not cid:
                    continue
                if cid in existing_ids and not replace_existing:
                    skipped += 1
                    continue
                payload = {
                    "comment_id": cid,
                    "content_id": str(row.get("content_id", "") or ""),
                    "platform": str(row.get("platform", "Instagram") or "Instagram"),
                    "topic": str(row.get("topic", "Unknown") or "Unknown"),
                    "comment_text": str(row.get("comment_text", "") or ""),
                    "comment_date": str(row.get("comment_date", "") or "")[:10],
                    "true_sentiment": None if pd.isna(row.get("true_sentiment")) else str(row.get("true_sentiment")),
                    "true_relatability": None if pd.isna(row.get("true_relatability")) else str(row.get("true_relatability")),
                    "data_source": str(row.get("data_source", "uploaded_user_data") or "uploaded_user_data"),
                }
                if cid in existing_ids and replace_existing:
                    conn.execute(text("DELETE FROM audience_comments WHERE comment_id=:comment_id"), {"comment_id": cid})
                conn.execute(
                    text(
                        """
                        INSERT INTO audience_comments (
                            comment_id, content_id, platform, topic, comment_text,
                            comment_date, true_sentiment, true_relatability, data_source
                        ) VALUES (
                            :comment_id, :content_id, :platform, :topic, :comment_text,
                            :comment_date, :true_sentiment, :true_relatability, :data_source
                        )
                        """
                    ),
                    payload,
                )
                existing_ids.add(cid)
                inserted += 1
        return {"inserted": inserted, "skipped_duplicates": skipped}

    def upsert_sentiment_predictions(self, df: pd.DataFrame) -> int:
        """Persist NLP sentiment & relatability predictions for comments."""
        if df is None or df.empty:
            return 0
        saved = 0
        with self.connect() as conn:
            for _, row in df.iterrows():
                cid = str(row["comment_id"])
                conn.execute(text("DELETE FROM sentiment_predictions WHERE comment_id=:cid"), {"cid": cid})
                conn.execute(
                    text(
                        """
                        INSERT INTO sentiment_predictions (
                            comment_id, cleaned_text, predicted_sentiment, sentiment_polarity,
                            sentiment_confidence, predicted_relatability, relatability_score,
                            relatability_confidence, linguistic_triggers, emotion_tag, model_version
                        ) VALUES (
                            :comment_id, :cleaned_text, :predicted_sentiment, :sentiment_polarity,
                            :sentiment_confidence, :predicted_relatability, :relatability_score,
                            :relatability_confidence, :linguistic_triggers, :emotion_tag, :model_version
                        )
                        """
                    ),
                    {
                        "comment_id": cid,
                        "cleaned_text": str(row.get("cleaned_text", "")),
                        "predicted_sentiment": str(row.get("predicted_sentiment", "Neutral")),
                        "sentiment_polarity": float(row.get("sentiment_polarity", 0.0) or 0.0),
                        "sentiment_confidence": float(row.get("sentiment_confidence", 0.0) or 0.0),
                        "predicted_relatability": str(row.get("predicted_relatability", "Neutral")),
                        "relatability_score": float(row.get("relatability_score", 0.0) or 0.0),
                        "relatability_confidence": float(row.get("relatability_confidence", 0.0) or 0.0),
                        "linguistic_triggers": str(row.get("linguistic_triggers", "")),
                        "emotion_tag": str(row.get("emotion_tag", "Neutral")),
                        "model_version": str(row.get("model_version", "tfidf_v1")),
                    },
                )
                saved += 1
        return saved

    def fetch_comments_with_predictions(self) -> pd.DataFrame:
        """Return comments joined with latest sentiment & relatability predictions."""
        query = """
            SELECT
                c.comment_id, c.content_id, c.platform, c.topic, c.comment_text,
                c.comment_date, c.true_sentiment, c.true_relatability, c.data_source,
                p.cleaned_text, p.predicted_sentiment, p.sentiment_polarity,
                p.sentiment_confidence, p.predicted_relatability, p.relatability_score,
                p.relatability_confidence, p.linguistic_triggers, p.emotion_tag, p.model_version
            FROM audience_comments c
            LEFT JOIN sentiment_predictions p ON c.comment_id = p.comment_id
            ORDER BY c.comment_date ASC, c.comment_id ASC
        """
        with self.engine.connect() as conn:
            df = pd.read_sql_query(text(query), conn)
        if not df.empty and "comment_date" in df.columns:
            df["comment_date"] = pd.to_datetime(df["comment_date"], errors="coerce")
        return df

    def log_virality_prediction(
        self,
        content_id: str | None,
        model_name: str,
        predicted_tier: str,
        probs: dict[str, float],
        viral_score_estimate: float,
        input_snapshot: dict[str, Any],
    ) -> None:
        """Append a virality prediction record to audit history."""
        with self.connect() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO virality_predictions (
                        content_id, model_name, predicted_tier, prob_low, prob_medium,
                        prob_high, viral_score_estimate, input_snapshot_json
                    ) VALUES (
                        :content_id, :model_name, :predicted_tier, :prob_low, :prob_medium,
                        :prob_high, :viral_score_estimate, :input_snapshot_json
                    )
                    """
                ),
                {
                    "content_id": content_id or "manual_input",
                    "model_name": model_name,
                    "predicted_tier": predicted_tier,
                    "prob_low": float(probs.get("Low", 0.0)),
                    "prob_medium": float(probs.get("Medium", 0.0)),
                    "prob_high": float(probs.get("High", 0.0)),
                    "viral_score_estimate": float(viral_score_estimate),
                    "input_snapshot_json": json.dumps(input_snapshot, default=str),
                },
            )

    def fetch_virality_predictions(self, limit: int = 100) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql_query(
                text(f"SELECT * FROM virality_predictions ORDER BY predicted_at DESC LIMIT {int(limit)}"),
                conn,
            )

    def save_ab_experiment(self, record: dict[str, Any]) -> None:
        """Insert or replace an A/B experiment summary record."""
        with self.connect() as conn:
            conn.execute(
                text("DELETE FROM ab_experiments WHERE experiment_id=:eid"),
                {"eid": record["experiment_id"]},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO ab_experiments (
                        experiment_id, experiment_name, variable_tested, variant_a_label,
                        variant_b_label, metric_name, sample_size_a, sample_size_b,
                        mean_a, mean_b, test_used, statistic, p_value, effect_size,
                        alpha, is_significant, winner, notes, data_source
                    ) VALUES (
                        :experiment_id, :experiment_name, :variable_tested, :variant_a_label,
                        :variant_b_label, :metric_name, :sample_size_a, :sample_size_b,
                        :mean_a, :mean_b, :test_used, :statistic, :p_value, :effect_size,
                        :alpha, :is_significant, :winner, :notes, :data_source
                    )
                    """
                ),
                record,
            )

    def fetch_ab_experiments(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql_query(
                text("SELECT * FROM ab_experiments ORDER BY created_at DESC"),
                conn,
            )

    def save_recommendations(self, calendar_df: pd.DataFrame) -> int:
        """Store a newly generated 7-day strategy calendar."""
        if calendar_df is None or calendar_df.empty:
            return 0
        batch_date = datetime.now().strftime("%Y-%m-%d")
        with self.connect() as conn:
            conn.execute(text("DELETE FROM recommendations WHERE batch_date=:bdate"), {"bdate": batch_date})
            for idx, row in calendar_df.iterrows():
                conn.execute(
                    text(
                        """
                        INSERT INTO recommendations (
                            batch_date, day_number, scheduled_date, suggested_topic,
                            content_format, suggested_hook, caption_style,
                            recommended_posting_time, suggested_duration_sec,
                            reason, evidence_metric
                        ) VALUES (
                            :batch_date, :day_number, :scheduled_date, :suggested_topic,
                            :content_format, :suggested_hook, :caption_style,
                            :recommended_posting_time, :suggested_duration_sec,
                            :reason, :evidence_metric
                        )
                        """
                    ),
                    {
                        "batch_date": batch_date,
                        "day_number": int(row.get("day_number", idx + 1)),
                        "scheduled_date": str(row.get("scheduled_date", batch_date)),
                        "suggested_topic": str(row.get("suggested_topic", "")),
                        "content_format": str(row.get("content_format", "")),
                        "suggested_hook": str(row.get("suggested_hook", "")),
                        "caption_style": str(row.get("caption_style", "")),
                        "recommended_posting_time": str(row.get("recommended_posting_time", "")),
                        "suggested_duration_sec": int(row.get("suggested_duration_sec", 45)),
                        "reason": str(row.get("reason", "")),
                        "evidence_metric": str(row.get("evidence_metric", "")),
                    },
                )
        return len(calendar_df)

    def fetch_recommendations(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql_query(
                text("SELECT * FROM recommendations ORDER BY batch_date DESC, day_number ASC"),
                conn,
            )

    def upsert_trends_dataframe(self, df: pd.DataFrame) -> int:
        """Persist historical or forecasted hashtag/topic trends."""
        if df is None or df.empty:
            return 0
        saved = 0
        with self.connect() as conn:
            for _, row in df.iterrows():
                week_start = str(row["week_start"])[:10]
                topic = str(row["topic"])
                hashtag = str(row["hashtag"])
                is_fc = int(bool(row.get("is_forecast", False)))
                conn.execute(
                    text(
                        """
                        DELETE FROM trend_records
                        WHERE week_start=:week_start AND topic=:topic AND hashtag=:hashtag AND is_forecast=:is_forecast
                        """
                    ),
                    {"week_start": week_start, "topic": topic, "hashtag": hashtag, "is_forecast": is_fc},
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO trend_records (
                            week_start, topic, hashtag, mention_volume, engagement_index,
                            growth_rate_pct, is_forecast, forecast_lower, forecast_upper, data_source
                        ) VALUES (
                            :week_start, :topic, :hashtag, :mention_volume, :engagement_index,
                            :growth_rate_pct, :is_forecast, :forecast_lower, :forecast_upper, :data_source
                        )
                        """
                    ),
                    {
                        "week_start": week_start,
                        "topic": topic,
                        "hashtag": hashtag,
                        "mention_volume": int(round(float(row.get("mention_volume", 0) or 0))),
                        "engagement_index": float(row.get("engagement_index", 0.0) or 0.0),
                        "growth_rate_pct": float(row.get("growth_rate_pct", 0.0) or 0.0),
                        "is_forecast": is_fc,
                        "forecast_lower": None if pd.isna(row.get("forecast_lower")) else float(row.get("forecast_lower")),
                        "forecast_upper": None if pd.isna(row.get("forecast_upper")) else float(row.get("forecast_upper")),
                        "data_source": str(row.get("data_source", "synthetic_demo")),
                    },
                )
                saved += 1
        return saved

    def fetch_trends_dataframe(self, include_forecast: bool = False) -> pd.DataFrame:
        where_clause = "" if include_forecast else "WHERE is_forecast = 0"
        query = f"SELECT * FROM trend_records {where_clause} ORDER BY week_start ASC, topic ASC"
        with self.engine.connect() as conn:
            df = pd.read_sql_query(text(query), conn)
        if not df.empty:
            df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
        return df

    def log_upload(
        self,
        batch_id: str,
        filename: str,
        dataset_type: str,
        rows_uploaded: int,
        rows_accepted: int,
        rows_rejected: int,
        duplicates_skipped: int,
        validation_summary: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO upload_logs (
                        batch_id, filename, dataset_type, rows_uploaded,
                        rows_accepted, rows_rejected, duplicates_skipped, validation_summary
                    ) VALUES (
                        :batch_id, :filename, :dataset_type, :rows_uploaded,
                        :rows_accepted, :rows_rejected, :duplicates_skipped, :validation_summary
                    )
                    """
                ),
                {
                    "batch_id": batch_id,
                    "filename": filename,
                    "dataset_type": dataset_type,
                    "rows_uploaded": int(rows_uploaded),
                    "rows_accepted": int(rows_accepted),
                    "rows_rejected": int(rows_rejected),
                    "duplicates_skipped": int(duplicates_skipped),
                    "validation_summary": validation_summary,
                },
            )

    def fetch_upload_logs(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql_query(
                text("SELECT * FROM upload_logs ORDER BY uploaded_at DESC"),
                conn,
            )

    def reset_demo_data(self) -> None:
        """Delete only synthetic demo rows across content, comments, and trends."""
        with self.connect() as conn:
            conn.execute(text("DELETE FROM sentiment_predictions WHERE comment_id IN (SELECT comment_id FROM audience_comments WHERE data_source='synthetic_demo')"))
            conn.execute(text("DELETE FROM audience_comments WHERE data_source='synthetic_demo'"))
            conn.execute(text("DELETE FROM content_metrics WHERE content_id IN (SELECT content_id FROM social_content WHERE data_source='synthetic_demo')"))
            conn.execute(text("DELETE FROM social_content WHERE data_source='synthetic_demo'"))
            conn.execute(text("DELETE FROM trend_records WHERE data_source='synthetic_demo'"))


_db_singleton: DatabaseManager | None = None


def get_db() -> DatabaseManager:
    """Return a shared, initialized DatabaseManager singleton."""
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = DatabaseManager()
        _db_singleton.initialize_schema()
    return _db_singleton
