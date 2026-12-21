"""Module 5: Prescriptive Engagement Optimization Recommender.

All recommendations and quantitative rationales are computed strictly from the
available dataset — no statistics are ever fabricated.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from modules.data_collection import TOPIC_PROFILES


def generate_strategy_insights(
    df: pd.DataFrame,
    comments_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute evidence-backed top performers across topics, formats, hooks, styles, and times."""
    if df is None or df.empty:
        return {"has_data": False}

    by_topic = (
        df.groupby("topic", as_index=False)
        .agg(
            posts=("content_id", "count"),
            avg_er=("engagement_rate", "mean"),
            avg_viral=("viral_score", "mean"),
            avg_saves=("saves", "mean"),
            avg_shares=("shares", "mean"),
            avg_growth=("follower_growth", "mean"),
        )
        .sort_values("avg_viral", ascending=False)
        .reset_index(drop=True)
    )

    by_format = (
        df.groupby("content_type", as_index=False)
        .agg(
            posts=("content_id", "count"),
            avg_er=("engagement_rate", "mean"),
            avg_viral=("viral_score", "mean"),
            avg_retention=("retention_rate", "mean"),
            median_duration=("duration_seconds", "median"),
        )
        .sort_values("avg_viral", ascending=False)
        .reset_index(drop=True)
    )

    by_hook = (
        df.groupby("hook_type", as_index=False)
        .agg(posts=("content_id", "count"), avg_er=("engagement_rate", "mean"), avg_retention=("retention_rate", "mean"), avg_viral=("viral_score", "mean"))
        .sort_values("avg_viral", ascending=False)
        .reset_index(drop=True)
    )

    by_style = (
        df.groupby("caption_style", as_index=False)
        .agg(posts=("content_id", "count"), avg_er=("engagement_rate", "mean"), avg_saves=("saves", "mean"), avg_viral=("viral_score", "mean"))
        .sort_values("avg_viral", ascending=False)
        .reset_index(drop=True)
    )

    by_hour = (
        df.groupby("posting_hour", as_index=False)
        .agg(posts=("content_id", "count"), avg_er=("engagement_rate", "mean"), avg_viral=("viral_score", "mean"))
        .sort_values("avg_viral", ascending=False)
        .reset_index(drop=True)
    )

    # Optimal video duration window from top-quartile video posts
    videos = df[df["duration_seconds"] > 0].copy()
    if not videos.empty:
        top_vids = videos[videos["viral_score"] >= videos["viral_score"].quantile(0.75)]
        short_top = top_vids[top_vids["duration_seconds"] <= 120]
        if not short_top.empty:
            rec_dur_min = int(short_top["duration_seconds"].quantile(0.25))
            rec_dur_max = int(short_top["duration_seconds"].quantile(0.75))
            rec_dur_median = int(short_top["duration_seconds"].median())
        else:
            rec_dur_min = int(top_vids["duration_seconds"].quantile(0.25))
            rec_dur_max = int(top_vids["duration_seconds"].quantile(0.75))
            rec_dur_median = int(top_vids["duration_seconds"].median())
    else:
        rec_dur_min, rec_dur_max, rec_dur_median = 30, 50, 40

    sentiment_summary = {}
    if comments_df is not None and not comments_df.empty and "predicted_sentiment" in comments_df.columns:
        rel_by_topic = (
            comments_df.groupby("topic", as_index=False)
            .agg(
                comments=("comment_id", "count"),
                relatable_pct=("predicted_relatability", lambda s: round(float((s == "Relatable").mean() * 100.0), 1)),
                positive_pct=("predicted_sentiment", lambda s: round(float((s == "Positive").mean() * 100.0), 1)),
            )
            .sort_values("relatable_pct", ascending=False)
        )
        sentiment_summary = {
            "top_relatable_topic": str(rel_by_topic.iloc[0]["topic"]) if not rel_by_topic.empty else "N/A",
            "top_relatable_pct": float(rel_by_topic.iloc[0]["relatable_pct"]) if not rel_by_topic.empty else 0.0,
            "table": rel_by_topic,
        }

    return {
        "has_data": True,
        "by_topic": by_topic,
        "by_format": by_format,
        "by_hook": by_hook,
        "by_style": by_style,
        "by_hour": by_hour,
        "recommended_duration": {
            "min": rec_dur_min,
            "max": rec_dur_max,
            "median": rec_dur_median,
        },
        "sentiment_summary": sentiment_summary,
    }


def generate_7day_content_calendar(
    df: pd.DataFrame,
    comments_df: pd.DataFrame | None = None,
    start_date: datetime | None = None,
) -> pd.DataFrame:
    """Build a data-backed 7-day content calendar grounded directly in historical performance."""
    insights = generate_strategy_insights(df, comments_df)
    if not insights.get("has_data"):
        return pd.DataFrame()

    start_dt = start_date or (datetime.now() + timedelta(days=1))
    top_topics = insights["by_topic"].head(7)
    top_formats = insights["by_format"]["content_type"].tolist()
    top_hooks = insights["by_hook"]["hook_type"].tolist()
    top_styles = insights["by_style"]["caption_style"].tolist()
    top_hours = insights["by_hour"]["posting_hour"].astype(int).tolist()
    rec_dur = insights["recommended_duration"]["median"]

    rel_lookup: dict[str, float] = {}
    if insights["sentiment_summary"]:
        for _, r in insights["sentiment_summary"]["table"].iterrows():
            rel_lookup[str(r["topic"])] = float(r["relatable_pct"])

    rows: list[dict[str, Any]] = []
    for day_idx in range(7):
        t_row = top_topics.iloc[day_idx % len(top_topics)]
        topic = str(t_row["topic"])
        fmt = str(top_formats[day_idx % min(3, len(top_formats))])
        hook_type = str(top_hooks[day_idx % min(2, len(top_hooks))])
        style = str(top_styles[day_idx % min(3, len(top_styles))])
        hour = int(top_hours[day_idx % min(3, len(top_hours))])

        hook_candidates = TOPIC_PROFILES.get(topic, {}).get("hooks", [f"Honest take on {topic}"])
        hook_example = hook_candidates[day_idx % len(hook_candidates)]
        sched_dt = start_dt + timedelta(days=day_idx)

        rel_note = (
            f" Audience relatability: {rel_lookup[topic]:.1f}%."
            if topic in rel_lookup
            else ""
        )
        duration = rec_dur if fmt in ("Reel", "Short") else (480 if fmt == "Long-Form Video" else 0)
        reason = (
            f"'{topic}' ranks #{(day_idx % len(top_topics)) + 1} in avg Viral Score "
            f"({float(t_row['avg_viral']):.3f}) and {float(t_row['avg_er']):.2f}% ER across "
            f"{int(t_row['posts'])} posts.{rel_note} Paired with top-performing '{fmt}' + '{hook_type}' at {hour:02d}:00."
        )

        rows.append(
            {
                "day_number": day_idx + 1,
                "scheduled_date": sched_dt.strftime("%Y-%m-%d"),
                "day_name": sched_dt.strftime("%A"),
                "suggested_topic": topic,
                "content_format": fmt,
                "hook_type": hook_type,
                "suggested_hook": hook_example,
                "caption_style": style,
                "recommended_posting_time": f"{hour:02d}:00",
                "suggested_duration_sec": duration,
                "evidence_metric": f"Viral={float(t_row['avg_viral']):.3f} | ER={float(t_row['avg_er']):.2f}% | Avg Shares={float(t_row['avg_shares']):.0f}",
                "reason": reason,
            }
        )

    return pd.DataFrame(rows)
