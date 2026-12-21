"""Generate reproducible Markdown strategy report and 20-section PDF Final Project Report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

import config
from database.db_connection import get_db
from modules.recommendation_engine import generate_7day_content_calendar, generate_strategy_insights
from modules.report_generator import generate_final_pdf_report


def write_strategy_markdown(content_df: pd.DataFrame, comments_df: pd.DataFrame, calendar_df: pd.DataFrame) -> Path:
    insights = generate_strategy_insights(content_df, comments_df)
    top_t = insights["by_topic"].iloc[0]
    top_f = insights["by_format"].iloc[0]
    top_h = insights["by_hook"].iloc[0]
    top_s = insights["by_style"].iloc[0]
    best_hr = int(insights["by_hour"].iloc[0]["posting_hour"])
    dur = insights["recommended_duration"]

    lines = [
        "# Data-Backed Social Engagement Strategy Report",
        "",
        "> **Data Provenance:** Computed directly from the active SQLite database (`synthetic_demo` records unless replaced by genuine uploads). No performance figures are fabricated.",
        "",
        "## Executive Recommendations",
        f"- **Top-Performing Struggle Topic:** **{top_t['topic']}** (Avg Viral Score: `{top_t['avg_viral']:.3f}`, Avg ER: `{top_t['avg_er']:.2f}%`, n={int(top_t['posts'])} posts).",
        f"- **Recommended Content Format:** **{top_f['content_type']}** (Avg Viral Score: `{top_f['avg_viral']:.3f}`, Avg Retention: `{top_f['avg_retention']:.1f}%`).",
        f"- **Winning Hook Style:** **{top_h['hook_type']}** (Avg Retention: `{top_h['avg_retention']:.1f}%`, Avg Viral Score: `{top_h['avg_viral']:.3f}`).",
        f"- **Best Caption Style:** **{top_s['caption_style']}** (Avg Saves: `{top_s['avg_saves']:.1f}`, Avg Viral Score: `{top_s['avg_viral']:.3f}`).",
        f"- **Optimal Posting Window:** **{best_hr:02d}:00** local time.",
        f"- **Suggested Short-Video Length:** **{dur['min']}–{dur['max']} seconds** (median `{dur['median']}s` among top-quartile videos).",
        "",
    ]
    if insights["sentiment_summary"]:
        ss = insights["sentiment_summary"]
        lines.append(
            f"- **Highest Audience Relatability Topic (NLP):** **{ss['top_relatable_topic']}** (`{ss['top_relatable_pct']:.1f}%` tagged Relatable)."
        )
        lines.append("")

    lines.extend([
        "## Topic Performance Ranking",
        "",
        "| Topic | Posts | Avg ER (%) | Avg Viral Score | Avg Saves | Avg Shares | Avg Follower Growth |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in insights["by_topic"].iterrows():
        lines.append(
            f"| {r['topic']} | {int(r['posts'])} | {r['avg_er']:.2f} | {r['avg_viral']:.3f} | "
            f"{r['avg_saves']:.1f} | {r['avg_shares']:.1f} | {r['avg_growth']:.1f} |"
        )

    lines.extend([
        "",
        "## 7-Day Content Strategy Calendar",
        "",
        "| Date | Topic | Format | Hook Type | Suggested Hook | Caption Style | Time | Evidence |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for _, r in calendar_df.iterrows():
        lines.append(
            f"| {r['scheduled_date']} | {r['suggested_topic']} | {r['content_format']} | {r['hook_type']} | "
            f"{r['suggested_hook']} | {r['caption_style']} | {r['recommended_posting_time']} | {r['evidence_metric']} |"
        )

    out = config.REPORTS_DIR / "strategy_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    db = get_db()
    content_df = db.fetch_content_dataframe()
    comments_df = db.fetch_comments_with_predictions()
    calendar_df = generate_7day_content_calendar(content_df, comments_df)

    md_path = write_strategy_markdown(content_df, comments_df, calendar_df)
    pdf_path = generate_final_pdf_report(content_df, comments_df, calendar_df)
    print(f"Strategy report saved: {md_path} ({md_path.stat().st_size} bytes)")
    print(f"PDF final report saved: {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
