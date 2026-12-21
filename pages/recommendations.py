"""Page 7: Module 5 — Engagement Optimization Recommender."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db_connection import get_db
from modules.recommendation_engine import generate_7day_content_calendar, generate_strategy_insights
from utils.helpers import (
    dataframe_to_csv_bytes,
    infer_data_source_mode,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from utils.visualization import apply_chart_theme

db = get_db()
content_df = db.fetch_content_dataframe()
comments_df = db.fetch_comments_with_predictions()

render_page_header(
    title="Module 5: Engagement Optimization Recommender",
    subtitle="Prescriptive content strategy derived strictly from historical performance — recommending winning topics, formats, video lengths, hooks, caption styles, posting hours, and a 7-day calendar.",
    data_source_mode=infer_data_source_mode(content_df),
)

if content_df.empty:
    st.warning("No content records available. Upload data or seed demo records first.")
    st.stop()

insights = generate_strategy_insights(content_df, comments_df)
top_topic = insights["by_topic"].iloc[0]
top_fmt = insights["by_format"].iloc[0]
top_hook = insights["by_hook"].iloc[0]
top_style = insights["by_style"].iloc[0]
top_hour = int(insights["by_hour"].iloc[0]["posting_hour"])
dur = insights["recommended_duration"]

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card("Top Topic", str(top_topic["topic"])[:18], f"Viral {top_topic['avg_viral']:.3f} | ER {top_topic['avg_er']:.2f}%", "#4F46E5")
with c2:
    render_kpi_card("Best Format", str(top_fmt["content_type"]), f"ER {top_fmt['avg_er']:.2f}% | Ret {top_fmt['avg_retention']:.1f}%", "#0D9488")
with c3:
    render_kpi_card("Winning Hook", str(top_hook["hook_type"]), f"Retention {top_hook['avg_retention']:.1f}%", "#0284C7")
with c4:
    render_kpi_card("Best Caption Style", str(top_style["caption_style"])[:18], f"Avg Saves: {top_style['avg_saves']:.0f}", "#7C3AED")
with c5:
    render_kpi_card("Optimal Slot & Length", f"{top_hour:02d}:00", f"Short-video: {dur['min']}–{dur['max']}s", "#D97706")

# Evidence breakdown charts
col_l, col_r = st.columns(2)
with col_l:
    fig_h = px.bar(
        insights["by_hook"].sort_values("avg_viral", ascending=True),
        x="avg_viral",
        y="hook_type",
        orientation="h",
        color="avg_retention",
        color_continuous_scale="Tealgrn",
        labels={"avg_viral": "Avg Viral Score", "hook_type": "", "avg_retention": "Retention (%)"},
    )
    st.plotly_chart(apply_chart_theme(fig_h, "Hook Type Effectiveness (Viral Score & Retention)", height=320), width="stretch")
with col_r:
    fig_s = px.bar(
        insights["by_style"].sort_values("avg_viral", ascending=True),
        x="avg_viral",
        y="caption_style",
        orientation="h",
        color="avg_saves",
        color_continuous_scale="Purples",
        labels={"avg_viral": "Avg Viral Score", "caption_style": "", "avg_saves": "Avg Saves"},
    )
    st.plotly_chart(apply_chart_theme(fig_s, "Caption Style Effectiveness (Viral Score & Saves)", height=320), width="stretch")

# Audience Sentiment insight callout
if insights["sentiment_summary"]:
    ss = insights["sentiment_summary"]
    st.markdown(
        f"""
        <div class="callout-note">
            <strong>Audience Relatability Evidence:</strong> Across analyzed comments,
            <strong>{ss['top_relatable_topic']}</strong> achieves the highest relatability rate
            at <strong>{ss['top_relatable_pct']:.1f}%</strong>. Prioritizing this topic in empathetic
            story formats aligns directly with audience problem awareness.
        </div>
        """,
        unsafe_allow_html=True,
    )

render_section_header("Data-Backed 7-Day Content Strategy Calendar")
if st.button("Regenerate & Save 7-Day Calendar to Database", type="primary"):
    cal_df = generate_7day_content_calendar(content_df, comments_df)
    saved = db.save_recommendations(cal_df)
    st.success(f"Generated and saved **{saved}** daily strategy recommendations to SQLite.")
else:
    cal_df = generate_7day_content_calendar(content_df, comments_df)

st.dataframe(
    cal_df[
        [
            "day_number",
            "scheduled_date",
            "day_name",
            "suggested_topic",
            "content_format",
            "hook_type",
            "suggested_hook",
            "caption_style",
            "recommended_posting_time",
            "suggested_duration_sec",
            "evidence_metric",
            "reason",
        ]
    ],
    width="stretch",
    hide_index=True,
)

st.download_button(
    "Download 7-Day Content Calendar (.csv)",
    data=dataframe_to_csv_bytes(cal_df),
    file_name="recommended_7day_content_calendar.csv",
    mime="text/csv",
)

render_section_header("Full Topic & Posting-Hour Evidence Tables")
ec1, ec2 = st.columns([1.3, 1])
with ec1:
    st.dataframe(insights["by_topic"].round(3), width="stretch", hide_index=True)
with ec2:
    st.dataframe(insights["by_hour"].round(3), width="stretch", hide_index=True)
