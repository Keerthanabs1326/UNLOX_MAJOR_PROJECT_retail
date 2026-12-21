"""Page 1: Home / Overview — Project Introduction & Executive Snapshot."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

import config
from database.db_connection import get_db
from modules.performance_tracker import compute_kpi_summary
from utils.helpers import (
    format_compact_number,
    infer_data_source_mode,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from utils.visualization import plot_engagement_trend, plot_topic_engagement

db = get_db()
content_df = db.fetch_content_dataframe()
comments_df = db.fetch_comments_with_predictions()
mode = infer_data_source_mode(content_df)

render_page_header(
    title=config.APP_TITLE,
    subtitle=(
        "An evidence-based Data Science ecosystem replacing creative guesswork with statistical modeling, "
        "leakage-free ML virality prediction, NLP relatability scoring, A/B experimentation, and trend forecasting."
    ),
    data_source_mode=mode,
)

# Dataset Validation Notice (prominent transparency)
retail_audit_path = config.REPORTS_DIR / "retail_audit_summary.json"
retail_rows = 73000
if retail_audit_path.exists():
    try:
        retail_rows = json.loads(retail_audit_path.read_text(encoding="utf-8"))["sheet_details"]["Sheet1"]["rows"]
    except Exception:
        pass

st.markdown(
    f"""
    <div class="callout-warn">
        <strong>Dataset Validation Disclosure:</strong> The accompanying Excel workbook
        <code>4877028-Retail_Sales_Data (1) (1).xlsx</code> ({retail_rows:,} rows × 19 columns) contains
        <em>retail store sales transactions</em> — not social media metrics. It is kept strictly isolated in
        <code>data/external/</code>. Charts below currently display clearly labeled <strong>synthetic demonstration data</strong>
        unless you upload genuine Instagram/YouTube CSV exports on the <em>Data Upload & Management</em> page.
    </div>
    """,
    unsafe_allow_html=True,
)

# Executive KPI strip
kpis = compute_kpi_summary(content_df, comments_df)
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card("Total Posts", f"{kpis['total_posts']:,}", "Instagram + YouTube", "#4F46E5")
with c2:
    render_kpi_card("Total Reach", format_compact_number(kpis["total_reach"]), f"{format_compact_number(kpis['total_impressions'])} impressions", "#0D9488")
with c3:
    render_kpi_card("Avg Engagement Rate", f"{kpis['avg_engagement_rate']:.2f}%", f"Retention: {kpis['avg_retention_rate']:.1f}%", "#0284C7")
with c4:
    render_kpi_card("Follower Growth", f"+{format_compact_number(kpis['follower_growth'])}", "Net followers gained", "#7C3AED")
with c5:
    render_kpi_card("Relatability Score", f"{kpis['relatability_pct']:.1f}%", "From NLP comment tagging", "#D97706")

# Quick visual preview
col_left, col_right = st.columns(2)
with col_left:
    st.plotly_chart(plot_engagement_trend(content_df), width="stretch")
with col_right:
    st.plotly_chart(plot_topic_engagement(content_df), width="stretch")

# Seven Modules Overview Cards
render_section_header("The Seven Core Project Modules")
modules_info = [
    ("Module 1", "Content Performance Tracker", "Upload CSV/Excel exports, validate schemas, calculate engagement & save-to-share ratios, rank content, and manage IG/YT API stubs."),
    ("Module 2", "Virality Prediction Engine", "Configurable weighted Viral Coefficient (Shares 0.35, Saves 0.30, Comments 0.20, Likes 0.15) with leakage-free LR, RF & GBC classifiers."),
    ("Module 3", "Audience Sentiment Analyzer", "NLTK/TextBlob + TF-IDF NLP pipeline separating general Sentiment (Pos/Neu/Neg) from Problem-Awareness Relatability."),
    ("Module 4", "A/B Testing Framework", "Controlled comparisons using Welch's t-test, Mann-Whitney U, and Chi-Square with effect sizes, alpha control, and power safeguards."),
    ("Module 5", "Engagement Optimizer", "Prescriptive recommendations for topics, formats, durations, hooks, caption styles, and a data-backed 7-day content calendar."),
    ("Module 6", "Growth Analytics Dashboard", "11 dynamic KPI cards and 12 interactive Plotly charts synced across date, platform, and topic filters."),
    ("Module 7", "Trend Forecasting Module", "Weekly hashtag momentum analysis and Holt/Holt-Winters ETS time-series forecasts with 90% prediction intervals."),
]

row1 = st.columns(4)
for idx in range(4):
    code, title, desc = modules_info[idx]
    with row1[idx]:
        st.markdown(
            f'<div class="module-card"><div class="module-num">{code}</div><div class="module-title">{title}</div><div class="module-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )

row2 = st.columns(3)
for idx in range(3):
    code, title, desc = modules_info[idx + 4]
    with row2[idx]:
        st.markdown(
            f'<div class="module-card"><div class="module-num">{code}</div><div class="module-title">{title}</div><div class="module-desc">{desc}</div></div>',
            unsafe_allow_html=True,
        )

# Quick navigation buttons (functional page_link!)
render_section_header("Quick Jump")
q1, q2, q3, q4 = st.columns(4)
with q1:
    st.page_link("pages/data_management.py", label="📥 Upload Your Social CSV", width="stretch")
with q2:
    st.page_link("pages/virality.py", label="🚀 Predict Content Virality", width="stretch")
with q3:
    st.page_link("pages/sentiment.py", label="💬 Analyze Comments (NLP)", width="stretch")
with q4:
    st.page_link("pages/reports.py", label="📑 Download PDF Report", width="stretch")
