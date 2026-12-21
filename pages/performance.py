"""Page 3: Module 1 — Content Performance Tracker."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db_connection import get_db
from modules.performance_tracker import (
    compute_kpi_summary,
    filter_content,
    get_grouped_summary,
    get_performance_rankings,
)
from utils.helpers import (
    dataframe_to_csv_bytes,
    format_compact_number,
    infer_data_source_mode,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from utils.visualization import plot_content_type_performance, plot_platform_comparison, plot_top_content_chart

db = get_db()
raw_df = db.fetch_content_dataframe()
comments_df = db.fetch_comments_with_predictions()

render_page_header(
    title="Module 1: Content Performance Tracker",
    subtitle="Filter Instagram & YouTube content records, inspect engagement rates and save-to-share ratios, and rank top-performing posts.",
    data_source_mode=infer_data_source_mode(raw_df),
)

if raw_df.empty:
    st.warning("No social media content found. Upload a CSV or reload demo data in Data Upload & Management.")
    st.stop()

# Sidebar-free clean horizontal filter bar
min_d, max_d = raw_df["posting_date"].min().date(), raw_df["posting_date"].max().date()
f1, f2, f3, f4 = st.columns([1.4, 1, 1.3, 1.2])
with f1:
    date_sel = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
with f2:
    plat_sel = st.multiselect("Platform", sorted(raw_df["platform"].unique()), default=sorted(raw_df["platform"].unique()))
with f3:
    topic_sel = st.multiselect("Topic", sorted(raw_df["topic"].unique()), default=[])
with f4:
    type_sel = st.multiselect("Content Format", sorted(raw_df["content_type"].unique()), default=[])

filtered = filter_content(
    raw_df,
    date_range=date_sel if isinstance(date_sel, tuple) and len(date_sel) == 2 else None,
    platforms=plat_sel,
    topics=topic_sel,
    content_types=type_sel,
)

if filtered.empty:
    st.info("No posts match the selected filters. Adjust your filter selections.")
    st.stop()

kpis = compute_kpi_summary(filtered, comments_df)
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Posts Matched", f"{kpis['total_posts']:,}", f"of {len(raw_df):,} total", "#4F46E5")
with k2:
    render_kpi_card("Total Views", format_compact_number(filtered["views"].sum()), f"Likes: {format_compact_number(kpis['total_likes'])}", "#0D9488")
with k3:
    render_kpi_card("Shares & Saves", f"{format_compact_number(kpis['total_shares'])} / {format_compact_number(kpis['total_saves'])}", "High-intent actions", "#0284C7")
with k4:
    render_kpi_card("Avg Engagement Rate", f"{kpis['avg_engagement_rate']:.2f}%", f"Avg Retention: {kpis['avg_retention_rate']:.1f}%", "#7C3AED")
with k5:
    render_kpi_card("Avg Save-to-Share", f"{kpis['avg_save_to_share']:.2f}×", f"Viral Score: {kpis['avg_viral_score']:.3f}", "#D97706")

col_a, col_b = st.columns(2)
with col_a:
    st.plotly_chart(plot_platform_comparison(filtered), width="stretch")
with col_b:
    st.plotly_chart(plot_content_type_performance(filtered), width="stretch")

render_section_header("Content Performance Rankings")
rc1, rc2, rc3 = st.columns([1.2, 1, 1])
with rc1:
    sort_col = st.selectbox(
        "Rank By",
        ["viral_score", "engagement_rate", "shares", "saves", "save_to_share_ratio", "retention_rate", "follower_growth", "impressions"],
    )
with rc2:
    top_n = st.slider("Number of Posts", 5, min(100, len(filtered)), min(15, len(filtered)))
with rc3:
    order = st.radio("Order", ["Top Performers", "Lowest Performers"], horizontal=True)

ranked = get_performance_rankings(filtered, sort_by=sort_col, top_n=top_n, ascending=(order == "Lowest Performers"))
st.dataframe(ranked, width="stretch", hide_index=True)

st.download_button(
    "Download Filtered Performance Table (.csv)",
    data=dataframe_to_csv_bytes(filtered),
    file_name="filtered_content_performance.csv",
    mime="text/csv",
)

render_section_header("Grouped Summary & Top Posts Visual")
gc1, gc2 = st.columns([1.15, 1])
with gc1:
    grp_by = st.selectbox("Group Metrics By", ["topic", "content_type", "platform", "hook_type", "caption_style"])
    st.dataframe(get_grouped_summary(filtered, grp_by), width="stretch", hide_index=True)
with gc2:
    st.plotly_chart(plot_top_content_chart(filtered, top_n=10), width="stretch")
