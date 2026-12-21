"""Page 8: Module 6 — Growth Visualization Dashboard (11 KPIs + 12 Interactive Charts)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db_connection import get_db
from modules.growth_analytics import compute_metric_correlations_with_target, compute_topic_growth_correlation
from modules.performance_tracker import compute_kpi_summary, filter_content
from utils.helpers import (
    format_compact_number,
    infer_data_source_mode,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from utils.visualization import (
    plot_content_type_performance,
    plot_correlation_heatmap,
    plot_engagement_trend,
    plot_follower_growth,
    plot_platform_comparison,
    plot_posting_time_heatmap,
    plot_save_to_share_ratio,
    plot_sentiment_distribution,
    plot_top_content_chart,
    plot_topic_engagement,
    plot_topic_relatability,
    plot_viral_score_distribution,
)

db = get_db()
raw_df = db.fetch_content_dataframe()
comments_df = db.fetch_comments_with_predictions()

render_page_header(
    title="Module 6: Growth Visualization Dashboard",
    subtitle="Interactive BI suite mapping 11 KPIs and 12 dynamic Plotly charts linking struggle topics, Save-to-Share ratios, relatability, and follower growth.",
    data_source_mode=infer_data_source_mode(raw_df),
)

if raw_df.empty:
    st.warning("No content data available.")
    st.stop()

# Global interactive filters
min_d, max_d = raw_df["posting_date"].min().date(), raw_df["posting_date"].max().date()
f1, f2, f3 = st.columns([1.4, 1, 1.4])
with f1:
    date_sel = st.date_input("Date Filter", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="growth_date")
with f2:
    plat_sel = st.multiselect("Platform Filter", sorted(raw_df["platform"].unique()), default=sorted(raw_df["platform"].unique()), key="growth_plat")
with f3:
    topic_sel = st.multiselect("Topic Filter", sorted(raw_df["topic"].unique()), default=[], key="growth_topic")

filtered = filter_content(
    raw_df,
    date_range=date_sel if isinstance(date_sel, tuple) and len(date_sel) == 2 else None,
    platforms=plat_sel,
    topics=topic_sel,
)
valid_ids = set(filtered["content_id"].astype(str))
filt_comments = comments_df[comments_df["content_id"].astype(str).isin(valid_ids)] if not comments_df.empty else comments_df
if filt_comments.empty and not comments_df.empty and topic_sel:
    filt_comments = comments_df[comments_df["topic"].isin(topic_sel)]

if filtered.empty:
    st.info("No records match these filters.")
    st.stop()

# All 11 Required KPI Cards
kpis = compute_kpi_summary(filtered, filt_comments)
r1 = st.columns(6)
with r1[0]:
    render_kpi_card("Total Posts", f"{kpis['total_posts']:,}", "", "#4F46E5")
with r1[1]:
    render_kpi_card("Impressions", format_compact_number(kpis["total_impressions"]), "", "#0D9488")
with r1[2]:
    render_kpi_card("Reach", format_compact_number(kpis["total_reach"]), "", "#0284C7")
with r1[3]:
    render_kpi_card("Total Likes", format_compact_number(kpis["total_likes"]), "", "#7C3AED")
with r1[4]:
    render_kpi_card("Total Comments", format_compact_number(kpis["total_comments"]), "", "#D97706")
with r1[5]:
    render_kpi_card("Total Shares", format_compact_number(kpis["total_shares"]), "", "#10B981")

r2 = st.columns(5)
with r2[0]:
    render_kpi_card("Total Saves", format_compact_number(kpis["total_saves"]), "", "#0D9488")
with r2[1]:
    render_kpi_card("Avg Engagement Rate", f"{kpis['avg_engagement_rate']:.2f}%", "", "#4F46E5")
with r2[2]:
    render_kpi_card("Avg Retention Rate", f"{kpis['avg_retention_rate']:.1f}%", "", "#0284C7")
with r2[3]:
    render_kpi_card("Follower Growth", f"+{format_compact_number(kpis['follower_growth'])}", "", "#7C3AED")
with r2[4]:
    render_kpi_card("Relatability Score", f"{kpis['relatability_pct']:.1f}%", "NLP tagged", "#E11D48")

# 12 Interactive Charts (2 per row × 6 rows)
row = st.columns(2)
with row[0]:
    st.plotly_chart(plot_engagement_trend(filtered), width="stretch")
with row[1]:
    st.plotly_chart(plot_follower_growth(filtered), width="stretch")

row = st.columns(2)
with row[0]:
    st.plotly_chart(plot_topic_engagement(filtered), width="stretch")
with row[1]:
    st.plotly_chart(plot_platform_comparison(filtered), width="stretch")

row = st.columns(2)
with row[0]:
    st.plotly_chart(plot_content_type_performance(filtered), width="stretch")
with row[1]:
    st.plotly_chart(plot_sentiment_distribution(filt_comments), width="stretch")

row = st.columns(2)
with row[0]:
    st.plotly_chart(plot_save_to_share_ratio(filtered), width="stretch")
with row[1]:
    st.plotly_chart(plot_viral_score_distribution(filtered), width="stretch")

row = st.columns(2)
with row[0]:
    st.plotly_chart(plot_top_content_chart(filtered, top_n=10), width="stretch")
with row[1]:
    st.plotly_chart(plot_posting_time_heatmap(filtered), width="stretch")

row = st.columns(2)
with row[0]:
    st.plotly_chart(plot_topic_relatability(filt_comments), width="stretch")
with row[1]:
    st.plotly_chart(plot_correlation_heatmap(filtered), width="stretch")

# Statistical drivers of follower growth
render_section_header("Statistical Drivers of Follower Growth (Pearson r)")
gc1, gc2 = st.columns(2)
with gc1:
    st.dataframe(compute_metric_correlations_with_target(filtered, "follower_growth"), width="stretch", hide_index=True)
with gc2:
    st.dataframe(compute_topic_growth_correlation(filtered), width="stretch", hide_index=True)
