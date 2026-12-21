"""Page 9: Module 7 — Trend Forecasting & Emerging Topics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database.db_connection import get_db
from modules.trend_forecasting import compute_topic_growth_summary, forecast_topic_series
from utils.helpers import (
    dataframe_to_csv_bytes,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from utils.visualization import apply_chart_theme

db = get_db()
trends_df = db.fetch_trends_dataframe(include_forecast=False)

is_sim = trends_df.empty or trends_df["data_source"].astype(str).str.contains("synthetic|demo", case=False).any()

render_page_header(
    title="Module 7: Trend Forecasting & Emerging Topics",
    subtitle="Identify rising hashtags and struggle topics using momentum analysis, moving averages, and Holt-Winters / Damped Holt Exponential Smoothing forecasts with 90% intervals.",
    data_source_mode="forecast" if is_sim else "real",
)

if is_sim:
    st.markdown(
        """
        <div class="callout-warn">
            <strong>Simulated Trends Disclosure:</strong> External live trend APIs are not connected.
            These weekly hashtag volumes represent <strong>simulated demonstration data</strong> — not live
            social media trends. You can upload your own historical hashtag CSV in <em>Data Upload & Management</em>.
        </div>
        """,
        unsafe_allow_html=True,
    )

if trends_df.empty:
    st.warning("No trend records available.")
    st.stop()

growth_df = compute_topic_growth_summary(trends_df)

rising_count = int(growth_df["trend_status"].isin(["Rising Fast", "Emerging"]).sum())
top_row = growth_df.iloc[0]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Fastest Rising Topic", str(top_row["topic"])[:20], f"Momentum: {top_row['momentum_pct']:+.1f}%", "#10B981")
with k2:
    render_kpi_card("Emerging Hashtag", str(top_row["hashtag"]), f"Latest vol: {top_row['latest_volume']:,}", "#4F46E5")
with k3:
    render_kpi_card("Rising / Emerging Topics", f"{rising_count} / {len(growth_df)}", "4-week momentum", "#0D9488")
with k4:
    render_kpi_card("History Depth", f"{int(top_row['weeks_observed'])} weeks", "Sufficient for ETS", "#0284C7")

# Momentum leaderboard
render_section_header("Emerging Topics & Hashtag Momentum Leaderboard")
col_t, col_b = st.columns([1.3, 1])
with col_t:
    st.dataframe(growth_df, width="stretch", hide_index=True)
with col_b:
    fig_mom = px.bar(
        growth_df.sort_values("momentum_pct", ascending=True),
        x="momentum_pct",
        y="topic",
        orientation="h",
        color="trend_status",
        color_discrete_map={"Rising Fast": "#10B981", "Emerging": "#0D9488", "Steady": "#94A3B8", "Cooling": "#E11D48"},
        labels={"momentum_pct": "Recent 4w Momentum (%)", "topic": ""},
    )
    st.plotly_chart(apply_chart_theme(fig_mom, "Topic Momentum Comparison (%)", height=360), width="stretch")

# Interactive Time-Series Forecaster
render_section_header("Interactive Time-Series Forecast")
fc1, fc2, fc3 = st.columns([1.5, 1.2, 1])
with fc1:
    sel_topic = st.selectbox("Select Topic to Forecast", growth_df["topic"].tolist())
with fc2:
    method = st.selectbox(
        "Forecasting Method",
        ["holt_winters", "holt_damped", "moving_average"],
        format_func=lambda m: {
            "holt_winters": "Holt-Winters Seasonal ETS (12w)",
            "holt_damped": "Damped Holt Exponential Smoothing",
            "moving_average": "4-Week Moving Average Baseline",
        }[m],
    )
with fc3:
    horizon = st.slider("Forecast Horizon (weeks)", 4, 16, 8)

try:
    fc = forecast_topic_series(trends_df, sel_topic, horizon_weeks=horizon, method=method)
    h = fc["history_df"]
    f = fc["forecast_df"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["week_start"], y=h["mention_volume"], mode="lines+markers", name="Historical Volume", line=dict(color="#4F46E5", width=2.2)))
    fig.add_trace(go.Scatter(x=h["week_start"], y=h["ma_4w"], mode="lines", name="4-Week Moving Avg", line=dict(color="#64748B", width=1.6, dash="dot")))
    fig.add_trace(go.Scatter(x=f["week_start"], y=f["mention_volume"], mode="lines+markers", name=f"Forecast ({fc['model_label']})", line=dict(color="#0D9488", width=2.6, dash="dash")))
    fig.add_trace(
        go.Scatter(
            x=pd.concat([f["week_start"], f["week_start"].iloc[::-1]]),
            y=pd.concat([f["forecast_upper"], f["forecast_lower"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(13, 148, 136, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Approx. 90% Prediction Interval",
        )
    )
    st.plotly_chart(apply_chart_theme(fig, f"{sel_topic} ({fc['hashtag']}) — Projected Change: {fc['projected_change_pct']:+.1f}%", height=420), width="stretch")

    if st.button("Save Forecast to Database", type="primary"):
        saved = db.upsert_trends_dataframe(f)
        st.success(f"Saved **{saved}** forecasted week(s) for **{sel_topic}** into `trend_records`.")

    st.dataframe(f[["week_start", "topic", "hashtag", "mention_volume", "forecast_lower", "forecast_upper"]], width="stretch", hide_index=True)
    st.download_button(
        "Download Forecast Table (.csv)",
        data=dataframe_to_csv_bytes(f),
        file_name=f"trend_forecast_{sel_topic.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )
except Exception as exc:
    st.error(f"Forecast failed: {exc}")

render_section_header("All Topics Historical Mention Curves")
fig_all = px.line(
    trends_df,
    x="week_start",
    y="mention_volume",
    color="topic",
    labels={"week_start": "Week", "mention_volume": "Mention Volume", "topic": "Topic"},
)
st.plotly_chart(apply_chart_theme(fig_all, "Historical Weekly Mention Volume Across All Topics", height=380), width="stretch")
