"""Reusable Plotly visualization builders with unified styling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config


def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 390) -> go.Figure:
    """Apply consistent SaaS dashboard typography, spacing, and color palette."""
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=title,
            font=dict(size=14, color=config.PALETTE["ink"]),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        height=height,
        margin=dict(l=44, r=28, t=68, b=74),
        font=dict(family="Inter, Segoe UI, sans-serif", color=config.PALETTE["slate"], size=12),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="top",
            y=-0.27,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    return fig


def plot_engagement_trend(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Engagement Rate Trend Over Time")
    daily = (
        df.assign(month=df["posting_date"].dt.to_period("W").dt.start_time)
        .groupby("month", as_index=False)
        .agg(
            avg_engagement=("engagement_rate", "mean"),
            avg_viral=("viral_score", "mean"),
            posts=("content_id", "count"),
        )
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["month"],
            y=daily["avg_engagement"],
            mode="lines+markers",
            name="Avg Engagement Rate (%)",
            line=dict(color=config.PALETTE["primary"], width=2.6),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["month"],
            y=daily["avg_viral"] * 100.0,
            mode="lines",
            name="Avg Viral Score (×100)",
            line=dict(color=config.PALETTE["secondary"], width=2.2, dash="dash"),
            yaxis="y2",
        )
    )
    fig.update_layout(
        yaxis=dict(title="Engagement Rate (%)"),
        yaxis2=dict(title="Viral Score (0–100)", overlaying="y", side="right", showgrid=False),
    )
    return apply_chart_theme(fig, "Weekly Engagement Rate & Viral Score Trend")


def plot_follower_growth(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Follower Growth Over Time")
    ts = df.sort_values("posting_date").copy()
    ts["cumulative_growth"] = ts["follower_growth"].fillna(0).cumsum()
    weekly = (
        ts.assign(week=ts["posting_date"].dt.to_period("W").dt.start_time)
        .groupby("week", as_index=False)
        .agg(weekly_gain=("follower_growth", "sum"), max_followers=("follower_count", "max"))
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=weekly["week"],
            y=weekly["weekly_gain"],
            name="Weekly New Followers",
            marker_color=config.PALETTE["primary_light"],
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weekly["week"],
            y=weekly["max_followers"],
            name="Total Followers",
            mode="lines+markers",
            line=dict(color=config.PALETTE["secondary"], width=2.5),
            yaxis="y2",
        )
    )
    fig.update_layout(
        yaxis=dict(title="Weekly Follower Gain"),
        yaxis2=dict(title="Total Follower Count", overlaying="y", side="right", showgrid=False),
    )
    return apply_chart_theme(fig, "Follower Growth Trajectory (Weekly Gain vs Total)")


def plot_topic_engagement(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Topic-wise Engagement Comparison")
    agg = (
        df.groupby("topic", as_index=False)
        .agg(
            avg_engagement=("engagement_rate", "mean"),
            avg_viral=("viral_score", "mean"),
            posts=("content_id", "count"),
        )
        .sort_values("avg_engagement", ascending=True)
    )
    fig = px.bar(
        agg,
        x="avg_engagement",
        y="topic",
        orientation="h",
        color="avg_viral",
        color_continuous_scale="Tealgrn",
        hover_data=["posts", "avg_viral"],
        labels={"avg_engagement": "Avg Engagement Rate (%)", "topic": "", "avg_viral": "Avg Viral Score"},
    )
    return apply_chart_theme(fig, "Topic-wise Average Engagement Rate (Colored by Viral Score)", height=400)


def plot_platform_comparison(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Platform-wise Performance")
    agg = (
        df.groupby("platform", as_index=False)
        .agg(
            avg_engagement=("engagement_rate", "mean"),
            avg_retention=("retention_rate", "mean"),
            avg_shares=("shares", "mean"),
            avg_saves=("saves", "mean"),
        )
    )
    fig = px.bar(
        agg.melt(id_vars="platform", value_vars=["avg_engagement", "avg_retention"], var_name="Metric", value_name="Value"),
        x="platform",
        y="Value",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[config.PALETTE["primary"], config.PALETTE["secondary"]],
        labels={"Value": "Percentage (%)", "platform": "Platform"},
    )
    return apply_chart_theme(fig, "Instagram vs YouTube: Engagement & Retention (%)")


def plot_content_type_performance(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Content-Type Performance")
    agg = (
        df.groupby("content_type", as_index=False)
        .agg(
            avg_engagement=("engagement_rate", "mean"),
            avg_viral=("viral_score", "mean"),
            avg_save_share=("save_to_share_ratio", "mean"),
            posts=("content_id", "count"),
        )
        .sort_values("avg_viral", ascending=False)
    )
    fig = px.bar(
        agg,
        x="content_type",
        y="avg_engagement",
        color="content_type",
        color_discrete_sequence=config.COLORWAY,
        hover_data=["posts", "avg_viral", "avg_save_share"],
        labels={"content_type": "Content Format", "avg_engagement": "Avg Engagement Rate (%)"},
    )
    fig.update_layout(showlegend=False)
    return apply_chart_theme(fig, "Engagement Rate by Content Format")


def plot_sentiment_distribution(comments_df: pd.DataFrame) -> go.Figure:
    if comments_df.empty or "predicted_sentiment" not in comments_df.columns:
        return apply_chart_theme(go.Figure(), "Audience Sentiment Distribution")
    counts = comments_df["predicted_sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    color_map = {"Positive": "#10B981", "Neutral": "#94A3B8", "Negative": "#E11D48"}
    fig = px.pie(
        counts,
        values="Count",
        names="Sentiment",
        hole=0.52,
        color="Sentiment",
        color_discrete_map=color_map,
    )
    fig.update_traces(textinfo="percent+label", textposition="outside")
    return apply_chart_theme(fig, "Overall Audience Sentiment Distribution")


def plot_save_to_share_ratio(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Save-to-Share Ratio by Topic")
    agg = (
        df.groupby("topic", as_index=False)
        .agg(
            avg_saves=("saves", "mean"),
            avg_shares=("shares", "mean"),
            avg_ratio=("save_to_share_ratio", "mean"),
            posts=("content_id", "count"),
        )
        .sort_values("avg_ratio", ascending=False)
    )
    fig = px.scatter(
        agg,
        x="avg_shares",
        y="avg_saves",
        size="posts",
        color="topic",
        text="topic",
        color_discrete_sequence=config.COLORWAY,
        hover_data=["avg_ratio", "posts"],
        labels={"avg_shares": "Avg Shares per Post", "avg_saves": "Avg Saves per Post"},
    )
    fig.update_traces(textposition="top center", textfont=dict(size=10))
    fig.update_layout(showlegend=False)
    return apply_chart_theme(fig, "Saves vs Shares Matrix (Save-to-Share Insight)", height=420)


def plot_viral_score_distribution(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Viral Score Distribution")
    fig = px.histogram(
        df,
        x="viral_score",
        color="viral_tier",
        nbins=30,
        barmode="overlay",
        color_discrete_map={"High": "#10B981", "Medium": "#F59E0B", "Low": "#94A3B8"},
        labels={"viral_score": "Viral Coefficient Score (0–1)", "viral_tier": "Viral Tier"},
    )
    fig.update_traces(opacity=0.8)
    return apply_chart_theme(fig, "Viral Coefficient Score Distribution by Tier")


def plot_posting_time_heatmap(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Posting Time Performance")
    tmp = df.copy()
    tmp["day_name"] = tmp["posting_date"].dt.day_name()
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = tmp.pivot_table(
        index="day_name",
        columns="posting_hour",
        values="engagement_rate",
        aggfunc="mean",
    ).reindex([d for d in day_order if d in tmp["day_name"].unique()])
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Indigo" if "Indigo" in px.colors.named_colorscales() else "Purples",
        labels=dict(x="Posting Hour (24h)", y="Day of Week", color="Avg ER (%)"),
    )
    return apply_chart_theme(fig, "Engagement Rate Heatmap: Day of Week × Posting Hour", height=360)


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cols = [
        "likes",
        "comments",
        "shares",
        "saves",
        "impressions",
        "reach",
        "views",
        "retention_rate",
        "engagement_rate",
        "follower_growth",
        "viral_score",
    ]
    available = [c for c in cols if c in df.columns]
    if df.empty or len(available) < 3:
        return apply_chart_theme(go.Figure(), "Engagement Metric Correlations")
    corr = df[available].corr(numeric_only=True).round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        labels=dict(color="Pearson r"),
    )
    return apply_chart_theme(fig, "Correlation Matrix of Engagement Metrics", height=440)


def plot_topic_relatability(comments_df: pd.DataFrame) -> go.Figure:
    if comments_df.empty or "predicted_relatability" not in comments_df.columns:
        return apply_chart_theme(go.Figure(), "Topic-wise Audience Relatability")
    grp = (
        comments_df.groupby(["topic", "predicted_relatability"])
        .size()
        .reset_index(name="count")
    )
    totals = grp.groupby("topic")["count"].transform("sum")
    grp["pct"] = (grp["count"] / np.where(totals == 0, 1, totals) * 100.0).round(1)
    fig = px.bar(
        grp,
        x="pct",
        y="topic",
        color="predicted_relatability",
        orientation="h",
        barmode="stack",
        color_discrete_map={"Relatable": "#0D9488", "Neutral": "#CBD5E1", "Not Relatable": "#E11D48"},
        labels={"pct": "Share of Comments (%)", "topic": "", "predicted_relatability": "Relatability"},
    )
    return apply_chart_theme(fig, "Topic-wise Audience Relatability Breakdown (%)", height=400)


def plot_top_content_chart(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    if df.empty:
        return apply_chart_theme(go.Figure(), "Top-Performing Content")
    top = df.sort_values("viral_score", ascending=False).head(top_n).copy()
    top["label"] = top["content_id"].astype(str) + " · " + top["topic"].astype(str).str.slice(0, 18)
    top = top.sort_values("viral_score", ascending=True)
    fig = px.bar(
        top,
        x="viral_score",
        y="label",
        color="platform",
        orientation="h",
        color_discrete_map={"Instagram": "#4F46E5", "YouTube": "#0D9488"},
        hover_data=["content_type", "engagement_rate", "shares", "saves"],
        labels={"viral_score": "Viral Coefficient Score", "label": ""},
    )
    return apply_chart_theme(fig, f"Top {top_n} Highest Viral-Score Posts", height=400)
