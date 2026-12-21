"""Consistent, publication-quality Plotly chart builders for Retail Analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config


def style_fig(fig: go.Figure, title: str = "", height: int = 330, legend_bottom: bool = False) -> go.Figure:
    """Apply crisp white executive BI theme with clear grids and uncluttered legends."""
    font_family = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    legend_cfg = (
        dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title_text="", font=dict(size=11, color=config.PALETTE["slate"]))
        if legend_bottom
        else dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title_text="", font=dict(size=11, color=config.PALETTE["slate"]))
    )
    bottom_margin = 70 if legend_bottom else 44
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>" if title else "", x=0.0, font=dict(size=13.5, color=config.PALETTE["ink"], family=font_family)),
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=48 if title else 24, b=bottom_margin),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(size=11, color=config.PALETTE["slate"], family=font_family),
        legend=legend_cfg,
        hoverlabel=dict(bgcolor="#0F2942", font_color="#FFFFFF", font_size=11.5, font_family=font_family),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", zeroline=False, tickfont=dict(size=10.5, color="#64748B"))
    fig.update_yaxes(gridcolor="#EEF2F6", linecolor="#E2E8F0", zeroline=False, tickfont=dict(size=10.5, color="#64748B"))
    return fig


def chart_monthly_revenue_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly_df["Month"],
            y=monthly_df["Revenue_Cr"],
            mode="lines+markers",
            name="Net Revenue (₹ Cr)",
            line=dict(color=config.PALETTE["teal"], width=2.8),
            marker=dict(size=6, color=config.PALETTE["navy"]),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.08)",
            hovertemplate="%{x|%b %Y}: <b>₹%{y:,.2f} Cr</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["Month"],
            y=monthly_df["Gross_Sales"] / 1e7,
            mode="lines",
            name="Gross Sales (₹ Cr)",
            line=dict(color=config.PALETTE["navy"], width=1.8, dash="dash"),
            hovertemplate="%{x|%b %Y}: <b>₹%{y:,.2f} Cr</b><extra></extra>",
        )
    )
    fig.update_yaxes(title_text="₹ Crore")
    return style_fig(fig, "Monthly Revenue vs Gross Sales Trend", height=320)


def chart_store_bubble(store_df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        store_df,
        x="Units_Sold",
        y="Revenue",
        size="Avg_Order_Value",
        color="Region",
        text="Store_Location",
        color_discrete_map=config.REGION_COLORS,
        hover_data={"Revenue_Cr": ":.2f", "Avg_Store_Rating": ":.3f", "Transactions": ":,"},
        size_max=34,
    )
    fig.update_traces(textposition="top center", textfont=dict(size=10, color=config.PALETTE["ink"]))
    fig.update_xaxes(title_text="Units Sold", gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="Net Revenue (₹)")
    return style_fig(fig, "Store-Wise Revenue vs Units Sold", height=330)


def chart_region_total_vs_per_store(region_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=region_df["Region"],
            y=region_df["Revenue_Cr"],
            name="Total Revenue (₹ Cr)",
            marker_color=config.PALETTE["navy"],
            text=region_df["Revenue_Cr"].apply(lambda v: f"₹{v:,.0f}"),
            textposition="outside",
            hovertemplate="%{x}: <b>₹%{y:,.2f} Cr</b><extra>Total</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=region_df["Region"],
            y=region_df["Revenue_Per_Store_Cr"],
            name="Revenue / Store (₹ Cr)",
            marker_color=config.PALETTE["teal"],
            text=region_df["Revenue_Per_Store_Cr"].apply(lambda v: f"₹{v:,.0f}"),
            textposition="outside",
            hovertemplate="%{x}: <b>₹%{y:,.2f} Cr</b><extra>Per Store</extra>",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="₹ Crore", range=[0, float(region_df["Revenue_Cr"].max()) * 1.18])
    return style_fig(fig, "Region: Total Revenue vs Revenue per Store", height=330)


def chart_store_rating_bar(store_df: pd.DataFrame) -> go.Figure:
    s = store_df.sort_values("Avg_Store_Rating", ascending=True)
    fig = px.bar(
        s,
        x="Avg_Store_Rating",
        y="Store_Location",
        color="Region",
        orientation="h",
        color_discrete_map=config.REGION_COLORS,
        text=s["Avg_Store_Rating"].apply(lambda v: f"{v:.3f}"),
    )
    fig.update_traces(textposition="outside")
    min_r = max(0.0, float(s["Avg_Store_Rating"].min()) - 0.15)
    fig.update_xaxes(title_text="Avg Store Rating", range=[min_r, 5.05], gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="")
    return style_fig(fig, "Average Store Rating by Location", height=320)


def chart_store_units_bar(store_df: pd.DataFrame) -> go.Figure:
    s = store_df.sort_values("Units_Sold", ascending=True)
    fig = px.bar(
        s,
        x="Units_Sold",
        y="Store_Location",
        orientation="h",
        color_discrete_sequence=[config.PALETTE["teal"]],
        text=s["Units_Sold"].apply(lambda v: f"{v / 1e3:,.1f} K"),
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(title_text="Units Sold", range=[0, float(s["Units_Sold"].max()) * 1.18], gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="")
    return style_fig(fig, "Units Sold by Store", height=320)


def chart_store_category_heatmap(df: pd.DataFrame) -> go.Figure:
    pivot = (
        df.pivot_table(
            index="Store_Location",
            columns="Product_Category",
            values="Revenue",
            aggfunc="sum",
            fill_value=0.0,
        )
        / 1e7
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            colorscale=config.TEAL_HEATMAP_SCALE,
            text=pivot.values.round(1),
            texttemplate="%{text:.1f}",
            textfont=dict(size=10),
            colorbar=dict(title="₹ Cr", thickness=12),
            hovertemplate="Store: <b>%{y}</b><br>Category: <b>%{x}</b><br>Revenue: <b>₹%{z:,.2f} Cr</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title_text="Store Location")
    fig.update_xaxes(title_text="Product Category")
    return style_fig(fig, "Store × Product Category Revenue Heatmap (₹ Crore)", height=360)


def chart_category_bar(cat_df: pd.DataFrame) -> go.Figure:
    c = cat_df.sort_values("Revenue_Cr", ascending=True)
    fig = px.bar(
        c,
        x="Revenue_Cr",
        y="Product_Category",
        orientation="h",
        color="Product_Category",
        color_discrete_sequence=config.COLORWAY,
        text=c["Revenue_Cr"].apply(lambda v: f"₹{v:,.1f} Cr"),
    )
    fig.update_layout(showlegend=False)
    fig.update_traces(textposition="outside")
    fig.update_xaxes(title_text="Net Revenue (₹ Crore)", range=[0, float(c["Revenue_Cr"].max()) * 1.2], gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="")
    return style_fig(fig, "Revenue by Product Category", height=300)


def chart_forecast(fc_result: dict) -> go.Figure:
    hist = fc_result["history_df"]
    fc = fc_result["forecast_df"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["Date"],
            y=hist["Revenue_Cr"],
            mode="lines",
            name="Actual Revenue",
            line=dict(color=config.PALETTE["navy"], width=2.2),
            hovertemplate="%{x|%Y-%m-%d}: <b>₹%{y:,.2f} Cr</b><extra>Actual</extra>",
        )
    )
    # Confidence interval ribbon
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["Date"], fc["Date"].iloc[::-1]]),
            y=pd.concat([fc["Upper_Cr"], fc["Lower_Cr"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(15, 118, 110, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Prediction Band",
        )
    )
    # Connect last actual point smoothly to forecast start
    conn_x = pd.concat([hist["Date"].iloc[-1:], fc["Date"]])
    conn_y = pd.concat([hist["Revenue_Cr"].iloc[-1:], fc["Forecast_Cr"]])
    fig.add_trace(
        go.Scatter(
            x=conn_x,
            y=conn_y,
            mode="lines+markers",
            name=f"Forecast ({fc_result['chosen_model']})",
            line=dict(color=config.PALETTE["teal"], width=2.6, dash="dash"),
            marker=dict(size=5, color=config.PALETTE["teal"]),
            hovertemplate="%{x|%Y-%m-%d}: <b>₹%{y:,.2f} Cr</b><extra>Forecast</extra>",
        )
    )
    fig.update_yaxes(title_text="Revenue (₹ Crore)")
    return style_fig(fig, f"Revenue Forecast — {fc_result['chosen_model']}", height=370)


def chart_cluster_scatter(clustered_df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        clustered_df,
        x="PCA_1",
        y="PCA_2",
        color="Segment",
        size="Revenue_Cr",
        text="Store_Location",
        color_discrete_sequence=config.COLORWAY,
        hover_data={
            "Region": True,
            "Revenue_Cr": ":.2f",
            "Avg_Store_Rating": ":.3f",
            "Avg_Discount_Pct": ":.2f",
            "Promo_Rate_Pct": ":.1f",
        },
        size_max=34,
    )
    fig.update_traces(textposition="top center", textfont=dict(size=10, color=config.PALETTE["ink"]))
    fig.update_xaxes(title_text="Principal Component 1", gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="Principal Component 2")
    return style_fig(fig, "K-Means Store Clusters (PCA 2D Projection)", height=350)
