"""Page 1: Executive Overview — High-level revenue, margin leakage, category & regional snapshot."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core.analytics import (
    compute_category_summary,
    compute_executive_kpis,
    compute_monthly_series,
    compute_region_summary,
    compute_store_summary,
)
from core.charts import chart_category_bar, chart_monthly_revenue_trend, style_fig
from ui.components import ensure_non_empty, format_inr_crore, format_units, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Executive Overview",
    subtitle="Enterprise retail sales snapshot covering net revenue, discount leakage, volume, loyalty, and top performers.",
    icon="🏠",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

kpis = compute_executive_kpis(df)
store_df = compute_store_summary(df)
cat_df = compute_category_summary(df)
reg_df = compute_region_summary(df)
monthly_df = compute_monthly_series(df)

r1 = st.columns(4)
with r1[0]:
    render_kpi("Net Revenue", format_inr_crore(kpis["total_revenue"]), f"Gross: {format_inr_crore(kpis['gross_sales'])}", "💰", config.PALETTE["teal"], "#F0FDFA")
with r1[1]:
    render_kpi("Units Sold", format_units(kpis["total_units"]), f"{kpis['transactions']:,} transactions", "📦", config.PALETTE["navy"], "#EFF6FF")
with r1[2]:
    render_kpi("Discount Leakage", format_inr_crore(kpis["discount_amount"]), f"Avg {kpis['avg_discount']:.1f}% ({kpis['discount_rate_effective']:.1f}% eff.)", "🏷️", config.PALETTE["amber"], "#FFFBEB")
with r1[3]:
    render_kpi("Avg Order Value", format_inr_crore(kpis["aov"]), f"Avg Store Rating: {kpis['avg_rating']:.3f} / 5.0", "🧾", config.PALETTE["blue"], "#EFF6FF")

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

r2 = st.columns(4)
with r2[0]:
    top_store = store_df.iloc[0] if not store_df.empty else None
    render_kpi("Top Store", str(top_store["Store_Location"]) if top_store is not None else "-", f"₹{top_store['Revenue_Cr']:,.2f} Cr" if top_store is not None else "", "🏆", config.PALETTE["emerald"], "#ECFDF5")
with r2[1]:
    top_cat = cat_df.iloc[0] if not cat_df.empty else None
    render_kpi("Leading Category", str(top_cat["Product_Category"]) if top_cat is not None else "-", f"{top_cat['Share_Pct']:.1f}% share" if top_cat is not None else "", "🛒", config.PALETTE["indigo"], "#EEF2FF")
with r2[2]:
    render_kpi("Returning Customers", f"{kpis['returning_share_pct']:.1f}%", f"Promo orders: {kpis['promo_share_pct']:.1f}%", "🔁", config.PALETTE["teal"], "#F0FDFA")
with r2[3]:
    render_kpi("Low-Stock Alerts", f"{kpis['low_stock_rows']:,}", "Records with stock < 100 units", "⚠️", config.PALETTE["rose"], "#FFF1F2")

st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    st.plotly_chart(chart_monthly_revenue_trend(monthly_df), width="stretch")

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.plotly_chart(chart_category_bar(cat_df), width="stretch")
with c2:
    with st.container(border=True):
        fig_reg = px.pie(
            reg_df,
            names="Region",
            values="Revenue_Cr",
            hole=0.52,
            color="Region",
            color_discrete_map=config.REGION_COLORS,
        )
        fig_reg.update_traces(textinfo="label+percent", hovertemplate="%{label}: <b>₹%{value:,.2f} Cr</b> (%{percent})<extra></extra>")
        style_fig(fig_reg, "Revenue Share by Region", height=300)
        st.plotly_chart(fig_reg, width="stretch")

with st.container(border=True):
    st.markdown('<div class="ret-sec-title">Store Leaderboard Snapshot</div>', unsafe_allow_html=True)
    disp = store_df[["Store_ID", "Store_Location", "Region", "Revenue_Cr", "Revenue_Share_Pct", "Units_Sold", "Avg_Store_Rating", "Avg_Discount_Pct", "Promo_Rate_Pct"]].copy()
    disp.columns = ["Store ID", "Location", "Region", "Revenue (₹ Cr)", "Share (%)", "Units Sold", "Avg Rating", "Avg Discount (%)", "Promo Share (%)"]
    st.dataframe(
        disp.style.format({
            "Revenue (₹ Cr)": "₹{:,.2f}",
            "Share (%)": "{:.2f}%",
            "Units Sold": "{:,}",
            "Avg Rating": "{:.3f}",
            "Avg Discount (%)": "{:.2f}%",
            "Promo Share (%)": "{:.1f}%",
        }),
        width="stretch",
        hide_index=True,
    )
