"""Page 4: Store Performance — Store benchmarks, regional comparison, ratings, units & category heatmap."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from core.analytics import compute_region_summary, compute_store_summary
from core.charts import (
    chart_region_total_vs_per_store,
    chart_store_bubble,
    chart_store_category_heatmap,
    chart_store_rating_bar,
    chart_store_units_bar,
)
from ui.components import ensure_non_empty, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Store Performance",
    subtitle="Store-wise revenue, units sold, customer ratings, regional per-store benchmarks, and category mix heatmaps.",
    icon="🏬",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

store_df = compute_store_summary(df)
reg_df = compute_region_summary(df)

best_store = store_df.iloc[0]
low_store = store_df.iloc[-1]
top_rated = store_df.sort_values("Avg_Store_Rating", ascending=False).iloc[0]
top_reg = reg_df.sort_values("Revenue_Per_Store_Cr", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Best-Performing Store", str(best_store["Store_Location"]), f"₹{best_store['Revenue_Cr']:,.2f} Cr ({best_store['Revenue_Share_Pct']:.2f}%)", "🏆", config.PALETTE["teal"], "#ECFDF5")
with k2:
    render_kpi("Lowest Revenue Store", str(low_store["Store_Location"]), f"₹{low_store['Revenue_Cr']:,.2f} Cr ({low_store['Revenue_Share_Pct']:.2f}%)", "📉", config.PALETTE["amber"], "#FFFBEB")
with k3:
    render_kpi("Highest Rated Store", str(top_rated["Store_Location"]), f"{top_rated['Avg_Store_Rating']:.3f} / 5.0", "⭐", "#EAB308", "#FEFCE8")
with k4:
    render_kpi("Top Region / Store", str(top_reg["Region"]), f"₹{top_reg['Revenue_Per_Store_Cr']:,.2f} Cr per store", "🗺️", config.PALETTE["blue"], "#EFF6FF")

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

r1c1, r1c2 = st.columns(2)
with r1c1:
    with st.container(border=True):
        st.plotly_chart(chart_store_bubble(store_df), width="stretch")
with r1c2:
    with st.container(border=True):
        st.plotly_chart(chart_region_total_vs_per_store(reg_df), width="stretch")

r2c1, r2c2 = st.columns(2)
with r2c1:
    with st.container(border=True):
        st.plotly_chart(chart_store_rating_bar(store_df), width="stretch")
with r2c2:
    with st.container(border=True):
        st.plotly_chart(chart_store_units_bar(store_df), width="stretch")

with st.container(border=True):
    st.plotly_chart(chart_store_category_heatmap(df), width="stretch")

with st.container(border=True):
    st.markdown('<div class="ret-sec-title">Complete Store Scorecard</div>', unsafe_allow_html=True)
    score_disp = store_df[
        ["Store_ID", "Store_Location", "Region", "Revenue_Cr", "Revenue_Share_Pct", "Units_Sold", "Transactions", "Avg_Order_Value", "Avg_Store_Rating", "Avg_Discount_Pct", "Promo_Rate_Pct", "Returning_Pct"]
    ].copy()
    score_disp.columns = [
        "Store ID", "Location", "Region", "Revenue (₹ Cr)", "Share (%)", "Units", "Orders", "AOV (₹)", "Avg Rating", "Discount (%)", "Promo (%)", "Returning (%)"
    ]
    st.dataframe(
        score_disp.style.format({
            "Revenue (₹ Cr)": "₹{:,.2f}",
            "Share (%)": "{:.2f}%",
            "Units": "{:,}",
            "Orders": "{:,}",
            "AOV (₹)": "₹{:,.0f}",
            "Avg Rating": "{:.3f}",
            "Discount (%)": "{:.2f}%",
            "Promo (%)": "{:.1f}%",
            "Returning (%)": "{:.1f}%",
        }),
        width="stretch",
        hide_index=True,
    )
