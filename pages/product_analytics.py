"""Page 3: Product Analytics — Category hierarchy, top brands, pricing vs volume & stock risks."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from core.analytics import compute_brand_summary, compute_category_summary
from core.charts import style_fig
from ui.components import ensure_non_empty, format_inr_crore, format_units, render_header, render_kpi

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Product Analytics",
    subtitle="Category & subcategory revenue hierarchy, brand benchmarks, price-volume scatter, and low-stock risk tables.",
    icon="📦",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

cat_df = compute_category_summary(df)
brand_df = compute_brand_summary(df)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Unique SKUs", f"{df['Product_ID'].nunique():,}", f"{df['Product_Category'].nunique()} categories • {df['Product_Subcategory'].nunique()} subcategories", "🏷️", config.PALETTE["navy"], "#EFF6FF")
with k2:
    render_kpi("Active Brands", f"{df['Brand'].nunique()}", f"Leader: {brand_df.iloc[0]['Brand']}" if not brand_df.empty else "", "⭐", config.PALETTE["teal"], "#F0FDFA")
with k3:
    render_kpi("Avg Unit Price", format_inr_crore(float(df["Unit_Price"].mean())), f"Avg effective: {format_inr_crore(float(df['Effective_Unit_Price'].mean()))}", "💵", config.PALETTE["blue"], "#EFF6FF")
with k4:
    render_kpi("Low-Stock Records", f"{int(df['Low_Stock_Flag'].sum()):,}", "Stock on hand < 100 units", "📉", config.PALETTE["rose"], "#FFF1F2")

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

c1, c2 = st.columns([1.25, 1.0])
with c1:
    with st.container(border=True):
        hier = df.groupby(["Product_Category", "Product_Subcategory"], as_index=False)["Revenue_Cr"].sum()
        fig_tree = px.treemap(
            hier,
            path=["Product_Category", "Product_Subcategory"],
            values="Revenue_Cr",
            color="Revenue_Cr",
            color_continuous_scale=config.TEAL_HEATMAP_SCALE,
        )
        fig_tree.update_traces(texttemplate="%{label}<br>₹%{value:,.1f} Cr")
        style_fig(fig_tree, "Category → Subcategory Revenue Treemap (₹ Cr)", height=360)
        st.plotly_chart(fig_tree, width="stretch")
with c2:
    with st.container(border=True):
        top_n = st.slider("Top Brands to Show", 5, min(20, max(5, len(brand_df))), min(10, len(brand_df)))
        b_top = brand_df.head(top_n).sort_values("Revenue_Cr", ascending=True)
        fig_br = px.bar(
            b_top,
            x="Revenue_Cr",
            y="Brand",
            orientation="h",
            color_discrete_sequence=[config.PALETTE["teal"]],
            text=b_top["Revenue_Cr"].apply(lambda v: f"₹{v:,.1f}"),
        )
        fig_br.update_traces(textposition="outside")
        fig_br.update_xaxes(title_text="Revenue (₹ Cr)", range=[0, float(b_top["Revenue_Cr"].max()) * 1.18], gridcolor="#F1F5F9")
        fig_br.update_yaxes(title_text="")
        style_fig(fig_br, f"Top {top_n} Brands by Net Revenue", height=320)
        st.plotly_chart(fig_br, width="stretch")

c3, c4 = st.columns(2)
with c3:
    with st.container(border=True):
        sub_stats = (
            df.groupby(["Product_Category", "Product_Subcategory"], as_index=False)
            .agg(Revenue_Cr=("Revenue_Cr", "sum"), Units_Sold=("Units_Sold", "sum"), Avg_Price=("Unit_Price", "mean"))
        )
        fig_sc = px.scatter(
            sub_stats,
            x="Avg_Price",
            y="Units_Sold",
            size="Revenue_Cr",
            color="Product_Category",
            text="Product_Subcategory",
            color_discrete_sequence=config.COLORWAY,
            size_max=28,
        )
        fig_sc.update_traces(textposition="top center", textfont=dict(size=9))
        fig_sc.update_xaxes(title_text="Avg Unit Price (₹)", gridcolor="#F1F5F9")
        fig_sc.update_yaxes(title_text="Total Units Sold")
        style_fig(fig_sc, "Subcategory Price vs Volume (Bubble = Revenue)", height=340)
        st.plotly_chart(fig_sc, width="stretch")
with c4:
    with st.container(border=True):
        st.markdown('<div class="ret-sec-title">Top 15 SKUs by Revenue</div>', unsafe_allow_html=True)
        sku = (
            df.groupby(["Product_ID", "Product_Category", "Brand"], as_index=False)
            .agg(Revenue_Cr=("Revenue_Cr", "sum"), Units_Sold=("Units_Sold", "sum"), Avg_Stock=("Stock_On_Hand", "mean"))
            .sort_values("Revenue_Cr", ascending=False)
            .head(15)
        )
        st.dataframe(
            sku.style.format({"Revenue_Cr": "₹{:,.2f}", "Units_Sold": "{:,}", "Avg_Stock": "{:.0f}"}),
            width="stretch",
            hide_index=True,
            height=295,
        )

with st.container(border=True):
    st.markdown('<div class="ret-sec-title">High-Value Low-Stock Risk Summary (Stock_On_Hand &lt; 100)</div>', unsafe_allow_html=True)
    ls = df[df["Low_Stock_Flag"] == 1]
    if ls.empty:
        st.success("No low-stock records found under current filters.")
    else:
        ls_grp = (
            ls.groupby(["Store_Location", "Product_Category"], as_index=False)
            .agg(Alerts=("Product_ID", "count"), Exposed_Revenue_Cr=("Revenue_Cr", "sum"), Min_Stock=("Stock_On_Hand", "min"))
            .sort_values("Exposed_Revenue_Cr", ascending=False)
            .head(12)
        )
        st.dataframe(
            ls_grp.style.format({"Exposed_Revenue_Cr": "₹{:,.2f}", "Alerts": "{:,}", "Min_Stock": "{:,}"}),
            width="stretch",
            hide_index=True,
        )
