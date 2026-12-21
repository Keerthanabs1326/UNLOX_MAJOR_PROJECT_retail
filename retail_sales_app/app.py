"""Retail Analytics & AI Sales Forecasting — Main Streamlit Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

import config
from core.data_loader import apply_global_filters, get_active_retail_data
from ui.components import format_inr_crore, inject_css

st.set_page_config(
    page_title="Retail Analytics & AI Sales Forecasting",
    page_icon="🏬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

pages = {
    "OVERVIEW": [
        st.Page("pages/executive_overview.py", title="Executive Overview", icon="🏠", default=True),
    ],
    "ANALYTICS": [
        st.Page("pages/sales_analytics.py", title="Sales Analytics", icon="📈"),
        st.Page("pages/product_analytics.py", title="Product Analytics", icon="📦"),
        st.Page("pages/store_performance.py", title="Store Performance", icon="🏬"),
        st.Page("pages/customer_insights.py", title="Customer Insights", icon="👥"),
    ],
    "AI & MACHINE LEARNING": [
        st.Page("pages/ai_sales_forecasting.py", title="AI Sales Forecasting", icon="🔮"),
        st.Page("pages/store_segmentation.py", title="Store Segmentation", icon="🧩"),
        st.Page("pages/ai_business_insights.py", title="AI Business Insights", icon="💡"),
    ],
    "WORKSPACE": [
        st.Page("pages/data_explorer.py", title="Data Explorer", icon="🗂️"),
    ],
}

pg = st.navigation(pages, position="sidebar")

raw_df, active_source_name = get_active_retail_data()
min_date = raw_df["Date"].min().date()
max_date = raw_df["Date"].max().date()

with st.sidebar:
    st.markdown(
        """
        <div class="ret-sidebar-brand">
            <div style="width:28px;height:28px;border-radius:7px;background:#0F2942;color:#FFFFFF;display:flex;align-items:center;justify-content:center;font-size:0.9rem;font-weight:700;">R</div>
            <div>
                <div style="font-size:0.74rem;font-weight:800;color:#0F2942;letter-spacing:0.05em;line-height:1.1;">RETAIL ANALYTICS</div>
                <div style="font-size:0.62rem;font-weight:600;color:#0F766E;letter-spacing:0.07em;">INTELLIGENCE</div>
            </div>
        </div>
        <div style="font-size:0.66rem;font-weight:700;color:#64748B;letter-spacing:0.08em;margin:0.35rem 0 0.25rem 0;">FILTERS</div>
        """,
        unsafe_allow_html=True,
    )

    date_val = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="flt_dates",
    )
    sel_regions = st.multiselect("Region", sorted(raw_df["Region"].unique().tolist()), key="flt_region")
    sel_stores = st.multiselect("Store Location", sorted(raw_df["Store_Location"].unique().tolist()), key="flt_store")
    sel_cats = st.multiselect("Product Category", sorted(raw_df["Product_Category"].unique().tolist()), key="flt_cat")
    sel_brands = st.multiselect("Brand", sorted(raw_df["Brand"].unique().tolist()), key="flt_brand")
    sel_cust = st.multiselect("Customer Type", sorted(raw_df["Customer_Type"].unique().tolist()), key="flt_cust")

    filters = {
        "date_range": date_val if isinstance(date_val, tuple) and len(date_val) == 2 else (min_date, max_date),
        "regions": sel_regions,
        "stores": sel_stores,
        "categories": sel_cats,
        "brands": sel_brands,
        "customer_types": sel_cust,
    }
    filtered_df = apply_global_filters(raw_df, filters)

    st.session_state["raw_retail_df"] = raw_df
    st.session_state["filtered_retail_df"] = filtered_df
    st.session_state["retail_source_name"] = active_source_name

    f_rev = float(filtered_df["Revenue"].sum()) if not filtered_df.empty else 0.0
    st.markdown(
        f"""
        <div class="ret-sidebar-box">
            <div><strong>Active Rows:</strong> {len(filtered_df):,} / {len(raw_df):,}</div>
            <div><strong>Filtered Revenue:</strong> {format_inr_crore(f_rev)}</div>
            <div style="color:#64748B;font-size:0.68rem;margin-top:0.2rem;">{filters['date_range'][0]} → {filters['date_range'][1]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Refresh Data Cache", width="stretch"):
        st.cache_data.clear()
        st.rerun()

pg.run()
