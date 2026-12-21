"""Clean light SaaS UI components matching modern executive BI dashboards."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stDateInput label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #475569;
        margin-bottom: 0.15rem;
    }
    /* Crisp top page header card */
    .ret-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.95rem 1.25rem;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .ret-header-left {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .ret-icon-tile {
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: linear-gradient(135deg, #E6F7F5 0%, #DBEAFE 100%);
        border: 1px solid #99F6E4;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        flex-shrink: 0;
    }
    .ret-header-title {
        color: #0F172A;
        font-size: 1.22rem;
        font-weight: 700;
        line-height: 1.2;
        letter-spacing: -0.015em;
        margin: 0;
    }
    .ret-header-sub {
        color: #64748B;
        font-size: 0.82rem;
        margin: 0.18rem 0 0 0;
        line-height: 1.35;
    }
    .ret-pill {
        background: #F0FDFA;
        color: #0F766E;
        border: 1px solid #99F6E4;
        border-radius: 999px;
        padding: 0.28rem 0.78rem;
        font-size: 0.73rem;
        font-weight: 600;
        white-space: nowrap;
    }
    /* Crisp KPI card with subtle accent bar */
    .ret-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1.0rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .ret-kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.35rem;
    }
    .ret-kpi-label {
        color: #64748B;
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.055em;
    }
    .ret-kpi-icon {
        width: 24px;
        height: 24px;
        border-radius: 7px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.78rem;
    }
    .ret-kpi-val {
        color: #0F172A;
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .ret-kpi-sub {
        color: #475569;
        font-size: 0.74rem;
        margin-top: 0.28rem;
    }
    /* Sidebar summary box */
    .ret-sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.5rem 0.2rem 0.65rem 0.2rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 0.65rem;
    }
    .ret-sidebar-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
        margin: 0.55rem 0 0.65rem 0;
        font-size: 0.76rem;
        color: #334155;
        line-height: 1.5;
    }
    /* Subtle bordered card wrapper via Streamlit container[border=True] */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-color: #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .ret-insight {
        background: #F0FDFA;
        border-left: 3.5px solid #0F766E;
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        color: #134E4A;
        font-size: 0.85rem;
        margin-bottom: 0.55rem;
        line-height: 1.45;
    }
    .ret-insight-warn {
        background: #FFFBEB;
        border-left: 3.5px solid #D97706;
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        color: #78350F;
        font-size: 0.85rem;
        margin-bottom: 0.55rem;
        line-height: 1.45;
    }
    .ret-sec-title {
        color: #0F172A;
        font-size: 0.94rem;
        font-weight: 700;
        margin: 0.15rem 0 0.45rem 0;
    }
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def format_inr_crore(value: float, decimals: int = 2) -> str:
    """Format an INR numeric amount in Crores (₹ Cr) or Lakhs (₹ L) cleanly."""
    if value is None or pd.isna(value):
        return "₹0"
    v = float(value)
    abs_v = abs(v)
    if abs_v >= 1e7:
        return f"₹{v / 1e7:,.{decimals}f} Cr"
    if abs_v >= 1e5:
        return f"₹{v / 1e5:,.{decimals}f} L"
    if abs_v >= 1e3:
        return f"₹{v / 1e3:,.1f} K"
    return f"₹{v:,.0f}"


def format_units(value: float | int) -> str:
    if value is None or pd.isna(value):
        return "0"
    n = float(value)
    if abs(n) >= 1e6:
        return f"{n / 1e6:.2f}M"
    if abs(n) >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{int(round(n)):,}"


def render_header(title: str, subtitle: str, icon: str, filtered_df: pd.DataFrame) -> None:
    if filtered_df is not None and not filtered_df.empty:
        max_dt = pd.to_datetime(filtered_df["Date"]).max().strftime("%b %d, %Y")
        pill = f"Data through {max_dt} • {len(filtered_df):,} rows"
    else:
        pill = "No rows match active filters"

    st.markdown(
        f"""
        <div class="ret-header">
            <div class="ret-header-left">
                <div class="ret-icon-tile">{icon}</div>
                <div>
                    <div class="ret-header-title">{title}</div>
                    <div class="ret-header-sub">{subtitle}</div>
                </div>
            </div>
            <div class="ret-pill">{pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(
    label: str,
    value: str,
    subtext: str = "",
    icon: str = "📊",
    accent: str = "#0F766E",
    icon_bg: str = "#F0FDFA",
) -> None:
    st.markdown(
        f"""
        <div class="ret-kpi" style="border-top: 2.5px solid {accent};">
            <div class="ret-kpi-top">
                <span class="ret-kpi-label">{label}</span>
                <span class="ret-kpi-icon" style="background:{icon_bg};">{icon}</span>
            </div>
            <div class="ret-kpi-val">{value}</div>
            <div class="ret-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_non_empty(df: pd.DataFrame) -> bool:
    """Show a friendly warning when global filters yield 0 rows."""
    if df is None or df.empty:
        st.warning("No transactions match the current sidebar filters. Clear or widen a filter in the left panel.")
        return False
    return True
