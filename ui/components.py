"""Polished executive SaaS BI UI components & design system for Retail Analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;
    }

    /* Subtle tinted app canvas so crisp white cards pop with depth */
    .stApp, [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #F1F5F9 0%, #F8FAFC 260px, #F4F7FB 100%);
    }

    /* Clean translucent top toolbar so content never clashes with Stop/Deploy */
    header[data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.90) !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(226, 232, 240, 0.8);
        height: 3.6rem;
    }

    /* Generous top clearance so page hero banner is NEVER clipped by Streamlit's toolbar */
    .block-container,
    [data-testid="stMainBlockContainer"],
    .main .block-container {
        padding-top: 4.55rem !important;
        padding-bottom: 2.8rem !important;
        padding-left: 2.0rem !important;
        padding-right: 2.0rem !important;
        max-width: 1460px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border-right: 1px solid #E2E8F0;
        box-shadow: 2px 0 12px rgba(15, 23, 42, 0.03);
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
        padding-top: 0.4rem;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
        border-radius: 9px;
        margin: 1px 0;
        padding: 0.42rem 0.7rem;
        font-size: 0.84rem;
        font-weight: 500;
        color: #334155;
        transition: all 0.16s ease;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
        background-color: #F0FDFA;
        color: #0F766E;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: linear-gradient(90deg, #E6F7F5 0%, #F0FDFA 100%);
        color: #0F766E;
        font-weight: 700;
        border-left: 3px solid #0F766E;
        box-shadow: 0 1px 3px rgba(15, 118, 110, 0.08);
    }
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stDateInput label {
        font-size: 0.71rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.18rem;
    }

    /* Premium Navy-to-Teal Hero Page Header */
    .ret-header {
        position: relative;
        overflow: hidden;
        background: linear-gradient(120deg, #0B1F3A 0%, #0F2942 48%, #0F766E 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 1.25rem 1.55rem;
        margin: 0.15rem 0 1.15rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.2rem;
        box-shadow: 0 10px 26px rgba(11, 31, 58, 0.16), 0 2px 6px rgba(15, 118, 110, 0.12);
    }
    .ret-header::before {
        content: "";
        position: absolute;
        top: -48%;
        right: -8%;
        width: 320px;
        height: 320px;
        background: radial-gradient(circle, rgba(45, 212, 191, 0.24) 0%, rgba(45, 212, 191, 0) 70%);
        pointer-events: none;
    }
    .ret-header-left {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .ret-icon-tile {
        width: 48px;
        height: 48px;
        border-radius: 13px;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        backdrop-filter: blur(6px);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.38rem;
        flex-shrink: 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
    }
    .ret-header-kicker {
        color: #5EEAD4;
        font-size: 0.66rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 0.16rem;
    }
    .ret-header-title {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif;
        color: #FFFFFF;
        font-size: 1.52rem;
        font-weight: 800;
        line-height: 1.2;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .ret-header-sub {
        color: rgba(226, 232, 240, 0.92);
        font-size: 0.85rem;
        font-weight: 400;
        margin: 0.26rem 0 0 0;
        line-height: 1.4;
        max-width: 720px;
    }
    .ret-pill {
        position: relative;
        z-index: 1;
        background: rgba(255, 255, 255, 0.14);
        color: #F0FDFA;
        border: 1px solid rgba(94, 234, 212, 0.42);
        backdrop-filter: blur(6px);
        border-radius: 999px;
        padding: 0.4rem 0.95rem;
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        letter-spacing: 0.01em;
    }
    .ret-pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34D399;
        box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.28);
        display: inline-block;
    }

    /* Elevated KPI cards with hover lift */
    .ret-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.98rem 1.15rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.02);
        height: 100%;
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }
    .ret-kpi:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(15, 23, 42, 0.08);
        border-color: #CBD5E1;
    }
    .ret-kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.42rem;
    }
    .ret-kpi-label {
        color: #64748B;
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.065em;
    }
    .ret-kpi-icon {
        width: 30px;
        height: 30px;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.92rem;
    }
    .ret-kpi-val {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif;
        color: #0F172A;
        font-size: 1.48rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
    }
    .ret-kpi-sub {
        color: #475569;
        font-size: 0.75rem;
        font-weight: 500;
        margin-top: 0.34rem;
    }

    /* Sidebar brand & active rows card */
    .ret-sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.68rem;
        padding: 0.65rem 0.75rem;
        border-radius: 12px;
        background: linear-gradient(125deg, #0B1F3A 0%, #0F2942 58%, #0F766E 100%);
        margin: 0.35rem 0 0.75rem 0;
        box-shadow: 0 4px 12px rgba(15, 41, 66, 0.16);
    }
    .ret-sidebar-filter-hdr {
        font-size: 0.67rem;
        font-weight: 800;
        color: #0F766E;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin: 0.25rem 0 0.35rem 0;
        padding-bottom: 0.25rem;
        border-bottom: 1px dashed #CBD5E1;
    }
    .ret-sidebar-box {
        background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%);
        border: 1px solid #99F6E4;
        border-radius: 12px;
        padding: 0.72rem 0.88rem;
        margin: 0.65rem 0 0.7rem 0;
        font-size: 0.77rem;
        color: #1E293B;
        line-height: 1.55;
        box-shadow: 0 2px 6px rgba(15, 118, 110, 0.06);
    }

    /* Elevated bordered card containers for charts & tables */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: box-shadow 0.18s ease, border-color 0.18s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #CBD5E1 !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }

    /* Polished buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.82rem;
        letter-spacing: 0.01em;
        transition: all 0.16s ease;
    }
    .stDownloadButton > button[kind="primary"], .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
        border: none;
        box-shadow: 0 3px 10px rgba(15, 118, 110, 0.25);
    }
    .stDownloadButton > button[kind="primary"]:hover, .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0B5E58 0%, #0F766E 100%);
        box-shadow: 0 6px 14px rgba(15, 118, 110, 0.32);
        transform: translateY(-1px);
    }

    /* Cleaner tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        color: #475569 !important;
        padding: 0.5rem 0.9rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0F766E !important;
    }

    /* Crisp radio pill styling */
    div[role="radiogroup"] {
        gap: 0.45rem;
    }

    /* Insight callouts */
    .ret-insight {
        background: linear-gradient(90deg, #F0FDFA 0%, #FFFFFF 100%);
        border: 1px solid #CCFBF1;
        border-left: 4px solid #0F766E;
        padding: 0.8rem 1.05rem;
        border-radius: 0 12px 12px 0;
        color: #134E4A;
        font-size: 0.86rem;
        margin-bottom: 0.5rem;
        line-height: 1.48;
        box-shadow: 0 1px 4px rgba(15, 118, 110, 0.05);
    }
    .ret-insight-warn {
        background: linear-gradient(90deg, #FFFBEB 0%, #FFFFFF 100%);
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        padding: 0.8rem 1.05rem;
        border-radius: 0 12px 12px 0;
        color: #78350F;
        font-size: 0.86rem;
        margin-bottom: 0.5rem;
        line-height: 1.48;
        box-shadow: 0 1px 4px rgba(217, 119, 6, 0.06);
    }
    .ret-sec-title {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif;
        color: #0F172A;
        font-size: 0.98rem;
        font-weight: 700;
        margin: 0.3rem 0 0.55rem 0;
        letter-spacing: -0.01em;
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
                    <div class="ret-header-kicker">Retail Analytics &amp; AI Forecasting</div>
                    <div class="ret-header-title">{title}</div>
                    <div class="ret-header-sub">{subtitle}</div>
                </div>
            </div>
            <div class="ret-pill"><span class="ret-pill-dot"></span>{pill}</div>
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
        <div class="ret-kpi" style="border-top: 3px solid {accent};">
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
        st.warning(
            "No transactions match the current sidebar filters. "
            "Check that your selected Store belongs to the chosen Region and Brand belongs to the chosen Category — "
            "or click **Reset Filters** in the left sidebar."
        )
        return False
    return True
