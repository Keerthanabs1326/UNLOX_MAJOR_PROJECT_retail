"""The Data-Driven Social Engagement Initiative — Main Streamlit Application."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

import config
from database.db_connection import get_db
from modules.data_collection import ensure_synthetic_datasets_exist
from utils.helpers import inject_custom_css

st.set_page_config(
    page_title="The Data-Driven Social Engagement Initiative",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def ensure_app_bootstrapped() -> None:
    """Seed synthetic demo data once if the database has no content records yet."""
    db = get_db()
    counts = db.get_table_counts()
    if counts.get("social_content", 0) == 0:
        paths = ensure_synthetic_datasets_exist(force_regenerate=False)
        content_df = pd.read_csv(paths["content"])
        content_df["posting_date"] = pd.to_datetime(content_df["posting_date"])
        comments_df = pd.read_csv(paths["comments"])
        trends_df = pd.read_csv(paths["trends"])
        db.upsert_content_dataframe(content_df, upload_batch_id="seed_synthetic_v1", replace_existing=True)
        db.upsert_comments_dataframe(comments_df, replace_existing=True)
        db.upsert_trends_dataframe(trends_df)


ensure_app_bootstrapped()

# Explicit page registry using st.navigation (clean grouping & zero auto-duplicate menus)
pages = {
    "Workspace": [
        st.Page("pages/overview.py", title="Home / Overview", icon="🏠", default=True),
        st.Page("pages/data_management.py", title="Data Upload & Management", icon="📥"),
    ],
    "Core Analytics Modules": [
        st.Page("pages/performance.py", title="Content Performance Tracker", icon="📈"),
        st.Page("pages/virality.py", title="Virality Prediction", icon="🚀"),
        st.Page("pages/sentiment.py", title="Audience Sentiment Analysis", icon="💬"),
        st.Page("pages/ab_testing.py", title="A/B Testing", icon="🧪"),
        st.Page("pages/recommendations.py", title="Engagement Recommendations", icon="🎯"),
        st.Page("pages/growth.py", title="Growth Analytics Dashboard", icon="📊"),
        st.Page("pages/trends.py", title="Trend Forecasting", icon="🔮"),
    ],
    "Deliverables & Docs": [
        st.Page("pages/reports.py", title="Reports & Downloads", icon="📑"),
        st.Page("pages/documentation.py", title="Project Documentation", icon="📚"),
    ],
}

pg = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.4rem 0 0.6rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 0.8rem;">
            <div style="font-size: 0.72rem; font-weight: 700; color: #4F46E5; letter-spacing: 0.08em; text-transform: uppercase;">
                UNLOX Major Project
            </div>
            <div style="font-size: 0.98rem; font-weight: 700; color: #0F172A; line-height: 1.25; margin-top: 0.15rem;">
                Social Engagement Intelligence
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    db = get_db()
    counts = db.get_table_counts()
    mode = db.get_data_source_mode()
    mode_text = {
        "synthetic": "🟡 Synthetic Demo Data",
        "real": "🟢 Uploaded User Data",
        "mixed": "🔵 Mixed (Real + Demo)",
    }.get(mode, "🟡 Synthetic Demo Data")

    st.caption(f"**Active Mode:** {mode_text}")
    st.caption(
        f"Posts: **{counts.get('social_content', 0):,}** · "
        f"Comments: **{counts.get('audience_comments', 0):,}** · "
        f"Trends: **{counts.get('trend_records', 0):,}**"
    )
    st.caption(f"DB: `SQLite` (PostgreSQL-ready) · v{config.APP_VERSION}")

pg.run()
