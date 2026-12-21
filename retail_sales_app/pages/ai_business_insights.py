"""Page 8: AI Business Insights — Data-backed executive recommendations & downloadable brief."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from core.analytics import compute_executive_kpis, compute_store_summary
from core.ml_models import generate_business_insights
from ui.components import ensure_non_empty, format_inr_crore, render_header

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="AI Business Insights",
    subtitle="Automated prescriptive intelligence synthesized strictly from the active filtered transactions — zero hallucinated metrics.",
    icon="💡",
    filtered_df=df,
)

if not ensure_non_empty(df):
    st.stop()

insights = generate_business_insights(df)
kpis = compute_executive_kpis(df)
store_df = compute_store_summary(df)

for item in insights:
    cls = "ret-insight-warn" if item["type"] == "warn" else "ret-insight"
    st.markdown(
        f"""
        <div class="{cls}">
            <div style="font-weight:700;margin-bottom:0.18rem;">{item['title']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(item["body"])

# Build downloadable Markdown executive brief
lines = [
    "# Retail Analytics & AI Sales Forecasting — Executive Brief",
    "",
    f"- **Active Transactions:** {kpis['transactions']:,}",
    f"- **Net Revenue:** {format_inr_crore(kpis['total_revenue'])}",
    f"- **Gross Sales:** {format_inr_crore(kpis['gross_sales'])}",
    f"- **Discount Leakage:** {format_inr_crore(kpis['discount_amount'])} (avg {kpis['avg_discount']:.2f}%)",
    f"- **Units Sold:** {kpis['total_units']:,}",
    f"- **Avg Store Rating:** {kpis['avg_rating']:.3f} / 5.0",
    "",
    "## Key Data-Backed Insights",
]
for idx, item in enumerate(insights, 1):
    lines.append(f"{idx}. **{item['title']}** — {item['body']}")

if not store_df.empty:
    lines += [
        "",
        "## Store Revenue Ranking",
        "",
        "| Rank | Store | Region | Revenue (₹ Cr) | Share (%) | Rating |",
        "|------|-------|--------|----------------|-----------|--------|",
    ]
    for i, r in store_df.iterrows():
        lines.append(
            f"| {i+1} | {r['Store_Location']} | {r['Region']} | ₹{r['Revenue_Cr']:,.2f} | {r['Revenue_Share_Pct']:.2f}% | {r['Avg_Store_Rating']:.3f} |"
        )

brief_md = "\n".join(lines)
st.markdown("---")
st.download_button(
    "Download Executive Brief (.md)",
    data=brief_md.encode("utf-8"),
    file_name="retail_executive_brief.md",
    mime="text/markdown",
    type="primary",
)
