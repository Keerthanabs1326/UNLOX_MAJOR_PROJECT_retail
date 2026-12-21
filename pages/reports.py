"""Page 10: Reports & Downloads — Download generated PDF report, executive brief, metrics JSON & docs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import config
from ui.components import render_header

df: pd.DataFrame = st.session_state.get("filtered_retail_df", pd.DataFrame())
render_header(
    title="Reports & Downloads",
    subtitle="Access reproducible project deliverables: Final PDF Report, executive summary, model evaluation metrics, data dictionary, and filtered dataset export.",
    icon="📄",
    filtered_df=df,
)

reports_dir = config.BASE_DIR / "reports"
docs_dir = config.BASE_DIR / "docs"

artifacts = [
    {
        "title": "Final Project Report (.pdf)",
        "path": reports_dir / "Final_Project_Report.pdf",
        "mime": "application/pdf",
        "desc": "Publication-style capstone PDF covering objectives, dataset profile, EDA figures, statistical tests, AI forecasting backtests, K-Means store segmentation, and business recommendations.",
    },
    {
        "title": "Executive Strategy Brief (.md)",
        "path": reports_dir / "retail_executive_brief.md",
        "mime": "text/markdown",
        "desc": "Management-ready summary of verified KPIs, store rankings, statistical test findings, forecast projections, and 7 data-backed action items.",
    },
    {
        "title": "Model Evaluation Summary (.json)",
        "path": reports_dir / "model_evaluation_summary.json",
        "mime": "application/json",
        "desc": "Machine-readable JSON snapshot of forecasting backtest metrics (MAPE, RMSE, MAE), K-Means silhouette score, and Welch/Chi-Square test statistics.",
    },
    {
        "title": "Data Dictionary (.md)",
        "path": docs_dir / "data_dictionary.md",
        "mime": "text/markdown",
        "desc": "Complete schema reference documenting all 19 raw columns and derived financial/calendar features.",
    },
]

c1, c2 = st.columns(2)
for idx, item in enumerate(artifacts):
    col = c1 if idx % 2 == 0 else c2
    p: Path = item["path"]
    with col:
        with st.container(border=True):
            st.markdown(f"**{item['title']}**")
            st.caption(item["desc"])
            if p.exists():
                size_kb = p.stat().st_size / 1024.0
                st.caption(f"Ready • `{p.name}` ({size_kb:,.1f} KB)")
                st.download_button(
                    label=f"Download {p.name}",
                    data=p.read_bytes(),
                    file_name=p.name,
                    mime=item["mime"],
                    type="primary" if p.suffix == ".pdf" else "secondary",
                    width="stretch",
                    key=f"dl_{p.name}",
                )
            else:
                st.warning(f"Not generated yet (`{p.relative_to(config.BASE_DIR)}`). Run `python scripts/generate_report.py`.")

st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    st.markdown('<div class="ret-sec-title">Quick Export: Active Filtered Transactions</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("No active rows match the current sidebar filters.")
    else:
        export_cols = [c for c in config.REQUIRED_RETAIL_COLUMNS if c in df.columns]
        st.caption(f"Exports **{len(df):,}** currently filtered transactions with the 19 core retail columns.")
        st.download_button(
            label="Download Active Filtered Data (.csv)",
            data=df[export_cols].to_csv(index=False).encode("utf-8"),
            file_name="filtered_retail_sales.csv",
            mime="text/csv",
            width="stretch",
        )

brief_path = reports_dir / "retail_executive_brief.md"
if brief_path.exists():
    with st.expander("Preview Executive Strategy Brief", expanded=False):
        st.markdown(brief_path.read_text(encoding="utf-8"))

fig_dir = reports_dir / "figures"
if fig_dir.exists():
    pngs = sorted(fig_dir.glob("*.png"))
    if pngs:
        with st.expander(f"Preview Generated Report Figures ({len(pngs)})", expanded=False):
            g_cols = st.columns(2)
            for i, img_path in enumerate(pngs):
                with g_cols[i % 2]:
                    st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), width="stretch")
