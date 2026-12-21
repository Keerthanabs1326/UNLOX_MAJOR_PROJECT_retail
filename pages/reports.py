"""Page 10: Reports & Downloads — PDF Report, Cleaned Datasets, Model Metrics & Example Series."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

import config
from database.db_connection import get_db
from modules.recommendation_engine import generate_7day_content_calendar
from modules.report_generator import generate_final_pdf_report
from utils.helpers import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    infer_data_source_mode,
    render_page_header,
    render_section_header,
)

db = get_db()
content_df = db.fetch_content_dataframe()
comments_df = db.fetch_comments_with_predictions()
trends_df = db.fetch_trends_dataframe(include_forecast=True)
ab_df = db.fetch_ab_experiments()
calendar_df = generate_7day_content_calendar(content_df, comments_df) if not content_df.empty else pd.DataFrame()

render_page_header(
    title="Reports & Downloads",
    subtitle="Generate and download the reproducible 20-section PDF Final Project Report, cleaned datasets, Excel workbooks, NLP outputs, and the example content series deliverable.",
    data_source_mode=infer_data_source_mode(content_df),
)

render_section_header("1. Final Project Report (PDF)")
pdf_path = config.REPORTS_DIR / "Final_Project_Report.pdf"

col_p1, col_p2 = st.columns([1.4, 1])
with col_p1:
    st.write(
        "The PDF report includes all 20 required sections: Introduction, Problem Statement, Objectives, "
        "System Architecture & Workflow Diagrams, Retail Excel Mismatch Audit, EDA Figures, ML/NLP Metrics, "
        "A/B Test Outcomes, Trend Forecasts, Limitations, and Conclusions."
    )
with col_p2:
    if st.button("Generate / Refresh PDF Final Report", type="primary", width="stretch"):
        with st.spinner("Building PDF report with embedded figures..."):
            pdf_path = generate_final_pdf_report(content_df, comments_df, calendar_df, pdf_path)
        st.success(f"Generated `{pdf_path.name}` ({pdf_path.stat().st_size / 1024:.1f} KB)!")

if pdf_path.exists():
    st.download_button(
        "📥 Download Final_Project_Report.pdf",
        data=pdf_path.read_bytes(),
        file_name="Final_Project_Report.pdf",
        mime="application/pdf",
        width="content",
    )

render_section_header("2. Structured Data & Deliverable Exports")
d1, d2, d3 = st.columns(3)
with d1:
    st.download_button(
        "Download Cleaned Social Content (.csv)",
        data=dataframe_to_csv_bytes(content_df),
        file_name="cleaned_social_content.csv",
        mime="text/csv",
        width="stretch",
    )
with d2:
    st.download_button(
        "Download Tagged Comments (.csv)",
        data=dataframe_to_csv_bytes(comments_df),
        file_name="tagged_audience_comments.csv",
        mime="text/csv",
        width="stretch",
    )
with d3:
    st.download_button(
        "Download 7-Day Content Calendar (.csv)",
        data=dataframe_to_csv_bytes(calendar_df),
        file_name="recommended_7day_calendar.csv",
        mime="text/csv",
        width="stretch",
    )

d4, d5, d6 = st.columns(3)
with d4:
    excel_bytes = dataframe_to_excel_bytes(
        {
            "Content_Performance": content_df,
            "Tagged_Comments": comments_df,
            "AB_Experiments": ab_df,
            "7Day_Calendar": calendar_df,
            "Trends": trends_df,
        }
    )
    st.download_button(
        "Download Complete Analytics Workbook (.xlsx)",
        data=excel_bytes,
        file_name="social_engagement_analytics_workbook.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
with d5:
    series_path = config.SYNTHETIC_CONTENT_SERIES_CSV
    if series_path.exists():
        st.download_button(
            "Download Example Content Series (.csv)",
            data=series_path.read_bytes(),
            file_name="example_content_series_the_unspoken_20s.csv",
            mime="text/csv",
            width="stretch",
        )
with d6:
    eval_path = config.REPORTS_DIR / "model_evaluation_report.json"
    if eval_path.exists():
        st.download_button(
            "Download Model Evaluation Metrics (.json)",
            data=eval_path.read_bytes(),
            file_name="model_evaluation_report.json",
            mime="application/json",
            width="stretch",
        )

render_section_header("3. Deliverable E — Example Content Series ('The Unspoken 20s')")
if config.SYNTHETIC_CONTENT_SERIES_CSV.exists():
    st.dataframe(pd.read_csv(config.SYNTHETIC_CONTENT_SERIES_CSV), width="stretch", hide_index=True)

render_section_header("4. Generated Markdown Validation & Evaluation Reports")
for doc_file, label in [
    (config.DOCS_DIR / "data_validation_report.md", "Data Validation Report (PDF vs Retail Excel)"),
    (config.REPORTS_DIR / "strategy_report.md", "Data-Backed Strategy Report"),
]:
    if doc_file.exists():
        with st.expander(label, expanded=False):
            st.markdown(doc_file.read_text(encoding="utf-8"))
