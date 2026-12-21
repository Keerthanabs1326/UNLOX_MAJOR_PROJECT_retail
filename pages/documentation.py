"""Page 11: Project Documentation — Architecture, Schema, Data Dictionary & API Setup."""

from __future__ import annotations

import streamlit as st

import config
from utils.helpers import render_page_header, render_section_header

render_page_header(
    title="Project Documentation",
    subtitle="Complete technical reference: architecture diagrams, database schema, data dictionary, API integration instructions, and Windows VS Code setup guide.",
    data_source_mode="synthetic",
)

tab_arch, tab_dict, tab_schema, tab_api, tab_setup = st.tabs(
    ["Architecture & Workflow", "Data Dictionary", "Database Schema (SQL)", "API Integration Guide", "Setup & Run Guide"]
)

with tab_arch:
    render_section_header("System Architecture")
    arch_png = config.FIGURES_DIR / "system_architecture.png"
    if arch_png.exists():
        st.image(str(arch_png), width="stretch")
    render_section_header("End-to-End ML & Analytics Workflow")
    wf_png = config.FIGURES_DIR / "ml_workflow.png"
    if wf_png.exists():
        st.image(str(wf_png), width="stretch")

with tab_dict:
    dd_path = config.DOCS_DIR / "data_dictionary.md"
    if dd_path.exists():
        st.markdown(dd_path.read_text(encoding="utf-8"))
    else:
        st.info("Data dictionary file is generated in `docs/data_dictionary.md`.")

with tab_schema:
    render_section_header("PostgreSQL-Compatible SQLite Schema (`database/schema.sql`)")
    schema_path = config.DATABASE_DIR / "schema.sql"
    if schema_path.exists():
        st.code(schema_path.read_text(encoding="utf-8"), language="sql")

with tab_api:
    api_path = config.DOCS_DIR / "api_integration_guide.md"
    if api_path.exists():
        st.markdown(api_path.read_text(encoding="utf-8"))
    else:
        st.info("See `docs/api_integration_guide.md`.")

with tab_setup:
    readme_path = config.BASE_DIR / "README.md"
    if readme_path.exists():
        st.markdown(readme_path.read_text(encoding="utf-8"))
