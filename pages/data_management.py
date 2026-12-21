"""Page 2: Data Upload & Management — CSV/Excel Ingestion, Validation, Column Mapping & Post-Upload Actions."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

import config
from database.db_connection import get_db
from modules.data_collection import ensure_synthetic_datasets_exist, get_api_integration_status
from modules.data_preprocessing import clean_social_content, compute_derived_metrics, compute_viral_coefficient
from modules.relatability_analysis import analyze_comments_batch, save_nlp_metadata, train_relatability_model
from modules.sentiment_analysis import train_sentiment_model
from modules.virality_prediction import train_and_evaluate_virality_models
from utils.helpers import (
    dataframe_to_csv_bytes,
    peek_uploaded_columns,
    render_kpi_card,
    render_page_header,
    render_section_header,
    safe_read_uploaded_file,
)
from utils.validation import (
    COMMENT_COLUMN_ALIASES,
    CONTENT_COLUMN_ALIASES,
    TREND_COLUMN_ALIASES,
    detect_dataset_type_from_columns,
    normalize_column_names,
    validate_comments_dataframe,
    validate_content_dataframe,
    validate_trends_dataframe,
)

DATASET_LABELS: dict[str, str] = {
    "content": "Content Performance (posts/videos)",
    "comments": "Audience Comments (NLP)",
    "trends": "Historical Hashtag Trends",
}

RADIO_OPTIONS: list[str] = [
    "Auto-Detect (Recommended)",
    DATASET_LABELS["content"],
    DATASET_LABELS["comments"],
    DATASET_LABELS["trends"],
]

REQUIRED_COLUMNS_BY_TYPE: dict[str, list[str]] = {
    "content": list(config.REQUIRED_CONTENT_COLUMNS),
    "comments": ["comment_text"],
    "trends": ["week_start", "topic", "hashtag", "mention_volume"],
}

OPTIONAL_MAP_COLUMNS_BY_TYPE: dict[str, list[str]] = {
    "content": ["caption", "hashtags", "posting_hour", "duration_seconds", "hook_type", "caption_style", "retention_rate", "follower_count", "follower_growth"],
    "comments": ["comment_id", "content_id", "platform", "topic", "comment_date", "true_sentiment", "true_relatability"],
    "trends": ["engagement_index", "growth_rate_pct"],
}


def _resolve_selected_type(choice: str, detected_type: str) -> str:
    if choice == RADIO_OPTIONS[0]:
        return detected_type if detected_type in DATASET_LABELS else "unknown"
    for key, label in DATASET_LABELS.items():
        if choice == label:
            return key
    return "unknown"


def _apply_column_mapping(df: pd.DataFrame, target_type: str, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename user-selected columns onto canonical schema names safely."""
    aliases = {
        "content": CONTENT_COLUMN_ALIASES,
        "comments": COMMENT_COLUMN_ALIASES,
        "trends": TREND_COLUMN_ALIASES,
    }.get(target_type, {})
    work = normalize_column_names(df, aliases)
    rename_map: dict[str, str] = {}
    for canonical, source_col in mapping.items():
        if source_col and source_col != "(skip)" and source_col in work.columns and source_col != canonical:
            if canonical in work.columns:
                continue
            rename_map[source_col] = canonical
    if rename_map:
        work = work.rename(columns=rename_map)
    return work


def _render_workflow_strip() -> None:
    cols = st.columns(4)
    steps = [
        ("STEP 1", "Upload CSV / XLSX", "Select Auto-Detect or pick Content, Comments, or Trends."),
        ("STEP 2", "Validate & Map", "Instant retail-mismatch check, alias detection & column mapper."),
        ("STEP 3", "Confirm & Save", "Archive raw file, clean rows, deduplicate & store in SQLite."),
        ("STEP 4", "Analyze & Retrain", "Download tagged outputs, retrain ML/NLP & jump to modules."),
    ]
    for col, (tag, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="module-card" style="padding:0.85rem 1rem;">
                    <div class="module-num">{tag}</div>
                    <div class="module-title" style="font-size:0.93rem;">{title}</div>
                    <div class="module-desc" style="font-size:0.80rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_post_upload_panel(result: dict[str, Any], db_instance: Any) -> None:
    """Display persistent post-upload results, downloads, retrain buttons, and next-step links."""
    dtype = result["dataset_type"]
    render_section_header("Post-Upload Summary & What To Do Next")
    st.success(
        f"**{result['filename']}** ({DATASET_LABELS.get(dtype, dtype)}) saved to SQLite! "
        f"Original file archived untouched to `data/raw/{result['batch_id']}_{result['filename']}`."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Rows Saved", f"{result['rows_saved']:,}", "Added to SQLite", config.PALETTE["success"])
    with k2:
        render_kpi_card("Rows Updated", f"{result.get('rows_updated', 0):,}", "Matched IDs overwritten", config.PALETTE["info"])
    with k3:
        render_kpi_card("Duplicates Skipped", f"{result.get('duplicates_skipped', 0):,}", "Protected against double-counting", config.PALETTE["accent"])
    with k4:
        mode_lbl = db_instance.get_data_source_mode().title()
        render_kpi_card("Active Mode", mode_lbl, "Sidebar updated", config.PALETTE["primary"])

    if result.get("processed_path"):
        st.caption(f"Processed dataset exported to: `{result['processed_path']}`")

    preview_df: pd.DataFrame | None = result.get("preview_df")
    if preview_df is not None and not preview_df.empty:
        st.markdown("**Preview of Saved / Processed Records (first 15 rows)**")
        st.dataframe(preview_df.head(15), width="stretch", hide_index=True)

    dl_bytes: bytes | None = result.get("download_bytes")
    if dl_bytes is not None:
        dl_label = (
            "Download Tagged Comments (.csv)"
            if dtype == "comments"
            else "Download Processed Dataset (.csv)"
        )
        st.download_button(
            dl_label,
            data=dl_bytes,
            file_name=result.get("download_filename", f"processed_{dtype}.csv"),
            mime="text/csv",
            type="primary",
            width="content",
        )

    # Optional one-click model retraining aligned with PDF Modules 2 & 3
    st.markdown("**Optional: Retrain Models on Current Database**")
    if dtype == "content":
        if st.button("Retrain Virality ML Models (Logistic Regression, RF, GB)", key="retrain_virality_btn"):
            with st.spinner("Retraining leakage-free virality models on SQLite content records..."):
                try:
                    full_content = db_instance.fetch_content_dataframe()
                    out = train_and_evaluate_virality_models(full_content, feature_mode="early_window", persist=True)
                    meta = out["metadata"]
                    best_row = out["comparison_df"].iloc[0]
                    st.success(
                        f"Virality models retrained on **{meta['total_rows']:,}** posts! "
                        f"Best model: **{meta['best_model_name']}** "
                        f"(Accuracy: `{best_row['accuracy']:.3f}`, Macro-F1: `{best_row['f1_macro']:.3f}`)."
                    )
                except Exception as exc:
                    st.warning(f"Could not retrain virality models yet: {exc}")
    elif dtype == "comments":
        if st.button("Retrain NLP Sentiment & Relatability Models", key="retrain_nlp_btn"):
            with st.spinner("Checking labeled comments and retraining TF-IDF models..."):
                try:
                    full_cmts = db_instance.fetch_comments_with_predictions()
                    has_sent = full_cmts["true_sentiment"].notna().sum() if "true_sentiment" in full_cmts.columns else 0
                    has_rel = full_cmts["true_relatability"].notna().sum() if "true_relatability" in full_cmts.columns else 0
                    if has_sent < 30 or has_rel < 30:
                        st.info(
                            f"Your uploaded comments were already tagged using the active trained model "
                            f"(and lexicon triggers). Supervised retraining requires >=30 rows with both "
                            f"`true_sentiment` (found {has_sent}) and `true_relatability` (found {has_rel})."
                        )
                    else:
                        sent_out = train_sentiment_model(full_cmts, persist=True)
                        rel_out = train_relatability_model(full_cmts, persist=True)
                        save_nlp_metadata(sent_out["metrics"], rel_out["metrics"])
                        st.success(
                            f"NLP models retrained! Sentiment F1: `{sent_out['metrics']['f1_macro']:.3f}` | "
                            f"Relatability F1: `{rel_out['metrics']['f1_macro']:.3f}`."
                        )
                except Exception as exc:
                    st.warning(f"Could not retrain NLP models: {exc}")
    else:
        st.caption("Trend forecasting uses live time-series models (Moving Average, Damped Holt, Holt-Winters) directly when you open the Trend Forecasting page.")

    # Direct navigation links to the PDF modules powered by this upload
    st.markdown("**Open the Analytics Modules Powered by This Upload**")
    if dtype == "content":
        l1, l2, l3, l4, l5 = st.columns(5)
        with l1:
            st.page_link("pages/performance.py", label="Module 1: Performance", icon="📈", width="stretch")
        with l2:
            st.page_link("pages/virality.py", label="Module 2: Virality", icon="🚀", width="stretch")
        with l3:
            st.page_link("pages/ab_testing.py", label="Module 4: A/B Testing", icon="🧪", width="stretch")
        with l4:
            st.page_link("pages/recommendations.py", label="Module 5: Strategy", icon="🎯", width="stretch")
        with l5:
            st.page_link("pages/growth.py", label="Module 6: Growth", icon="📊", width="stretch")
    elif dtype == "comments":
        l1, l2, l3 = st.columns(3)
        with l1:
            st.page_link("pages/sentiment.py", label="Module 3: Sentiment & Relatability", icon="💬", width="stretch")
        with l2:
            st.page_link("pages/recommendations.py", label="Module 5: Recommendations", icon="🎯", width="stretch")
        with l3:
            st.page_link("pages/growth.py", label="Module 6: Growth Dashboard", icon="📊", width="stretch")
    else:
        l1, l2 = st.columns(2)
        with l1:
            st.page_link("pages/trends.py", label="Module 7: Trend Forecasting", icon="🔮", width="stretch")
        with l2:
            st.page_link("pages/reports.py", label="Reports & Downloads", icon="📑", width="stretch")

    if st.button("Clear Upload Summary & Start Another Upload", key="clear_upload_summary"):
        st.session_state.pop("last_upload_result", None)
        st.rerun()


db = get_db()
active_mode = db.get_data_source_mode()

render_page_header(
    title="Data Upload & Management",
    subtitle="Upload genuine Instagram/YouTube CSV or Excel exports, auto-detect & map columns (with instant retail-mismatch rejection), save to SQLite, retrain models, and jump straight into the analytics modules.",
    data_source_mode=active_mode,
)

tab_upload, tab_templates, tab_api, tab_db = st.tabs(
    ["Upload Dataset", "Sample Templates", "API Integrations", "Database & Audit Logs"]
)

with tab_upload:
    _render_workflow_strip()
    if "last_upload_result" in st.session_state:
        _render_post_upload_panel(st.session_state["last_upload_result"], db)
        st.markdown("---")

    render_section_header("Import Social Media CSV or Excel File")

    dataset_choice = st.radio(
        "Select Dataset Type",
        RADIO_OPTIONS,
        index=0,
        horizontal=True,
        help="Auto-Detect inspects your header row immediately and chooses Content, Comments, or Trends for you.",
    )
    opt_col1, opt_col2 = st.columns(2)
    with opt_col1:
        replace_existing = st.checkbox(
            "Overwrite matching IDs if duplicates already exist in the database",
            value=False,
        )
    with opt_col2:
        clear_demo_on_save = st.checkbox(
            "Replace synthetic demo data with only my uploaded data",
            value=False,
            help="Deletes only rows marked synthetic_demo before saving this upload. Previous real uploads are kept.",
        )

    uploaded = st.file_uploader(
        "Choose a .csv or .xlsx file",
        type=["csv", "xlsx", "xls"],
        help="Original uploaded files are archived untouched in data/raw/ before cleaning. Headers are checked instantly.",
    )

    if uploaded is None:
        if "last_upload_result" not in st.session_state:
            st.markdown(
                """
                <div class="callout-note">
                    <strong>No file selected yet.</strong> Drag and drop a <code>.csv</code> or <code>.xlsx</code> file above.
                    Once a file is attached, validation controls, an optional column mapper, and the
                    <strong>Confirm &amp; Save to Database</strong> button will appear right here — followed by
                    downloads, model retraining, and direct links to each analytics module.
                    Need the right format first? Open the <strong>Sample Templates</strong> tab above.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Already loaded in the database — jump straight into any module:**")
            q1, q2, q3, q4 = st.columns(4)
            with q1:
                st.page_link("pages/performance.py", label="Performance Tracker", icon="📈", width="stretch")
            with q2:
                st.page_link("pages/virality.py", label="Virality Prediction", icon="🚀", width="stretch")
            with q3:
                st.page_link("pages/sentiment.py", label="Sentiment & Relatability", icon="💬", width="stretch")
            with q4:
                st.page_link("pages/growth.py", label="Growth Dashboard", icon="📊", width="stretch")
    else:
        try:
            # Fast header peek (<0.1s) catches huge retail Excel files before parsing tens of thousands of rows
            header_cols = peek_uploaded_columns(uploaded)
            detected_type = detect_dataset_type_from_columns(header_cols)

            if detected_type == "retail_mismatch":
                st.error(
                    "**Schema Mismatch Detected Immediately (Retail Sales File Rejected):** "
                    f"`{uploaded.name}` contains retail columns ({', '.join(header_cols[:8])}...) instead of social media metrics. "
                    "Per the project specification PDF (`Data_Science_Major_Project_December.pdf`), retail sales data is kept "
                    "strictly isolated and cannot be used for engagement, virality, or sentiment analytics. "
                    "Please upload a genuine Instagram/YouTube export or download a CSV from the **Sample Templates** tab."
                )
            else:
                effective_type = _resolve_selected_type(dataset_choice, detected_type)

                if dataset_choice == RADIO_OPTIONS[0] and detected_type in DATASET_LABELS:
                    st.info(f"Auto-detected dataset type from headers: **{DATASET_LABELS[detected_type]}**")
                elif dataset_choice != RADIO_OPTIONS[0] and detected_type in DATASET_LABELS and effective_type != detected_type:
                    st.warning(
                        f"You selected **{DATASET_LABELS.get(effective_type, dataset_choice)}**, "
                        f"but the uploaded headers look like **{DATASET_LABELS[detected_type]}**. "
                        "Switch to **Auto-Detect (Recommended)** or select the matching type above if this was unintentional."
                    )

                if effective_type not in DATASET_LABELS:
                    effective_type = "content"
                    st.warning(
                        "Could not confidently auto-detect dataset type from headers. "
                        "Defaulting to **Content Performance (posts/videos)** — select a different type above or map columns below."
                    )

                with st.spinner(f"Loading rows from {uploaded.name}..."):
                    raw_df = safe_read_uploaded_file(uploaded)

                st.caption(
                    f"Loaded **{uploaded.name}** — **{len(raw_df):,}** rows × **{raw_df.shape[1]}** columns. "
                    f"Headers: `{', '.join(str(c) for c in raw_df.columns[:12])}`"
                    + (" ..." if raw_df.shape[1] > 12 else "")
                )
                with st.expander("Preview Raw Uploaded Rows (first 10)", expanded=True):
                    st.dataframe(raw_df.head(10), width="stretch")

                def _run_validation(df_in: pd.DataFrame, dtype: str):
                    if dtype == "content":
                        return validate_content_dataframe(df_in)
                    if dtype == "comments":
                        return validate_comments_dataframe(df_in)
                    return validate_trends_dataframe(df_in)

                val = _run_validation(raw_df, effective_type)
                working_df = raw_df

                # Interactive Column Mapper when required columns are missing (helps real IG/YT exports)
                if not val.is_valid and not val.is_retail_mismatch and val.missing_columns:
                    st.warning(
                        f"Missing required column(s) for **{DATASET_LABELS[effective_type]}**: "
                        f"`{', '.join(val.missing_columns)}`. Map your file's columns below to continue."
                    )
                    aliases = {
                        "content": CONTENT_COLUMN_ALIASES,
                        "comments": COMMENT_COLUMN_ALIASES,
                        "trends": TREND_COLUMN_ALIASES,
                    }[effective_type]
                    norm_preview = normalize_column_names(raw_df, aliases)
                    avail_cols = ["(skip)"] + list(norm_preview.columns)

                    with st.expander("Interactive Column Mapper (Map Your Export Headers)", expanded=True):
                        req_cols = REQUIRED_COLUMNS_BY_TYPE[effective_type]
                        opt_cols = OPTIONAL_MAP_COLUMNS_BY_TYPE[effective_type]
                        user_mapping: dict[str, str] = {}

                        st.caption("**Required Columns**")
                        m_cols = st.columns(3)
                        for idx, canon in enumerate(req_cols):
                            default_idx = avail_cols.index(canon) if canon in avail_cols else 0
                            with m_cols[idx % 3]:
                                user_mapping[canon] = st.selectbox(
                                    f"{canon} *",
                                    options=avail_cols,
                                    index=default_idx,
                                    key=f"map_{effective_type}_{canon}",
                                )

                        st.caption("**Optional Columns (skip if unavailable)**")
                        o_cols = st.columns(3)
                        for idx, canon in enumerate(opt_cols):
                            default_idx = avail_cols.index(canon) if canon in avail_cols else 0
                            with o_cols[idx % 3]:
                                user_mapping[canon] = st.selectbox(
                                    canon,
                                    options=avail_cols,
                                    index=default_idx,
                                    key=f"map_opt_{effective_type}_{canon}",
                                )

                        working_df = _apply_column_mapping(raw_df, effective_type, user_mapping)
                        val = _run_validation(working_df, effective_type)

                if val.is_retail_mismatch:
                    st.error(val.errors[0])
                elif not val.is_valid:
                    for err in val.errors:
                        st.error(err)
                    st.info("Tip: Map all required columns above, or download a ready-to-use CSV from the **Sample Templates** tab.")
                else:
                    st.success(
                        f"**Validation Passed!** Ready to import **{val.rows_valid:,}** valid rows | "
                        f"Rejected: **{val.rows_rejected:,}** | "
                        f"Duplicates removed: **{val.duplicates_found:,}** | "
                        f"Missing values filled: **{val.missing_values_filled:,}**"
                    )
                    for warn in val.warnings:
                        st.warning(warn)

                    action_hint = {
                        "content": "Saves cleaned posts + metrics, calculates Engagement Rate, Save-to-Share Ratio & Viral Score, and unlocks Modules 1, 2, 4, 5 & 6.",
                        "comments": "Saves comments, immediately runs NLP Sentiment & Relatability tagging (Module 3), and unlocks CSV export + Deliverable #3.",
                        "trends": "Saves historical hashtag/topic time-series records and unlocks Module 7 Trend Forecasting.",
                    }[effective_type]
                    st.caption(f"Next step when you click save: {action_hint}")

                    if st.button("Confirm & Save to Database", type="primary", width="content"):
                        batch_id = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                        raw_save_path = config.RAW_DATA_DIR / f"{batch_id}_{uploaded.name}"
                        raw_save_path.write_bytes(uploaded.getvalue())

                        if clear_demo_on_save:
                            db.reset_demo_data()

                        if effective_type == "content":
                            cleaned = clean_social_content(val.cleaned_df)
                            cleaned["data_source"] = "uploaded_user_data"
                            cleaned = compute_derived_metrics(cleaned)
                            cleaned = compute_viral_coefficient(cleaned)
                            res = db.upsert_content_dataframe(
                                cleaned, upload_batch_id=batch_id, replace_existing=replace_existing
                            )
                            proc_path = config.PROCESSED_DATA_DIR / f"{batch_id}_cleaned_content.csv"
                            cleaned.to_csv(proc_path, index=False)
                            db.log_upload(
                                batch_id, uploaded.name, "content", val.rows_input,
                                res["inserted"] + res["updated"], val.rows_rejected,
                                val.duplicates_found + res["skipped_duplicates"],
                                f"Accepted={res['inserted']} new, {res['updated']} updated"
                                + (" (demo cleared)" if clear_demo_on_save else ""),
                            )
                            st.session_state["last_upload_result"] = {
                                "batch_id": batch_id,
                                "filename": uploaded.name,
                                "dataset_type": "content",
                                "rows_saved": res["inserted"],
                                "rows_updated": res["updated"],
                                "duplicates_skipped": val.duplicates_found + res["skipped_duplicates"],
                                "processed_path": str(proc_path.relative_to(config.BASE_DIR)),
                                "preview_df": cleaned[
                                    ["content_id", "platform", "topic", "content_type", "posting_date", "engagement_rate", "save_to_share_ratio", "viral_score", "viral_tier"]
                                ].copy(),
                                "download_bytes": dataframe_to_csv_bytes(cleaned),
                                "download_filename": f"{batch_id}_processed_content.csv",
                            }
                        elif effective_type == "comments":
                            cmt = val.cleaned_df.copy()
                            cmt["data_source"] = "uploaded_user_data"
                            res = db.upsert_comments_dataframe(cmt, replace_existing=replace_existing)
                            with st.spinner("Running NLP sentiment & relatability tagging..."):
                                preds = analyze_comments_batch(cmt)
                                db.upsert_sentiment_predictions(preds)
                            proc_path = config.PROCESSED_DATA_DIR / f"{batch_id}_tagged_comments.csv"
                            preds.to_csv(proc_path, index=False)
                            db.log_upload(
                                batch_id, uploaded.name, "comments", val.rows_input,
                                res["inserted"], val.rows_rejected,
                                val.duplicates_found + res["skipped_duplicates"],
                                "Comments stored and tagged with NLP predictions"
                                + (" (demo cleared)" if clear_demo_on_save else ""),
                            )
                            display_cols = [
                                c for c in [
                                    "comment_id", "content_id", "topic", "comment_text",
                                    "predicted_sentiment", "predicted_relatability",
                                    "relatability_score", "emotion_tag", "linguistic_triggers",
                                ] if c in preds.columns
                            ]
                            st.session_state["last_upload_result"] = {
                                "batch_id": batch_id,
                                "filename": uploaded.name,
                                "dataset_type": "comments",
                                "rows_saved": res["inserted"],
                                "rows_updated": 0,
                                "duplicates_skipped": val.duplicates_found + res["skipped_duplicates"],
                                "processed_path": str(proc_path.relative_to(config.BASE_DIR)),
                                "preview_df": preds[display_cols].copy(),
                                "download_bytes": dataframe_to_csv_bytes(preds),
                                "download_filename": f"{batch_id}_tagged_comments.csv",
                            }
                        else:
                            tr = val.cleaned_df.copy()
                            tr["data_source"] = "uploaded_user_data"
                            saved = db.upsert_trends_dataframe(tr)
                            proc_path = config.PROCESSED_DATA_DIR / f"{batch_id}_cleaned_trends.csv"
                            tr.to_csv(proc_path, index=False)
                            db.log_upload(
                                batch_id, uploaded.name, "trends", val.rows_input,
                                saved, val.rows_rejected, 0,
                                "Historical hashtag trends saved"
                                + (" (demo cleared)" if clear_demo_on_save else ""),
                            )
                            st.session_state["last_upload_result"] = {
                                "batch_id": batch_id,
                                "filename": uploaded.name,
                                "dataset_type": "trends",
                                "rows_saved": saved,
                                "rows_updated": 0,
                                "duplicates_skipped": 0,
                                "processed_path": str(proc_path.relative_to(config.BASE_DIR)),
                                "preview_df": tr.copy(),
                                "download_bytes": dataframe_to_csv_bytes(tr),
                                "download_filename": f"{batch_id}_cleaned_trends.csv",
                            }
                        st.rerun()
        except Exception as exc:
            st.error(f"Could not process file: {exc}")

with tab_templates:
    render_section_header("Download Canonical CSV Templates")
    st.write("Use these exact column layouts when exporting genuine Instagram Insights, YouTube Studio, or comment logs.")

    content_tmpl = pd.DataFrame(
        [
            {
                "content_id": "IG_REAL_001",
                "platform": "Instagram",
                "topic": "Social Anxiety",
                "content_type": "Reel",
                "caption": "POV: You rehearsed your coffee order 5 times.",
                "hashtags": "#SocialAnxiety #Relatable",
                "posting_date": "2026-12-01",
                "posting_hour": 19,
                "duration_seconds": 38,
                "hook_type": "Visual Hook",
                "caption_style": "Empathetic Story",
                "likes": 1240,
                "comments": 95,
                "shares": 410,
                "saves": 530,
                "impressions": 22500,
                "reach": 18400,
                "views": 21100,
                "retention_rate": 68.5,
                "follower_count": 24100,
                "follower_growth": 180,
            }
        ]
    )
    comments_tmpl = pd.DataFrame(
        [
            {
                "comment_id": "CMT_REAL_001",
                "content_id": "IG_REAL_001",
                "platform": "Instagram",
                "topic": "Social Anxiety",
                "comment_text": "Literally me every single morning, thought I was the only one!",
                "comment_date": "2026-12-02",
            }
        ]
    )
    trends_tmpl = pd.DataFrame(
        [
            {
                "week_start": "2026-11-30",
                "topic": "Burnout & Work-Life Balance",
                "hashtag": "#BurnoutRecovery",
                "mention_volume": 640,
                "engagement_index": 890.5,
            }
        ]
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "Download Content Template (.csv)",
            data=dataframe_to_csv_bytes(content_tmpl),
            file_name="template_social_content.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption("Unlocks Modules 1, 2, 4, 5 & 6")
    with col2:
        st.download_button(
            "Download Comments Template (.csv)",
            data=dataframe_to_csv_bytes(comments_tmpl),
            file_name="template_audience_comments.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption("Unlocks Module 3 (NLP) & Deliverable #3")
    with col3:
        st.download_button(
            "Download Trends Template (.csv)",
            data=dataframe_to_csv_bytes(trends_tmpl),
            file_name="template_hashtag_trends.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption("Unlocks Module 7 (Trend Forecasting)")

    st.markdown("---")
    render_section_header("Practice Immediately With Built-in Example Files")
    ex_content = config.SYNTHETIC_CONTENT_CSV
    ex_comments = config.SYNTHETIC_COMMENTS_CSV
    ex_trends = config.SYNTHETIC_TRENDS_CSV
    e1, e2, e3 = st.columns(3)
    with e1:
        if ex_content.exists():
            st.download_button(
                "Download Sample Content (.csv)",
                data=ex_content.read_bytes(),
                file_name="synthetic_social_content.csv",
                mime="text/csv",
                width="stretch",
            )
            st.caption("320 labeled synthetic posts — ready to test upload + ML retrain.")
    with e2:
        if ex_comments.exists():
            st.download_button(
                "Download Sample Comments (.csv)",
                data=ex_comments.read_bytes(),
                file_name="synthetic_audience_comments.csv",
                mime="text/csv",
                width="stretch",
            )
            st.caption("961 synthetic comments — ready to test upload + NLP tagging.")
    with e3:
        if ex_trends.exists():
            st.download_button(
                "Download Sample Trends (.csv)",
                data=ex_trends.read_bytes(),
                file_name="synthetic_hashtag_trends.csv",
                mime="text/csv",
                width="stretch",
            )
            st.caption("Weekly hashtag volume series — ready to test upload + forecasting.")

with tab_api:
    render_section_header("Official API Integration Readiness (No Scraping Violations)")
    st.markdown(
        """
        <div class="callout-note">
            This application prefers <strong>official APIs and permitted CSV exports</strong>.
            Credentials are read strictly from environment variables (<code>.env</code>) and are never hardcoded
            or exposed in source files. No live API data is ever fabricated.
        </div>
        """,
        unsafe_allow_html=True,
    )
    for api in get_api_integration_status():
        with st.expander(f"{api['platform']} — {'Configured' if api['configured'] else 'Not Configured'}", expanded=True):
            st.write(f"**Status:** {api['status_message']}")
            st.write(f"**Required Environment Variables:** `{', '.join(api['required_env_vars'])}`")
            st.write(f"**Permissions / Scopes:** {', '.join(api['permissions_needed'])}")

with tab_db:
    render_section_header("SQLite Database Table Counts")
    counts = db.get_table_counts()
    cnt_df = pd.DataFrame([{"Table": k, "Rows": v} for k, v in counts.items()])
    st.dataframe(cnt_df, width="stretch", hide_index=True)

    render_section_header("Manage Synthetic Demo Records")
    c_a, c_b = st.columns(2)
    with c_a:
        if st.button("Reload Synthetic Demo Seed Data", width="stretch"):
            paths = ensure_synthetic_datasets_exist(force_regenerate=False)
            cdf = pd.read_csv(paths["content"])
            cdf["posting_date"] = pd.to_datetime(cdf["posting_date"])
            db.upsert_content_dataframe(cdf, upload_batch_id="seed_synthetic_v1", replace_existing=True)
            cmf = pd.read_csv(paths["comments"])
            db.upsert_comments_dataframe(cmf, replace_existing=True)
            preds = analyze_comments_batch(cmf)
            db.upsert_sentiment_predictions(preds)
            db.upsert_trends_dataframe(pd.read_csv(paths["trends"]))
            st.success("Synthetic demonstration data reloaded into SQLite.")
            st.rerun()
    with c_b:
        if st.button("Remove Synthetic Demo Data (Keep Uploads)", width="stretch"):
            db.reset_demo_data()
            st.warning("All synthetic_demo records deleted. Upload real CSVs to populate.")
            st.rerun()

    render_section_header("Upload Audit History")
    logs = db.fetch_upload_logs()
    if logs.empty:
        st.info("No manual file uploads recorded yet.")
    else:
        st.dataframe(logs, width="stretch", hide_index=True)

    # Show read-only isolated retail audit summary
    retail_audit_path = config.REPORTS_DIR / "retail_audit_summary.json"
    if retail_audit_path.exists():
        render_section_header("Isolated Reference File Audit (Retail Excel — NOT Used in Analytics)")
        audit = json.loads(retail_audit_path.read_text(encoding="utf-8"))
        info = audit["sheet_details"]["Sheet1"]
        st.caption(
            f"File: `{audit['file']}` | Sheet: `Sheet1` | Rows: **{info['rows']:,}** | "
            f"Cols: **{info['columns']}** | Missing: **{info['total_missing']}** | "
            f"Duplicates: **{info['duplicate_rows']}** | Dates: `{info['date_min']}` → `{info['date_max']}`"
        )
