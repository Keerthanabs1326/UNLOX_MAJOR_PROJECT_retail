"""Page 5: Module 3 — Audience Sentiment & Relatability NLP Analyzer."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from database.db_connection import get_db
from modules.relatability_analysis import (
    analyze_comments_batch,
    load_nlp_metadata,
    predict_relatability_text,
    save_nlp_metadata,
    train_relatability_model,
)
from modules.sentiment_analysis import get_top_words, predict_sentiment_text, train_sentiment_model
from utils.helpers import (
    dataframe_to_csv_bytes,
    infer_data_source_mode,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from utils.visualization import apply_chart_theme, plot_sentiment_distribution, plot_topic_relatability

db = get_db()
comments_df = db.fetch_comments_with_predictions()

render_page_header(
    title="Module 3: Audience Sentiment & Relatability Analyzer",
    subtitle="Separate general sentiment (Positive / Neutral / Negative) from problem-awareness relatability (Relatable / Neutral / Not Relatable), detect linguistic triggers, and inspect word patterns.",
    data_source_mode=infer_data_source_mode(comments_df),
)

if comments_df.empty:
    st.warning("No audience comments found. Upload a comments CSV or reload demo data.")
    st.stop()

st.markdown(
    """
    <div class="callout-note">
        <strong>Why Sentiment ≠ Relatability:</strong> A comment like <em>"Great editing and lighting!"</em> is
        <strong>Positive + Not Relatable</strong>, whereas <em>"Ugh I hate how painfully accurate this burnout post is"</em>
        is <strong>Negative + Relatable</strong>. Both axes are modeled independently with TF-IDF + Logistic Regression
        and TextBlob polarity features.
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPIs
total_c = len(comments_df)
has_preds = "predicted_sentiment" in comments_df.columns and comments_df["predicted_sentiment"].notna().any()
if has_preds:
    pos_pct = float((comments_df["predicted_sentiment"] == "Positive").mean() * 100.0)
    neg_pct = float((comments_df["predicted_sentiment"] == "Negative").mean() * 100.0)
    rel_pct = float((comments_df["predicted_relatability"] == "Relatable").mean() * 100.0)
    triggers_pct = float((comments_df["linguistic_triggers"].fillna("").astype(str).str.len() > 0).mean() * 100.0)
else:
    pos_pct = neg_pct = rel_pct = triggers_pct = 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Analyzed Comments", f"{total_c:,}", "Stored in SQLite", "#4F46E5")
with k2:
    render_kpi_card("Relatability Rate", f"{rel_pct:.1f}%", f"Triggers found: {triggers_pct:.1f}%", "#0D9488")
with k3:
    render_kpi_card("Positive Sentiment", f"{pos_pct:.1f}%", "General tone polarity", "#10B981")
with k4:
    render_kpi_card("Negative Sentiment", f"{neg_pct:.1f}%", "Includes relatable struggle venting", "#E11D48")

tab_overview, tab_live, tab_models, tab_table = st.tabs(
    ["Analytics & Cross-Tab", "Analyze Single Comment", "NLP Model Evaluation", "Tagged Comments Explorer"]
)

with tab_overview:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_sentiment_distribution(comments_df), width="stretch")
    with col2:
        st.plotly_chart(plot_topic_relatability(comments_df), width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        ct = pd.crosstab(comments_df["predicted_sentiment"], comments_df["predicted_relatability"])
        fig_ct = px.imshow(
            ct,
            text_auto=True,
            color_continuous_scale="YlGnBu",
            labels=dict(x="Predicted Relatability", y="Predicted Sentiment", color="Comments"),
        )
        st.plotly_chart(apply_chart_theme(fig_ct, "Sentiment × Relatability Matrix (Independent Axes)", height=360), width="stretch")
    with col4:
        top_words = get_top_words(comments_df["comment_text"], top_n=15).sort_values("frequency", ascending=True)
        fig_w = px.bar(
            top_words,
            x="frequency",
            y="word",
            orientation="h",
            color_discrete_sequence=["#4F46E5"],
            labels={"frequency": "Occurrences", "word": ""},
        )
        st.plotly_chart(apply_chart_theme(fig_w, "Top 15 Most Common Preprocessed Words", height=360), width="stretch")

    # Emotional engagement trend over time
    if comments_df["comment_date"].notna().any():
        emo_ts = (
            comments_df.assign(week=comments_df["comment_date"].dt.to_period("W").dt.start_time)
            .groupby("week", as_index=False)
            .agg(
                relatable_pct=("predicted_relatability", lambda s: (s == "Relatable").mean() * 100.0),
                positive_pct=("predicted_sentiment", lambda s: (s == "Positive").mean() * 100.0),
            )
        )
        fig_emo = px.line(
            emo_ts.melt(id_vars="week", var_name="Metric", value_name="Percentage"),
            x="week",
            y="Percentage",
            color="Metric",
            color_discrete_map={"relatable_pct": "#0D9488", "positive_pct": "#4F46E5"},
            labels={"week": "Week", "Percentage": "Share of Comments (%)"},
        )
        st.plotly_chart(apply_chart_theme(fig_emo, "Weekly Emotional Engagement Trends (Relatability vs Positivity)", height=320), width="stretch")

with tab_live:
    render_section_header("Test Any Audience Comment Live")
    sample_text = st.text_area(
        "Enter a comment to run the full preprocessing, sentiment, emotion & relatability pipeline:",
        value="Ugh I hate how painfully accurate this is, burnout has been exhausting me all month.",
    )
    if st.button("Analyze Comment", type="primary"):
        s_res = predict_sentiment_text(sample_text)
        r_res = predict_relatability_text(sample_text)

        lc1, lc2, lc3, lc4 = st.columns(4)
        with lc1:
            render_kpi_card("Sentiment", s_res["predicted_sentiment"], f"Polarity: {s_res['sentiment_polarity']:+.2f} | Conf: {s_res['sentiment_confidence']:.2f}", "#4F46E5")
        with lc2:
            render_kpi_card("Relatability", r_res["predicted_relatability"], f"Score: {r_res['relatability_score']:.2f} | Conf: {r_res['relatability_confidence']:.2f}", "#0D9488")
        with lc3:
            render_kpi_card("Emotion Tag", r_res["emotion_tag"], "Lexicon pattern", "#D97706")
        with lc4:
            render_kpi_card("Triggers Found", r_res["linguistic_triggers"] or "None", "Problem-awareness cues", "#0284C7")
        st.caption(f"**Cleaned text (after URL/special-char/stopword pipeline):** `{s_res['cleaned_text']}`")

with tab_models:
    render_section_header("Train & Evaluate NLP Classifiers")
    if st.button("Retrain Sentiment & Relatability Models on Labeled Comments", type="primary"):
        try:
            with st.spinner("Training TF-IDF + Logistic Regression models and re-tagging comments..."):
                s_out = train_sentiment_model(comments_df, persist=True)
                r_out = train_relatability_model(comments_df, persist=True)
                save_nlp_metadata(s_out["metrics"], r_out["metrics"])
                preds_df = analyze_comments_batch(comments_df)
                db.upsert_sentiment_predictions(preds_df)
            st.success("Both NLP models retrained and database predictions updated!")
            st.rerun()
        except Exception as exc:
            st.error(f"NLP training failed: {exc}")

    nlp_meta = load_nlp_metadata()
    if nlp_meta:
        mc1, mc2 = st.columns(2)
        for col, key, title in [(mc1, "sentiment", "Sentiment Classifier"), (mc2, "relatability", "Relatability Classifier")]:
            m = nlp_meta[key]
            with col:
                st.markdown(f"**{title}** — Accuracy: `{m['accuracy']:.3f}` | Macro-F1: `{m['f1_macro']:.3f}` (n_train={m['train_rows']}, n_test={m['test_rows']})")
                fig_m = px.imshow(
                    m["confusion_matrix"],
                    text_auto=True,
                    x=m["classes"],
                    y=m["classes"],
                    color_continuous_scale="Teal" if key == "relatability" else "Purples",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                )
                st.plotly_chart(apply_chart_theme(fig_m, f"{title} Confusion Matrix", height=320), width="stretch")
    else:
        st.info("No saved NLP evaluation metadata found. Click the button above to train.")

with tab_table:
    render_section_header("Tagged Audience Comments")
    fc1, fc2 = st.columns(2)
    with fc1:
        s_filt = st.multiselect("Filter Sentiment", sorted(comments_df["predicted_sentiment"].dropna().unique()), default=[])
    with fc2:
        r_filt = st.multiselect("Filter Relatability", sorted(comments_df["predicted_relatability"].dropna().unique()), default=[])
    view_df = comments_df.copy()
    if s_filt:
        view_df = view_df[view_df["predicted_sentiment"].isin(s_filt)]
    if r_filt:
        view_df = view_df[view_df["predicted_relatability"].isin(r_filt)]
    cols = ["comment_id", "topic", "comment_text", "predicted_sentiment", "predicted_relatability", "emotion_tag", "linguistic_triggers", "sentiment_polarity"]
    st.dataframe(view_df[[c for c in cols if c in view_df.columns]].head(200), width="stretch", hide_index=True)
    st.download_button(
        "Download Tagged Comments (.csv)",
        data=dataframe_to_csv_bytes(view_df),
        file_name="tagged_audience_comments.csv",
        mime="text/csv",
    )
