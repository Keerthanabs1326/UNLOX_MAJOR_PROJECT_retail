"""Page 4: Module 2 — Virality Prediction Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from database.db_connection import get_db
from modules.data_preprocessing import compute_viral_coefficient
from modules.virality_prediction import (
    load_virality_artifacts,
    predict_virality_single,
    train_and_evaluate_virality_models,
)
from utils.helpers import infer_data_source_mode, render_kpi_card, render_page_header, render_section_header
from utils.visualization import apply_chart_theme

db = get_db()
content_df = db.fetch_content_dataframe()

render_page_header(
    title="Module 2: Virality Prediction Engine",
    subtitle="Configure weighted Viral Coefficient scoring, compare leakage-free Logistic Regression, Random Forest & Gradient Boosting classifiers, and estimate viral potential for new content drafts.",
    data_source_mode=infer_data_source_mode(content_df),
)

if content_df.empty:
    st.warning("No content data available. Seed demo data or upload a CSV first.")
    st.stop()

st.markdown(
    """
    <div class="callout-note">
        <strong>Data Leakage Safeguard:</strong> Viral tier labels (<em>Low / Medium / High</em>) are computed from
        tertiles of the weighted Viral Coefficient (log1p Min-Max scaled). Raw <code>likes</code>, <code>comments</code>,
        <code>shares</code>, <code>saves</code>, <code>engagement_rate</code>, and <code>save_to_share_ratio</code>
        are <strong>strictly excluded</strong> from ML input features. Models estimate statistical potential only —
        they never guarantee virality.
    </div>
    """,
    unsafe_allow_html=True,
)

# Configurable Viral Coefficient Weights
render_section_header("1. Configurable Viral Coefficient Formula")
wc1, wc2, wc3, wc4 = st.columns(4)
with wc1:
    w_shares = st.slider("Shares Weight", 0.0, 1.0, float(config.DEFAULT_VIRAL_WEIGHTS["shares"]), 0.05)
with wc2:
    w_saves = st.slider("Saves Weight", 0.0, 1.0, float(config.DEFAULT_VIRAL_WEIGHTS["saves"]), 0.05)
with wc3:
    w_comments = st.slider("Comments Weight", 0.0, 1.0, float(config.DEFAULT_VIRAL_WEIGHTS["comments"]), 0.05)
with wc4:
    w_likes = st.slider("Likes Weight", 0.0, 1.0, float(config.DEFAULT_VIRAL_WEIGHTS["likes"]), 0.05)

w_total = max(w_shares + w_saves + w_comments + w_likes, 1e-6)
weights = {
    "shares": w_shares / w_total,
    "saves": w_saves / w_total,
    "comments": w_comments / w_total,
    "likes": w_likes / w_total,
}
st.caption(
    f"Normalized formula: `Viral Score = {weights['shares']:.2f}·Norm(Shares) + "
    f"{weights['saves']:.2f}·Norm(Saves) + {weights['comments']:.2f}·Norm(Comments) + "
    f"{weights['likes']:.2f}·Norm(Likes)` *(log1p Min-Max scaled to [0, 1])*"
)

tab_eval, tab_predict, tab_scores = st.tabs(
    ["Model Comparison & Evaluation", "Predict Draft Virality", "Viral Score Explorer"]
)

artifacts = load_virality_artifacts()

with tab_eval:
    col_m1, col_m2 = st.columns([2, 1])
    with col_m1:
        feat_mode = st.radio(
            "Feature Mode (Both Exclude Target Engagement Metrics)",
            ["early_window", "pre_publish"],
            format_func=lambda m: (
                "Early-Window (Context + Retention + Log Impressions)"
                if m == "early_window"
                else "Strict Pre-Publish Only (Topic, Format, Hook, Timing, Caption, Followers)"
            ),
            horizontal=False,
        )
    with col_m2:
        st.write("")
        if st.button("Train / Retrain All 3 Models", type="primary", width="stretch"):
            try:
                with st.spinner("Training Logistic Regression, Random Forest & Gradient Boosting..."):
                    res = train_and_evaluate_virality_models(
                        content_df,
                        weights=weights,
                        feature_mode=feat_mode,
                        persist=True,
                    )
                    artifacts = load_virality_artifacts()
                st.success(f"Models trained & saved! Best model: **{res['best_model_name']}**")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    if artifacts is None:
        st.info("No saved model artifact yet. Click **Train / Retrain All 3 Models** above.")
    else:
        meta = artifacts["metadata"]
        comp_df = pd.DataFrame(meta["model_comparison"]).sort_values("f1_macro", ascending=False)
        best_name = meta["best_model_name"]
        best_row = comp_df.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Best Model", best_name, f"Mode: {meta['feature_mode']}", "#4F46E5")
        with k2:
            render_kpi_card("Macro F1-Score", f"{best_row['f1_macro']:.3f}", f"CV F1: {best_row['cv_f1_mean']:.3f} ± {best_row['cv_f1_std']:.3f}", "#0D9488")
        with k3:
            render_kpi_card("Accuracy", f"{best_row['accuracy']:.3f}", f"Test n = {meta['test_rows']}", "#0284C7")
        with k4:
            auc_val = best_row.get("roc_auc_ovr")
            render_kpi_card("ROC-AUC (OvR)", f"{auc_val:.3f}" if auc_val is not None else "N/A", f"Trained: {meta['trained_at'][:10]}", "#7C3AED")

        st.dataframe(comp_df, width="stretch", hide_index=True)

        c_cm, c_fi = st.columns(2)
        with c_cm:
            sel_cm_model = st.selectbox("Confusion Matrix Model", list(meta["confusion_matrices"].keys()), index=list(meta["confusion_matrices"].keys()).index(best_name))
            cm = np.array(meta["confusion_matrices"][sel_cm_model])
            labels = meta["labels"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=labels,
                y=labels,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Tier", y="Actual Tier", color="Count"),
            )
            st.plotly_chart(apply_chart_theme(fig_cm, f"Confusion Matrix — {sel_cm_model}", height=360), width="stretch")

        with c_fi:
            fi_df = pd.DataFrame(meta["feature_importance"]).sort_values("importance_mean", ascending=True).tail(12)
            fig_fi = px.bar(
                fi_df,
                x="importance_mean",
                y="feature",
                orientation="h",
                error_x="importance_std",
                color_discrete_sequence=["#0D9488"],
                labels={"importance_mean": "Permutation Importance (Δ Macro-F1)", "feature": ""},
            )
            st.plotly_chart(apply_chart_theme(fig_fi, f"Top Feature Importances — {best_name}", height=390), width="stretch")

with tab_predict:
    render_section_header("Simulate Viral Potential for a New Content Draft")
    if artifacts is None:
        st.warning("Train models first in the **Model Comparison & Evaluation** tab.")
    else:
        meta = artifacts["metadata"]
        with st.form("virality_predict_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                p_platform = st.selectbox("Platform", sorted(content_df["platform"].unique()))
                p_topic = st.selectbox("Topic", sorted(content_df["topic"].unique()))
                p_format = st.selectbox("Content Format", sorted(content_df["content_type"].unique()))
            with p2:
                p_hook = st.selectbox("Hook Type", sorted(content_df["hook_type"].unique()))
                p_style = st.selectbox("Caption Style", sorted(content_df["caption_style"].unique()))
                p_hour = st.slider("Posting Hour (24h)", 0, 23, 20)
            with p3:
                p_dur = st.number_input("Duration (seconds)", 0, 1200, 42)
                p_followers = st.number_input("Current Followers", 100, 10_000_000, int(content_df["follower_count"].median()))
                p_model = st.selectbox("Classifier", list(artifacts["all_pipelines"].keys()))

            p_caption = st.text_area(
                "Draft Caption",
                value="POV: Nobody talks about how exhausting social anxiety feels after a 2-hour hangout. Save this for later — have you felt this too?",
            )
            p_hashtags = st.text_input("Hashtags", value="#SocialAnxiety #RelatableStruggles #Overthinking")

            ex1, ex2 = st.columns(2)
            with ex1:
                p_imp = st.number_input("Expected / Early Impressions", 500, 2_000_000, int(content_df["impressions"].median()))
            with ex2:
                p_ret = st.slider("Expected / Early Retention Rate (%)", 10.0, 100.0, 66.0, 0.5)

            submitted = st.form_submit_button("Estimate Viral Potential", type="primary")

        if submitted:
            payload = {
                "platform": p_platform,
                "topic": p_topic,
                "content_type": p_format,
                "hook_type": p_hook,
                "caption_style": p_style,
                "posting_hour": int(p_hour),
                "duration_seconds": int(p_dur),
                "follower_count": int(p_followers),
                "caption": p_caption,
                "hashtags": p_hashtags,
                "impressions": int(p_imp),
                "retention_rate": float(p_ret),
            }
            pred = predict_virality_single(payload, model_name=p_model, artifacts=artifacts)
            db.log_virality_prediction(
                content_id="draft_simulator",
                model_name=pred["model_name"],
                predicted_tier=pred["predicted_tier"],
                probs=pred["probabilities"],
                viral_score_estimate=pred["potential_index"] / 100.0,
                input_snapshot=payload,
            )
            tier_color = {"High": "#10B981", "Medium": "#F59E0B", "Low": "#64748B"}.get(pred["predicted_tier"], "#4F46E5")
            rc1, rc2 = st.columns([1, 1.5])
            with rc1:
                render_kpi_card(
                    "Predicted Viral Tier",
                    f"{pred['predicted_tier']} Potential",
                    f"Potential Index: {pred['potential_index']:.1f}/100 ({pred['model_name']})",
                    tier_color,
                )
            with rc2:
                probs_df = pd.DataFrame(
                    [{"Tier": k, "Probability (%)": v * 100.0} for k, v in pred["probabilities"].items()]
                )
                fig_p = px.bar(
                    probs_df,
                    x="Tier",
                    y="Probability (%)",
                    color="Tier",
                    color_discrete_map={"Low": "#94A3B8", "Medium": "#F59E0B", "High": "#10B981"},
                    text_auto=".1f",
                )
                fig_p.update_layout(showlegend=False, yaxis_range=[0, 105])
                st.plotly_chart(apply_chart_theme(fig_p, "Prediction Class Probabilities", height=250), width="stretch")

            st.caption("Disclaimer: Statistical estimate only based on historical patterns; does not guarantee virality.")

    hist = db.fetch_virality_predictions(limit=15)
    if not hist.empty:
        render_section_header("Recent Prediction Log (SQLite)")
        st.dataframe(hist[["predicted_at", "model_name", "predicted_tier", "prob_low", "prob_medium", "prob_high"]], width="stretch", hide_index=True)

with tab_scores:
    render_section_header("Live Recomputed Viral Coefficient Distribution")
    recomputed = compute_viral_coefficient(content_df, weights=weights)
    fig_hist = px.histogram(
        recomputed,
        x="viral_score",
        color="viral_tier",
        nbins=30,
        color_discrete_map={"High": "#10B981", "Medium": "#F59E0B", "Low": "#94A3B8"},
    )
    st.plotly_chart(apply_chart_theme(fig_hist, "Viral Score Distribution with Current Slider Weights", height=360), width="stretch")
    st.dataframe(
        recomputed.sort_values("viral_score", ascending=False)[
            ["content_id", "platform", "topic", "content_type", "shares", "saves", "comments", "likes", "viral_score", "viral_tier"]
        ].head(20),
        width="stretch",
        hide_index=True,
    )
