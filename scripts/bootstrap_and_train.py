"""End-to-end data seeding, ML/NLP training, and static figure generation script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

import config
from database.db_connection import get_db
from modules.ab_testing import run_preset_experiments
from modules.data_collection import ensure_synthetic_datasets_exist
from modules.growth_analytics import compute_metric_correlations_with_target
from modules.recommendation_engine import generate_7day_content_calendar
from modules.relatability_analysis import (
    analyze_comments_batch,
    save_nlp_metadata,
    train_relatability_model,
)
from modules.sentiment_analysis import train_sentiment_model
from modules.trend_forecasting import compute_topic_growth_summary, forecast_topic_series
from modules.virality_prediction import train_and_evaluate_virality_models

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 10})


def generate_architecture_diagram(out_path: Path) -> None:
    """Render clean system architecture diagram PNG."""
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(5.5, 5.25, "The Data-Driven Social Engagement Initiative — System Architecture",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0F172A")

    layers = [
        (0.3, 3.3, 2.2, 1.5, "#EEF2FF", "#4F46E5", "1. Data Sources",
         "• CSV / Excel Uploads\n• Synthetic Demo Data\n• Instagram Graph API*\n• YouTube Data API v3*\n(*optional via .env)"),
        (2.85, 3.3, 2.15, 1.5, "#F0FDFA", "#0D9488", "2. Ingestion & QA",
         "• Schema Validator\n• Retail Mismatch Guard\n• Dedup & Cleaning\n• Derived Metrics\n• Viral Coefficient"),
        (5.35, 3.3, 2.35, 1.5, "#FEFCE8", "#D97706", "3. Storage Layer",
         "• SQLite (Default)\n• PostgreSQL-Ready\n• 9 Relational Tables\n• Model Artifacts\n  (models/*.joblib)"),
        (8.05, 3.3, 2.65, 1.5, "#F8FAFC", "#334155", "4. Presentation Layer",
         "• Streamlit Dashboard\n• 11 Interactive Pages\n• Plotly Charts & KPIs\n• PDF / CSV / XLSX\n  Report Downloads"),
    ]
    for x, y, w, h, fc, ec, title, body in layers:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                                       facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=ec)
        ax.text(x + 0.12, y + h / 2 - 0.14, body, ha="left", va="center", fontsize=7.9, color="#1E293B", linespacing=1.42)

    for x_start in (2.56, 5.06, 7.76):
        ax.annotate("", xy=(x_start + 0.25, 4.05), xytext=(x_start - 0.02, 4.05),
                    arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.8))

    # Seven core analytics modules bar
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 0.55), 10.4, 2.15, boxstyle="round,pad=0.06,rounding_size=0.16",
                                         facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.4, linestyle="--"))
    ax.text(5.5, 2.46, "Core Data Science & Analytics Engine (7 Modules)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")

    modules = [
        ("M1", "Performance\nTracker", "#4F46E5"),
        ("M2", "Virality ML\nEngine", "#6366F1"),
        ("M3", "NLP Sentiment\n& Relatability", "#0D9488"),
        ("M4", "A/B Testing\nFramework", "#0284C7"),
        ("M5", "Strategy\nRecommender", "#7C3AED"),
        ("M6", "Growth\nDashboard", "#D97706"),
        ("M7", "Trend\nForecasting", "#E11D48"),
    ]
    bw = 1.32
    gap = 0.13
    start_x = 0.52
    for i, (code, label, color) in enumerate(modules):
        mx = start_x + i * (bw + gap)
        ax.add_patch(mpatches.FancyBboxPatch((mx, 0.88), bw, 1.3, boxstyle="round,pad=0.04,rounding_size=0.1",
                                             facecolor="#FFFFFF", edgecolor=color, linewidth=1.6))
        ax.text(mx + bw / 2, 1.92, code, ha="center", va="center", fontsize=9.5, fontweight="bold", color=color)
        ax.text(mx + bw / 2, 1.36, label, ha="center", va="center", fontsize=7.9, color="#1E293B", linespacing=1.35)

    # Vertical connector arrows
    ax.annotate("", xy=(6.5, 3.22), xytext=(6.5, 2.75), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.6))
    ax.annotate("", xy=(9.35, 3.22), xytext=(9.35, 2.75), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.6))

    fig.text(0.5, 0.03, "External Retail Sales Excel file (73,000 rows) is intentionally isolated in data/external/ and never mixed with social analytics.",
             ha="center", fontsize=8, color="#64748B", style="italic")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_workflow_diagram(out_path: Path) -> None:
    """Render reproducible ML & analytics workflow PNG."""
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2.8)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")
    ax.text(5.5, 2.48, "End-to-End Data Science & ML Pipeline Workflow",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    steps = [
        ("1. Load &\nValidate", "#4F46E5"),
        ("2. Clean &\nDeduplicate", "#6366F1"),
        ("3. Feature Eng.\n(No Leakage)", "#0284C7"),
        ("4. Stratified\nSplit & CV", "#0D9488"),
        ("5. Train LR,\nRF & GBC", "#7C3AED"),
        ("6. Evaluate &\nPersist", "#D97706"),
        ("7. Dashboard\n& PDF Report", "#E11D48"),
    ]
    w = 1.30
    gap = 0.24
    x0 = 0.25
    for i, (label, col) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(mpatches.FancyBboxPatch((x, 0.65), w, 1.25, boxstyle="round,pad=0.04,rounding_size=0.14",
                                             facecolor=col, edgecolor="none"))
        ax.text(x + w / 2, 1.27, label, ha="center", va="center", fontsize=8.4, color="#FFFFFF", fontweight="bold", linespacing=1.35)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.03, 1.27), xytext=(x + w + 0.03, 1.27),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.8))

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_eda_and_model_figures(
    content_df: pd.DataFrame,
    comments_pred_df: pd.DataFrame,
    virality_res: dict,
    sent_metrics: dict,
    rel_metrics: dict,
    trends_df: pd.DataFrame,
) -> None:
    """Create crisp Matplotlib/Seaborn report charts grounded in actual run outputs."""
    figs = config.FIGURES_DIR

    # 1. Topic Engagement & Viral Score
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    agg = content_df.groupby("topic", as_index=False).agg(
        er=("engagement_rate", "mean"),
        vs=("viral_score", "mean"),
    ).sort_values("er", ascending=True)
    bars = ax.barh(agg["topic"], agg["er"], color="#4F46E5", alpha=0.88)
    ax.set_xlabel("Average Engagement Rate (%)")
    ax.set_title("Topic-wise Average Engagement Rate (Synthetic Demo Dataset, n=320 posts)", fontweight="bold")
    for bar, vs in zip(bars, agg["vs"]):
        ax.text(bar.get_width() + 0.08, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f}%  (Viral: {vs:.3f})", va="center", fontsize=8.2, color="#334155")
    ax.set_xlim(0, agg["er"].max() * 1.32)
    fig.tight_layout()
    fig.savefig(figs / "topic_engagement.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation Matrix
    cols = ["likes", "comments", "shares", "saves", "impressions", "retention_rate", "engagement_rate", "follower_growth", "viral_score"]
    corr = content_df[cols].corr()
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix of Social Engagement Metrics", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "correlation_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Virality Model Comparison
    comp = virality_res["comparison_df"]
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    x = np.arange(len(comp))
    w = 0.25
    ax.bar(x - w, comp["accuracy"], w, label="Accuracy", color="#4F46E5")
    ax.bar(x, comp["f1_macro"], w, label="Macro F1", color="#0D9488")
    ax.bar(x + w, comp["roc_auc_ovr"].fillna(0), w, label="ROC-AUC (OvR)", color="#F59E0B")
    ax.set_xticks(x)
    ax.set_xticklabels(comp["model_name"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Virality Classification Comparison (Mode: {virality_res['metadata']['feature_mode']}, Leakage-Free)", fontweight="bold")
    ax.legend(loc="upper right")
    for idx, row in comp.iterrows():
        ax.text(idx, row["f1_macro"] + 0.025, f"{row['f1_macro']:.2f}", ha="center", fontsize=8.2, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "virality_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Confusion matrix for Best Virality Model
    best_name = virality_res["best_model_name"]
    labels = virality_res["metadata"]["labels"]
    cm = np.array(virality_res["metadata"]["confusion_matrices"][best_name])
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted Viral Tier")
    ax.set_ylabel("Actual Viral Tier")
    ax.set_title(f"Confusion Matrix — {best_name}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "virality_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Sentiment vs Relatability Cross-tabulation
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    sent_counts = comments_pred_df["predicted_sentiment"].value_counts()
    axes[0].bar(sent_counts.index, sent_counts.values, color=["#10B981", "#94A3B8", "#E11D48"][: len(sent_counts)])
    axes[0].set_title("Predicted Sentiment Distribution", fontweight="bold")
    axes[0].set_ylabel("Comments")

    ct = pd.crosstab(comments_pred_df["predicted_sentiment"], comments_pred_df["predicted_relatability"])
    sns.heatmap(ct, annot=True, fmt="d", cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu", ax=axes[1])
    axes[1].set_title("Sentiment × Relatability Cross-Tab\n(Shows Positive ≠ Relatable)", fontweight="bold")
    axes[1].set_xlabel("Predicted Relatability")
    axes[1].set_ylabel("Predicted Sentiment")
    fig.tight_layout()
    fig.savefig(figs / "sentiment_relatability_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Top rising trend forecast
    growth = compute_topic_growth_summary(trends_df)
    if not growth.empty:
        top_topic = str(growth.iloc[0]["topic"])
        fc = forecast_topic_series(trends_df, top_topic, horizon_weeks=8, method="holt_winters")
        fig, ax = plt.subplots(figsize=(9.2, 4.3))
        h = fc["history_df"]
        f = fc["forecast_df"]
        ax.plot(h["week_start"], h["mention_volume"], marker="o", ms=3.5, color="#4F46E5", label="Simulated Historical Volume")
        ax.plot(h["week_start"], h["ma_4w"], linestyle="--", color="#64748B", lw=1.4, label="4-Week Moving Average")
        ax.plot(f["week_start"], f["mention_volume"], marker="s", ms=4, color="#0D9488", label=f"Forecast ({fc['model_label']})")
        ax.fill_between(f["week_start"], f["forecast_lower"], f["forecast_upper"], color="#0D9488", alpha=0.16, label="Approx. 90% Interval")
        ax.set_title(f"Simulated Trend Forecast: {top_topic} ({fc['hashtag']})", fontweight="bold")
        ax.set_ylabel("Weekly Mention Volume (Simulated)")
        ax.legend(loc="upper left", fontsize=8.3)
        fig.tight_layout()
        fig.savefig(figs / "trend_forecast_example.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    print("[1/6] Ensuring synthetic demo datasets exist...")
    paths = ensure_synthetic_datasets_exist(force_regenerate=False)
    content_df = pd.read_csv(paths["content"])
    content_df["posting_date"] = pd.to_datetime(content_df["posting_date"])
    comments_df = pd.read_csv(paths["comments"])
    trends_df = pd.read_csv(paths["trends"])

    print(f"      Content rows: {len(content_df)}, Comments: {len(comments_df)}, Trend rows: {len(trends_df)}")

    print("[2/6] Initializing SQLite database & seeding tables...")
    db = get_db()
    db.initialize_schema()
    db.upsert_content_dataframe(content_df, upload_batch_id="seed_synthetic_v1", replace_existing=True)
    db.upsert_comments_dataframe(comments_df, replace_existing=True)
    db.upsert_trends_dataframe(trends_df)

    print("[3/6] Training Virality Prediction models (early_window & pre_publish benchmarks)...")
    vir_early = train_and_evaluate_virality_models(content_df, feature_mode="early_window", persist=True)
    vir_pre = train_and_evaluate_virality_models(content_df, feature_mode="pre_publish", persist=False)
    print(f"      Best early-window model: {vir_early['best_model_name']}")
    print(vir_early["comparison_df"].to_string(index=False))

    print("[4/6] Training NLP Sentiment & Relatability classifiers...")
    sent_res = train_sentiment_model(comments_df, persist=True)
    rel_res = train_relatability_model(comments_df, persist=True)
    save_nlp_metadata(sent_res["metrics"], rel_res["metrics"])
    print(f"      Sentiment Accuracy={sent_res['metrics']['accuracy']:.4f}, Macro-F1={sent_res['metrics']['f1_macro']:.4f}")
    print(f"      Relatability Accuracy={rel_res['metrics']['accuracy']:.4f}, Macro-F1={rel_res['metrics']['f1_macro']:.4f}")

    comments_pred_df = analyze_comments_batch(comments_df)
    db.upsert_sentiment_predictions(comments_pred_df)
    comments_pred_df.to_csv(config.PROCESSED_DATA_DIR / "cleaned_audience_comments.csv", index=False)

    print("[5/6] Running preset A/B tests & saving 7-day strategy calendar...")
    ab_results = run_preset_experiments(content_df)
    for i, res in enumerate(ab_results):
        db.save_ab_experiment(
            {
                "experiment_id": f"PRESET_AB_{i+1:02d}",
                "experiment_name": res["experiment_name"],
                "variable_tested": res["variable_tested"],
                "variant_a_label": res["variant_a_label"],
                "variant_b_label": res["variant_b_label"],
                "metric_name": res["metric_name"],
                "sample_size_a": res["sample_size_a"],
                "sample_size_b": res["sample_size_b"],
                "mean_a": res["mean_a"],
                "mean_b": res["mean_b"],
                "test_used": res["test_used"],
                "statistic": res["statistic"],
                "p_value": res["p_value"],
                "effect_size": res["effect_size"],
                "alpha": res["alpha"],
                "is_significant": int(res["is_significant"]),
                "winner": res["winner"],
                "notes": res["conclusion"],
                "data_source": "synthetic_demo",
            }
        )

    calendar_df = generate_7day_content_calendar(content_df, comments_pred_df)
    db.save_recommendations(calendar_df)
    calendar_df.to_csv(config.PROCESSED_DATA_DIR / "recommended_7day_calendar.csv", index=False)

    # Export Excel workbook ready for Excel / PowerBI / Tableau
    ab_df = db.fetch_ab_experiments()
    xlsx_out = config.PROCESSED_DATA_DIR / "social_engagement_analytics_workbook.xlsx"
    with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
        content_df.to_excel(writer, sheet_name="Content_Performance", index=False)
        comments_pred_df.to_excel(writer, sheet_name="Tagged_Comments", index=False)
        ab_df.to_excel(writer, sheet_name="AB_Experiments", index=False)
        calendar_df.to_excel(writer, sheet_name="7Day_Calendar", index=False)
        trends_df.to_excel(writer, sheet_name="Trends", index=False)

    print("[6/6] Generating diagrams, EDA charts, and model evaluation summary...")
    generate_architecture_diagram(config.FIGURES_DIR / "system_architecture.png")
    generate_workflow_diagram(config.FIGURES_DIR / "ml_workflow.png")
    generate_eda_and_model_figures(
        content_df, comments_pred_df, vir_early, sent_res["metrics"], rel_res["metrics"], trends_df
    )

    corr_growth = compute_metric_correlations_with_target(content_df, "follower_growth")
    eval_summary = {
        "content_rows": int(len(content_df)),
        "comments_rows": int(len(comments_df)),
        "trends_rows": int(len(trends_df)),
        "virality_early_window": vir_early["metadata"],
        "virality_pre_publish_comparison": vir_pre["metadata"]["model_comparison"],
        "sentiment_metrics": sent_res["metrics"],
        "relatability_metrics": rel_res["metrics"],
        "ab_experiments": ab_results,
        "follower_growth_correlations": corr_growth.to_dict(orient="records"),
        "sentiment_x_relatability_crosstab": pd.crosstab(
            comments_pred_df["predicted_sentiment"],
            comments_pred_df["predicted_relatability"],
        ).to_dict(),
        "table_counts": db.get_table_counts(),
    }
    (config.REPORTS_DIR / "model_evaluation_report.json").write_text(
        json.dumps(eval_summary, indent=2, default=str),
        encoding="utf-8",
    )
    print("DONE! Database tables:", db.get_table_counts())


if __name__ == "__main__":
    main()
