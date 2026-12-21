"""Module 2: Leakage-Free Virality Prediction Engine.

Compares Logistic Regression, Random Forest, and Gradient Boosting classifiers
using scikit-learn Pipelines with ColumnTransformer preprocessing.

Data Leakage Safeguard:
- Viral tier labels (Low / Medium / High) are defined from tertiles of the
  configurable Viral Coefficient (weighted log-normalized Shares, Saves,
  Comments, Likes).
- None of those four raw engagement metrics — nor engagement_rate or
  save_to_share_ratio — are ever passed as input features to the ML models.
- Users may choose between:
    * 'pre_publish' (strict pre-publication context: topic, platform, format,
      hook, caption style, posting time, duration, caption features, followers)
    * 'early_window' (adds early exposure metrics: log_impressions, retention_rate)
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from modules.data_preprocessing import compute_viral_coefficient, engineer_ml_features

CLASSES: list[str] = ["Low", "Medium", "High"]

CATEGORICAL_FEATURES: list[str] = [
    "platform",
    "topic",
    "content_type",
    "hook_type",
    "caption_style",
]

PRE_PUBLISH_NUMERIC_FEATURES: list[str] = [
    "posting_hour",
    "day_of_week",
    "is_weekend",
    "month",
    "is_prime_time",
    "duration_seconds",
    "caption_length",
    "caption_word_count",
    "has_question",
    "relatable_keyword_count",
    "hashtag_count",
    "log_followers",
    "is_short_form",
]

EARLY_WINDOW_EXTRA_FEATURES: list[str] = [
    "retention_rate",
    "log_impressions",
]


def _get_feature_lists(feature_mode: str = "early_window") -> tuple[list[str], list[str]]:
    num_cols = list(PRE_PUBLISH_NUMERIC_FEATURES)
    if feature_mode == "early_window":
        num_cols = num_cols + EARLY_WINDOW_EXTRA_FEATURES
    return CATEGORICAL_FEATURES, num_cols


def _build_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def _build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.8,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=140,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.85,
            random_state=random_state,
        ),
    }


def train_and_evaluate_virality_models(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    feature_mode: str = "early_window",
    test_size: float = 0.25,
    random_state: int = 42,
    persist: bool = True,
) -> dict[str, Any]:
    """Train, cross-validate, compare, and persist the best virality classifier."""
    if df is None or len(df) < 30:
        raise ValueError(
            f"Insufficient data for ML training ({0 if df is None else len(df)} rows). "
            "At least 30 content records with valid metrics are required."
        )

    scored_df = compute_viral_coefficient(df, weights=weights)
    feat_df = engineer_ml_features(scored_df)

    cat_cols, num_cols = _get_feature_lists(feature_mode)
    X = feat_df[cat_cols + num_cols].copy()
    y = feat_df["viral_tier"].astype(str)

    # Guard against degenerate class counts
    class_counts = y.value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 4:
        raise ValueError(
            f"Not enough samples in every viral tier to run stratified splitting: {class_counts.to_dict()}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    present_labels = [lbl for lbl in CLASSES if lbl in set(y)]
    cv_splits = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=max(2, cv_splits), shuffle=True, random_state=random_state)

    candidates = _build_candidate_models(random_state=random_state)
    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    confusion_matrices: dict[str, list[list[int]]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(cat_cols, num_cols)),
                ("classifier", estimator),
            ]
        )
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        # Align probabilities with sorted labels (required by sklearn roc_auc_score multi_class='ovr')
        sorted_labels = sorted(present_labels)
        pipe_classes = list(pipe.named_steps["classifier"].classes_)
        aligned_proba = np.zeros((len(X_test), len(sorted_labels)))
        for idx, lbl in enumerate(sorted_labels):
            if lbl in pipe_classes:
                aligned_proba[:, idx] = y_proba[:, pipe_classes.index(lbl)]
        # Renormalize rows to sum cleanly to 1.0
        row_sums = aligned_proba.sum(axis=1, keepdims=True)
        aligned_proba = np.where(row_sums > 0, aligned_proba / row_sums, 1.0 / len(sorted_labels))

        try:
            if len(sorted_labels) == 2:
                roc_auc = float(roc_auc_score((y_test == sorted_labels[1]).astype(int), aligned_proba[:, 1]))
            else:
                roc_auc = float(
                    roc_auc_score(
                        y_test,
                        aligned_proba,
                        multi_class="ovr",
                        average="macro",
                        labels=sorted_labels,
                    )
                )
        except ValueError:
            roc_auc = float("nan")

        cm = confusion_matrix(y_test, y_pred, labels=present_labels)
        confusion_matrices[name] = cm.tolist()
        fitted_pipelines[name] = pipe

        results.append(
            {
                "model_name": name,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
                "roc_auc_ovr": None if np.isnan(roc_auc) else round(roc_auc, 4),
                "cv_f1_mean": round(float(cv_f1.mean()), 4),
                "cv_f1_std": round(float(cv_f1.std()), 4),
            }
        )

    comparison_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    best_model_name = str(comparison_df.iloc[0]["model_name"])
    best_pipeline = fitted_pipelines[best_model_name]

    # Permutation importance on held-out test set (interpretable across all model types)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=8,
        random_state=random_state,
        scoring="f1_macro",
    )
    importance_rows = [
        {
            "feature": col,
            "importance_mean": round(float(perm.importances_mean[i]), 5),
            "importance_std": round(float(perm.importances_std[i]), 5),
        }
        for i, col in enumerate(X.columns)
    ]
    importance_df = pd.DataFrame(importance_rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    metadata: dict[str, Any] = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_mode": feature_mode,
        "best_model_name": best_model_name,
        "labels": present_labels,
        "categorical_features": cat_cols,
        "numeric_features": num_cols,
        "weights_used": weights or config.DEFAULT_VIRAL_WEIGHTS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_rows": int(len(X)),
        "class_distribution": {k: int(v) for k, v in class_counts.items()},
        "viral_score_thresholds": {
            "low_max": round(float(scored_df["viral_score"].quantile(0.33)), 4),
            "high_min": round(float(scored_df["viral_score"].quantile(0.67)), 4),
        },
        "model_comparison": results,
        "confusion_matrices": confusion_matrices,
        "feature_importance": importance_rows,
        "disclaimer": (
            "Estimates reflect statistical patterns in historical/demo data only. "
            "No model guarantees social media virality."
        ),
    }

    if persist:
        joblib.dump(
            {
                "pipeline": best_pipeline,
                "all_pipelines": fitted_pipelines,
                "metadata": metadata,
            },
            config.VIRALITY_MODEL_PATH,
        )
        config.VIRALITY_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "comparison_df": comparison_df,
        "importance_df": importance_df,
        "metadata": metadata,
    }


def load_virality_artifacts() -> dict[str, Any] | None:
    """Load persisted virality models and metadata if present."""
    if not config.VIRALITY_MODEL_PATH.exists():
        return None
    try:
        return joblib.load(config.VIRALITY_MODEL_PATH)
    except Exception:
        return None


def predict_virality_single(
    input_dict: dict[str, Any],
    model_name: str | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict viral potential tier and class probabilities for one content draft."""
    bundle = artifacts or load_virality_artifacts()
    if bundle is None:
        raise FileNotFoundError("No trained virality model found. Train the models first.")

    meta = bundle["metadata"]
    chosen_name = model_name or meta["best_model_name"]
    pipe: Pipeline = bundle["all_pipelines"].get(chosen_name, bundle["pipeline"])

    row = pd.DataFrame([input_dict])
    # Fill missing fields with safe defaults so engineer_ml_features succeeds
    defaults = {
        "posting_date": datetime.now().strftime("%Y-%m-%d"),
        "posting_hour": 19,
        "duration_seconds": 40,
        "platform": "Instagram",
        "topic": "Social Anxiety",
        "content_type": "Reel",
        "hook_type": "Visual Hook",
        "caption_style": "Empathetic Story",
        "caption": "",
        "hashtags": "",
        "impressions": 15000,
        "retention_rate": 60.0,
        "follower_count": 20000,
    }
    for k, v in defaults.items():
        if k not in row.columns or pd.isna(row[k].iloc[0]):
            row[k] = v

    feat_row = engineer_ml_features(row)
    cols = meta["categorical_features"] + meta["numeric_features"]
    X_in = feat_row[cols]

    pred_tier = str(pipe.predict(X_in)[0])
    proba_arr = pipe.predict_proba(X_in)[0]
    pipe_classes = list(pipe.named_steps["classifier"].classes_)
    probs = {lbl: 0.0 for lbl in CLASSES}
    for idx, cls_name in enumerate(pipe_classes):
        probs[str(cls_name)] = round(float(proba_arr[idx]), 4)

    # Expected normalized tier index as intuitive 0-100 potential indicator
    expected_score = round((probs["Low"] * 20.0 + probs["Medium"] * 55.0 + probs["High"] * 90.0), 1)

    return {
        "model_name": chosen_name,
        "predicted_tier": pred_tier,
        "probabilities": probs,
        "potential_index": expected_score,
        "feature_mode": meta.get("feature_mode", "early_window"),
    }
