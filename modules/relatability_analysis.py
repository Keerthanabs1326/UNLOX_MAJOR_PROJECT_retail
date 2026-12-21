"""Module 3B: Project-Specific Relatability & Problem-Awareness NLP Analyzer.

CRITICAL DESIGN DISTINCTION:
- Relatability is modeled SEPARATELY from general sentiment.
- A comment can be Positive + Not Relatable (e.g., 'Nice editing!') or
  Negative + Highly Relatable (e.g., 'Ugh I hate how true this burnout feeling is!').
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import config
from modules.sentiment_analysis import load_sentiment_model, predict_sentiment_text, preprocess_text

# Linguistic triggers capturing Problem Awareness, Emotional Identification, and Self-Recognition
RELATABILITY_TRIGGERS: list[str] = [
    "literally me",
    "felt seen",
    "hits so close",
    "too real",
    "thought it was just me",
    "exact week",
    "exact feelings",
    "same exact",
    "relate",
    "relatable",
    "every single day",
    "every single second",
    "called out",
    "in my soul",
    "2am",
    "struggling",
    "draining",
    "exhausting",
    "burned out",
    "saving this",
    "sending this",
    "less alone",
    "painfully accurate",
    "weirdly accurate",
    "needed this",
]

EMOTION_LEXICON: dict[str, list[str]] = {
    "Validation & Relief": ["seen", "understood", "less alone", "comforting", "needed this", "grateful", "saving"],
    "Anxiety & Overwhelm": ["2am", "spiral", "exhausting", "draining", "stressed", "overwhelming", "hurts", "burned out", "struggling"],
    "Recognition & Humor": ["literally", "called out", "accurate", "exact", "same", "me watching"],
    "Appreciation": ["editing", "lighting", "camera", "typography", "audio", "helpful", "nice job", "great"],
    "Skepticism / Critique": ["disagree", "generic", "buzzwords", "staged", "oversimplified", "unfollowing", "loud"],
}


def detect_linguistic_triggers(text: str) -> list[str]:
    low = str(text or "").lower()
    return [phrase for phrase in RELATABILITY_TRIGGERS if phrase in low]


def detect_emotion_tag(text: str) -> str:
    low = str(text or "").lower()
    scores: dict[str, int] = {}
    for emotion, kws in EMOTION_LEXICON.items():
        scores[emotion] = sum(1 for kw in kws if kw in low)
    best_emotion = max(scores, key=lambda k: scores[k])
    return best_emotion if scores[best_emotion] > 0 else "Neutral / Curious"


def compute_lexicon_relatability_score(text: str) -> tuple[float, str]:
    """Fallback heuristic relatability score in [0, 1] when no trained model is present."""
    low = str(text or "").lower()
    triggers = detect_linguistic_triggers(low)
    anti_triggers = ["not relatable", "doesn't match", "disagree", "generic", "editing", "lighting", "camera", "staged"]
    anti_hits = sum(1 for p in anti_triggers if p in low)
    raw = 0.42 + 0.22 * len(triggers) - 0.28 * anti_hits
    score = float(np.clip(raw, 0.02, 0.98))
    if score >= 0.60:
        label = "Relatable"
    elif score <= 0.30:
        label = "Not Relatable"
    else:
        label = "Neutral"
    return round(score, 4), label


def train_relatability_model(
    comments_df: pd.DataFrame,
    random_state: int = 42,
    persist: bool = True,
) -> dict[str, Any]:
    """Train and evaluate the TF-IDF + Logistic Regression relatability classifier."""
    if "true_relatability" not in comments_df.columns:
        raise ValueError("Comments dataset must contain a 'true_relatability' column for training.")

    valid = comments_df.dropna(subset=["comment_text", "true_relatability"]).copy()
    # Keep stopwords lightly preserved ('i', 'me', 'my', 'just', 'not') because they matter for identification!
    valid["cleaned_text"] = valid["comment_text"].apply(lambda t: preprocess_text(t, remove_stopwords=True))
    valid = valid[valid["cleaned_text"].str.len() > 0]
    if len(valid) < 30 or valid["true_relatability"].nunique() < 2:
        raise ValueError("Insufficient labeled relatability comments to train a model.")

    X = valid["cleaned_text"]
    y = valid["true_relatability"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    pipe = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 3), max_features=3500, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.4, random_state=random_state)),
        ]
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    labels = sorted(y.unique().tolist())
    metrics = {
        "task": "relatability",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classes": labels,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }

    if persist:
        joblib.dump({"pipeline": pipe, "metrics": metrics}, config.RELATABILITY_MODEL_PATH)

    return {"pipeline": pipe, "metrics": metrics}


def load_relatability_model() -> dict[str, Any] | None:
    if not config.RELATABILITY_MODEL_PATH.exists():
        return None
    try:
        return joblib.load(config.RELATABILITY_MODEL_PATH)
    except Exception:
        return None


def predict_relatability_text(text: str, model_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    cleaned = preprocess_text(text, remove_stopwords=True)
    triggers = detect_linguistic_triggers(text)
    emotion = detect_emotion_tag(text)
    lex_score, lex_label = compute_lexicon_relatability_score(text)

    bundle = model_bundle or load_relatability_model()
    if bundle is not None and cleaned:
        pipe: Pipeline = bundle["pipeline"]
        pred = str(pipe.predict([cleaned])[0])
        proba = pipe.predict_proba([cleaned])[0]
        classes = list(pipe.named_steps["clf"].classes_)
        conf = float(np.max(proba))
        rel_prob = float(proba[classes.index("Relatable")]) if "Relatable" in classes else lex_score
        rel_score = round(rel_prob, 4)
        source = "tfidf_logreg"
    else:
        pred = lex_label
        conf = 0.65
        rel_score = lex_score
        source = "lexicon_fallback"

    return {
        "predicted_relatability": pred,
        "relatability_score": rel_score,
        "relatability_confidence": round(conf, 4),
        "linguistic_triggers": ", ".join(triggers),
        "emotion_tag": emotion,
        "model_version": source,
    }


def analyze_comments_batch(comments_df: pd.DataFrame) -> pd.DataFrame:
    """Run full sentiment + relatability + emotion pipeline across a comments table."""
    if comments_df is None or comments_df.empty:
        return pd.DataFrame()

    sent_bundle = load_sentiment_model()
    rel_bundle = load_relatability_model()

    records: list[dict[str, Any]] = []
    for _, row in comments_df.iterrows():
        text = str(row.get("comment_text", "") or "")
        s_res = predict_sentiment_text(text, model_bundle=sent_bundle)
        r_res = predict_relatability_text(text, model_bundle=rel_bundle)
        merged = dict(row)
        merged.update(s_res)
        merged.update(r_res)
        merged["model_version"] = f"sent:{s_res['model_version']}|rel:{r_res['model_version']}"
        records.append(merged)

    return pd.DataFrame(records)


def save_nlp_metadata(sent_metrics: dict[str, Any], rel_metrics: dict[str, Any]) -> None:
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "sentiment": sent_metrics,
        "relatability": rel_metrics,
    }
    config.NLP_METADATA_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_nlp_metadata() -> dict[str, Any] | None:
    if not config.NLP_METADATA_PATH.exists():
        return None
    try:
        return json.loads(config.NLP_METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
