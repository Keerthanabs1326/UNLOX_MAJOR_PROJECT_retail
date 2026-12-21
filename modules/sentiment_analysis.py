"""Module 3A: NLP Text Preprocessing & Audience Sentiment Analysis.

Combines NLTK-compatible tokenization/stopword filtering (with a clean built-in
offline fallback), TextBlob polarity lexicons, and a TF-IDF + Logistic Regression
classifier trained on labeled audience comments.
"""

from __future__ import annotations

import json
import re
from collections import Counter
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
from textblob import TextBlob

import config

# Built-in fallback English stopwords (keeps domain-critical negations/pronouns!)
BUILTIN_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "hers",
    "him", "his", "if", "in", "into", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "was", "were", "will", "with", "would", "could",
    "should", "about", "after", "all", "also", "am", "any", "because", "been",
    "both", "can", "each", "few", "more", "most", "other", "out", "over",
    "some", "such", "than", "too", "under", "up", "very", "what", "when",
    "where", "which", "while", "who", "whom", "you", "your", "yours",
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s']")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def _get_stopwords() -> set[str]:
    """Use NLTK stopwords when locally available; fall back cleanly offline."""
    try:
        from nltk.corpus import stopwords

        words = set(stopwords.words("english"))
        # Retain meaningful negation & personal identification terms
        keep = {"i", "me", "my", "mine", "myself", "not", "no", "never", "same", "just", "too", "but", "why"}
        return words - keep
    except Exception:
        return BUILTIN_STOPWORDS


def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """Apply full NLP cleaning pipeline: lowercase, strip URLs/mentions/noise, tokenize, stopwords."""
    if not isinstance(text, str):
        text = "" if text is None or pd.isna(text) else str(text)
    cleaned = text.lower()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.replace("#", " ")
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()

    tokens = re.findall(r"[a-z0-9']+", cleaned)
    if remove_stopwords:
        sw = _get_stopwords()
        tokens = [t for t in tokens if t not in sw and len(t) > 1]
    return " ".join(tokens)


def compute_textblob_polarity(text: str) -> tuple[float, str]:
    """Return TextBlob polarity score [-1, 1] and lexicon-based sentiment class."""
    try:
        polarity = float(TextBlob(str(text or "")).sentiment.polarity)
    except Exception:
        polarity = 0.0
    if polarity > 0.12:
        label = "Positive"
    elif polarity < -0.10:
        label = "Negative"
    else:
        label = "Neutral"
    return round(polarity, 4), label


def train_sentiment_model(comments_df: pd.DataFrame, random_state: int = 42, persist: bool = True) -> dict[str, Any]:
    """Train and evaluate a TF-IDF + Logistic Regression sentiment classifier."""
    if "true_sentiment" not in comments_df.columns:
        raise ValueError("Comments dataset must contain a 'true_sentiment' column for supervised training.")

    valid = comments_df.dropna(subset=["comment_text", "true_sentiment"]).copy()
    valid["cleaned_text"] = valid["comment_text"].apply(lambda t: preprocess_text(t, remove_stopwords=True))
    valid = valid[valid["cleaned_text"].str.len() > 0]
    if len(valid) < 30 or valid["true_sentiment"].nunique() < 2:
        raise ValueError("Insufficient labeled sentiment comments to train a model (need >= 30 rows, >= 2 classes).")

    X = valid["cleaned_text"]
    y = valid["true_sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=random_state
    )

    pipe = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.2, random_state=random_state)),
        ]
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    labels = sorted(y.unique().tolist())
    metrics = {
        "task": "sentiment",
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
        joblib.dump({"pipeline": pipe, "metrics": metrics}, config.SENTIMENT_MODEL_PATH)

    return {"pipeline": pipe, "metrics": metrics}


def load_sentiment_model() -> dict[str, Any] | None:
    if not config.SENTIMENT_MODEL_PATH.exists():
        return None
    try:
        return joblib.load(config.SENTIMENT_MODEL_PATH)
    except Exception:
        return None


def predict_sentiment_text(text: str, model_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Predict sentiment using trained TF-IDF model (with TextBlob fallback)."""
    cleaned = preprocess_text(text, remove_stopwords=True)
    polarity, tb_label = compute_textblob_polarity(text)

    bundle = model_bundle or load_sentiment_model()
    if bundle is not None and cleaned:
        pipe: Pipeline = bundle["pipeline"]
        pred = str(pipe.predict([cleaned])[0])
        proba = pipe.predict_proba([cleaned])[0]
        conf = float(np.max(proba))
        source = "tfidf_logreg"
    else:
        pred = tb_label
        conf = round(min(0.95, 0.55 + abs(polarity) * 0.4), 4)
        source = "textblob_lexicon"

    return {
        "cleaned_text": cleaned,
        "predicted_sentiment": pred,
        "sentiment_polarity": polarity,
        "sentiment_confidence": round(conf, 4),
        "model_version": source,
    }


def get_top_words(texts: pd.Series, top_n: int = 20) -> pd.DataFrame:
    """Compute top word frequencies after NLP preprocessing."""
    counter: Counter[str] = Counter()
    for t in texts.fillna("").astype(str):
        cleaned = preprocess_text(t, remove_stopwords=True)
        counter.update(cleaned.split())
    common = counter.most_common(top_n)
    return pd.DataFrame(common, columns=["word", "frequency"])
