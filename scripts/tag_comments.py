"""Standalone CLI script to tag audience comments as Relatable / Neutral / Not Relatable
and classify Sentiment (Positive / Neutral / Negative).

Directly fulfills UNLOX Deliverable #3: "NLP Sentiment Model (Script that tags comments
as 'Relatable' or 'Neutral')."

Usage examples:
    python scripts/tag_comments.py --text "Literally me at 2am overthinking everything"
    python scripts/tag_comments.py --input data/synthetic/synthetic_audience_comments.csv --output data/processed/cleaned_audience_comments.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from modules.relatability_analysis import analyze_comments_batch, predict_relatability_text
from modules.sentiment_analysis import predict_sentiment_text
from utils.validation import validate_comments_dataframe


def tag_single_comment(text: str) -> dict:
    s_res = predict_sentiment_text(text)
    r_res = predict_relatability_text(text)
    return {
        "comment_text": text,
        "cleaned_text": s_res["cleaned_text"],
        "predicted_sentiment": s_res["predicted_sentiment"],
        "sentiment_polarity": s_res["sentiment_polarity"],
        "sentiment_confidence": s_res["sentiment_confidence"],
        "predicted_relatability": r_res["predicted_relatability"],
        "relatability_score": r_res["relatability_score"],
        "relatability_confidence": r_res["relatability_confidence"],
        "emotion_tag": r_res["emotion_tag"],
        "linguistic_triggers": r_res["linguistic_triggers"],
    }


def tag_comments_file(input_path: Path, output_path: Path) -> dict:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if input_path.suffix.lower() == ".csv":
        raw_df = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".xlsx", ".xls"}:
        raw_df = pd.read_excel(input_path)
    else:
        raise ValueError(f"Unsupported file type: {input_path.suffix}. Use .csv or .xlsx.")

    val = validate_comments_dataframe(raw_df)
    if not val.is_valid or val.cleaned_df is None:
        raise ValueError(f"Validation failed: {'; '.join(val.errors)}")

    tagged_df = analyze_comments_batch(val.cleaned_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tagged_df.to_csv(output_path, index=False)

    rel_counts = tagged_df["predicted_relatability"].value_counts().to_dict()
    sent_counts = tagged_df["predicted_sentiment"].value_counts().to_dict()
    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "rows_tagged": int(len(tagged_df)),
        "duplicates_removed": int(val.duplicates_found),
        "sentiment_distribution": sent_counts,
        "relatability_distribution": rel_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tag social media comments with Sentiment & Relatability labels."
    )
    parser.add_argument("--text", type=str, help="Single comment text to classify.")
    parser.add_argument("--input", type=Path, help="Path to input CSV/Excel file with comments.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "tagged_comments_output.csv",
        help="Path to write tagged CSV output.",
    )
    args = parser.parse_args()

    if args.text:
        print(json.dumps(tag_single_comment(args.text), indent=2))
        return

    if args.input:
        summary = tag_comments_file(args.input, args.output)
        print(json.dumps(summary, indent=2))
        return

    parser.error("Provide either --text '...' or --input path/to/comments.csv")


if __name__ == "__main__":
    main()
