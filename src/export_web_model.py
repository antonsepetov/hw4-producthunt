"""Export the trained text model to JSON so the webpage can score launches.

The browser launch checker (docs/checker.js) re-implements the text
model's steps: the same tokenizing, TF-IDF weighting, timing features and
logistic regression. The combined model's gradient-boosting part is left
out of the browser version; on the 2024 test the text model alone scores the
same as the combined model (20% of daily picks were hits for both).

Also writes data/processed/web_check.json: 300 test launches with the
Python probabilities, used to confirm the browser gives the same numbers.

Usage:
    python src/export_web_model.py
"""

import json
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config
from features import MAX_TEXT_CHARS, structured_features

WEB_MODEL = config.ROOT / "docs" / "model" / "text_model.json"
CHECK_FILE = config.PROCESSED_DIR / "web_check.json"
DECIMALS = 6


def main():
    """Write the browser model and the verification cases."""
    model_path = config.MODELS_DIR / "final_model.pkl"
    if not model_path.exists() or not config.LAUNCHES_PKL.exists():
        sys.exit("Run src/prepare.py and src/train_evaluate.py first.")
    with open(model_path, "rb") as handle:
        bundle = pickle.load(handle)
    text_model = bundle["model"].text_model
    vectorizer, scaler, regression = text_model.vectorizer, text_model.scaler, text_model.model

    vocabulary = vectorizer.vocabulary_
    terms = sorted(vocabulary, key=vocabulary.get)
    n_terms = len(terms)
    coefficients = regression.coef_[0]

    data = pd.read_pickle(config.LAUNCHES_PKL)
    test = data[data["split"] == "test"].reset_index(drop=True)
    train = data[data["split"] == "train"]
    test_scores = text_model.score(test)

    topic_counts = pd.Series([
        topic for value in train["topic_slugs"] for topic in value.split("|") if topic
    ]).value_counts()

    web_model = {
        "about": "Text model (TF-IDF + logistic regression) trained on Product Hunt launches, Jan 2021 - Jun 2023.",
        "max_text_chars": MAX_TEXT_CHARS,
        "stop_words": sorted(ENGLISH_STOP_WORDS),
        "terms": terms,
        "idf": np.round(vectorizer.idf_, DECIMALS).tolist(),
        "term_weights": np.round(coefficients[:n_terms], DECIMALS).tolist(),
        "numeric_features": list(structured_features(test.head(1)).columns),
        "numeric_mean": np.round(scaler.mean_, DECIMALS).tolist(),
        "numeric_scale": np.round(scaler.scale_, DECIMALS).tolist(),
        "numeric_weights": np.round(coefficients[n_terms:], DECIMALS).tolist(),
        "intercept": round(float(regression.intercept_[0]), DECIMALS),
        "base_rate": round(float(train["hit"].mean()), DECIMALS),
        "test_score_percentiles": np.round(np.percentile(test_scores, np.arange(101)), 8).tolist(),
        "topics": topic_counts.index[:80].tolist(),
    }
    WEB_MODEL.parent.mkdir(parents=True, exist_ok=True)
    WEB_MODEL.write_text(json.dumps(web_model, separators=(",", ":")))
    print(f"Saved {WEB_MODEL} ({WEB_MODEL.stat().st_size / 1e6:.1f} MB, {n_terms:,} terms)")

    sample = test.sample(300, random_state=config.RANDOM_STATE)
    cases = [{
        "name": row.name, "tagline": row.tagline, "description": row.description,
        "topics": row.topic_slugs.split("|") if row.topic_slugs else [],
        "launched_at": row.launched_at.strftime("%Y-%m-%dT%H:%M"),
        "python_probability": float(score),
    } for row, score in zip(sample.itertuples(index=False), text_model.score(sample))]
    CHECK_FILE.write_text(json.dumps(cases))
    print(f"Saved {len(cases)} verification cases to {CHECK_FILE}")


if __name__ == "__main__":
    main()
