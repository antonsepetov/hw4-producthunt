"""Launch checker: score a new product launch with the trained model.

Example:
    python src/predict.py --name "RecipeBox" \\
        --tagline "Notion for your recipes" \\
        --description "Save, organize and share recipes from any site in one click." \\
        --topics "productivity,food-drink" --launch "2026-12-15 00:01"

Inputs are checked before scoring. Missing required fields or an unreadable
date stop with a clear message; unusual but usable inputs (very long text,
unknown topics, mostly non-English text, a launch time in the past) produce
warnings and are still scored.
"""

import argparse
import pickle
import re
import sys

import numpy as np
import pandas as pd

import config
from features import MAX_TEXT_CHARS, launch_text, topic_list

TAGLINE_LIMIT = 60  # Product Hunt's own tagline limit


class LaunchInputError(ValueError):
    """Raised when a launch cannot be scored because an input is invalid."""


def load_model(path=config.MODELS_DIR / "final_model.pkl"):
    """Load the trained final model saved by train_evaluate.py.

    Args:
        path: Location of the pickled model bundle.

    Returns:
        Dict with the model, its name, the training hit rate and the 2024 test scores.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python src/train_evaluate.py` first.")
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _clean_text(value, field, required, warnings):
    """Validate one text field and normalize whitespace.

    Args:
        value: The raw input (any type).
        field: Field name used in messages.
        required: Whether an empty value is an error.
        warnings: List that warning messages are appended to.

    Returns:
        The cleaned string (possibly empty if not required).
    """
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise LaunchInputError(f"{field} must be text, got {type(value).__name__}.")
    value = " ".join(value.split())
    if required and not value:
        raise LaunchInputError(f"{field} is required and cannot be empty.")
    if len(value) > MAX_TEXT_CHARS:
        warnings.append(f"{field} is {len(value):,} characters; only the first {MAX_TEXT_CHARS:,} are used.")
        value = value[:MAX_TEXT_CHARS]
    return value


def _parse_launch_time(launch, warnings):
    """Turn the launch time input into a Pacific-time timestamp.

    Args:
        launch: A string like "2026-12-15 00:01", a datetime, or None for the
            next 12:01 am Pacific.
        warnings: List that warning messages are appended to.

    Returns:
        Timezone-aware pandas Timestamp in Pacific time.
    """
    now = pd.Timestamp.now(tz=config.TIMEZONE)
    if launch is None or (isinstance(launch, str) and not launch.strip()):
        return (now + pd.Timedelta(days=1)).normalize() + pd.Timedelta(minutes=1)
    try:
        stamp = pd.Timestamp(launch)
    except (ValueError, TypeError) as error:
        raise LaunchInputError(f"Could not read launch time {launch!r}; use a format like 2026-12-15 00:01.") from error
    if pd.isna(stamp):
        raise LaunchInputError(f"Could not read launch time {launch!r}.")
    stamp = stamp.tz_localize(config.TIMEZONE) if stamp.tzinfo is None else stamp.tz_convert(config.TIMEZONE)
    if stamp < now - pd.Timedelta(days=1):
        warnings.append("The launch time is in the past; the score is what the model would have predicted then.")
    return stamp


def check_launch(name, tagline, description="", topics="", launch=None, bundle=None):
    """Score one launch and explain the result.

    Args:
        name: Product name (required).
        tagline: One-line pitch (required).
        description: Longer description (optional).
        topics: Comma- or pipe-separated Product Hunt topic slugs (optional).
        launch: Planned launch time; naive times are read as Pacific time.
            Defaults to the next 12:01 am Pacific.
        bundle: Model bundle from load_model; loaded from disk if None.

    Returns:
        Dict with probability, times_base_rate, percentile, the words pushing
        the score up and down, and any warnings.
    """
    warnings = []
    name = _clean_text(name, "name", True, warnings)
    tagline = _clean_text(tagline, "tagline", True, warnings)
    description = _clean_text(description, "description", False, warnings)
    if not isinstance(topics, str):
        raise LaunchInputError("topics must be text such as 'productivity,ios'.")
    launched_at = _parse_launch_time(launch, warnings)

    if len(tagline) > TAGLINE_LIMIT:
        warnings.append(f"Tagline is {len(tagline)} characters; Product Hunt allows {TAGLINE_LIMIT}.")
    if not description:
        warnings.append("No description given; scores are usually lower without one.")
    letters = re.findall(r"[^\W\d_]", name + " " + tagline)
    if letters and np.mean([character.isascii() for character in letters]) < 0.5:
        warnings.append("Text looks mostly non-English; the model learned from English launches.")

    bundle = bundle or load_model()
    model = bundle["model"]
    known_topics = set(model.boosted_model.topics) if hasattr(model, "boosted_model") else set()
    topic_slugs = topic_list(topics.replace(" ", "-") if "," not in topics and "|" not in topics else topics)
    unknown = [topic for topic in topic_slugs if known_topics and topic not in known_topics]
    if unknown:
        warnings.append(f"Unknown topics ignored by the topic features: {', '.join(unknown)}.")

    row = pd.DataFrame([{
        "name": name, "tagline": tagline, "description": description,
        "topic_slugs": "|".join(topic_slugs), "launched_at": launched_at,
    }])
    probability = float(model.score(row)[0])
    percentile = float((bundle["test_scores"] < probability).mean() * 100)

    text_model = model.text_model if hasattr(model, "text_model") else model
    vector = text_model.vectorizer.transform(launch_text(row))
    terms = text_model.vectorizer.get_feature_names_out()
    weights = text_model.model.coef_[0][: len(terms)]
    present = vector.nonzero()[1]
    contributions = pd.Series(weights[present] * vector.toarray()[0][present], index=terms[present]).sort_values()

    return {
        "probability": probability,
        "times_base_rate": probability / bundle["base_rate"],
        "percentile": percentile,
        "launched_at": launched_at,
        "helping_words": contributions[contributions > 0].sort_values(ascending=False).head(5).index.tolist(),
        "hurting_words": contributions[contributions < 0].head(5).index.tolist(),
        "warnings": warnings,
    }


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Score a Product Hunt launch before it goes live.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--tagline", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--topics", default="", help="comma-separated topic slugs, e.g. productivity,ios")
    parser.add_argument("--launch", default=None, help="launch time in Pacific time, e.g. '2026-12-15 00:01'")
    args = parser.parse_args()
    try:
        result = check_launch(args.name, args.tagline, args.description, args.topics, args.launch)
    except (LaunchInputError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")

    for message in result["warnings"]:
        print(f"Warning: {message}")
    chance = "under 0.1%" if result["probability"] < 0.001 else f"{result['probability']:.1%}"
    print(f"\nChance of a top-5 finish: {chance} "
          f"({result['times_base_rate']:.1f}x a typical launch)")
    print(f"Scores higher than {result['percentile']:.0f}% of 2024 launches")
    print(f"Words helping:  {', '.join(result['helping_words']) or 'none'}")
    print(f"Words hurting:  {', '.join(result['hurting_words']) or 'none'}")


if __name__ == "__main__":
    main()
