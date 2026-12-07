"""Tests for labeling, leakage protection and input error handling."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config  # noqa: E402
from features import structured_features, topic_list  # noqa: E402
from prepare import add_labels, clean  # noqa: E402


def make_raw(n_days=2, per_day=25):
    """Build a small fake raw table with known vote counts.

    Args:
        n_days: Number of launch days.
        per_day: Launches per day.

    Returns:
        DataFrame shaped like the raw CSV.
    """
    rows = []
    for day in range(n_days):
        for i in range(per_day):
            rows.append({
                "name": f"P{day}-{i}", "tagline": "tag", "description": "desc",
                "votes_count": i, "topic_slugs": "productivity|ios",
                "launch_date": f"2023-03-0{day + 1}T09:00:{i:02d}",  # 09:00 UTC = 01:00 Pacific
                "ph_url": f"url{day}-{i}", "featured_at": None,
            })
    return pd.DataFrame(rows)


def test_exactly_top_k_hits_per_day():
    """Each day has exactly TOP_K hits and they are the most-voted launches."""
    data = add_labels(clean(make_raw()))
    assert (data.groupby("day")["hit"].sum() == config.TOP_K).all()
    assert set(data.loc[data["hit"] == 1, "votes_count"]) == set(range(25 - config.TOP_K, 25))


def test_thin_days_dropped():
    """Days with fewer launches than the minimum are removed."""
    data = add_labels(clean(make_raw(per_day=config.MIN_LAUNCHES_PER_DAY - 1)))
    assert data.empty


def test_utc_converted_to_pacific():
    """Launch times stored in UTC become Pacific time."""
    data = clean(make_raw(n_days=1, per_day=1))
    assert data["launched_at"].iloc[0].hour == 1


def test_features_never_use_leaky_columns():
    """Changing post-launch columns does not change any feature."""
    data = clean(make_raw(n_days=1))
    before = structured_features(data)
    data["votes_count"], data["featured_at"] = 9999, "2023-03-01"
    pd.testing.assert_frame_equal(before, structured_features(data))


def test_topic_list_handles_blanks_and_separators():
    """Topic parsing copes with empty strings and both separators."""
    assert topic_list("") == []
    assert topic_list("A|b, c") == ["a", "b", "c"]


model_path = config.MODELS_DIR / "final_model.pkl"
needs_model = pytest.mark.skipif(not model_path.exists(), reason="run src/train_evaluate.py first")


@needs_model
def test_missing_tagline_is_rejected():
    """An empty tagline raises a clear input error."""
    from predict import LaunchInputError, check_launch
    with pytest.raises(LaunchInputError):
        check_launch("Name", "   ")


@needs_model
def test_bad_date_is_rejected():
    """An unreadable launch time raises a clear input error."""
    from predict import LaunchInputError, check_launch
    with pytest.raises(LaunchInputError):
        check_launch("Name", "A tagline", launch="next tuesday-ish")


@needs_model
def test_unusual_inputs_warn_but_still_score():
    """Long text, unknown topics and non-English text give warnings, not errors."""
    from predict import check_launch
    result = check_launch("Имя", "Очень хороший продукт для команд", "x" * 6000, "not-a-real-topic")
    assert 0 <= result["probability"] <= 1
    assert len(result["warnings"]) >= 3
