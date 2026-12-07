"""Turn the raw Product Hunt CSV into a clean, labeled table of launches.

Steps:
    1. Parse launch times (stored in UTC) and convert them to Pacific time,
       because a Product Hunt day runs midnight to midnight Pacific.
    2. Keep launches from 2021 through mid-2026 and drop duplicate rows.
    3. Label each launch: a "hit" is a top-5 finish by upvotes on its day.
    4. Assign each launch to train / validation / test / drift by date.

Usage:
    python src/prepare.py
"""

import sys

import numpy as np
import pandas as pd

import config


def load_raw(path=config.RAW_CSV):
    """Read the raw CSV and check that the needed columns exist.

    Args:
        path: Location of producthunt_posts.csv.

    Returns:
        DataFrame with one row per launch, as downloaded.
    """
    if not path.exists():
        sys.exit(f"{path} not found. Run `python src/download_data.py` first.")
    raw = pd.read_csv(path, on_bad_lines="warn")
    missing = [column for column in config.REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        sys.exit(f"The raw CSV is missing columns {missing}; the dataset may have changed.")
    return raw


def clean(raw):
    """Parse dates, restrict to the study window and tidy text fields.

    Args:
        raw: DataFrame returned by load_raw.

    Returns:
        DataFrame of launches between config.START and config.DRIFT_END, with a
        Pacific-time timestamp column `launched_at` and a `day` column.
    """
    data = raw.copy()
    launched = pd.to_datetime(data["launch_date"], utc=True, errors="coerce")
    bad_dates = int(launched.isna().sum())
    if bad_dates:
        print(f"Dropping {bad_dates} rows with unreadable launch dates.")
    data["launched_at"] = launched.dt.tz_convert(config.TIMEZONE)
    data = data.dropna(subset=["launched_at"])

    start = pd.Timestamp(config.START, tz=config.TIMEZONE)
    end = pd.Timestamp(config.DRIFT_END, tz=config.TIMEZONE)
    data = data[(data["launched_at"] >= start) & (data["launched_at"] < end)]

    # The same launch page occasionally appears twice; keep the first copy.
    if "ph_url" in data.columns:
        data = data.drop_duplicates(subset="ph_url")

    for column in ["name", "tagline", "description", "topic_slugs"]:
        data[column] = data[column].fillna("").astype(str).str.strip()
    data = data[data["name"] != ""]
    data["votes_count"] = pd.to_numeric(data["votes_count"], errors="coerce").fillna(0)
    data["day"] = data["launched_at"].dt.date
    return data.reset_index(drop=True)


def add_labels(data, top_k=config.TOP_K, min_launches=config.MIN_LAUNCHES_PER_DAY):
    """Rank launches within each day by upvotes and flag the top k.

    Ties on votes are broken by launch time (earlier launch ranks higher), so
    exactly top_k launches are hits on every day.

    Args:
        data: DataFrame returned by clean.
        top_k: Number of launches per day counted as hits.
        min_launches: Days with fewer launches than this are dropped.

    Returns:
        DataFrame with `day_rank`, `launches_that_day` and the 0/1 label `hit`.
    """
    data = data.sort_values(["day", "votes_count", "launched_at"], ascending=[True, False, True])
    data["day_rank"] = data.groupby("day").cumcount() + 1
    data["launches_that_day"] = data.groupby("day")["name"].transform("size")
    thin_days = data.loc[data["launches_that_day"] < min_launches, "day"].nunique()
    if thin_days:
        print(f"Dropping {thin_days} day(s) with fewer than {min_launches} launches.")
    data = data[data["launches_that_day"] >= min_launches].copy()
    data["hit"] = (data["day_rank"] <= top_k).astype(int)
    return data


def add_split(data):
    """Assign each launch to a time period used for training or evaluation.

    Args:
        data: DataFrame with a `launched_at` column.

    Returns:
        DataFrame with a `split` column: train, valid, test or drift.
    """
    cuts = [pd.Timestamp(value, tz=config.TIMEZONE)
            for value in (config.TRAIN_END, config.VALID_END, config.TEST_END)]
    data["split"] = np.select(
        [data["launched_at"] < cuts[0], data["launched_at"] < cuts[1], data["launched_at"] < cuts[2]],
        ["train", "valid", "test"],
        default="drift",
    )
    return data


def main():
    """Build data/processed/launches.pkl and print a summary."""
    data = add_split(add_labels(clean(load_raw())))
    keep = [
        "name", "tagline", "description", "topic_slugs", "launched_at", "day",
        "votes_count", "featured_at", "day_rank", "launches_that_day", "hit", "split", "ph_url",
    ]
    data = data[[column for column in keep if column in data.columns]].reset_index(drop=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data.to_pickle(config.LAUNCHES_PKL)

    summary = data.groupby("split").agg(
        launches=("hit", "size"), days=("day", "nunique"), hit_rate=("hit", "mean"),
        first=("day", "min"), last=("day", "max"),
    ).reindex(["train", "valid", "test", "drift"])
    print(summary.to_string())
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.OUTPUTS_DIR / "data_summary.csv")
    print(f"Saved {config.LAUNCHES_PKL}")


if __name__ == "__main__":
    main()
