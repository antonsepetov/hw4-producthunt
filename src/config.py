"""Shared paths and settings for the Product Hunt launch project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "docs" / "figures"
MODELS_DIR = ROOT / "outputs" / "models"

DATASET_REF = "mathisco01/product-hunt-launches"
DATASET_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_REF}"
DATASET_PAGE = f"https://www.kaggle.com/datasets/{DATASET_REF}"
RAW_CSV = RAW_DIR / "producthunt_posts.csv"
LAUNCHES_PKL = PROCESSED_DIR / "launches.pkl"

# Columns the raw file must contain for the pipeline to work.
REQUIRED_COLUMNS = [
    "name", "tagline", "description", "votes_count", "launch_date", "topic_slugs",
]

# Columns that are only known after a launch (or that define the label).
# They are never used as model inputs.
LEAKY_COLUMNS = [
    "votes_count", "comments_count", "reviews_count", "reviews_rating", "featured_at",
]

# Product Hunt days run on Pacific time.
TIMEZONE = "US/Pacific"

# Study window and time-based split.
START = "2021-01-01"
TRAIN_END = "2023-07-01"   # train: 2021-01-01 .. 2023-06-30
VALID_END = "2024-01-01"   # validation: 2023-07-01 .. 2023-12-31
TEST_END = "2025-01-01"    # test: 2024-01-01 .. 2024-12-31
DRIFT_END = "2026-07-01"   # 2025 and 2026 are kept only for a drift check

TOP_K = 5                  # a "hit" is a top-5 finish on its launch day
MIN_LAUNCHES_PER_DAY = 20  # skip days too thin to have a meaningful top 5
RANDOM_STATE = 42
