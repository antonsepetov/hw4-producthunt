"""Download the Product Hunt launches dataset from Kaggle.

The data is not stored in this repository (its license is unstated and
Product Hunt's terms apply), so this script fetches it from the public
Kaggle page. No Kaggle account is needed at the time of writing.

Usage:
    python src/download_data.py          # skip if the CSV already exists
    python src/download_data.py --force  # download again
"""

import argparse
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile

import pandas as pd

from config import DATASET_PAGE, DATASET_URL, RAW_CSV, RAW_DIR, REQUIRED_COLUMNS

MAX_ATTEMPTS = 3
MIN_ZIP_BYTES = 10_000_000  # the real file is ~80 MB; anything tiny is an error page


def fetch(url, attempts=MAX_ATTEMPTS):
    """Download a URL into memory, retrying on network errors.

    Args:
        url: Address to download.
        attempts: Maximum number of tries before giving up.

    Returns:
        The response body as bytes.
    """
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "hw4-producthunt"})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"Download attempt {attempt} failed: {error}")
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)
    raise RuntimeError("unreachable")


def main():
    """Download, unzip and sanity-check the raw CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="download even if the CSV exists")
    args = parser.parse_args()

    if RAW_CSV.exists() and not args.force:
        print(f"{RAW_CSV} already exists; use --force to download again.")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATASET_URL} ...")
    try:
        payload = fetch(DATASET_URL)
    except Exception as error:  # noqa: BLE001 - report any failure the same way
        sys.exit(
            f"Could not download the dataset ({error}).\n"
            f"Download it manually from {DATASET_PAGE} and unzip "
            f"producthunt_posts.csv into {RAW_DIR}."
        )

    if len(payload) < MIN_ZIP_BYTES:
        sys.exit(
            f"Downloaded only {len(payload):,} bytes, which is not the dataset "
            f"(Kaggle may now require a login). Download it manually from {DATASET_PAGE}."
        )

    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile:
        sys.exit(f"The download is not a valid zip file. Download it manually from {DATASET_PAGE}.")

    csv_names = [name for name in archive.namelist() if name.endswith(".csv")]
    if not csv_names:
        sys.exit("The zip file contains no CSV; the dataset layout may have changed.")
    RAW_CSV.write_bytes(archive.read(csv_names[0]))

    header = pd.read_csv(RAW_CSV, nrows=5)
    missing = [column for column in REQUIRED_COLUMNS if column not in header.columns]
    if missing:
        sys.exit(f"The CSV is missing expected columns: {missing}")
    print(f"Saved {RAW_CSV} ({RAW_CSV.stat().st_size / 1e6:.0f} MB).")


if __name__ == "__main__":
    main()
