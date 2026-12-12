"""Step 1 — download MovieLens latest-small from GroupLens.

* Keeps the original zip and every original file (including README.txt).
* Records SHA-256 checksum, download date, exact row counts and usage terms
  in data/raw/dataset_manifest.json.

Run:  python -m ml.download            (skips if already downloaded)
      python -m ml.download --force    (re-download)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone

import pandas as pd
import requests

from ml.config import DATASET_DIR, DATASET_NAME, DATASET_URL, RAW_DIR, ensure_dirs

ZIP_PATH = RAW_DIR / f"{DATASET_NAME}.zip"
MANIFEST_PATH = RAW_DIR / "dataset_manifest.json"

USAGE_TERMS = (
    "MovieLens data is provided by GroupLens Research (University of Minnesota). It may be "
    "redistributed (including transformations) only under the same license conditions, and may "
    "not be used for commercial or revenue-bearing purposes without permission from GroupLens. "
    "Publications must cite: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens "
    "Datasets: History and Context. ACM TiiS 5, 4: 19:1-19:19. Full terms: README.txt."
)


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> dict:
    ensure_dirs()
    if ZIP_PATH.exists() and DATASET_DIR.exists() and MANIFEST_PATH.exists() and not force:
        manifest = json.loads(MANIFEST_PATH.read_text())
        if sha256_of(ZIP_PATH) == manifest["sha256"]:
            print(f"Dataset already present and checksum verified: {manifest['sha256']}")
            return manifest
        print("Checksum mismatch — re-downloading.")

    print(f"Downloading {DATASET_URL} ...")
    with requests.get(DATASET_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)

    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(RAW_DIR)

    counts = {}
    for name in ("movies", "ratings", "tags", "links"):
        df = pd.read_csv(DATASET_DIR / f"{name}.csv")
        counts[name] = int(len(df))
        if name == "ratings":
            counts["unique_users"] = int(df["userId"].nunique())
            counts["unique_rated_movies"] = int(df["movieId"].nunique())

    manifest = {
        "dataset": DATASET_NAME,
        "source_url": DATASET_URL,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256_of(ZIP_PATH),
        "zip_bytes": ZIP_PATH.stat().st_size,
        "files": sorted(p.name for p in DATASET_DIR.iterdir()),
        "row_counts": counts,
        "usage_terms": USAGE_TERMS,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    download(force=ap.parse_args().force)
