"""Step 2 — validate, clean and split the MovieLens data.

What this does (beginner summary):
1. Checks every file has the expected columns and valid values.
2. Cleans movie titles ("Matrix, The (1999)" -> "The Matrix", year 1999).
3. Removes duplicate (user, movie) ratings, keeping the LATEST one.
4. Splits ratings by time: the oldest 80 % train, next 10 % validation,
   newest 10 % test. Using time (not random shuffling) mimics reality: the
   model only learns from the past and is judged on the future.
5. Writes processed files + a split report with real counts and cutoffs.

Run:  python -m ml.preprocess
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ml.config import (
    DATASET_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    RATING_MAX,
    RATING_MIN,
    PipelineConfig,
    ensure_dirs,
)

EXPECTED_COLUMNS = {
    "movies": ["movieId", "title", "genres"],
    "ratings": ["userId", "movieId", "rating", "timestamp"],
    "tags": ["userId", "movieId", "tag", "timestamp"],
    "links": ["movieId", "imdbId", "tmdbId"],
}

NO_GENRE = "(no genres listed)"
YEAR_RE = re.compile(r"\s*\((\d{4})(?:\s*[-–]\s*(\d{4})?)?\)\s*$")
ARTICLES = ("The", "A", "An", "Les", "La", "Le", "L'", "Il", "El", "Die", "Der", "Das", "Los", "Las", "Det", "Den")
ARTICLE_RE = re.compile(r"^(?P<body>.+?),\s(?P<art>" + "|".join(re.escape(a) for a in ARTICLES) + r")$")


class DataValidationError(ValueError):
    pass


# ---------------------------------------------------------------- loading


def load_raw(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATASET_DIR / f"{name}.csv")
    expected = EXPECTED_COLUMNS[name]
    if list(df.columns) != expected:
        raise DataValidationError(f"{name}.csv columns {list(df.columns)} != expected {expected}")
    return df


# ---------------------------------------------------------------- titles


def _move_article(text: str) -> str:
    """'Matrix, The' -> 'The Matrix'.  'Amelie, L'' style handled too."""
    m = ARTICLE_RE.match(text.strip())
    if not m:
        return text.strip()
    art = m.group("art")
    sep = "" if art.endswith("'") else " "
    return f"{art}{sep}{m.group('body')}"


def parse_title(raw: str) -> tuple[str, str | None, int | None]:
    """Return (display_title, alternate_title, year) from a MovieLens title.

    Year is taken ONLY from a trailing "(YYYY)" or "(YYYY-YYYY)" group, so titles
    such as "2001: A Space Odyssey (1968)" keep 1968 and "1984 (1984)" works.
    """
    raw = raw.strip()
    year = None
    m = YEAR_RE.search(raw)
    if m:
        year = int(m.group(1))
        raw = raw[: m.start()].strip()

    alt = None
    # trailing alternate title: "Spirited Away (Sen to Chihiro no kamikakushi)"
    alt_m = re.search(r"\s\(([^()]+)\)$", raw)
    if alt_m and alt_m.start() > 0:
        alt = alt_m.group(1).strip()
        if alt.lower().startswith("a.k.a. "):
            alt = alt[7:]
        raw = raw[: alt_m.start()].strip()
        alt = _move_article(alt)
    return _move_article(raw), alt, year


# ---------------------------------------------------------------- validation


def validate_ratings(ratings: pd.DataFrame) -> dict:
    report: dict = {"rows_in": int(len(ratings))}
    report["missing_values"] = int(ratings.isna().sum().sum())
    ratings = ratings.dropna()

    valid_scale = ratings["rating"].between(RATING_MIN, RATING_MAX) & (
        (ratings["rating"] * 2) == np.round(ratings["rating"] * 2)
    )
    report["invalid_rating_values"] = int((~valid_scale).sum())
    ratings = ratings[valid_scale]

    bad_ts = ratings["timestamp"] <= 0
    report["invalid_timestamps"] = int(bad_ts.sum())
    ratings = ratings[~bad_ts]

    # Documented rule: if a user rated the same movie twice, keep the most recent rating
    # (highest timestamp; ties broken by keeping the last row in file order).
    dup_mask = ratings.duplicated(["userId", "movieId"], keep=False)
    report["duplicate_user_movie_rows"] = int(dup_mask.sum())
    ratings = (
        ratings.reset_index()
        .sort_values(["userId", "movieId", "timestamp", "index"])
        .drop_duplicates(["userId", "movieId"], keep="last")
        .drop(columns="index")
    )
    report["rows_out"] = int(len(ratings))
    return report, ratings.reset_index(drop=True)


def build_movies(movies: pd.DataFrame, links: pd.DataFrame, ratings: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict = {}
    if movies["movieId"].duplicated().any():
        raise DataValidationError("duplicate movieId in movies.csv")
    df = movies.merge(links, on="movieId", how="left", validate="one_to_one")  # join by ID, never by title

    parsed = df["title"].map(parse_title)
    df["clean_title"] = parsed.map(lambda t: t[0])
    df["alt_title"] = parsed.map(lambda t: t[1])
    df["year"] = parsed.map(lambda t: t[2]).astype("Int64")
    df["genres"] = df["genres"].replace(NO_GENRE, "")
    report["movies_without_year"] = int(df["year"].isna().sum())
    report["movies_without_genres"] = int((df["genres"] == "").sum())
    report["movies_without_tmdb_id"] = int(df["tmdbId"].isna().sum())

    # tmdbId must be unique in the app database. If two MovieLens ids point to the same
    # TMDB id, keep it on the movie with more ratings and null it on the other.
    counts = ratings.groupby("movieId").size()
    df["n_ratings_all"] = df["movieId"].map(counts).fillna(0).astype(int)
    dup = df["tmdbId"].notna() & df["tmdbId"].duplicated(keep=False)
    report["duplicate_tmdb_ids"] = df.loc[dup, ["movieId", "title", "tmdbId"]].to_dict("records")
    keep_idx = df[dup].sort_values(["tmdbId", "n_ratings_all", "movieId"], ascending=[True, False, True]).drop_duplicates("tmdbId").index
    df.loc[dup & ~df.index.isin(keep_idx), "tmdbId"] = np.nan
    df["tmdbId"] = df["tmdbId"].astype("Int64")
    df = df.drop(columns="n_ratings_all")
    return df[["movieId", "title", "clean_title", "alt_title", "year", "genres", "imdbId", "tmdbId"]], report


# ---------------------------------------------------------------- split


def chronological_split(ratings: pd.DataFrame, train_frac: float, val_frac: float) -> tuple[pd.DataFrame, dict]:
    """Global time cutoffs. A rating is train if ts < t1, val if t1 <= ts < t2, else test.

    Cutoffs are timestamp quantiles; because many ratings share a timestamp the actual
    fractions can differ slightly from the 80/10/10 target, so actual counts are recorded.
    """
    ts = ratings["timestamp"].to_numpy()
    t1 = int(np.quantile(ts, train_frac, method="higher"))
    t2 = int(np.quantile(ts, train_frac + val_frac, method="higher"))
    split = np.where(ts < t1, "train", np.where(ts < t2, "val", "test"))
    out = ratings.copy()
    out["split"] = split

    def iso(t: int) -> str:
        return datetime.fromtimestamp(t, tz=timezone.utc).isoformat()

    info = {
        "method": "global chronological cutoffs (timestamp quantiles)",
        "target_fractions": {"train": train_frac, "val": val_frac, "test": round(1 - train_frac - val_frac, 4)},
        "train_cutoff_ts": t1,
        "val_cutoff_ts": t2,
        "train_cutoff_utc": iso(t1),
        "val_cutoff_utc": iso(t2),
    }
    total = len(out)
    train_users = set(out.loc[out.split == "train", "userId"])
    train_items = set(out.loc[out.split == "train", "movieId"])
    trainval_users = set(out.loc[out.split != "test", "userId"])
    for name in ("train", "val", "test"):
        part = out[out.split == name]
        entry = {
            "ratings": int(len(part)),
            "fraction": round(len(part) / total, 4),
            "users": int(part["userId"].nunique()),
            "movies": int(part["movieId"].nunique()),
            "first_utc": iso(int(part["timestamp"].min())),
            "last_utc": iso(int(part["timestamp"].max())),
        }
        if name != "train":
            users = set(part["userId"])
            items = set(part["movieId"])
            known_users = train_users if name == "val" else trainval_users
            entry["cold_start_users"] = len(users - known_users)
            entry["warm_users"] = len(users & known_users)
            entry["cold_start_items_not_in_train"] = len(items - train_items)
            entry["ratings_on_cold_items"] = int((~part["movieId"].isin(train_items)).sum())
        info[name] = entry
    return out, info


# ---------------------------------------------------------------- main


def preprocess(cfg: PipelineConfig | None = None) -> dict:
    cfg = cfg or PipelineConfig()
    ensure_dirs()
    movies_raw = load_raw("movies")
    ratings_raw = load_raw("ratings")
    tags_raw = load_raw("tags")
    links_raw = load_raw("links")

    rating_report, ratings = validate_ratings(ratings_raw)
    unknown_movie = ~ratings["movieId"].isin(movies_raw["movieId"])
    rating_report["ratings_with_unknown_movie"] = int(unknown_movie.sum())
    ratings = ratings[~unknown_movie]

    movies, movie_report = build_movies(movies_raw, links_raw, ratings)
    ratings, split_info = chronological_split(ratings, cfg.split.train_frac, cfg.split.val_frac)

    tags = tags_raw.dropna(subset=["tag"]).copy()
    tags["tag"] = tags["tag"].astype(str).str.strip().str.lower()
    tags = tags[tags["tag"] != ""]
    # Tags are only usable as features if they were written BEFORE the training cutoff.
    tags["train_eligible"] = tags["timestamp"] < split_info["train_cutoff_ts"]

    ratings.to_csv(PROCESSED_DIR / "ratings_split.csv", index=False)
    movies.to_csv(PROCESSED_DIR / "movies.csv", index=False)
    tags.to_csv(PROCESSED_DIR / "tags.csv", index=False)

    manifest = json.loads((RAW_DIR / "dataset_manifest.json").read_text())
    report = {
        "dataset_sha256": manifest["sha256"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ratings_validation": rating_report,
        "movies": {"rows": int(len(movies)), **movie_report},
        "tags": {
            "rows": int(len(tags)),
            "train_eligible_rows": int(tags["train_eligible"].sum()),
        },
        "split": split_info,
        "sparsity": {
            "users": int(ratings["userId"].nunique()),
            "movies_rated": int(ratings["movieId"].nunique()),
            "density": float(len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique())),
        },
    }
    (PROCESSED_DIR / "preprocess_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("ratings_validation", "split", "sparsity")}, indent=2, default=str))
    return report


if __name__ == "__main__":
    preprocess()
