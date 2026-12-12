"""Load processed data and build ID mappings fitted on TRAINING data only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.config import PROCESSED_DIR


@dataclass
class Dataset:
    movies: pd.DataFrame  # full catalog (all MovieLens movies)
    ratings: pd.DataFrame  # all ratings with a "split" column
    tags: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    user_ids: np.ndarray  # training users (MF row order)
    item_ids: np.ndarray  # training catalog movies (MF column order)
    user_index: dict[int, int]
    item_index: dict[int, int]


def load_dataset() -> Dataset:
    ratings = pd.read_csv(PROCESSED_DIR / "ratings_split.csv")
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv", dtype={"tmdbId": "Int64", "year": "Int64"})
    tags = pd.read_csv(PROCESSED_DIR / "tags.csv")
    train = ratings[ratings["split"] == "train"].reset_index(drop=True)
    val = ratings[ratings["split"] == "val"].reset_index(drop=True)
    test = ratings[ratings["split"] == "test"].reset_index(drop=True)
    # Mappings use ONLY training data, sorted for determinism.
    user_ids = np.sort(train["userId"].unique())
    item_ids = np.sort(train["movieId"].unique())
    return Dataset(
        movies=movies,
        ratings=ratings,
        tags=tags,
        train=train,
        val=val,
        test=test,
        user_ids=user_ids,
        item_ids=item_ids,
        user_index={int(u): i for i, u in enumerate(user_ids)},
        item_index={int(m): i for i, m in enumerate(item_ids)},
    )
