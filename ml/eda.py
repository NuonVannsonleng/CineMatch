"""Exploratory data analysis: saves real charts to reports/figures/ and a summary JSON.

Run:  python -m ml.eda
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ml.config import FIGURES_DIR, METRICS_DIR, PROCESSED_DIR, ensure_dirs

NAVY = "#101827"
RED = "#E44756"
TEAL = "#087E83"
GRAY = "#9CA3AF"


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
        }
    )


def run() -> dict:
    ensure_dirs()
    _style()
    ratings = pd.read_csv(PROCESSED_DIR / "ratings_split.csv")
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
    summary: dict = {}

    # 1. rating distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = ratings["rating"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color=RED)
    ax.set(title="Rating distribution (all 100,836 ratings)", xlabel="Rating (stars)", ylabel="Number of ratings")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rating_distribution.png", dpi=140)
    plt.close(fig)
    summary["rating_counts"] = {str(k): int(v) for k, v in counts.items()}
    summary["rating_mean"] = float(ratings["rating"].mean())

    # 2. most-rated genres
    g = ratings.merge(movies[["movieId", "genres"]], on="movieId")
    g = g.assign(genre=g["genres"].fillna("").str.split("|")).explode("genre")
    g = g[g["genre"] != ""]
    gc = g["genre"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(gc.index[::-1], gc.values[::-1], color=TEAL)
    ax.set(title="Ratings per genre (a movie counts once per genre)", xlabel="Number of ratings")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ratings_per_genre.png", dpi=140)
    plt.close(fig)
    summary["ratings_per_genre"] = {k: int(v) for k, v in gc.items()}

    # 3. ratings per user / per movie (long tail)
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(per_user, bins=np.logspace(np.log10(per_user.min()), np.log10(per_user.max()), 30), color=RED)
    axes[0].set(xscale="log", title="Ratings per user", xlabel="Ratings (log scale)", ylabel="Users")
    axes[1].hist(per_movie, bins=np.logspace(0, np.log10(per_movie.max()), 30), color=TEAL)
    axes[1].set(xscale="log", yscale="log", title="Ratings per movie", xlabel="Ratings (log scale)", ylabel="Movies (log)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ratings_per_user_movie.png", dpi=140)
    plt.close(fig)
    summary["ratings_per_user"] = {"min": int(per_user.min()), "median": float(per_user.median()), "max": int(per_user.max())}
    summary["ratings_per_movie"] = {
        "min": int(per_movie.min()),
        "median": float(per_movie.median()),
        "max": int(per_movie.max()),
        "movies_with_1_rating": int((per_movie == 1).sum()),
    }

    # 4. activity over time, coloured by split
    ratings["date"] = pd.to_datetime(ratings["timestamp"], unit="s")
    monthly = ratings.groupby([ratings["date"].dt.to_period("Q"), "split"]).size().unstack(fill_value=0)
    monthly = monthly.reindex(columns=["train", "val", "test"], fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = monthly.index.to_timestamp()
    bottom = np.zeros(len(monthly))
    for col, color in (("train", NAVY), ("val", TEAL), ("test", RED)):
        ax.bar(x, monthly[col].values, width=80, bottom=bottom, color=color, label=col)
        bottom += monthly[col].values
    ax.set(title="Rating activity per quarter, coloured by chronological split", ylabel="Ratings")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "activity_over_time.png", dpi=140)
    plt.close(fig)

    # 5. user-item matrix sparsity
    users = {u: i for i, u in enumerate(per_user.sort_values(ascending=False).index)}
    items = {m: i for i, m in enumerate(per_movie.sort_values(ascending=False).index)}
    mat = sp.coo_matrix(
        (np.ones(len(ratings)), (ratings["userId"].map(users), ratings["movieId"].map(items))),
        shape=(len(users), len(items)),
    )
    density = mat.nnz / (mat.shape[0] * mat.shape[1])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(mat.col, mat.row, s=0.05, color=NAVY, alpha=0.6, rasterized=True)
    ax.set(
        title=f"User–item matrix: {mat.shape[0]} users × {mat.shape[1]} movies, {mat.nnz:,} ratings "
        f"(density {density:.2%}, sparsity {1 - density:.2%})",
        xlabel="Movies (sorted by popularity)",
        ylabel="Users (sorted by activity)",
    )
    ax.invert_yaxis()
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sparsity.png", dpi=140)
    plt.close(fig)
    summary["matrix"] = {"users": mat.shape[0], "movies": mat.shape[1], "nnz": int(mat.nnz), "density": density, "sparsity": 1 - density}

    # 6. split proportions (observed)
    sc = ratings["split"].value_counts().reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(sc.index, sc.values, color=[NAVY, TEAL, RED])
    for i, v in enumerate(sc.values):
        ax.text(i, v, f"{v:,}\n({v / sc.sum():.1%})", ha="center", va="bottom", fontsize=9)
    ax.set(title="Observed chronological split", ylabel="Ratings", ylim=(0, sc.max() * 1.25))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "split_counts.png", dpi=140)
    plt.close(fig)
    summary["split_counts"] = {k: int(v) for k, v in sc.items()}

    (METRICS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved EDA figures to {FIGURES_DIR}")
    return summary


if __name__ == "__main__":
    run()
