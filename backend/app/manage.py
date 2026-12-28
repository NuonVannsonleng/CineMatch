"""Management commands.

    python -m app.manage init            # migrate + seed catalog from MovieLens + model stats
    python -m app.manage migrate         # alembic upgrade head
    python -m app.manage seed            # (re)seed / update the movie catalog
    python -m app.manage sync-tmdb [--pages 5] [--details 1000]
    python -m app.manage sync-wiki [--recent 150]   # posters/summaries/languages from Wikipedia + Wikidata (no key)
    python -m app.manage fill-posters             # recover missing posters via quad/drama rules, TMDB-ID & non-EN wiki
    python -m app.manage sync-world [--refresh]   # world films + new and upcoming releases (never Thailand)
    python -m app.manage sync-dramas     # Asian TV dramas (K/C/J/TW/HK/...; never Thailand) + their cast & crew
    python -m app.manage sync-credits    # cast & crew: credits.csv for MovieLens titles, Wikidata for the rest
    python -m app.manage stats

Run from the backend/ folder (or with --app-dir semantics: PYTHONPATH=backend).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from alembic import command
from alembic.config import Config
from sqlalchemy import func, select

from app.config import ROOT, get_settings
from app.db import SessionLocal
from app.models import Credit, Movie

BACKEND = Path(__file__).resolve().parents[1]
DISPLAY_PRIOR_VOTES = 10.0


def migrate(url: str | None = None) -> None:
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url or get_settings().database_url)
    command.upgrade(cfg, "head")
    print("database migrated to head")


def seed(session_factory=SessionLocal, processed_dir: Path | None = None, artifacts_dir: Path | None = None) -> dict:
    """Upsert all MovieLens movies (merge by movielens_id / tmdb_id, never by title) and copy
    popularity statistics from the served model artifacts (its training window)."""
    processed_dir = processed_dir or ROOT / "data" / "processed"
    artifacts_dir = artifacts_dir or get_settings().artifacts_dir
    path = processed_dir / "movies.csv"
    if not path.exists():
        sys.exit("data/processed/movies.csv missing. Run: python -m ml.download && python -m ml.preprocess")
    df = pd.read_csv(path, dtype={"tmdbId": "Int64", "year": "Int64", "imdbId": "string"})
    stats = {}
    pop_path = artifacts_dir / "popularity.npz"
    if pop_path.exists():
        z = np.load(pop_path)
        # Display rating: Bayesian mean with a LIGHT prior (DISPLAY_PRIOR_VOTES). The popularity
        # ranker itself uses the much stronger validated prior stored in the artifacts.
        v, m, C = z["counts"].astype(float), DISPLAY_PRIOR_VOTES, float(z["global_mean"])
        bayes = v / (v + m) * z["means"] + m / (v + m) * C
        stats = {int(i): (int(c), float(mu), float(b)) for i, c, mu, b in zip(z["item_ids"], z["counts"], z["means"], bayes)}
    else:
        print("WARNING: artifacts/popularity.npz missing — community ratings left empty. Train the model first.")
    created = updated = 0
    with session_factory() as db:
        existing = {m.movielens_id: m for m in db.scalars(select(Movie).where(Movie.movielens_id.is_not(None)))}
        by_tmdb = {m.tmdb_id: m for m in db.scalars(select(Movie).where(Movie.tmdb_id.is_not(None), Movie.movielens_id.is_(None)))}
        for row in df.itertuples(index=False):
            ml_id = int(row.movieId)
            tmdb_id = None if pd.isna(row.tmdbId) else int(row.tmdbId)
            movie = existing.get(ml_id)
            if movie is None and tmdb_id is not None and tmdb_id in by_tmdb:
                movie = by_tmdb.pop(tmdb_id)  # a TMDB-only entry that is actually this MovieLens movie
            if movie is None:
                movie = Movie(movielens_id=ml_id, source="movielens", collections="")
                db.add(movie)
                created += 1
            else:
                updated += 1
            movie.movielens_id = ml_id
            movie.source = "movielens"
            movie.tmdb_id = tmdb_id if tmdb_id is not None else movie.tmdb_id
            movie.imdb_id = None if pd.isna(row.imdbId) else str(row.imdbId)
            movie.title = row.clean_title
            movie.alt_title = None if pd.isna(row.alt_title) else row.alt_title
            movie.genres = "" if pd.isna(row.genres) else row.genres
            movie.year = None if pd.isna(row.year) else int(row.year)
            c, mu, b = stats.get(ml_id, (0, None, None))
            movie.ml_rating_count, movie.ml_rating_mean, movie.ml_bayes_rating = c, mu, b
        db.commit()
        total = db.scalar(select(func.count()).select_from(Movie))
        from app.people import load_credits_csv

        credits = load_credits_csv(db, processed_dir / "credits.csv")
    result = {"created": created, "updated": updated, "catalog_total": total, "credits": credits}
    print(json.dumps(result))
    return result


def sync_tmdb(pages: int, details: int) -> None:
    from app import tmdb

    s = get_settings()
    if not s.tmdb_enabled:
        sys.exit(
            "TMDB_API_TOKEN is not set.\n"
            "1. Create a free account at https://www.themoviedb.org/ and request an API key (Settings > API).\n"
            "2. Put the 'API Read Access Token' in the project .env as TMDB_API_TOKEN=...\n"
            "3. Re-run: python -m app.manage sync-tmdb"
        )
    client = tmdb.TMDBClient(s)
    with SessionLocal() as db:
        print("collections:", tmdb.sync_collections(db, client, pages=pages))
        print("details synced:", tmdb.sync_details(db, client, limit=details))


def sync_wiki(recent: int, limit: int | None) -> None:
    import logging

    from app import wiki

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with SessionLocal() as db:
        print(json.dumps(wiki.sync(db, recent=recent, limit=limit), indent=2))


def fill_posters() -> None:
    import logging

    from app import wiki

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with SessionLocal() as db:
        print(json.dumps(wiki.fill_missing_posters(db), indent=2))


def sync_dramas() -> None:
    import logging

    from app.dramas import sync_dramas as run

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with SessionLocal() as db:
        print(json.dumps(run(db), indent=2))


def sync_world(refresh: bool, step: str) -> None:
    import logging

    from app import world

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    fetcher = world.Fetcher()
    if step in ("all", "download"):
        world.download(fetcher, refresh=refresh)
    if step in ("all", "import"):
        with SessionLocal() as db:
            print(json.dumps(world.import_world(db, fetcher), indent=2))


def sync_credits() -> None:
    from app.people import fetch_missing_credits, load_credits_csv

    with SessionLocal() as db:
        print("MovieLens titles:", load_credits_csv(db, ROOT / "data" / "processed" / "credits.csv"))
        print("other titles (Wikidata):", fetch_missing_credits(db))


def stats() -> None:
    with SessionLocal() as db:
        q = lambda cond=None: db.scalar(select(func.count()).select_from(Movie).where(cond) if cond is not None else select(func.count()).select_from(Movie))
        print(json.dumps({
            "movies": q(),
            "with_tmdb_id": q(Movie.tmdb_id.is_not(None)),
            "with_poster": q(Movie.poster_path.is_not(None)),
            "with_runtime": q(Movie.runtime.is_not(None)),
            "tmdb_only": q(Movie.source == "tmdb"),
            "wikidata_only": q(Movie.source == "wikidata"),
            "wikipedia_posters": q(Movie.poster_source == "wikipedia"),
            "with_language": q(Movie.original_language.is_not(None)),
            "series": q(Movie.kind == "series"),
            "credits": db.scalar(select(func.count()).select_from(Credit)),
            "people": db.scalar(select(func.count(func.distinct(Credit.person_id)))),
        }, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description="CineMatch management")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("migrate")
    sub.add_parser("seed")
    sub.add_parser("stats")
    sub.add_parser("sync-dramas")
    sub.add_parser("sync-credits")
    sub.add_parser("fill-posters")
    wo = sub.add_parser("sync-world")
    wo.add_argument("--refresh", action="store_true", help="re-read the new/upcoming film lists and their details")
    wo.add_argument("--step", choices=["all", "download", "import"], default="all")
    sp = sub.add_parser("sync-tmdb")
    sp.add_argument("--pages", type=int, default=5)
    sp.add_argument("--details", type=int, default=1000)
    sw = sub.add_parser("sync-wiki")
    sw.add_argument("--recent", type=int, default=150, help="recent box-office films to add (0 = none)")
    sw.add_argument("--limit", type=int, default=None, help="only enrich the N most-rated movies (testing)")
    a = ap.parse_args(argv)
    if a.cmd in ("init", "migrate"):
        migrate()
    if a.cmd in ("init", "seed"):
        seed()
    if a.cmd == "sync-tmdb":
        sync_tmdb(a.pages, a.details)
    if a.cmd == "sync-wiki":
        sync_wiki(a.recent, a.limit)
    if a.cmd == "fill-posters":
        fill_posters()
    if a.cmd == "sync-world":
        sync_world(a.refresh, a.step)
    if a.cmd == "sync-dramas":
        sync_dramas()
    if a.cmd == "sync-credits":
        sync_credits()
    if a.cmd == "stats":
        stats()


if __name__ == "__main__":
    main()
