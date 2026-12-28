import logging
import math

import numpy as np
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import case, func, not_, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.deps import get_engine, get_optional_user
from app.engine import Engine
from app.models import Movie, Rating, User, WatchlistItem
from app.schemas import ML_GENRES, CountryCount, MovieDetail, Page, RecItem, SimilarResponse, Components
from app.people import credits_for, shared_people
from app.services import apply_filters, card, detail
from app.releases import WORLD_SOURCE, latest, upcoming
from app import tmdb, world

log = logging.getLogger("cinematch.movies")
router = APIRouter(prefix="/movies", tags=["movies"])

UNRATED_WEIGHT = 0.85  # a display heuristic, not tuned on ratings
MAX_PAGE = 1000  # nobody pages further; filters and search narrow the list instead
SORTS = {
    "popularity": (Movie.ml_rating_count.desc(), Movie.tmdb_popularity.desc().nulls_last(),
                   Movie.wiki_sitelinks.desc().nulls_last(), Movie.id),
    "rating": (Movie.ml_bayes_rating.desc().nulls_last(), Movie.ml_rating_count.desc(), Movie.id),
    "title": (Movie.title.asc(), Movie.id),
    "year": (Movie.year.desc().nulls_last(), Movie.release_date.desc().nulls_last(), Movie.id),
    "soonest": (Movie.release_date.asc().nulls_last(), Movie.wiki_sitelinks.desc().nulls_last(), Movie.id),
    "trending": (Movie.tmdb_popularity.desc().nulls_last(), Movie.ml_rating_count.desc(), Movie.id),
    "box_office": (Movie.box_office_usd.desc().nulls_last(), Movie.ml_rating_count.desc(), Movie.id),
    # Wikipedia language editions covering the title (used for dramas, which have no MovieLens ratings)
    "coverage": (Movie.wiki_sitelinks.desc().nulls_last(), Movie.ml_rating_count.desc(), Movie.id),
}


@router.get("", response_model=Page)
def list_movies(
    request: Request,
    q: str | None = Query(None, max_length=100),
    genre: list[str] = Query(default=[]),
    year_min: int | None = Query(None, ge=1870, le=2100),
    year_max: int | None = Query(None, ge=1870, le=2100),
    runtime_min: int | None = Query(None, ge=0, le=600),
    runtime_max: int | None = Query(None, ge=0, le=600),
    min_rating: float | None = Query(None, ge=0.5, le=5.0),
    collection: str | None = Query(None, pattern="^(popular|top_rated|trending|now_playing|upcoming|box_office|asian_drama)$"),
    kind: Literal["movie", "series"] | None = None,
    country: str | None = Query(None, pattern="^[A-Z]{2}$"),
    person: str | None = Query(None, pattern=r"^Q\d{1,12}$", description="Wikidata id of a cast/crew member"),
    release: Literal["latest", "upcoming"] | None = Query(None, description="latest: released in the last 12 months"),
    has_poster: bool = False,
    international: bool = Query(False, description="Only films whose TMDB original language is not English (needs a TMDB details sync)"),
    sort: Literal["popularity", "rating", "title", "year", "soonest", "trending", "box_office", "coverage"] = "popularity",
    page: int = Query(1, ge=1, le=MAX_PAGE),
    page_size: int = Query(24, ge=1, le=60),
    db: Session = Depends(get_db),
):
    bad = [g for g in genre if g not in ML_GENRES]
    if bad:
        raise HTTPException(422, f"unknown genres: {bad}")
    if year_min and year_max and year_min > year_max:
        raise HTTPException(422, "year_min must be <= year_max")
    engine: Engine | None = getattr(request.app.state, "engine", None)
    notes: list[str] = []
    source = "local"

    def build():
        query = apply_filters(select(Movie), text=q, genres=genre or None, genre_mode="all", year_min=year_min, year_max=year_max,
                              runtime_min=runtime_min, runtime_max=runtime_max, min_rating=min_rating, collection=collection,
                              kind=kind, country=country, person=person)
        if release == "latest":
            query = query.where(latest())
        elif release == "upcoming":
            query = query.where(upcoming())
        elif sort == "year":  # "newest" means newest films you can already watch
            query = query.where(not_(upcoming()))
        if has_poster:
            query = query.where(Movie.poster_path.is_not(None))
        if international:
            query = query.where(Movie.original_language.is_not(None), Movie.original_language != "en")
        return query

    query = build()
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    s = get_settings()
    # Live TMDB search when the local catalog has few matches (results cached + deduplicated by tmdb_id).
    if q and page == 1 and total < page_size and s.tmdb_enabled and s.tmdb_live_search:
        try:
            added = tmdb.live_search(db, tmdb.TMDBClient(s), q)
            if added:
                source = "local+tmdb"
                if engine is not None:
                    engine.attach_catalog(db)
                query = build()
                total = db.scalar(select(func.count()).select_from(query.subquery()))
        except tmdb.TMDBError as e:
            log.warning("live search failed: %s", e)
            notes.append("Live TMDB search is temporarily unavailable; showing local results.")
    if (runtime_min or runtime_max) and not db.scalar(select(func.count()).select_from(Movie).where(Movie.runtime.is_not(None))):
        notes.append("No runtime metadata yet — runtime filters need a TMDB details sync.")
    if international and not total and not db.scalar(select(func.count()).select_from(Movie).where(Movie.original_language.is_not(None))):
        notes.append("No language metadata yet — the international filter needs a TMDB details sync.")
    order = SORTS[sort]
    if q and sort == "popularity":  # exact title first, then titles that start with the text
        t = func.lower(Movie.title)
        order = (case((t == q.strip().lower(), 0), (t.startswith(q.strip().lower(), autoescape=True), 1), else_=2), *order)
    rows = db.scalars(query.order_by(*order).offset((page - 1) * page_size).limit(page_size)).all()
    return Page(
        items=[card(m, engine) for m in rows],
        page=page,
        page_size=page_size,
        total=total,
        pages=min(MAX_PAGE, max(1, math.ceil(total / page_size))),
        source=source,
        notes=notes,
    )


@router.get("/genres", response_model=list[str])
def genres():
    return ML_GENRES


@router.get("/countries", response_model=list[CountryCount])
def countries(kind: Literal["movie", "series"] = "movie", min_titles: int = Query(20, ge=1), db: Session = Depends(get_db)):
    """Countries of origin in the catalog, most titles first."""
    n = func.count()
    rows = db.execute(select(Movie.country, n).where(Movie.kind == kind, Movie.country.is_not(None))
                      .group_by(Movie.country).having(n >= min_titles).order_by(n.desc())).all()
    return [CountryCount(code=c, count=k) for c, k in rows]


@router.get("/{movie_id}", response_model=MovieDetail)
def get_movie(movie_id: int, request: Request, db: Session = Depends(get_db), user: User | None = Depends(get_optional_user)):
    m = db.get(Movie, movie_id)
    if m is None:
        raise HTTPException(404, "Movie not found")
    s = get_settings()
    if s.tmdb_enabled and m.tmdb_id and m.details_synced_at is None:
        try:  # lazily fetch details the first time a movie is opened (cached on disk)
            d = tmdb.TMDBClient(s).details(m.tmdb_id)
            if d:
                tmdb.apply_details(m, d)
                db.commit()
        except tmdb.TMDBError as e:
            log.warning("details fetch failed for %s: %s", m.tmdb_id, e)
    if m.source == WORLD_SOURCE and m.details_synced_at is None:
        world.enrich(db, m)  # summary, poster and credits, the first time a world film is opened
    user_rating, in_wl = None, False
    if user is not None:
        r = db.scalar(select(Rating).where(Rating.user_id == user.id, Rating.movie_id == m.id))
        user_rating = r.rating if r else None
        in_wl = db.scalar(select(WatchlistItem).where(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == m.id)) is not None
    return detail(m, getattr(request.app.state, "engine", None), user_rating, in_wl, credits_for(db, m.id))


@router.get("/{movie_id}/similar", response_model=SimilarResponse)
def similar(movie_id: int, k: int = Query(12, ge=1, le=50), kind: Literal["movie", "series"] | None = None,
            db: Session = Depends(get_db), engine: Engine = Depends(get_engine)):
    m = db.get(Movie, movie_id)
    if m is None:
        raise HTTPException(404, "Movie not found")
    engine.attach_catalog(db)
    row = engine.row_of_movie.get(m.id, -1)
    vector = engine.content_vector(m) if row < 0 else None
    if vector is not None and not vector.nnz:
        raise HTTPException(404, "Movie has no content features")
    rec = engine.rec
    valid = engine.movie_of_row >= 0
    # prefer movies with some MovieLens support so the list is not dominated by obscure titles
    pool = valid & ((rec.pop_count >= 1) | (engine.rec.mf_col < 0))
    if kind:
        same = set(db.scalars(select(Movie.id).where(Movie.kind == kind)))
        pool &= np.isin(engine.movie_of_row, list(same))
    # Titles from outside MovieLens (negative catalog ids) are often described by genres alone, and such short
    # vectors match many films almost perfectly. Next to a MovieLens film they must be a clearly closer match.
    weights = np.where(rec.catalog_ids < 0, UNRATED_WEIGHT, 1.0) if m.movielens_id is not None and not kind else None
    rows, sims = rec.similar(row, k=k, vector=vector, weights=weights, candidate_rows=list(map(int, (pool.nonzero()[0]))))
    mids = [int(engine.movie_of_row[r]) for r in rows]
    movies = {x.id: x for x in db.scalars(select(Movie).where(Movie.id.in_(mids)))}
    src_genres = set(m.genre_list)
    people = shared_people(db, m.id, mids)
    items = []
    for i, (mid, sim) in enumerate(zip(mids, sims)):
        mv = movies[mid]
        shared = [g for g in mv.genre_list if g in src_genres]
        why = f"Shares {', '.join(shared[:3])} with {m.title}" if shared else f"Similar themes/tags to {m.title}"
        if people.get(mid):
            why = f"{people[mid]} · {why}"
        items.append(RecItem(rank=i + 1, movie=card(mv, engine), score=round(float(sim), 5), predicted_rating=None,
                             components=Components(content=round(float(sim), 5), collaborative=None, popularity=None),
                             explanation=f"{why} (cosine similarity {sim:.2f})", fallback=False))
    return SimilarResponse(model_version=engine.version, source_movie_id=m.id, method="content-based TF-IDF cosine similarity", items=items)
