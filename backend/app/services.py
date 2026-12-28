"""Business logic shared by the routers: serialisation, filtering and ranking."""
from __future__ import annotations

from urllib.parse import quote

import numpy as np
from sqlalchemy import Select, and_, or_, select, union_all
from sqlalchemy.orm import Session

from app.config import get_settings
from app.engine import MOODS, Engine
from app.models import Credit, Movie, Preference, Rating, User
from app.schemas import Components, MovieCard, MovieDetail, RecItem, RecResponse
from app.people import person_groups, person_titles
from app.releases import is_upcoming, rankable
from app.tmdb import IMAGE_BASE_DEFAULT

IMAGE_BASE = IMAGE_BASE_DEFAULT


def poster_url(path: str | None, size: str = "w342") -> str | None:
    """TMDB stores relative paths; other providers (Wikipedia) store absolute https URLs."""
    if not path:
        return None
    return path if path.startswith("https://") else f"{IMAGE_BASE}{size}{path}"


def card(m: Movie, engine: Engine | None) -> MovieCard:
    return MovieCard(
        id=m.id,
        title=m.title,
        year=m.year,
        genres=m.genre_list,
        poster_url=poster_url(m.poster_path),
        backdrop_url=poster_url(m.backdrop_path, "w1280"),
        poster_source=m.poster_source if m.poster_path else None,
        movielens_id=m.movielens_id,
        tmdb_id=m.tmdb_id,
        community_rating=round(m.ml_bayes_rating, 2) if m.ml_bayes_rating is not None else None,
        community_rating_count=m.ml_rating_count or 0,
        tmdb_vote_average=m.tmdb_vote_average,
        runtime=m.runtime,
        in_model=bool(engine and engine.rec is not None and engine.in_model(m.id)),
        kind=m.kind or "movie",
        country=m.country,
        episodes=m.episodes,
        release_date=m.release_date,
        upcoming=is_upcoming(m),
    )


def detail(m: Movie, engine: Engine | None, user_rating: float | None, in_watchlist: bool,
           credits: list[dict] | None = None) -> MovieDetail:
    base = card(m, engine).model_dump()
    return MovieDetail(
        **base,
        alt_title=m.alt_title,
        overview=m.overview,
        tagline=m.tagline,
        original_language=m.original_language,
        director=m.director,
        cast=m.cast,
        keywords=m.keywords,
        trailer_url=f"https://www.youtube.com/watch?v={m.trailer_key}" if m.trailer_key else None,
        tmdb_vote_count=m.tmdb_vote_count,
        imdb_url=f"https://www.imdb.com/title/tt{int(m.imdb_id):07d}/" if m.imdb_id and m.imdb_id.isdigit() else None,
        tmdb_url=f"https://www.themoviedb.org/movie/{m.tmdb_id}" if m.tmdb_id else None,
        wikipedia_url=f"https://en.wikipedia.org/wiki/{quote(m.wiki_title.replace(' ', '_'))}" if m.wiki_title else None,
        overview_source=m.overview_source if m.overview else None,
        box_office_usd=m.box_office_usd,
        collections=[c for c in (m.collections or "").split("|") if c],
        details_synced_at=m.details_synced_at,
        user_rating=user_rating,
        in_watchlist=in_watchlist,
        credits=credits or [],
    )


# ------------------------------------------------------------------ filters


def contains(col, pattern: str):
    """Case-insensitive LIKE. SQLite's own LIKE already ignores ASCII case and is several times
    faster than the lower(a) LIKE lower(b) that ilike() turns into there."""
    return col.like(pattern) if get_settings().database_url.startswith("sqlite") else col.ilike(pattern)


def apply_filters(
    q: Select,
    *,
    text: str | None = None,
    genres: list[str] | None = None,
    genre_mode: str = "any",
    year_min: int | None = None,
    year_max: int | None = None,
    runtime_min: int | None = None,
    runtime_max: int | None = None,
    include_unknown_runtime: bool = False,
    min_rating: float | None = None,
    collection: str | None = None,
    kind: str | None = None,
    country: str | None = None,
    person: str | None = None,
) -> Select:
    if text:
        like = f"%{text.strip()}%"
        # titles, plus titles whose cast or director match (e.g. "Nolan", "Park Seo-joon")
        by_person = select(Credit.movie_id).where(contains(Credit.name, like), Credit.group.in_(("cast", "director")))
        # the inner select reads only the ix_movies_search index, not the full rows
        by_title = select(Movie.id).where(or_(*(contains(c, like) for c in (Movie.title, Movie.alt_title, Movie.director))))
        q = q.where(Movie.id.in_(union_all(by_title, by_person)))
    if genres:
        conds = [Movie.genres.like(f"%{g}%") for g in genres]
        q = q.where(or_(*conds) if genre_mode == "any" else and_(*conds))
    if year_min is not None:
        q = q.where(Movie.year >= year_min)
    if year_max is not None:
        q = q.where(Movie.year <= year_max)
    if runtime_min is not None or runtime_max is not None:
        rc = []
        if runtime_min is not None:
            rc.append(Movie.runtime >= runtime_min)
        if runtime_max is not None:
            rc.append(Movie.runtime <= runtime_max)
        cond = and_(*rc)
        q = q.where(or_(cond, Movie.runtime.is_(None)) if include_unknown_runtime else cond)
    if min_rating is not None:
        q = q.where(Movie.ml_bayes_rating >= min_rating)
    if collection:
        q = q.where(Movie.collections.like(f"%{collection}%"))
    if kind:
        q = q.where(Movie.kind == kind)
    if country:
        q = q.where(Movie.country == country)
    if person:
        q = q.where(Movie.id.in_(select(Credit.movie_id).where(Credit.person_id == person)))
    return q


# ------------------------------------------------------------------ user state


def user_history(db: Session, user: User | None, engine: Engine):
    if user is None:
        return np.array([], dtype=int), np.array([], dtype=float), []
    rows = db.execute(select(Rating.movie_id, Rating.rating).where(Rating.user_id == user.id).order_by(Rating.movie_id)).all()
    mids = [r[0] for r in rows]
    return engine.rows(mids), np.array([r[1] for r in rows], dtype=float), mids


def favorite_genres(db: Session, user: User | None) -> list[str]:
    if user is None:
        return []
    pref = db.get(Preference, user.id)
    return pref.genre_list if pref else []


def favorite_people(db: Session, user: User | None) -> list[dict]:
    if user is None:
        return []
    pref = db.get(Preference, user.id)
    return pref.people_list if pref else []


def _favorite_credits(db: Session, movie_ids: list[int], people: list[dict]) -> dict[int, str]:
    """movie id -> "Stars X" / "Directed by X" for favourite people credited on it."""
    if not people or not movie_ids:
        return {}
    ids = {p["id"] for p in people}
    out: dict[int, dict[str, list[str]]] = {}
    for mid, g, name in db.execute(select(Credit.movie_id, Credit.group, Credit.name).where(
            Credit.movie_id.in_(movie_ids), Credit.person_id.in_(ids)).order_by(Credit.rank)):
        out.setdefault(mid, {}).setdefault(g, []).append(name)
    verbs = [("cast", "Stars {}"), ("director", "Directed by {}"), ("writer", "Written by {}"), ("composer", "Music by {}"),
             ("producer", "Produced by {}"), ("crew", "Crew: {}"), ("casting", "Casting by {}"), ("studio", "From {}")]
    res = {}
    for mid, groups in out.items():
        for g, verb in verbs:
            if g in groups:
                res[mid] = verb.format(" & ".join(groups[g][:2])) + ", one of your favourites"
                break
    return res


# ------------------------------------------------------------------ ranking


def _items_from(engine: Engine, db: Session, res, hist_rows, hist_ratings, fav, start_rank: int, content_only_fill=False,
                people: list[dict] | None = None) -> list[RecItem]:
    mids = [int(engine.movie_of_row[r]) for r in res.rows]
    movies = {m.id: m for m in db.scalars(select(Movie).where(Movie.id.in_(mids)))}
    fav_credit = _favorite_credits(db, mids, people or []) if res.mode_used in ("content", "hybrid") else {}
    items = []
    for i, mid in enumerate(mids):
        m = movies.get(mid)
        if m is None:
            continue
        nz = lambda a: None if a is None or len(a) <= i or np.isnan(a[i]) else round(float(a[i]), 4)
        pred = None
        if res.predicted_ratings is not None and not np.isnan(res.predicted_ratings[i]):
            pred = round(float(res.predicted_ratings[i]), 2)
        items.append(
            RecItem(
                rank=start_rank + len(items),
                movie=card(m, engine),
                score=round(float(res.scores[i]), 5) if np.isfinite(res.scores[i]) else 0.0,
                predicted_rating=pred,
                components=Components(content=nz(res.content), collaborative=nz(res.collab), popularity=nz(res.popularity)),
                explanation=(f"{fav_credit[mid]} · " if mid in fav_credit else "")
                + engine.explain(res, i, hist_rows, hist_ratings, fav, content_only_fill=content_only_fill,
                                 people_names=[p["name"] for p in people or []]),
                fallback=res.fallback or content_only_fill,
                fallback_reason="movie has no trained collaborative factors" if content_only_fill else res.fallback_reason,
            )
        )
    return items


def recommend(
    db: Session,
    engine: Engine,
    user: User | None,
    mode: str | None,
    k: int,
    candidate_movie_ids: list[int] | None = None,
    extra_genres: list[str] | None = None,
    notes: list[str] | None = None,
    allow_content_only_fill: bool = True,
) -> RecResponse:
    rec = engine.rec
    hist_rows, hist_ratings, _ = user_history(db, user, engine)
    fav = sorted(set(favorite_genres(db, user)) | set(extra_genres or []))
    people = favorite_people(db, user)
    # each favourite person = their "taste vector" (mean of their titles' content vectors, plus their own
    # cast & crew feature when the model knows them); it counts like one extra liked movie
    people_vecs = [v for p in people if (v := engine.person_vector(person_titles(db, p["id"]), person_groups(db, p["id"]), people_space=False)) is not None] or None
    if mode is None:
        mode = rec.manifest.get("default_personalized_mode", rec.default_mode) if user is not None else "popularity"

    if candidate_movie_ids is None:
        cand_rows = np.array([r for r in rec.train_rows if engine.movie_of_row[r] >= 0], dtype=int)
        all_rows = np.flatnonzero(engine.movie_of_row >= 0)
    else:
        all_rows = engine.rows(candidate_movie_ids)
        all_rows = all_rows[all_rows >= 0]
        cand_rows = all_rows

    res = rec.rank(hist_rows, hist_ratings, mode=mode, k=k, candidate_rows=cand_rows, favorite_genres=fav or None,
                   extra_vectors=people_vecs)
    items = _items_from(engine, db, res, hist_rows, hist_ratings, fav, 1, people=people)
    notes = list(notes or [])

    # Not enough collaborative candidates (e.g. strict filters or new releases): fill with a
    # clearly labelled content-only ranking of movies that have no trained factors.
    if allow_content_only_fill and len(items) < k and res.mode_used in ("mf", "hybrid", "content"):
        rated = set(hist_rows.tolist())
        taken = set(res.rows.tolist())
        rest = [int(r) for r in all_rows if r not in taken and r not in rated and rec.mf_col[r] < 0]
        if rest:
            prof_needed = rec.profile(hist_rows, hist_ratings, fav or None, extra_vectors=people_vecs)
            if prof_needed is not None:
                fill = rec.rank(hist_rows, hist_ratings, mode="content", k=k - len(items), candidate_rows=np.array(rest),
                                favorite_genres=fav or None, extra_vectors=people_vecs, apply_min_support=False)
                items += _items_from(engine, db, fill, hist_rows, hist_ratings, fav, len(items) + 1, content_only_fill=True,
                                     people=people)
                if fill.rows.size:
                    notes.append(f"{fill.rows.size} result(s) are ranked by content only because they are not in the training data.")
    if res.mode_used in ("mf", "hybrid", "content") and rec.min_support > 1:
        notes.append(f"Personalised modes only recommend movies with at least {rec.min_support} MovieLens training ratings (validated hard filter).")
    return RecResponse(
        model_version=engine.version,
        mode_requested=res.mode_requested,
        mode_used=res.mode_used,
        fallback=res.fallback,
        fallback_reason=res.fallback_reason,
        alpha=rec.alpha if res.mode_used == "hybrid" else None,
        items=items,
        notes=notes,
        latency_ms=round(res.latency_ms, 2),
    )


def discover(db: Session, engine: Engine, user: User | None, body) -> RecResponse:
    notes = []
    genres = list(body.genres)
    mood_genres: list[str] = []
    if body.mood:
        if body.mood not in MOODS:
            raise ValueError(f"unknown mood '{body.mood}'")
        mood_genres = MOODS[body.mood]["genres"]
        notes.append(f"Mood '{MOODS[body.mood]['label']}' is a heuristic mapped to genres: {', '.join(mood_genres)}.")
    q = select(Movie.id, Movie.runtime).where(rankable())
    # explicit genres are required (ANY match); a mood widens the genre pool only if no genres are chosen
    q = apply_filters(
        q,
        genres=genres or mood_genres or None,
        year_min=body.year_min,
        year_max=body.year_max,
        runtime_min=body.runtime_min,
        runtime_max=body.runtime_max,
        include_unknown_runtime=body.include_unknown_runtime,
        min_rating=body.min_rating,
    )
    found = db.execute(q).all()
    ids = [r.id for r in found]
    if (body.runtime_min or body.runtime_max) and body.include_unknown_runtime:
        unknown = sum(r.runtime is None for r in found)
        if unknown:
            notes.append(f"{unknown} matching movies have no runtime metadata and were kept (sync TMDB details to fill runtimes).")
    if body.min_rating:
        notes.append("Minimum rating uses the smoothed MovieLens community rating (0.5–5 stars).")
    if not ids:
        return RecResponse(model_version=engine.version, mode_requested=body.mode or "auto", mode_used="none", fallback=False,
                           fallback_reason=None, alpha=None, items=[], notes=notes + ["No movies match these filters."], latency_ms=0.0)
    mode = body.mode
    if mode is None and user is None:
        mode = "content" if (genres or mood_genres) else "popularity"
    return recommend(db, engine, user, mode, body.k, candidate_movie_ids=ids, extra_genres=genres + mood_genres, notes=notes)
