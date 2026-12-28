from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_engine, get_optional_user
from app.engine import MOODS, Engine
from app.releases import rankable
from app.models import Movie, User
from app.schemas import ML_GENRES, DiscoverIn, RecResponse
from app.services import apply_filters, discover, recommend

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.get("/me", response_model=RecResponse)
def my_recommendations(
    mode: Literal["popularity", "content", "mf", "hybrid"] | None = None,
    k: int = Query(12, ge=1, le=50),
    genre: list[str] = Query(default=[]),
    year_min: int | None = Query(None, ge=1870, le=2100),
    year_max: int | None = Query(None, ge=1870, le=2100),
    min_rating: float | None = Query(None, ge=0.5, le=5.0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    engine: Engine = Depends(get_engine),
):
    bad = [g for g in genre if g not in ML_GENRES]
    if bad:
        raise HTTPException(422, f"unknown genres: {bad}")
    engine.attach_catalog(db)
    ids = None
    if genre or year_min or year_max or min_rating:
        ids = list(db.scalars(apply_filters(select(Movie.id).where(rankable()), genres=genre or None, year_min=year_min, year_max=year_max, min_rating=min_rating)))
    return recommend(db, engine, user, mode, k, candidate_movie_ids=ids)


@router.get("/popular", response_model=RecResponse)
def popular(
    k: int = Query(20, ge=1, le=50),
    genre: str | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
    engine: Engine = Depends(get_engine),
):
    """Popularity baseline (training-only Bayesian rating). Excludes movies the user already rated."""
    if genre and genre not in ML_GENRES:
        raise HTTPException(422, "unknown genre")
    engine.attach_catalog(db)
    ids = list(db.scalars(apply_filters(select(Movie.id).where(rankable()), genres=[genre]))) if genre else None
    return recommend(db, engine, user, "popularity", k, candidate_movie_ids=ids, allow_content_only_fill=False)


@router.post("/discover", response_model=RecResponse)
def discover_endpoint(
    body: DiscoverIn,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
    engine: Engine = Depends(get_engine),
):
    if body.year_min and body.year_max and body.year_min > body.year_max:
        raise HTTPException(422, "year_min must be <= year_max")
    if body.runtime_min and body.runtime_max and body.runtime_min > body.runtime_max:
        raise HTTPException(422, "runtime_min must be <= runtime_max")
    engine.attach_catalog(db)
    try:
        return discover(db, engine, user, body)
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.get("/moods")
def moods():
    return {"disclaimer": "Moods are a documented genre heuristic, not emotion recognition.",
            "moods": [{"id": k, **v} for k, v in MOODS.items()]}
