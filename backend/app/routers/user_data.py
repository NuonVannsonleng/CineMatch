"""Ratings, watchlist and preferences — all scoped to the authenticated user."""
import json

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.db import get_db
from app.deps import get_current_user
from app.models import Credit, Movie, Preference, Rating, User, WatchlistItem, utcnow
from app.schemas import PreferencesIn, PreferencesOut, RatingIn, RatingOut, RatingSaved, WatchlistOut
from app.services import card

router = APIRouter(tags=["user"])


def _movie_or_404(db: Session, movie_id: int) -> Movie:
    m = db.get(Movie, movie_id)
    if m is None:
        raise HTTPException(404, "Movie not found")
    return m


# ------------------------------------------------------------------ ratings
@router.get("/ratings", response_model=list[RatingOut])
def my_ratings(request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    engine = getattr(request.app.state, "engine", None)
    rows = db.scalars(select(Rating).options(joinedload(Rating.movie)).where(Rating.user_id == user.id).order_by(Rating.updated_at.desc())).all()
    return [RatingOut(movie=card(r.movie, engine), rating=r.rating, updated_at=r.updated_at) for r in rows]


@router.put("/ratings/{movie_id}", response_model=RatingSaved)
def upsert_rating(movie_id: int, body: RatingIn, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    _movie_or_404(db, movie_id)
    r = db.scalar(select(Rating).where(Rating.user_id == user.id, Rating.movie_id == movie_id))
    if r is None:
        r = Rating(user_id=user.id, movie_id=movie_id, rating=body.rating)
        db.add(r)
    else:
        r.rating = body.rating
        r.updated_at = utcnow()
    db.commit()
    total = db.scalar(select(func.count()).select_from(Rating).where(Rating.user_id == user.id))
    engine = getattr(request.app.state, "engine", None)
    min_cf = engine.rec.min_cf_ratings if engine and engine.rec else 3
    in_model = 0
    if engine and engine.rec is not None:
        mids = list(db.scalars(select(Rating.movie_id).where(Rating.user_id == user.id)))
        in_model = sum(1 for m in mids if engine.in_model(m))
    # Recommendations are computed on request from current ratings, so the profile is refreshed immediately.
    return RatingSaved(movie_id=movie_id, rating=r.rating, updated_at=r.updated_at, total_ratings=total,
                       collaborative_ready=in_model >= min_cf, min_ratings_for_collaborative=min_cf)


@router.delete("/ratings/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rating(movie_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    r = db.scalar(select(Rating).where(Rating.user_id == user.id, Rating.movie_id == movie_id))
    if r is None:
        raise HTTPException(404, "Rating not found")
    db.delete(r)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ------------------------------------------------------------------ watchlist
@router.get("/watchlist", response_model=list[WatchlistOut])
def my_watchlist(request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    engine = getattr(request.app.state, "engine", None)
    rows = db.scalars(select(WatchlistItem).options(joinedload(WatchlistItem.movie)).where(WatchlistItem.user_id == user.id).order_by(WatchlistItem.created_at.desc())).all()
    return [WatchlistOut(movie=card(w.movie, engine), created_at=w.created_at) for w in rows]


@router.put("/watchlist/{movie_id}", response_model=WatchlistOut)
def add_watchlist(movie_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    m = _movie_or_404(db, movie_id)
    w = db.scalar(select(WatchlistItem).where(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == movie_id))
    if w is None:  # idempotent PUT
        w = WatchlistItem(user_id=user.id, movie_id=movie_id)
        db.add(w)
        db.commit()
    return WatchlistOut(movie=card(m, getattr(request.app.state, "engine", None)), created_at=w.created_at)


@router.delete("/watchlist/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_watchlist(movie_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    w = db.scalar(select(WatchlistItem).where(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == movie_id))
    if w is None:
        raise HTTPException(404, "Movie is not in your watchlist")
    db.delete(w)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ------------------------------------------------------------------ preferences
@router.get("/preferences", response_model=PreferencesOut)
def get_preferences(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    p = db.get(Preference, user.id)
    if p is None:
        return PreferencesOut(favorite_genres=[], favorite_people=[], onboarding_completed=False, updated_at=None)
    return PreferencesOut(favorite_genres=p.genre_list, favorite_people=p.people_list, onboarding_completed=p.onboarding_completed,
                          updated_at=p.updated_at)


@router.put("/preferences", response_model=PreferencesOut)
def put_preferences(body: PreferencesIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    p = db.get(Preference, user.id)
    if p is None:
        p = Preference(user_id=user.id)
        db.add(p)
    p.favorite_genres = "|".join(body.favorite_genres)
    if body.favorite_people is not None:  # omitted = keep; [] = clear
        known = set(db.scalars(select(Credit.person_id).where(Credit.person_id.in_([x.id for x in body.favorite_people])).distinct()))
        unknown = [x.id for x in body.favorite_people if x.id not in known]
        if unknown:
            raise HTTPException(422, f"unknown people: {unknown}")
        seen, people = set(), []
        for x in body.favorite_people:
            if x.id not in seen:
                seen.add(x.id)
                name = db.scalar(select(Credit.name).where(Credit.person_id == x.id).limit(1))  # never trust the client's name
                people.append({"id": x.id, "name": name})
        p.favorite_people_json = json.dumps(people)
    if body.onboarding_completed is not None:
        p.onboarding_completed = body.onboarding_completed
    p.updated_at = utcnow()
    db.commit()
    return PreferencesOut(favorite_genres=p.genre_list, favorite_people=p.people_list, onboarding_completed=p.onboarding_completed,
                          updated_at=p.updated_at)
