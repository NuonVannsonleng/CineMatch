"""Release status as SQL conditions, evaluated against today's date on every request.

`Movie.release_date` is only as exact as the source knows it: "2027-03-05", "2027-03" or "2027".
A film counts as upcoming if that date is in the future, or if Wikipedia lists it as an upcoming
film and no exact past release date is known.
"""
from __future__ import annotations

from datetime import date, timedelta

from sqlalchemy import and_, func, not_, or_

from app.models import Movie

WORLD_SOURCE = "world"  # Movie.source of titles added by app.world
RANK_MIN_SITELINKS = 6  # world films need this many Wikipedia language editions to be recommended


def upcoming(today: date | None = None):
    iso = (today or date.today()).isoformat()
    no_exact_date = or_(Movie.release_date.is_(None), func.length(Movie.release_date) < 10)
    return or_(
        and_(Movie.release_date.is_not(None), Movie.release_date > iso),
        and_(Movie.collections.like("%upcoming%"), no_exact_date),
    )


def released(today: date | None = None):
    iso = (today or date.today()).isoformat()
    return and_(or_(Movie.release_date.is_(None), Movie.release_date <= iso), not_(upcoming(today)),
                or_(Movie.year.is_(None), Movie.year <= int(iso[:4])))


def latest(days: int = 365, today: date | None = None):
    """Released within the last `days` days (exact release dates only)."""
    today = today or date.today()
    return and_(func.length(Movie.release_date) == 10, Movie.release_date <= today.isoformat(),
                Movie.release_date > (today - timedelta(days=days)).isoformat())


def rankable():
    """Titles the recommender may suggest: everything from the curated syncs, plus world films that
    are released, have a poster and are covered by enough Wikipedia editions to be findable."""
    return or_(
        Movie.source != WORLD_SOURCE,
        and_(Movie.wiki_sitelinks >= RANK_MIN_SITELINKS, Movie.poster_path.is_not(None), Movie.genres != "", released()),
    )


def is_upcoming(m: Movie, today: date | None = None) -> bool:
    """Python twin of upcoming() for one loaded movie."""
    iso = (today or date.today()).isoformat()
    d = m.release_date
    return bool((d and d > iso) or ("upcoming" in (m.collections or "") and (not d or len(d) < 10)))
