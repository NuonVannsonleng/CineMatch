"""SQLAlchemy ORM models (schema mirrored by alembic migration 0001)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    ratings: Mapped[list["Rating"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    watchlist: Mapped[list["WatchlistItem"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    preferences: Mapped["Preference | None"] = relationship(back_populates="user", cascade="all, delete-orphan", uselist=False)


class Movie(Base):
    __tablename__ = "movies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)  # internal stable id
    movielens_id: Mapped[int | None] = mapped_column(Integer, unique=True, nullable=True, index=True)
    tmdb_id: Mapped[int | None] = mapped_column(Integer, unique=True, nullable=True, index=True)
    imdb_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    title: Mapped[str] = mapped_column(String(300), index=True)
    alt_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    genres: Mapped[str] = mapped_column(String(300), default="")  # pipe-separated, MovieLens vocabulary
    overview: Mapped[str | None] = mapped_column(Text, nullable=True)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    release_date: Mapped[str | None] = mapped_column(String(10), nullable=True, index=True)  # YYYY[-MM[-DD]]
    runtime: Mapped[int | None] = mapped_column(Integer, nullable=True)
    poster_path: Mapped[str | None] = mapped_column(String(200), nullable=True)
    backdrop_path: Mapped[str | None] = mapped_column(String(200), nullable=True)
    original_language: Mapped[str | None] = mapped_column(String(8), nullable=True)
    tagline: Mapped[str | None] = mapped_column(String(400), nullable=True)
    director: Mapped[str | None] = mapped_column(String(200), nullable=True)
    cast_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    keywords_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    trailer_key: Mapped[str | None] = mapped_column(String(40), nullable=True)  # verified official YouTube trailer
    # external (TMDB) scale 0-10 — kept separate from MovieLens 0.5-5 stars
    tmdb_vote_average: Mapped[float | None] = mapped_column(Float, nullable=True)
    tmdb_vote_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tmdb_popularity: Mapped[float | None] = mapped_column(Float, nullable=True)
    collections: Mapped[str] = mapped_column(String(200), default="")  # e.g. "trending|popular"
    # MovieLens training statistics (0.5-5 stars) copied from model artifacts at seed time
    ml_rating_count: Mapped[int] = mapped_column(Integer, default=0, index=True)
    ml_rating_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    ml_bayes_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="movielens", index=True)  # movielens | tmdb | wikidata | world
    # Wikipedia / Wikidata metadata (keyless provider); provenance kept for attribution
    wikidata_id: Mapped[str | None] = mapped_column(String(16), unique=True, nullable=True, index=True)
    wiki_title: Mapped[str | None] = mapped_column(String(300), nullable=True)
    overview_source: Mapped[str | None] = mapped_column(String(20), nullable=True)  # tmdb | wikipedia
    poster_source: Mapped[str | None] = mapped_column(String(20), nullable=True)  # tmdb | wikipedia | tvmaze
    box_office_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    kind: Mapped[str] = mapped_column(String(10), default="movie", server_default="movie", index=True)  # movie | series
    country: Mapped[str | None] = mapped_column(String(4), nullable=True, index=True)  # ISO 3166-1 alpha-2 of origin
    episodes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # number of Wikipedia language editions with an article (Wikidata sitelinks): a coverage signal
    wiki_sitelinks: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    details_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    @property
    def genre_list(self) -> list[str]:
        return [g for g in (self.genres or "").split("|") if g]

    @property
    def cast(self) -> list[str]:
        return json.loads(self.cast_json) if self.cast_json else []

    @property
    def keywords(self) -> list[str]:
        return json.loads(self.keywords_json) if self.keywords_json else []


class Credit(Base):
    """One person's credit on a title (Wikidata, matched by IMDb id or Wikidata id).

    `group` is the feature group the model uses (cast, director, writer, producer, studio,
    composer, crew, casting); `role` is the label shown in the app. person_id is a Wikidata id.
    """

    __tablename__ = "credits"
    __table_args__ = (UniqueConstraint("movie_id", "group", "person_id", name="uq_credit_movie_group_person"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), index=True)
    person_id: Mapped[str] = mapped_column(String(16), index=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    group: Mapped[str] = mapped_column(String(16))
    role: Mapped[str] = mapped_column(String(80))
    rank: Mapped[int] = mapped_column(Integer, default=0)
    sitelinks: Mapped[int] = mapped_column(Integer, default=0)

    movie: Mapped[Movie] = relationship()


class Rating(Base):
    __tablename__ = "ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", name="uq_rating_user_movie"),
        CheckConstraint("rating >= 0.5 AND rating <= 5.0", name="ck_rating_range"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), index=True)
    rating: Mapped[float] = mapped_column(Float)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    user: Mapped[User] = relationship(back_populates="ratings")
    movie: Mapped[Movie] = relationship()


class WatchlistItem(Base):
    __tablename__ = "watchlist"
    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_watchlist_user_movie"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="watchlist")
    movie: Mapped[Movie] = relationship()


class Preference(Base):
    __tablename__ = "preferences"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    favorite_genres: Mapped[str] = mapped_column(String(300), default="")
    favorite_people_json: Mapped[str] = mapped_column(Text, default="[]", server_default="[]")  # [{"id": "Q41422", "name": ...}]
    onboarding_completed: Mapped[bool] = mapped_column(default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    user: Mapped[User] = relationship(back_populates="preferences")

    @property
    def genre_list(self) -> list[str]:
        return [g for g in (self.favorite_genres or "").split("|") if g]

    @property
    def people_list(self) -> list[dict]:
        return json.loads(self.favorite_people_json) if self.favorite_people_json else []


class SyncState(Base):
    """Bookkeeping for incremental TMDB catalog sync."""

    __tablename__ = "sync_state"
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
