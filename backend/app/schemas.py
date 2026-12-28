"""Pydantic request/response models for the /api/v1 JSON contract."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

Mode = Literal["popularity", "content", "mf", "hybrid"]
ML_GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


# ------------------------------------------------------------------ auth
class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str | None = Field(default=None, max_length=80)


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    display_name: str | None
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ------------------------------------------------------------------ movies
class MovieCard(BaseModel):
    id: int
    title: str
    year: int | None
    genres: list[str]
    poster_url: str | None
    backdrop_url: str | None
    poster_source: str | None = Field(None, description="tmdb | wikipedia | tvmaze")
    movielens_id: int | None
    tmdb_id: int | None
    community_rating: float | None = Field(None, description="Smoothed MovieLens training rating, 0.5–5 stars")
    community_rating_count: int = 0
    tmdb_vote_average: float | None = Field(None, description="TMDB vote average, 0–10 scale")
    runtime: int | None = None
    in_model: bool = Field(description="True if the collaborative model has trained factors for this movie")
    kind: Literal["movie", "series"] = "movie"
    country: str | None = Field(None, description="ISO country of origin")
    episodes: int | None = None
    release_date: str | None = Field(None, description="YYYY-MM-DD, or YYYY-MM / YYYY when the exact day is unknown")
    upcoming: bool = False


class CountryCount(BaseModel):
    code: str
    count: int


class PersonRef(BaseModel):
    id: str = Field(pattern=r"^Q\d{1,12}$", description="Wikidata id")
    name: str = Field(max_length=200)
    role: str | None = None


class CreditGroup(BaseModel):
    group: str
    label: str
    people: list[PersonRef]


class MovieDetail(MovieCard):
    alt_title: str | None
    overview: str | None
    tagline: str | None
    release_date: str | None
    original_language: str | None
    director: str | None
    cast: list[str]
    keywords: list[str]
    trailer_url: str | None
    tmdb_vote_count: int | None
    imdb_url: str | None
    tmdb_url: str | None
    wikipedia_url: str | None = None
    overview_source: str | None = None
    box_office_usd: float | None = None
    collections: list[str]
    details_synced_at: datetime | None
    user_rating: float | None = None
    in_watchlist: bool = False
    credits: list[CreditGroup] = []


class Page(BaseModel):
    items: list[MovieCard]
    page: int
    page_size: int
    total: int
    pages: int
    source: str = "local"
    notes: list[str] = []


# ------------------------------------------------------------------ recommendations
class Components(BaseModel):
    content: float | None
    collaborative: float | None
    popularity: float | None


class RecItem(BaseModel):
    rank: int
    movie: MovieCard
    score: float = Field(description="Relevance score used for ranking (not a probability)")
    predicted_rating: float | None = Field(None, description="MF predicted rating on the 0.5–5 scale, if available")
    components: Components
    explanation: str
    fallback: bool
    fallback_reason: str | None = None


class RecResponse(BaseModel):
    model_version: str
    mode_requested: str
    mode_used: str
    fallback: bool
    fallback_reason: str | None
    alpha: float | None
    items: list[RecItem]
    notes: list[str] = []
    latency_ms: float


class DiscoverIn(BaseModel):
    genres: list[str] = []
    mood: str | None = None
    runtime_min: int | None = Field(None, ge=0, le=600)
    runtime_max: int | None = Field(None, ge=0, le=600)
    include_unknown_runtime: bool = True
    min_rating: float | None = Field(None, ge=0.5, le=5.0)
    year_min: int | None = Field(None, ge=1870, le=2100)
    year_max: int | None = Field(None, ge=1870, le=2100)
    mode: Mode | None = None
    k: int = Field(12, ge=1, le=50)

    @field_validator("genres")
    @classmethod
    def _genres(cls, v):
        bad = [g for g in v if g not in ML_GENRES]
        if bad:
            raise ValueError(f"unknown genres: {bad}")
        return v


class SimilarResponse(BaseModel):
    model_version: str
    source_movie_id: int | None
    method: str
    items: list[RecItem]


# ------------------------------------------------------------------ ratings / watchlist / prefs
class RatingIn(BaseModel):
    rating: float = Field(ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def _half_star(cls, v):
        if round(v * 2) != v * 2:
            raise ValueError("rating must be in half-star steps (0.5, 1.0, ... 5.0)")
        return v


class RatingOut(BaseModel):
    movie: MovieCard
    rating: float
    updated_at: datetime


class RatingSaved(BaseModel):
    movie_id: int
    rating: float
    updated_at: datetime
    total_ratings: int
    recommendations_refreshed: bool = True
    collaborative_ready: bool
    min_ratings_for_collaborative: int


class WatchlistOut(BaseModel):
    movie: MovieCard
    created_at: datetime


class PreferencesIn(BaseModel):
    favorite_genres: list[str] = []
    favorite_people: list[PersonRef] | None = Field(None, max_length=30)
    onboarding_completed: bool | None = None

    @field_validator("favorite_genres")
    @classmethod
    def _genres(cls, v):
        bad = [g for g in v if g not in ML_GENRES]
        if bad:
            raise ValueError(f"unknown genres: {bad}")
        return sorted(set(v))


class PreferencesOut(BaseModel):
    favorite_genres: list[str]
    favorite_people: list[PersonRef] = []
    onboarding_completed: bool
    updated_at: datetime | None


# ------------------------------------------------------------------ people (cast & crew)
class PersonSummary(BaseModel):
    id: str
    name: str
    roles: list[str]
    titles: int
    known_by_model: bool = Field(description="True if the trained model has this person as a feature")


class PersonTitle(BaseModel):
    movie: MovieCard
    roles: list[str]


class PersonDetail(BaseModel):
    id: str
    name: str
    roles: dict[str, int]
    wikidata_url: str
    known_by_model: bool
    titles: list[PersonTitle]
