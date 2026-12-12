"""TMDB client + catalog synchronisation (optional — the app works without it).

* The API token stays server-side (read from TMDB_API_TOKEN).
* Every response is cached on disk under data/cache/tmdb with a TTL.
* 429 / 5xx responses are retried with exponential backoff (Retry-After honoured).
* Movies are merged ONLY by IDs (tmdb_id), never by title.
* TMDB popularity / vote averages are stored as provider metadata and are never
  used as ground-truth user ratings for the models.

This product uses the TMDB API but is not endorsed or certified by TMDB.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import Movie, SyncState

IMAGE_BASE_DEFAULT = "https://image.tmdb.org/t/p/"

# TMDB genre id -> MovieLens genre vocabulary (None = no MovieLens equivalent)
TMDB_GENRES = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime", 99: "Documentary", 18: "Drama",
    10751: "Children", 14: "Fantasy", 36: None, 27: "Horror", 10402: "Musical", 9648: "Mystery", 10749: "Romance",
    878: "Sci-Fi", 10770: None, 53: "Thriller", 10752: "War", 37: "Western",
}
COLLECTIONS = {
    "popular": "/movie/popular",
    "top_rated": "/movie/top_rated",
    "trending": "/trending/movie/week",
    "now_playing": "/movie/now_playing",
    "upcoming": "/movie/upcoming",
}


class TMDBError(RuntimeError):
    pass


class TMDBClient:
    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None):
        self.s = settings or get_settings()
        if not self.s.tmdb_enabled:
            raise TMDBError("TMDB_API_TOKEN is not set. Add it to .env to enable posters and live catalog sync.")
        token = self.s.tmdb_api_token.strip()
        self._params: dict = {}
        headers = {"accept": "application/json"}
        if "." in token and len(token) > 60:  # v4 read access token (JWT)
            headers["Authorization"] = f"Bearer {token}"
        else:  # v3 api key
            self._params["api_key"] = token
        self.http = client or httpx.Client(base_url=self.s.tmdb_api_base, headers=headers, timeout=20)
        self.cache_dir = Path(self.s.cache_dir) / "tmdb"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------- low level
    def _cache_path(self, path: str, params: dict) -> Path:
        key = json.dumps([path, sorted(params.items())])
        return self.cache_dir / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def get(self, path: str, params: dict | None = None, ttl_hours: float | None = None) -> dict:
        params = dict(params or {})
        ttl = self.s.tmdb_cache_ttl_hours if ttl_hours is None else ttl_hours
        cp = self._cache_path(path, params)
        if cp.exists():
            cached = json.loads(cp.read_text(encoding="utf-8"))
            age = time.time() - cached["fetched_at"]
            if age < ttl * 3600:
                return cached["data"]
        delay = 1.0
        for attempt in range(5):
            try:
                r = self.http.get(path, params={**self._params, **params})
            except httpx.HTTPError as e:
                if attempt == 4:
                    raise TMDBError(f"TMDB request failed: {e}") from e
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("Retry-After", delay))
                time.sleep(min(wait, 30))
                delay *= 2
                continue
            if r.status_code == 401:
                raise TMDBError("TMDB rejected the API token (401). Check TMDB_API_TOKEN.")
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            data = r.json()
            cp.write_text(json.dumps({"fetched_at": time.time(), "data": data}), encoding="utf-8")
            return data
        raise TMDBError(f"TMDB request to {path} kept failing after retries")

    # -------------------------------------------------------------- endpoints
    def image_base(self) -> str:
        cfg = self.get("/configuration", ttl_hours=24 * 7)
        return cfg.get("images", {}).get("secure_base_url", IMAGE_BASE_DEFAULT)

    def collection(self, name: str, page: int = 1) -> dict:
        params = {"page": page}
        if name in ("now_playing", "upcoming", "popular", "top_rated"):
            params["region"] = self.s.tmdb_region
        return self.get(COLLECTIONS[name], params)

    def search(self, query: str, page: int = 1, year: int | None = None) -> dict:
        params = {"query": query, "page": page, "include_adult": "false"}
        if year:
            params["year"] = year
        return self.get("/search/movie", params, ttl_hours=6)

    def discover(self, **filters) -> dict:
        return self.get("/discover/movie", {"include_adult": "false", **filters})

    def details(self, tmdb_id: int) -> dict:
        return self.get(f"/movie/{tmdb_id}", {"append_to_response": "credits,videos,keywords"})


# ------------------------------------------------------------------ mapping helpers


def map_genres(ids_or_objs) -> list[str]:
    out = []
    for g in ids_or_objs or []:
        gid = g["id"] if isinstance(g, dict) else g
        name = TMDB_GENRES.get(int(gid))
        if name and name not in out:
            out.append(name)
    return out


def official_trailer_key(videos: dict) -> str | None:
    """Only a YouTube video TMDB marks as an *official* "Trailer" counts as verified."""
    for v in (videos or {}).get("results", []):
        if v.get("site") == "YouTube" and v.get("type") == "Trailer" and v.get("official") is True and v.get("key"):
            return v["key"]
    return None


def _year(date: str | None) -> int | None:
    try:
        return int(date[:4]) if date else None
    except ValueError:
        return None


def apply_summary(movie: Movie, item: dict) -> None:
    """Apply fields from a TMDB list/search result (no credits)."""
    if item.get("poster_path"):
        movie.poster_path, movie.poster_source = item["poster_path"], "tmdb"
    movie.backdrop_path = item.get("backdrop_path") or movie.backdrop_path
    if item.get("overview"):
        movie.overview, movie.overview_source = item["overview"], "tmdb"
    movie.release_date = item.get("release_date") or movie.release_date
    movie.original_language = item.get("original_language") or movie.original_language
    movie.tmdb_vote_average = item.get("vote_average", movie.tmdb_vote_average)
    movie.tmdb_vote_count = item.get("vote_count", movie.tmdb_vote_count)
    movie.tmdb_popularity = item.get("popularity", movie.tmdb_popularity)
    if movie.source == "tmdb":  # keep MovieLens title/genres/year for MovieLens movies
        movie.title = item.get("title") or movie.title
        if item.get("original_title") and item.get("original_title") != movie.title:
            movie.alt_title = item["original_title"]
        movie.year = _year(item.get("release_date")) or movie.year
        genres = map_genres(item.get("genre_ids") or item.get("genres"))
        if genres:
            movie.genres = "|".join(genres)


def apply_details(movie: Movie, d: dict) -> None:
    apply_summary(movie, d)
    movie.runtime = d.get("runtime") or movie.runtime
    movie.tagline = d.get("tagline") or movie.tagline
    movie.imdb_id = movie.imdb_id or (d.get("imdb_id") or "").replace("tt", "") or None
    crew = (d.get("credits") or {}).get("crew", [])
    directors = [c["name"] for c in crew if c.get("job") == "Director"]
    movie.director = ", ".join(directors[:2]) or movie.director
    cast = [c["name"] for c in sorted((d.get("credits") or {}).get("cast", []), key=lambda c: c.get("order", 99))[:8]]
    if cast:
        movie.cast_json = json.dumps(cast)
    kws = [k["name"] for k in (d.get("keywords") or {}).get("keywords", [])][:20]
    if kws:
        movie.keywords_json = json.dumps(kws)
    movie.trailer_key = official_trailer_key(d.get("videos"))
    movie.details_synced_at = datetime.now(timezone.utc)


def upsert_from_tmdb(db: Session, item: dict) -> Movie | None:
    """Merge a TMDB result into the catalog by tmdb_id (deduplicated). Adult titles skipped."""
    tid = item.get("id")
    if not tid or item.get("adult"):
        return None
    movie = db.scalar(select(Movie).where(Movie.tmdb_id == tid))
    if movie is None:
        movie = Movie(tmdb_id=tid, title=item.get("title") or "Untitled", source="tmdb", genres="", collections="")
        db.add(movie)
    apply_summary(movie, item)
    db.flush()  # make the row visible to the next lookup in this session (dedup within one batch)
    return movie


def set_state(db: Session, key: str, value) -> None:
    st = db.get(SyncState, key) or SyncState(key=key)
    st.value = json.dumps(value)
    db.merge(st)


def get_state(db: Session, key: str):
    st = db.get(SyncState, key)
    return json.loads(st.value) if st else None


# ------------------------------------------------------------------ sync jobs


def sync_collections(db: Session, client: TMDBClient, pages: int = 5) -> dict:
    """Fetch popular/top_rated/trending/now_playing/upcoming lists and tag movies."""
    summary = {}
    for name in COLLECTIONS:
        seen_ids: list[int] = []
        for page in range(1, pages + 1):
            data = client.collection(name, page)
            for item in data.get("results", []):
                m = upsert_from_tmdb(db, item)
                if m is not None and item["id"] not in seen_ids:
                    seen_ids.append(item["id"])
            if page >= data.get("total_pages", 1):
                break
        db.flush()
        # clear old membership, then tag current members (ordered list kept in sync_state)
        for m in db.scalars(select(Movie).where(Movie.collections.like(f"%{name}%"))):
            m.collections = "|".join(c for c in m.collections.split("|") if c and c != name)
        for m in db.scalars(select(Movie).where(Movie.tmdb_id.in_(seen_ids))):
            m.collections = "|".join(sorted(set(filter(None, m.collections.split("|"))) | {name}))
        set_state(db, f"collection:{name}", {"tmdb_ids": seen_ids, "synced_at": datetime.now(timezone.utc).isoformat(), "region": client.s.tmdb_region})
        summary[name] = len(seen_ids)
        db.commit()
    return summary


def sync_details(db: Session, client: TMDBClient, limit: int = 500, stale_days: int = 30) -> int:
    """Fetch full details (runtime, cast, director, keywords, verified trailer) for catalog movies.

    Incremental: only movies never synced or older than `stale_days`, most-rated first.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=stale_days)
    q = (
        select(Movie)
        .where(Movie.tmdb_id.is_not(None))
        .where((Movie.details_synced_at.is_(None)) | (Movie.details_synced_at < cutoff))
        .order_by(Movie.collections.desc(), Movie.ml_rating_count.desc(), Movie.id)
        .limit(limit)
    )
    n = 0
    for movie in db.scalars(q).all():
        d = client.details(movie.tmdb_id)
        if d:
            apply_details(movie, d)
        else:
            movie.details_synced_at = datetime.now(timezone.utc)
        n += 1
        if n % 50 == 0:
            db.commit()
            print(f"  details synced: {n}", flush=True)
    db.commit()
    set_state(db, "details", {"synced_at": datetime.now(timezone.utc).isoformat(), "count": n})
    db.commit()
    return n


def live_search(db: Session, client: TMDBClient, query: str, page: int = 1) -> int:
    data = client.search(query, page)
    n = 0
    for item in data.get("results", []):
        if upsert_from_tmdb(db, item) is not None:
            n += 1
    db.commit()
    return n
