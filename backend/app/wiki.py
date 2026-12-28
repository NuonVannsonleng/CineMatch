"""Wikipedia + Wikidata metadata provider (no API key needed).

* Wikidata (CC0) supplies IDs, original language, director, runtime, genres, release
  date and box office.  English Wikipedia supplies the infobox poster and a short
  summary (text CC BY-SA 4.0).  Poster images are the copyright of their owners and
  are hot-linked from upload.wikimedia.org for identification only.
* Movies are matched ONLY by IDs (IMDb id → Wikidata item; then Wikidata/IMDb/TMDB id
  for new films), never by title.
* TMDB data, when present, takes precedence: a TMDB poster/overview is never replaced.
* Every HTTP response is cached on disk (data/cache/wiki) with a TTL; 429/5xx are
  retried with exponential backoff, honouring Retry-After. (Uses `requests`: the
  Wikidata Query Service refuses some HTTP client fingerprints.)
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import requests
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Movie
from app.tmdb import set_state

log = logging.getLogger("cinematch.wiki")

USER_AGENT = "CineMatch-student-project/1.0 (educational, non-commercial)"
SPARQL_URL = "https://query.wikidata.org/sparql"
WIKI_API = "https://en.wikipedia.org/w/api.php"
BOX_OFFICE_COLLECTION = "box_office"
RECENT_SINCE = "2018-10-01"  # MovieLens latest-small ends in September 2018

# Wikidata genre label substring -> MovieLens genre (checked in order; several may match)
GENRE_KEYWORDS: list[tuple[str, str]] = [
    ("science fiction", "Sci-Fi"), ("sci-fi", "Sci-Fi"), ("superhero", "Action"), ("superhero", "Adventure"),
    ("action", "Action"), ("adventure", "Adventure"), ("animat", "Animation"), ("children", "Children"),
    ("family", "Children"), ("comedy", "Comedy"), ("crime", "Crime"), ("heist", "Crime"), ("gangster", "Crime"),
    ("documentary", "Documentary"), ("drama", "Drama"), ("biographical", "Drama"), ("fantasy", "Fantasy"),
    ("noir", "Film-Noir"), ("horror", "Horror"), ("musical", "Musical"), ("mystery", "Mystery"),
    ("romance", "Romance"), ("romantic", "Romance"), ("thriller", "Thriller"), ("war film", "War"),
    ("western", "Western"),
]


class WikiError(RuntimeError):
    pass


def map_genres(labels: list[str]) -> list[str]:
    out: list[str] = []
    for label in labels:
        low = label.lower()
        for key, genre in GENRE_KEYWORDS:
            if key in low and genre not in out:
                out.append(genre)
    return out


EN_COUNTRIES = {"US", "GB", "CA", "AU", "NZ", "IE"}


def pick_language(codes: list[str], countries: list[str] | None = None) -> str | None:
    """Heuristic original language. Wikidata lists every spoken language, unordered, so when
    English and other languages are both listed, the countries of origin break the tie
    (English wins if at least half the producing countries are English-speaking)."""
    codes = [c for c in codes if c]
    if not codes:
        return None
    others = sorted(c for c in codes if c != "en")
    if "en" not in codes:
        return ISO3_TO_ISO1.get(c := min(others, key=lambda c: (len(c), c)), c)
    if not others:
        return "en"
    countries = [c for c in (countries or []) if c]
    en_n = sum(c in EN_COUNTRIES for c in countries)
    if not countries or en_n * 2 >= len(countries):
        return "en"
    c = min(others, key=lambda c: (len(c), c))
    return ISO3_TO_ISO1.get(c, c)


def imdb_tt(imdb_id: str | int | None) -> str | None:
    if imdb_id is None or str(imdb_id).strip() == "":
        return None
    s = str(imdb_id).strip().removeprefix("tt")
    return f"tt{int(s):07d}" if s.isdigit() else None


def title_from_article(url: str | None) -> str | None:
    if not url or "/wiki/" not in url:
        return None
    return unquote(url.rsplit("/wiki/", 1)[1]).replace("_", " ")


def clean_image_url(url: str | None) -> str | None:
    return url.split("?", 1)[0] if url else None


class WikiClient:
    def __init__(self, cache_dir: Path | None = None, ttl_hours: int = 24 * 14, http: requests.Session | None = None):
        self.cache = (cache_dir or get_settings().cache_dir) / "wiki"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_hours * 3600
        if http is None:
            http = requests.Session()
            http.headers["User-Agent"] = USER_AGENT
        self.http = http
        self._last_net = 0.0

    def _get(self, url: str, params: dict) -> dict:
        key = hashlib.sha256((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:32]
        path = self.cache / f"{key}.json"
        if path.exists() and time.time() - path.stat().st_mtime < self.ttl:
            return json.loads(path.read_text(encoding="utf-8"))
        delay = 2.0
        for attempt in range(6):
            gap = 0.35 - (time.time() - self._last_net)
            if gap > 0:
                time.sleep(gap)
            self._last_net = time.time()
            try:
                r = self.http.get(url, params=params, timeout=90)
            except requests.RequestException as e:
                if attempt == 5:
                    raise WikiError(f"network error: {e}") from e
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 200:
                try:
                    data = r.json()
                except ValueError:  # Wikidata sometimes cuts a response off at its 60 s limit
                    if attempt == 5:
                        raise WikiError(f"{url} returned truncated JSON")
                    log.warning("wiki %s -> truncated response, retrying in %.0fs", url, delay)
                    time.sleep(delay)
                    delay *= 2
                    continue
                path.write_text(json.dumps(data), encoding="utf-8")
                return data
            if r.status_code in (429, 500, 502, 503, 504):
                wait = float(r.headers.get("Retry-After", delay))
                log.warning("wiki %s -> %s, retrying in %.0fs", url, r.status_code, wait)
                time.sleep(min(wait, 60))
                delay *= 2
                continue
            raise WikiError(f"{url} returned {r.status_code}: {r.text[:200]}")
        raise WikiError(f"{url} kept failing after retries")

    def sparql(self, query: str) -> list[dict]:
        data = self._get(SPARQL_URL, {"query": query, "format": "json"})
        return [{k: v["value"] for k, v in b.items()} for b in data["results"]["bindings"]]

    def cached_pages(self) -> dict[str, dict]:
        """Index any Wikipedia page payloads already stored in the local cache directory."""
        indexed: dict[str, dict] = {}
        if not self.cache.exists():
            return indexed
        for path in self.cache.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            pages = (data.get("query") or {}).get("pages")
            if not isinstance(pages, list):
                continue
            for p in pages:
                title = p.get("title")
                if title and not p.get("missing") and "extract" in p:
                    indexed[title] = p
        return indexed

    def pages(self, titles: list[str], api_url: str = WIKI_API) -> dict[str, dict]:
        """Wikipedia pages (poster + intro) keyed by the *requested* title. Max 20 titles per call."""
        out: dict[str, dict] = {}
        if api_url == WIKI_API:
            local = self.cached_pages()
            remaining = []
            for t in titles:
                if t in local:
                    out[t] = local[t]
                else:
                    remaining.append(t)
        else:
            remaining = list(titles)
        for i in range(0, len(remaining), 20):
            chunk = remaining[i : i + 20]
            data = self._get(api_url, {
                "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                "titles": "|".join(chunk), "prop": "pageimages|extracts|pageprops",
                "piprop": "original|thumbnail|name", "pithumbsize": 500, "pilicense": "any",
                "exintro": 1, "explaintext": 1, "exsentences": 3, "exlimit": 20, "ppprop": "disambiguation",
            })
            q = data.get("query", {})
            alias = {t: t for t in chunk}
            for step in ("normalized", "redirects"):
                hop = {x["from"]: x["to"] for x in q.get(step, [])}
                alias = {req: hop.get(cur, cur) for req, cur in alias.items()}
            by_title = {p["title"]: p for p in q.get("pages", []) if not p.get("missing")}
            for req, final in alias.items():
                if final in by_title:
                    out[req] = by_title[final]
        return out

    def page_images(self, titles: list[str], api_url: str = WIKI_API) -> dict[str, dict]:
        """Lightweight Wikipedia pageimages lookup (no extracts). Used for non-English poster fallbacks."""
        out: dict[str, dict] = {}
        for i in range(0, len(titles), 20):
            chunk = titles[i : i + 20]
            data = self._get(api_url, {
                "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                "titles": "|".join(chunk), "prop": "pageimages",
                "piprop": "original|thumbnail|name", "pithumbsize": 500, "pilicense": "any",
            })
            q = data.get("query", {})
            alias = {t: t for t in chunk}
            for step in ("normalized", "redirects"):
                hop = {x["from"]: x["to"] for x in q.get(step, [])}
                alias = {req: hop.get(cur, cur) for req, cur in alias.items()}
            by_title = {p["title"]: p for p in q.get("pages", []) if not p.get("missing")}
            for req, final in alias.items():
                if final in by_title:
                    out[req] = by_title[final]
        return out


# ------------------------------------------------------------------ Wikidata queries

FACTS_QUERY = """
SELECT ?imdb ?film (SAMPLE(?label) AS ?name) (SAMPLE(?article) AS ?art)
  (GROUP_CONCAT(DISTINCT ?iso; separator="|") AS ?langs)
  (GROUP_CONCAT(DISTINCT ?cc; separator="|") AS ?countries)
  (GROUP_CONCAT(DISTINCT ?dl; separator="|") AS ?directors)
  (GROUP_CONCAT(DISTINCT ?gl; separator="|") AS ?genres)
  (MIN(?dur) AS ?duration) (MIN(?date) AS ?first) (SAMPLE(?tmdb) AS ?tmdbid)
WHERE {
  VALUES ?imdb { %s }
  ?film wdt:P345 ?imdb .
  OPTIONAL { ?film rdfs:label ?le FILTER(LANG(?le) = "en") }
  OPTIONAL { ?film rdfs:label ?lm FILTER(LANG(?lm) = "mul") }
  BIND(COALESCE(?le, ?lm) AS ?label)
  OPTIONAL { ?film wdt:P495 ?c . ?c wdt:P297 ?cc }
  OPTIONAL { ?article schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> }
  OPTIONAL { ?film wdt:P364 ?l . OPTIONAL { ?l wdt:P218 ?iso1 } OPTIONAL { ?l wdt:P220 ?iso3 } BIND(COALESCE(?iso1, ?iso3) AS ?iso) }
  OPTIONAL { ?film wdt:P57 ?d . ?d rdfs:label ?dl FILTER(LANG(?dl) IN ("en", "mul")) }
  OPTIONAL { ?film wdt:P136 ?g . ?g rdfs:label ?gl FILTER(LANG(?gl) IN ("en", "mul")) }
  OPTIONAL { ?film wdt:P2047 ?dur }
  OPTIONAL { ?film wdt:P577 ?date }
  OPTIONAL { ?film wdt:P4947 ?tmdb }
}
GROUP BY ?imdb ?film
"""

TMDB_FACTS_QUERY = """
SELECT ?tmdb ?film (SAMPLE(?label) AS ?name) (SAMPLE(?article) AS ?art)
  (GROUP_CONCAT(DISTINCT ?iso; separator="|") AS ?langs)
  (GROUP_CONCAT(DISTINCT ?cc; separator="|") AS ?countries)
  (GROUP_CONCAT(DISTINCT ?dl; separator="|") AS ?directors)
  (GROUP_CONCAT(DISTINCT ?gl; separator="|") AS ?genres)
  (MIN(?dur) AS ?duration) (MIN(?date) AS ?first)
WHERE {
  VALUES ?tmdb { %s }
  ?film wdt:P4947 ?tmdb .
  OPTIONAL { ?film rdfs:label ?le FILTER(LANG(?le) = "en") }
  OPTIONAL { ?film rdfs:label ?lm FILTER(LANG(?lm) = "mul") }
  BIND(COALESCE(?le, ?lm) AS ?label)
  OPTIONAL { ?film wdt:P495 ?c . ?c wdt:P297 ?cc }
  OPTIONAL { ?article schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> }
  OPTIONAL { ?film wdt:P364 ?l . OPTIONAL { ?l wdt:P218 ?iso1 } OPTIONAL { ?l wdt:P220 ?iso3 } BIND(COALESCE(?iso1, ?iso3) AS ?iso) }
  OPTIONAL { ?film wdt:P57 ?d . ?d rdfs:label ?dl FILTER(LANG(?dl) IN ("en", "mul")) }
  OPTIONAL { ?film wdt:P136 ?g . ?g rdfs:label ?gl FILTER(LANG(?gl) IN ("en", "mul")) }
  OPTIONAL { ?film wdt:P2047 ?dur }
  OPTIONAL { ?film wdt:P577 ?date }
}
GROUP BY ?tmdb ?film
"""

FALLBACK_POSTER_QUERY = """
SELECT ?film (SAMPLE(?p3383) AS ?commons_poster) (SAMPLE(?p18) AS ?commons_img)
       (GROUP_CONCAT(DISTINCT ?art; separator="|") AS ?sitelinks)
WHERE {
  VALUES ?film { %s }
  OPTIONAL { ?film wdt:P3383 ?p3383 }
  OPTIONAL { ?film wdt:P18 ?p18 }
  OPTIONAL {
    ?art schema:about ?film ; schema:isPartOf ?wiki .
    FILTER(?wiki IN (%s))
  }
}
GROUP BY ?film
"""

FALLBACK_WIKI_LANGS = ("fr", "es", "de", "it", "pt", "ru", "ko", "ja", "zh", "pl", "nl", "id", "ms", "vi", "tr", "uk", "cs",
                       "hu", "ro", "sv", "fi", "ca", "ar", "fa", "he", "cy")
TVMAZE_LOOKUP = "https://api.tvmaze.com/lookup/shows"  # free, no key; CC BY-SA, credited in the app

TV_IDS_QUERY = """
SELECT ?film ?imdb ?tvdb WHERE {
  VALUES ?film { %s }
  OPTIONAL { ?film wdt:P345 ?imdb } OPTIONAL { ?film wdt:P4835 ?tvdb }
}
"""

BOX_OFFICE_QUERY = """
SELECT ?film ?imdb ?bo ?first WHERE {
  {
    SELECT ?film (MAX(?amount) AS ?bo) (MIN(?d) AS ?first) WHERE {
      ?film wdt:P31 wd:Q11424 ; p:P2142 ?st ; wdt:P577 ?d .
      ?st psv:P2142 ?v . ?v wikibase:quantityAmount ?amount ; wikibase:quantityUnit wd:Q4917 .
    } GROUP BY ?film
    HAVING (MIN(?d) >= "%s"^^xsd:dateTime)
    ORDER BY DESC(?bo) LIMIT %d
  }
  ?film wdt:P345 ?imdb .
}
"""


def _split(v: str | None) -> list[str]:
    """Split a GROUP_CONCAT value, dropping empties and duplicates (en/mul labels repeat)."""
    return list(dict.fromkeys(x for x in (v or "").split("|") if x))


ISO3_TO_ISO1 = {"cmn": "zh", "yue": "cn"}  # TMDB's codes for Mandarin / Cantonese


def _row_to_fact(r: dict, tmdb_override: str | None = None) -> dict:
    first = r.get("first")
    dur = r.get("duration")
    article = title_from_article(r.get("art"))
    tmdb_raw = tmdb_override or r.get("tmdbid", "")
    return {
        "qid": r["film"].rsplit("/", 1)[1],
        # fallback: the Wikipedia title without its "(2019 film)" disambiguator
        "label": r.get("name") or (re.sub(r"\s*\([^)]*\bfilm\)$", "", article) if article else None),
        "article": article,
        "language": pick_language(_split(r.get("langs")), _split(r.get("countries"))),
        "directors": _split(r.get("directors"))[:2],
        "genres": map_genres(_split(r.get("genres"))),
        # finer labels ("superhero", "space opera") become content tags for films outside MovieLens
        "keywords": list(dict.fromkeys(re.sub(r"\s+film$", "", g.lower()) for g in _split(r.get("genres"))))[:12],
        "runtime": int(float(dur)) if dur and 40 <= float(dur) <= 400 else None,
        "release_date": first[:10] if first else None,
        "tmdb_id": int(tmdb_raw) if str(tmdb_raw).isdigit() else None,
    }


def fetch_facts(client: WikiClient, tt_ids: list[str], batch: int = 60) -> dict[str, dict]:
    facts: dict[str, dict] = {}
    for i in range(0, len(tt_ids), batch):
        chunk = tt_ids[i : i + batch]
        rows = client.sparql(FACTS_QUERY % " ".join(f'"{t}"' for t in chunk))
        for r in rows:
            fact = _row_to_fact(r)
            prev = facts.get(r["imdb"])
            # When several Wikidata items share an IMDb id, prefer one with an English Wikipedia article.
            if prev is not None and (prev["article"] or not fact["article"]):
                continue
            facts[r["imdb"]] = fact
        log.info("wikidata facts: %d/%d", min(i + batch, len(tt_ids)), len(tt_ids))
    return facts


def fetch_facts_by_tmdb(client: WikiClient, tmdb_ids: list[int], batch: int = 60) -> dict[int, dict]:
    """ID-only Wikidata lookup by TMDB id (wdt:P4947) for movies whose MovieLens IMDb id missed."""
    facts: dict[int, dict] = {}
    for i in range(0, len(tmdb_ids), batch):
        chunk = tmdb_ids[i : i + batch]
        rows = client.sparql(TMDB_FACTS_QUERY % " ".join(f'"{t}"' for t in chunk))
        for r in rows:
            tid_raw = r.get("tmdb", "")
            if not tid_raw.isdigit():
                continue
            tid = int(tid_raw)
            fact = _row_to_fact(r, tmdb_override=tid_raw)
            prev = facts.get(tid)
            if prev is not None and (prev["article"] or not fact["article"]):
                continue
            facts[tid] = fact
        log.info("wikidata facts (tmdb): %d/%d", min(i + batch, len(tmdb_ids)), len(tmdb_ids))
    return facts


def fetch_box_office(client: WikiClient, limit: int) -> list[dict]:
    rows = client.sparql(BOX_OFFICE_QUERY % (RECENT_SINCE + "T00:00:00Z", limit))
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: -float(r["bo"])):
        if r["imdb"] in seen:
            continue
        seen.add(r["imdb"])
        out.append({"imdb": r["imdb"], "box_office_usd": float(r["bo"])})
    return out


_POSTER_NAME_HINTS = (
    "poster", "cover", "title", "logo", "banner", "promo", "intertitle",
    "dvd", "vhs", "bluray", "blu-ray", "quad", "theatrical", "key_art",
    "ver2", "ver3", "ver4", "film", "movie", "drama", "series",
)
_BAD_IMAGE_HINTS = ("flag_of_", "commons-logo", "ambox", "question_book", "wiki_letter", "nuvola_", "crystal_clear")


def poster_from_page(page: dict) -> str | None:
    """Use the article's lead image when it looks like a poster or official title artwork.

    Accepts portrait, square and standard 4:3 theatrical quad / drama posters (height/width >= 0.65),
    plus wider official posters/title cards/logos (height/width >= 0.35) whose filename explicitly
    identifies artwork rather than a random landscape photo.
    """
    img = page.get("thumbnail") or page.get("original")
    if not img or not img.get("width") or not img.get("height"):
        return None
    url = clean_image_url(img["source"])
    name = (page.get("pageimage") or (url.rsplit("/", 1)[-1] if url else "")).lower()
    if any(bad in name for bad in _BAD_IMAGE_HINTS):
        return None
    ratio = img["height"] / img["width"]
    if ratio >= 0.65:
        return url
    if ratio >= 0.35 and any(k in name for k in _POSTER_NAME_HINTS):
        return url
    return None


def summary_from_page(page: dict) -> str | None:
    if (page.get("pageprops") or {}).get("disambiguation") is not None:
        return None
    text = re.sub(r"\s+", " ", (page.get("extract") or "")).strip()
    return text[:900] or None


# ------------------------------------------------------------------ apply to the catalog


def apply_facts(movie: Movie, f: dict, page: dict | None, wikidata_taken: set[str]) -> None:
    if f["qid"] not in wikidata_taken:
        movie.wikidata_id = f["qid"]
        wikidata_taken.add(f["qid"])
    movie.original_language = movie.original_language or f["language"]
    if not movie.director and f["directors"]:
        movie.director = ", ".join(f["directors"])
    movie.runtime = movie.runtime or f["runtime"]
    movie.release_date = movie.release_date or f["release_date"]
    if page is not None:
        movie.wiki_title = page["title"]
        poster = poster_from_page(page)
        if poster and movie.poster_source != "tmdb":
            movie.poster_path, movie.poster_source = poster, "wikipedia"
        summary = summary_from_page(page)
        if summary and movie.overview_source != "tmdb":
            movie.overview, movie.overview_source = summary, "wikipedia"


def sync(db: Session, client: WikiClient | None = None, recent: int = 150, limit: int | None = None) -> dict:
    """Enrich the MovieLens catalog and add recent box-office films. Idempotent."""
    client = client or WikiClient()
    movies = db.scalars(select(Movie).where(Movie.imdb_id.is_not(None)).order_by(Movie.ml_rating_count.desc(), Movie.id)).all()
    if limit:
        movies = movies[:limit]
    by_tt: dict[str, Movie] = {}
    for m in movies:
        tt = imdb_tt(m.imdb_id)
        if tt:
            by_tt.setdefault(tt, m)

    box = fetch_box_office(client, recent) if recent else []
    box_tt = [b["imdb"] for b in box]
    facts = fetch_facts(client, list(by_tt) + [t for t in box_tt if t not in by_tt])

    titles = sorted({f["article"] for f in facts.values() if f["article"]})
    pages = client.pages(titles)
    log.info("wikipedia pages: %d of %d", len(pages), len(titles))

    wikidata_taken = set(db.scalars(select(Movie.wikidata_id).where(Movie.wikidata_id.is_not(None))))
    stats = {"enriched": 0, "posters": 0, "summaries": 0, "languages": 0, "new_movies": 0, "box_office": 0}

    for tt, m in by_tt.items():
        f = facts.get(tt)
        if not f:
            continue
        if m.wikidata_id == f["qid"]:
            wikidata_taken.discard(f["qid"])
        apply_facts(m, f, pages.get(f["article"]) if f["article"] else None, wikidata_taken)
        stats["enriched"] += 1
    db.flush()

    # Recent box-office films: merge by Wikidata id, then IMDb id, then TMDB id; otherwise insert.
    collection_ids: list[int] = []
    for b in box:
        f = facts.get(b["imdb"])
        if not f or not f["label"]:
            continue
        digits = b["imdb"].removeprefix("tt").lstrip("0")
        m = (
            db.scalar(select(Movie).where(Movie.wikidata_id == f["qid"]))
            or db.scalar(select(Movie).where(Movie.imdb_id.in_([digits, digits.zfill(7)])))
            or (db.scalar(select(Movie).where(Movie.tmdb_id == f["tmdb_id"])) if f["tmdb_id"] else None)
        )
        if m is None:
            m = Movie(title=f["label"], source="wikidata", imdb_id=digits, collections="",
                      genres="|".join(f["genres"]), year=int(f["release_date"][:4]) if f["release_date"] else None)
            if f["tmdb_id"] and not db.scalar(select(Movie.id).where(Movie.tmdb_id == f["tmdb_id"])):
                m.tmdb_id = f["tmdb_id"]
            db.add(m)
            stats["new_movies"] += 1
        elif m.source == "wikidata":
            m.title, m.genres = f["label"], "|".join(f["genres"]) or m.genres
        if m.source == "wikidata" and f.get("keywords"):
            m.keywords_json = json.dumps(f["keywords"])
        apply_facts(m, f, pages.get(f["article"]) if f["article"] else None, wikidata_taken)
        m.box_office_usd = b["box_office_usd"]
        db.flush()
        if m.id not in collection_ids:
            collection_ids.append(m.id)

    for m in db.scalars(select(Movie).where(Movie.collections.like(f"%{BOX_OFFICE_COLLECTION}%"))):
        m.collections = "|".join(c for c in m.collections.split("|") if c and c != BOX_OFFICE_COLLECTION)
    for m in db.scalars(select(Movie).where(Movie.id.in_(collection_ids))):
        m.collections = "|".join(sorted(set(filter(None, m.collections.split("|"))) | {BOX_OFFICE_COLLECTION}))
    set_state(db, f"collection:{BOX_OFFICE_COLLECTION}", {
        "movie_ids": collection_ids, "synced_at": datetime.now(timezone.utc).isoformat(), "region": None, "source": "wikidata",
    })
    stats["box_office"] = len(collection_ids)
    db.commit()

    count = lambda cond: db.scalar(select(func.count()).select_from(Movie).where(cond))
    stats["posters"] = count(Movie.poster_source == "wikipedia")
    stats["summaries"] = count(Movie.overview_source == "wikipedia")
    stats["languages"] = count(Movie.original_language.is_not(None))
    return stats


def _commons_thumb_url(commons_uri: str | None) -> str | None:
    """Convert a Wikidata Special:FilePath URI into a clean HTTPS Wikimedia URL."""
    if not commons_uri:
        return None
    url = clean_image_url(commons_uri.replace("http://", "https://", 1))
    name = url.rsplit("/", 1)[-1].lower()
    if any(bad in name for bad in _BAD_IMAGE_HINTS):
        return None
    return url


def tvmaze_poster(id_type: str, value: str) -> str | None:
    """Poster of a series matched by its IMDb or TheTVDB id, or None."""
    try:
        r = requests.get(TVMAZE_LOOKUP, params={id_type: value}, headers={"User-Agent": USER_AGENT}, timeout=15)
        time.sleep(0.6)  # TVmaze allows 20 calls per 10 seconds
        return ((r.json() or {}).get("image") or {}).get("medium") if r.status_code == 200 else None
    except (requests.RequestException, ValueError) as e:
        log.warning("TVmaze lookup %s=%s failed: %s", id_type, value, e)
        return None


def fill_missing_posters(db: Session, client: WikiClient | None = None) -> dict:
    """Fill missing posters across movies and dramas using ID-matched Wikipedia + Wikidata sources.

    1. Re-evaluate existing English Wikipedia pages (recovers UK quad / square / drama posters).
    2. Match movies missing an English Wikipedia article via Wikidata TMDB id (wdt:P4947).
    3. For items still missing a poster that have a Wikidata id, check Wikimedia Commons P3383
       (film poster) and other-language Wikipedia sitelinks (FALLBACK_WIKI_LANGS).
    4. For TV series, look the IMDb / TheTVDB id up on TVmaze.
    """
    client = client or WikiClient()
    missing = db.scalars(
        select(Movie).where((Movie.poster_path.is_(None)) | (Movie.poster_path == ""), Movie.source != "world")
    ).all()
    before = len(missing)
    stats = {"missing_before": before, "from_enwiki": 0, "from_tmdb_match": 0, "from_commons": 0, "from_other_wiki": 0}

    # Pass 1: existing English Wikipedia titles
    with_en = [m for m in missing if m.wiki_title]
    if with_en:
        pages = client.pages(sorted({m.wiki_title for m in with_en}))
        for m in with_en:
            page = pages.get(m.wiki_title)
            if not page:
                continue
            poster = poster_from_page(page)
            if poster and m.poster_source != "tmdb":
                m.poster_path, m.poster_source = poster, "wikipedia"
                stats["from_enwiki"] += 1
            if not m.overview:
                summary = summary_from_page(page)
                if summary and m.overview_source != "tmdb":
                    m.overview, m.overview_source = summary, "wikipedia"
        db.flush()

    # Pass 2: TMDB id -> Wikidata for movies without wiki_title
    still = [m for m in missing if not m.poster_path]
    need_tmdb = [m for m in still if not m.wiki_title and m.tmdb_id]
    if need_tmdb:
        tmdb_facts = fetch_facts_by_tmdb(client, sorted({int(m.tmdb_id) for m in need_tmdb}))
        articles = sorted({f["article"] for f in tmdb_facts.values() if f["article"]})
        pages = client.pages(articles) if articles else {}
        wikidata_taken = set(db.scalars(select(Movie.wikidata_id).where(Movie.wikidata_id.is_not(None))))
        for m in need_tmdb:
            f = tmdb_facts.get(int(m.tmdb_id))
            if not f:
                continue
            if m.wikidata_id == f["qid"]:
                wikidata_taken.discard(f["qid"])
            had_poster = bool(m.poster_path)
            apply_facts(m, f, pages.get(f["article"]) if f["article"] else None, wikidata_taken)
            if not had_poster and m.poster_path:
                stats["from_tmdb_match"] += 1
        db.flush()

    # Pass 3: Wikidata P3383 film poster + non-English Wikipedia sitelinks
    still = [m for m in missing if not m.poster_path and m.wikidata_id]
    if still:
        by_qid = {m.wikidata_id: m for m in still}
        qids = list(by_qid)
        lang_queues: dict[str, list[tuple[str, str]]] = {lang: [] for lang in FALLBACK_WIKI_LANGS}
        for i in range(0, len(qids), 60):
            chunk = qids[i : i + 60]
            rows = client.sparql(FALLBACK_POSTER_QUERY % (
                " ".join(f"wd:{q}" for q in chunk), ", ".join(f"<https://{x}.wikipedia.org/>" for x in FALLBACK_WIKI_LANGS)))
            for r in rows:
                qid = r["film"].rsplit("/", 1)[1]
                m = by_qid.get(qid)
                if m is None or m.poster_path:
                    continue
                commons_url = _commons_thumb_url(r.get("commons_poster"))
                if commons_url:
                    m.poster_path, m.poster_source = commons_url, "wikipedia"
                    stats["from_commons"] += 1
                    continue
                sitelinks = _split(r.get("sitelinks"))
                by_lang: dict[str, str] = {}
                for url in sitelinks:
                    match = re.match(r"https://([a-z]{2})\.wikipedia\.org/wiki/(.+)", url)
                    if match:
                        by_lang[match.group(1)] = unquote(match.group(2)).replace("_", " ")
                for lang in FALLBACK_WIKI_LANGS:
                    if lang in by_lang:
                        lang_queues[lang].append((qid, by_lang[lang]))
        db.flush()

        for lang in FALLBACK_WIKI_LANGS:
            pending = [(qid, t) for qid, t in lang_queues[lang] if not by_qid[qid].poster_path]
            if not pending:
                continue
            api_url = f"https://{lang}.wikipedia.org/w/api.php"
            pages = client.page_images(sorted({t for _, t in pending}), api_url=api_url)
            for qid, title in pending:
                m = by_qid[qid]
                if m.poster_path:
                    continue
                page = pages.get(title)
                if not page:
                    continue
                poster = poster_from_page(page)
                if poster and m.poster_source != "tmdb":
                    m.poster_path, m.poster_source = poster, "wikipedia"
                    stats["from_other_wiki"] += 1
        db.flush()

    # Pass 4: TV series by IMDb / TheTVDB id on TVmaze
    stats["from_tvmaze"] = 0
    series = {m.wikidata_id: m for m in missing if m.kind == "series" and not m.poster_path and m.wikidata_id}
    if series:
        for r in client.sparql(TV_IDS_QUERY % " ".join(f"wd:{q}" for q in series)):
            m = series.get(r["film"].rsplit("/", 1)[1])
            if m is None or m.poster_path:
                continue
            for key, value in (("imdb", r.get("imdb")), ("thetvdb", r.get("tvdb"))):
                url = tvmaze_poster(key, value) if value else None
                if url:
                    m.poster_path, m.poster_source = url, "tvmaze"
                    stats["from_tvmaze"] += 1
                    break

    db.commit()
    stats["missing_after"] = db.scalar(
        select(func.count()).select_from(Movie).where(
            (Movie.poster_path.is_(None)) | (Movie.poster_path == ""), Movie.source != "world")
    )
    stats["filled_total"] = before - stats["missing_after"]
    stats["with_poster_total"] = db.scalar(
        select(func.count()).select_from(Movie).where(Movie.poster_path.is_not(None), Movie.poster_path != "")
    )
    return stats
