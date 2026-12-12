"""Step 1b — cast & crew for every MovieLens movie, from Wikidata (free, no API key).

Films are matched by IMDb ID only (MovieLens links.csv -> Wikidata P345), never by title.
People are identified by their Wikidata ID (e.g. Q41422 = Christopher Nolan), so two
people who share a name never merge.

Roles collected (Wikidata property -> group used as a model feature):
  cast            P161 cast member, P725 voice actor   (top 8 per film, see below)
  director        P57
  writer          P58 screenwriter
  producer        P162 producer, P1431 executive producer
  studio          P272 production company
  composer        P86
  crew            P344 director of photography, P1040 film editor
  casting         P3092 crew member with role "casting director" (Q1049296)
Casting directors are rarely recorded on Wikidata (about 100 films in all), so they are
shown in the app but are not a model feature.

Cast lists can be very long (Forrest Gump lists 118 people) and Wikidata does not store
billing order, so each film keeps its 8 best-known cast members, ranked by the number of
Wikipedia language editions with an article about them (Wikidata "sitelinks").

Credits are static film metadata (who made the film), not user behaviour, so using them
does not leak anything from the validation or test periods.

Run:  python -m ml.credits      (after python -m ml.preprocess)
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from ml.config import CACHE_DIR, PROCESSED_DIR, ensure_dirs

log = logging.getLogger(__name__)
SPARQL_URL = "https://query.wikidata.org/sparql"
USER_AGENT = "CineMatch-student-project/1.0 (educational, non-commercial)"
CREDITS_FILE = PROCESSED_DIR / "credits.csv"
REPORT_FILE = PROCESSED_DIR / "credits_report.json"

# property -> (feature group, role label shown in the app)
ROLES: dict[str, tuple[str, str]] = {
    "P161": ("cast", "Cast"),
    "P725": ("cast", "Voice cast"),
    "P57": ("director", "Director"),
    "P58": ("writer", "Screenwriter"),
    "P162": ("producer", "Producer"),
    "P1431": ("producer", "Executive producer"),
    "P272": ("studio", "Production company"),
    "P86": ("composer", "Composer"),
    "P344": ("crew", "Cinematographer"),
    "P1040": ("crew", "Film editor"),
}
GROUPS = ("cast", "director", "writer", "producer", "studio", "composer", "crew", "casting")
LIMITS = {"cast": 8, "director": 3, "writer": 4, "producer": 6, "studio": 3, "composer": 2, "crew": 4, "casting": 2}
BATCH = 50
WORKERS = 4

QUERY = """
SELECT ?imdb ?prop ?person ?name ?links WHERE {
  VALUES ?imdb { %s }
  VALUES ?prop { %s }
  ?film wdt:P345 ?imdb ; ?prop ?person .
  ?person wikibase:sitelinks ?links .
  OPTIONAL { ?person rdfs:label ?le FILTER(LANG(?le) = "en") }
  OPTIONAL { ?person rdfs:label ?lm FILTER(LANG(?lm) = "mul") }
  BIND(COALESCE(?le, ?lm) AS ?name)
}
"""


class CreditsClient:
    """Wikidata SPARQL with a file cache (14 days) and polite retries on 429/5xx."""

    def __init__(self, cache_dir: Path | None = None, ttl_hours: int = 24 * 14, http: requests.Session | None = None):
        self.cache = cache_dir or CACHE_DIR / "wiki_credits"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_hours * 3600
        self.http = http or requests.Session()
        self.http.headers["User-Agent"] = USER_AGENT

    def sparql(self, query: str) -> list[dict]:
        key = hashlib.sha256(query.encode()).hexdigest()[:32]
        path = self.cache / f"{key}.json"
        if path.exists() and time.time() - path.stat().st_mtime < self.ttl:
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data, delay = None, 2.0
            for attempt in range(6):
                try:
                    r = self.http.get(SPARQL_URL, params={"query": query, "format": "json"}, timeout=120)
                except requests.RequestException as e:
                    if attempt == 5:
                        raise RuntimeError(f"Wikidata network error: {e}") from e
                    time.sleep(delay)
                    delay *= 2
                    continue
                if r.status_code == 200:
                    data = r.json()
                    path.write_text(json.dumps(data), encoding="utf-8")
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(float(r.headers.get("Retry-After", delay)), 60))
                    delay *= 2
                    continue
                raise RuntimeError(f"Wikidata returned {r.status_code}: {r.text[:200]}")
            if data is None:
                raise RuntimeError("Wikidata kept failing after retries")
        return [{k: v["value"] for k, v in b.items()} for b in data["results"]["bindings"]]


def imdb_tt(raw) -> str | None:
    """MovieLens stores IMDb ids as digits ('0114709'); Wikidata uses 'tt0114709'."""
    if raw is None or pd.isna(raw):
        return None
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    return f"tt{int(digits):07d}" if digits else None


def fetch_credits(imdb_ids: list[str], client: CreditsClient | None = None, progress: bool = False) -> pd.DataFrame:
    """Return one row per (imdb, group, person): imdb, group, role, person_id, name, sitelinks, rank.

    `rank` is the person's position within the film's group (0 = best known); groups are
    cut to LIMITS. A person credited twice in one group (e.g. producer AND executive
    producer) keeps one row, with both role labels joined.
    """
    client = client or CreditsClient()
    ids = sorted({i for i in imdb_ids if i})
    props = " ".join(f"wdt:{p}" for p in ROLES)
    chunks = [ids[s:s + BATCH] for s in range(0, len(ids), BATCH)]
    rows = []

    def one(chunk):
        return client.sparql(QUERY % (" ".join(f'"{t}"' for t in chunk), props))

    # Wikidata allows 5 parallel queries per client; 4 leaves headroom. Results keep batch order.
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for n, result in enumerate(pool.map(one, chunks), 1):
            for r in result:
                prop = r["prop"].rsplit("/", 1)[1]
                if prop not in ROLES or not r.get("name"):
                    continue
                group, role = ROLES[prop]
                rows.append({"imdb": r["imdb"], "group": group, "role": role, "person_id": r["person"].rsplit("/", 1)[1],
                             "name": r["name"], "sitelinks": int(r.get("links", 0))})
            if progress and (n % 10 == 0 or n == len(chunks)):
                print(f"  credits: {min(n * BATCH, len(ids))}/{len(ids)} films queried, {len(rows):,} credits so far", flush=True)
    rows += fetch_casting(ids, client)
    return rank_credits(rows, "imdb")


def rank_credits(rows: list[dict], key: str) -> pd.DataFrame:
    """Merge duplicate roles, rank people by fame (sitelinks) within each title + group, apply LIMITS."""
    cols = [key, "group", "role", "person_id", "name", "sitelinks", "rank"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df = (df.groupby([key, "group", "person_id"], as_index=False)
            .agg(role=("role", lambda s: " / ".join(sorted(set(s)))), name=("name", "first"), sitelinks=("sitelinks", "max")))
    df = df.sort_values([key, "group", "sitelinks", "name"], ascending=[True, True, False, True])
    df["rank"] = df.groupby([key, "group"]).cumcount()
    df = df[df["rank"] < df["group"].map(LIMITS)]
    return df[cols].reset_index(drop=True)


QID_QUERY = """
SELECT ?film ?prop ?person ?name ?links WHERE {
  VALUES ?film { %s }
  VALUES ?prop { %s }
  ?film ?prop ?person .
  ?person wikibase:sitelinks ?links .
  OPTIONAL { ?person rdfs:label ?le FILTER(LANG(?le) = "en") }
  OPTIONAL { ?person rdfs:label ?lm FILTER(LANG(?lm) = "mul") }
  BIND(COALESCE(?le, ?lm) AS ?name)
}
"""


def fetch_credits_by_qid(qids: list[str], client: CreditsClient | None = None) -> pd.DataFrame:
    """Same roles and ranking as fetch_credits, for titles identified by Wikidata id (e.g. TV series)."""
    client = client or CreditsClient()
    ids = sorted(set(qids))
    props = " ".join(f"wdt:{p}" for p in ROLES)
    chunks = [ids[s:s + BATCH] for s in range(0, len(ids), BATCH)]
    rows = []

    def one(chunk):
        return client.sparql(QID_QUERY % (" ".join(f"wd:{q}" for q in chunk), props))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for result in pool.map(one, chunks):
            for r in result:
                prop = r["prop"].rsplit("/", 1)[1]
                if prop in ROLES and r.get("name"):
                    group, role = ROLES[prop]
                    rows.append({"qid": r["film"].rsplit("/", 1)[1], "group": group, "role": role,
                                 "person_id": r["person"].rsplit("/", 1)[1], "name": r["name"], "sitelinks": int(r.get("links", 0))})
    return rank_credits(rows, "qid")


CASTING_QUERY = """
SELECT ?imdb ?person ?name ?links WHERE {
  VALUES ?imdb { %s }
  ?film wdt:P345 ?imdb ; p:P3092 ?st .
  ?st ps:P3092 ?person ; pq:P3831 wd:Q1049296 .
  ?person wikibase:sitelinks ?links .
  OPTIONAL { ?person rdfs:label ?le FILTER(LANG(?le) = "en") }
  OPTIONAL { ?person rdfs:label ?lm FILTER(LANG(?lm) = "mul") }
  BIND(COALESCE(?le, ?lm) AS ?name)
}
"""


def fetch_casting(ids: list[str], client: CreditsClient) -> list[dict]:
    """Casting directors (crew member P3092 with role Q1049296). Sparse on Wikidata, so shown in
    the app but not used as a model feature."""
    rows = []
    for s in range(0, len(ids), 400):
        for r in client.sparql(CASTING_QUERY % " ".join(f'"{t}"' for t in ids[s:s + 400])):
            if r.get("name"):
                rows.append({"imdb": r["imdb"], "group": "casting", "role": "Casting director",
                             "person_id": r["person"].rsplit("/", 1)[1], "name": r["name"], "sitelinks": int(r.get("links", 0))})
    return rows


def run(limit: int | None = None) -> dict:
    ensure_dirs()
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv", dtype={"imdbId": "string"})
    movies["imdb"] = movies["imdbId"].map(imdb_tt)
    movies = movies.dropna(subset=["imdb"])
    if limit:
        movies = movies.head(limit)
    t0 = time.perf_counter()
    print(f"fetching cast & crew from Wikidata for {len(movies):,} movies (matched by IMDb id)", flush=True)
    credits = fetch_credits(movies["imdb"].tolist(), progress=True)
    df = credits.merge(movies[["movieId", "imdb"]], on="imdb", how="inner")
    df = df[["movieId", "group", "role", "person_id", "name", "sitelinks", "rank"]].sort_values(["movieId", "group", "rank"])
    df.to_csv(CREDITS_FILE, index=False)
    per_movie = df.groupby("movieId")["group"].agg(set)
    report = {
        "source": "Wikidata SPARQL (query.wikidata.org), matched by IMDb id",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "movies_queried": int(len(movies)),
        "movies_with_any_credit": int(df["movieId"].nunique()),
        "credits": int(len(df)),
        "unique_people": int(df["person_id"].nunique()),
        "movies_with_group": {g: int(sum(g in s for s in per_movie)) for g in GROUPS},
        "limits_per_film": LIMITS,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N movies (smoke test)")
    run(ap.parse_args().limit)
