"""World film catalog from Wikidata + Wikipedia (free, no API key).

What it collects: every item Wikidata classes as a film (feature, television, animated, anime,
documentary, silent) plus everything English Wikipedia lists as a film of 2025-2029 or as an
upcoming film. Short films and pornographic films are left out.

Thailand is excluded at the user's request: a film with Thailand among its countries of origin,
Thai among its original languages, or listed by Wikipedia as a Thai(-language) film is dropped.

Titles are identified by ID only (Wikidata, IMDb, TMDB), never matched by name. They have no
MovieLens ratings, so they never affect training or evaluation.

The download is resumable: each step appends to a JSONL file in data/cache/world and skips what
is already there. Delete that folder to start afresh.

Run:  python -m app.manage sync-world            # download, then import
      python -m app.manage sync-world --refresh  # only the new/upcoming lists, then import
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import requests
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Credit, Movie
from app.tmdb import set_state
from app.wiki import (SPARQL_URL, USER_AGENT, WIKI_API, WikiError, map_genres, pick_language, poster_from_page,
                      summary_from_page, title_from_article)
from ml.credits import fetch_credits_by_qid

log = logging.getLogger("cinematch.world")

WORLD_SOURCE = "world"  # Movie.source of titles added here
FILM_TYPES = {
    "Q11424": "film", "Q24869": "feature film", "Q506240": "television film", "Q202866": "animated film",
    "Q29168811": "animated feature film", "Q93204": "documentary film", "Q226730": "silent film",
    "Q20650540": "anime film",
}
SHORT_FILM = "Q24862"
EXCLUDED_COUNTRY, EXCLUDED_LANGUAGE = "TH", "th"
THAI_CATEGORIES = ("Thai films", "Thai-language films")
ADULT = re.compile(r"porn|hentai|adult film|adult video", re.I)
FIRST_LIST_YEAR = 2025
FACT_WORKERS = 2  # the query service allows 60 seconds of computing per minute; more workers only get throttled

# One row per value (no cross products), so big batches stay fast.
FACTS_QUERY = """
SELECT ?f ?p ?v WHERE {
  VALUES ?f { %s }
  { ?f rdfs:label ?v FILTER(LANG(?v) = "en") BIND("label" AS ?p) }
  UNION { ?f rdfs:label ?v FILTER(LANG(?v) = "mul") BIND("mul" AS ?p) }
  UNION { ?f wdt:P1476 ?v BIND("original" AS ?p) }
  UNION { ?f wikibase:sitelinks ?v BIND("links" AS ?p) }
  UNION { ?v schema:about ?f ; schema:isPartOf <https://en.wikipedia.org/> BIND("article" AS ?p) }
  UNION { ?f wdt:P31 ?v BIND("type" AS ?p) }
  UNION { ?f wdt:P136 ?v BIND("genre" AS ?p) }
  UNION { ?f wdt:P495/wdt:P297 ?v BIND("country" AS ?p) }
  UNION { ?f wdt:P364 ?l . ?l wdt:P218 ?v BIND("lang" AS ?p) }
  UNION { ?f wdt:P57 ?d . ?d rdfs:label ?v FILTER(LANG(?v) = "en") BIND("director" AS ?p) }
  UNION { ?f wdt:P2047 ?v BIND("runtime" AS ?p) }
  UNION { ?f wdt:P345 ?v BIND("imdb" AS ?p) }
  UNION { ?f wdt:P4947 ?v BIND("tmdb" AS ?p) }
  UNION { ?f p:P577/psv:P577 ?n . ?n wikibase:timeValue ?t ; wikibase:timePrecision ?pr
          BIND(CONCAT(STR(?t), "|", STR(?pr)) AS ?v) BIND("date" AS ?p) }
}
"""


# ------------------------------------------------------------------ download helpers


class Fetcher:
    """Polite HTTP: backs off on 429/5xx. Wikipedia allows about 10 anonymous API calls a minute, so
    calls are spaced to stay below that; the Wikidata Query Service allows five parallel queries per
    client, of which FACT_WORKERS are used."""

    def __init__(self, cache_dir: Path | None = None, http: requests.Session | None = None, gap: float = 0.1,
                 wiki_gap: float = 6.3):
        self.dir = (cache_dir or get_settings().cache_dir) / "world"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.http = http or requests.Session()
        if http is None:
            self.http.headers["User-Agent"] = USER_AGENT
        self.gap, self.wiki_gap, self._last_wiki = gap, wiki_gap, 0.0

    def request(self, method: str, url: str, **kw) -> requests.Response:
        delay = 3.0
        last = ""
        for _ in range(7):
            time.sleep(self.gap)
            try:
                r = self.http.request(method, url, timeout=120, **kw)
                if r.status_code == 200:
                    return r
                last = f"{r.status_code} {r.text[:120]!r}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise WikiError(f"{url}: {last}")
                retry = r.headers.get("Retry-After", "")
                wait = float(retry) if retry.isdigit() else delay
            except requests.RequestException as e:
                last, wait = str(e)[:160], delay
            log.warning("retrying in %.0fs: %s", min(wait, 120), last)
            time.sleep(min(wait, 120))
            delay *= 2
        raise WikiError(f"{url} kept failing: {last}")

    def csv(self, query: str) -> list[dict]:
        r = self.request("POST", SPARQL_URL, data={"query": query}, headers={"Accept": "text/csv"})
        text = r.content.decode("utf-8")
        # a query that fails half-way still returns 200, with a Java stack trace after the partial rows
        if re.search(r"^\s+at [\w.$]+\(|java\.[\w.]+Exception", text, re.M):
            raise WikiError("the server stopped half-way through the answer")
        return list(csv.DictReader(io.StringIO(text)))

    def wiki(self, **params) -> dict:
        time.sleep(max(0.0, self._last_wiki + self.wiki_gap - time.time()))
        r = self.request("GET", WIKI_API, params={"action": "query", "format": "json", "formatversion": 2, "maxlag": 10, **params})
        self._last_wiki = time.time()
        return r.json()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a line cut short by an interrupted run is fetched again
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp.replace(path)


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


# ------------------------------------------------------------------ step 1: which films


def fetch_ids(f: Fetcher, refresh: bool = False) -> list[str]:
    """Every Wikidata id whose class is one of FILM_TYPES (short films excluded)."""
    path = f.dir / "ids.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    ids: dict[str, None] = {}
    for t, name in FILM_TYPES.items():
        rows = f.csv(f"SELECT ?f WHERE {{ ?f wdt:P31 wd:{t} }}")
        ids.update(dict.fromkeys(_qid(r["f"]) for r in rows))
        log.info("%s: %d items (total %d)", name, len(rows), len(ids))
    path.write_text(json.dumps(list(ids)))
    return list(ids)


def category_members(f: Fetcher, category: str, subcats: bool = False) -> tuple[dict[str, str], list[str], list[str]]:
    """({wikidata id: article title}, subcategory names, articles without a Wikidata id)."""
    found, subs, orphans = {}, [], []
    cont: dict = {}
    while True:
        data = f.wiki(generator="categorymembers", gcmtitle=f"Category:{category}", gcmlimit=500,
                      gcmtype="page|subcat" if subcats else "page", prop="pageprops", ppprop="wikibase_item", **cont)
        for p in data.get("query", {}).get("pages", []):
            if p["ns"] == 14:
                subs.append(p["title"].removeprefix("Category:"))
            elif p["ns"] == 0 and not p["title"].startswith("List"):
                qid = (p.get("pageprops") or {}).get("wikibase_item")
                if qid:
                    found[qid] = p["title"]
                elif p["title"] not in orphans:
                    orphans.append(p["title"])
        cont = data.get("continue") or {}
        if not cont:
            return found, sorted(set(subs)), [t for t in orphans if t not in found.values()]


def fetch_lists(f: Fetcher, refresh: bool = False) -> dict:
    """Wikipedia's film lists: {"year": {qid: year}, "titles": {qid: article}, "upcoming": [qid], "thai": [qid]}."""
    path = f.dir / "lists.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    years: dict[str, int] = {}
    titles: dict[str, str] = {}
    for y in range(FIRST_LIST_YEAR, date.today().year + 4):
        members, _, _ = category_members(f, f"{y} films")
        titles |= members
        for q in members:
            years.setdefault(q, y)
        log.info("Wikipedia '%d films': %d", y, len(members))
    upcoming, _, _ = category_members(f, "Upcoming films")
    thai: dict[str, str] = {}
    for cat in THAI_CATEGORIES:
        members, subs, _ = category_members(f, cat, subcats=True)
        thai.update(members)
        for sub in subs:
            if "film" in sub.lower():
                thai.update(category_members(f, sub)[0])
    log.info("Wikipedia: %d upcoming, %d Thai (excluded)", len(upcoming), len(thai))
    out = {"year": years, "titles": titles | upcoming, "upcoming": sorted(upcoming), "thai": sorted(thai),
           "fetched_at": datetime.now(timezone.utc).isoformat()}
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


# ------------------------------------------------------------------ step 2: facts


def fetch_facts(f: Fetcher, ids: list[str], batch: int = 400, on_facts: Callable[[list[dict]], None] = lambda facts: None) -> None:
    """Append raw facts for ids that are not in facts.jsonl yet. Halves a batch that times out."""
    path = f.dir / "facts.jsonl"
    have = {r["q"] for r in _read_jsonl(path)}
    todo = [q for q in ids if q not in have]
    log.info("facts: %d cached, %d to fetch", len(ids) - len(todo), len(todo))
    t0, done = time.time(), 0
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def one(chunk: list[str]) -> list[dict]:
        try:
            return _facts_for(f, chunk)
        except WikiError as e:  # not cached, so the next run tries these again
            log.error("skipped %d films for now: %s", len(chunk), e)
            return []

    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(FACT_WORKERS) as pool:
        # results are written by this thread only, a window at a time so memory stays flat
        for w in range(0, len(chunks), FACT_WORKERS * 10):
            for facts in pool.map(one, chunks[w:w + FACT_WORKERS * 10]):
                fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in facts)
                on_facts(facts)
                done += len(facts)
            fh.flush()
            rate = max(done, 1) / (time.time() - t0)
            log.info("facts: %d/%d (%.0f/s, ~%.0f min left)", done, len(todo), rate, (len(todo) - done) / rate / 60)


def _facts_for(f: Fetcher, chunk: list[str]) -> list[dict]:
    facts: dict[str, dict] = {q: {"q": q} for q in chunk}
    try:
        rows = f.csv(FACTS_QUERY % " ".join(f"wd:{q}" for q in chunk))
        if any(_qid(r["f"] or "") not in facts or not r["p"] or r["v"] is None for r in rows):
            raise WikiError("garbled rows in the answer")
    except WikiError as e:
        if len(chunk) <= 25:
            raise
        log.warning("splitting a batch of %d: %s", len(chunk), e)
        mid = len(chunk) // 2
        return _facts_for(f, chunk[:mid]) + _facts_for(f, chunk[mid:])
    for r in rows:
        v = _qid(r["v"]) if r["p"] in ("type", "genre") else r["v"]
        vals = facts[_qid(r["f"])].setdefault(r["p"], [])
        if v not in vals:
            vals.append(v)
    return list(facts.values())


def fetch_genre_labels(f: Fetcher, facts: list[dict]) -> dict[str, str]:
    path = f.dir / "genres.json"
    labels = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    need = sorted({g for r in facts for g in r.get("genre", [])} - set(labels))
    for i in range(0, len(need), 400):
        rows = f.csv('SELECT ?g ?l WHERE { VALUES ?g { %s } ?g rdfs:label ?l FILTER(LANG(?l) = "en") }'
                     % " ".join(f"wd:{g}" for g in need[i:i + 400]))
        got = {_qid(r["g"]): r["l"] for r in rows}
        labels.update({g: got.get(g, "") for g in need[i:i + 400]})
    path.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    return labels


TITLE_LANGUAGES = ("es", "fr", "de", "it", "pt", "nl", "da", "sv", "nb", "nn", "fi", "pl", "cs", "sk", "hu", "ro", "tr", "id", "ca", "gl")


def pick_title(labels: dict[str, str], languages: list[str]) -> str | None:
    """Title for a film without an English one: in its own language if known, else in a widely read
    language, else whatever exists. Welsh comes last because those labels are machine-translated."""
    order = [*languages, *TITLE_LANGUAGES, *sorted(set(labels) - {"cy"}), "cy"]
    return next((labels[x] for x in order if labels.get(x)), None)


def fetch_native_titles(f: Fetcher, facts: list[dict], batch: int = 400) -> None:
    """Append {q, title} to titles.jsonl for films that have no English label, original title or article."""
    path = f.dir / "titles.jsonl"
    have = {r["q"] for r in _read_jsonl(path)}
    todo = {r["q"]: r.get("lang", []) for r in facts
            if r["q"] not in have and not any(r.get(k) for k in ("label", "mul", "original", "article"))}
    log.info("native titles: %d to fetch", len(todo))
    ids = list(todo)

    def one(chunk: list[str]) -> list[dict]:
        labels: dict[str, dict[str, str]] = {q: {} for q in chunk}
        try:
            for r in f.csv("SELECT ?f ?l (LANG(?l) AS ?g) WHERE { VALUES ?f { %s } ?f rdfs:label ?l }" % " ".join(f"wd:{q}" for q in chunk)):
                labels[_qid(r["f"])][r["g"]] = r["l"]
        except (WikiError, KeyError) as e:
            log.error("skipped %d titles for now: %s", len(chunk), e)
            return []
        return [{"q": q, "title": pick_title(v, todo[q])} for q, v in labels.items()]

    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(FACT_WORKERS) as pool:
        for rows in pool.map(one, [ids[i:i + batch] for i in range(0, len(ids), batch)]):
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            fh.flush()


# ------------------------------------------------------------------ step 3: posters


def fetch_posters(f: Fetcher, titles: list[str], batch: int = 50) -> None:
    """Append {title, poster url or null} to images.jsonl for articles that are not in it yet."""
    path = f.dir / "images.jsonl"
    have = {r["t"] for r in _read_jsonl(path)}
    todo = [t for t in titles if t not in have]
    log.info("posters: %d cached, %d to fetch", len(titles) - len(todo), len(todo))
    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            q = f.wiki(titles="|".join(chunk), prop="pageimages", piprop="original|thumbnail|name", pithumbsize=500,
                       pilicense="any", pilimit=batch, redirects=1).get("query", {})
            final = {t: t for t in chunk}
            for step in ("normalized", "redirects"):
                hop = {x["from"]: x["to"] for x in q.get(step, [])}
                final = {t: hop.get(cur, cur) for t, cur in final.items()}
            pages = {p["title"]: p for p in q.get("pages", []) if not p.get("missing")}
            for t in chunk:
                page = pages.get(final[t])
                fh.write(json.dumps({"t": t, "poster": poster_from_page(page) if page else None}, ensure_ascii=False) + "\n")
            fh.flush()
            n = i + len(chunk)
            if (i // batch) % 25 == 24:
                log.info("posters: %d/%d (~%.0f min left)", n, len(todo), (len(todo) - n) / n * (time.time() - t0) / 60)


# ------------------------------------------------------------------ facts -> catalog row


def parse_date(values: list[str] | None) -> str | None:
    """Earliest release date, only as exact as Wikidata knows it: "2027-03-05", "2027-03" or "2027"."""
    best = None
    for v in values or []:
        t, _, prec = v.partition("|")
        if not re.match(r"\d{4}-", t) or not prec.isdigit() or int(prec) < 9:
            continue
        s = t[:{9: 4, 10: 7}.get(int(prec), 10)]
        # "2026" and "2026-05-01" both start in 2026: prefer the more exact one within a year
        key = (s[:4], -len(s), s)
        if best is None or key < best[0]:
            best = (key, s)
    return best[1] if best else None


def to_row(r: dict, genre_labels: dict[str, str], lists: dict, native: dict[str, str] | None = None) -> tuple[dict | None, str | None]:
    """(catalog row, None) or (None, reason it was left out)."""
    q = r["q"]
    types = set(r.get("type", []))
    listed_year = lists["year"].get(q)
    upcoming = q in lists["_upcoming"]
    if q in lists["_thai"] or EXCLUDED_COUNTRY in r.get("country", []) or EXCLUDED_LANGUAGE in r.get("lang", []):
        return None, "thai"
    if not types & set(FILM_TYPES) and not (listed_year or upcoming):
        return None, "not a film"
    if SHORT_FILM in types:
        return None, "short film"
    labels = [g for g in (genre_labels.get(g, "") for g in r.get("genre", [])) if g]
    if any(ADULT.search(g) for g in labels):
        return None, "adult"
    article = title_from_article((r.get("article") or [None])[0])
    title = next((v[0] for k in ("label", "mul") if (v := r.get(k))), None)
    if title is None and article:
        title = re.sub(r"\s*\([^)]*\bfilm\)$", "", article)
    title = title or (r.get("original") or [None])[0] or (native or {}).get(q)
    if not title or re.fullmatch(r"Q\d+", title):
        return None, "no title"
    release = parse_date(r.get("date"))
    year = int(release[:4]) if release else listed_year
    if year is not None and not 1870 <= year <= 2100:
        release = year = None
    today = date.today().isoformat()
    if upcoming and release and len(release) < 10 and release < today[:len(release)]:
        release = year = None  # delayed or shelved: the announced month or year has passed
    original = (r.get("original") or [None])[0]
    runtimes = [float(x) for x in r.get("runtime", []) if re.fullmatch(r"\+?\d+(\.\d+)?", x) and 40 <= float(x) <= 900]
    imdb = next((x.removeprefix("tt").lstrip("0") for x in r.get("imdb", []) if re.fullmatch(r"tt\d+", x)), None)
    tmdb = next((int(x) for x in r.get("tmdb", []) if x.isdigit()), None)
    keywords = list(dict.fromkeys(re.sub(r"\s+film$", "", g.lower()) for g in labels))[:12]
    genres = map_genres(labels)
    if types & {"Q202866", "Q29168811", "Q20650540"} and "Animation" not in genres:
        genres.append("Animation")
    if "Q93204" in types and "Documentary" not in genres:
        genres.append("Documentary")
    countries = r.get("country", [])
    return {
        "wikidata_id": q, "title": title[:300], "alt_title": original[:300] if original and original != title else None,
        "genres": "|".join(genres), "keywords_json": json.dumps(keywords) if keywords else None,
        "year": year, "release_date": release, "runtime": round(min(runtimes)) if runtimes else None,
        "original_language": pick_language(r.get("lang", []), countries), "country": countries[0] if countries else None,
        "director": ", ".join(r.get("director", [])[:2])[:200] or None, "imdb_id": imdb, "tmdb_id": tmdb,
        "wiki_title": article, "wiki_sitelinks": int(float(r["links"][0])) if r.get("links") else 0,
        "collections": "upcoming" if upcoming else "", "source": WORLD_SOURCE, "kind": "movie",
    }, None


# ------------------------------------------------------------------ import


def import_world(db: Session, f: Fetcher) -> dict:
    """Insert or update world films. Titles already in the catalog (MovieLens etc.) are kept as they
    are; only an empty country / coverage value is filled in."""
    lists = fetch_lists(f)
    lists["_upcoming"], lists["_thai"] = set(lists["upcoming"]), set(lists["thai"])
    facts = {r["q"]: r for r in _read_jsonl(f.dir / "facts.jsonl")}
    genre_labels = fetch_genre_labels(f, list(facts.values()))
    native = {r["q"]: r["title"] for r in _read_jsonl(f.dir / "titles.jsonl") if r["title"]}
    pages = {r["t"]: r for r in _read_jsonl(f.dir / "images.jsonl")}

    known = db.execute(select(Movie.id, Movie.wikidata_id, Movie.imdb_id, Movie.tmdb_id, Movie.source, Movie.country,
                              Movie.wiki_sitelinks)).all()
    by_q = {m.wikidata_id: m for m in known if m.wikidata_id}
    by_imdb = {str(m.imdb_id).lstrip("0"): m for m in known if m.imdb_id and m.source != WORLD_SOURCE}
    by_tmdb = {m.tmdb_id: m for m in known if m.tmdb_id and m.source != WORLD_SOURCE}
    seen_imdb = set(by_imdb)
    seen_tmdb = {m.tmdb_id for m in known if m.tmdb_id}
    tmdb_owner = {m.tmdb_id: m.wikidata_id for m in known if m.tmdb_id}

    stats = {"listed": len(facts), "new": 0, "updated": 0, "already_in_catalog": 0, "skipped": {}}
    new, changed, fill = [], [], []
    now = datetime.now(timezone.utc)
    # best-covered first, so a duplicate IMDb/TMDB id stays with the better-known item
    for r in sorted(facts.values(), key=lambda r: -float((r.get("links") or [0])[0])):
        row, why = to_row(r, genre_labels, lists, native)
        if row is None:
            stats["skipped"][why] = stats["skipped"].get(why, 0) + 1
            continue
        old = by_q.get(row["wikidata_id"]) or by_imdb.get(row["imdb_id"]) or by_tmdb.get(row["tmdb_id"])
        if old is not None and old.source != WORLD_SOURCE:
            stats["already_in_catalog"] += 1
            if (old.country is None and row["country"]) or old.wiki_sitelinks is None:
                fill.append({"id": old.id, "country": old.country or row["country"],
                             "wiki_sitelinks": old.wiki_sitelinks if old.wiki_sitelinks is not None else row["wiki_sitelinks"]})
            continue
        if row["imdb_id"] in seen_imdb and old is None:
            stats["skipped"]["duplicate id"] = stats["skipped"].get("duplicate id", 0) + 1
            continue
        if row["imdb_id"]:
            seen_imdb.add(row["imdb_id"])
        if row["tmdb_id"] in seen_tmdb and tmdb_owner.get(row["tmdb_id"]) != row["wikidata_id"]:
            row["tmdb_id"] = None
        elif row["tmdb_id"]:
            seen_tmdb.add(row["tmdb_id"])
            tmdb_owner[row["tmdb_id"]] = row["wikidata_id"]
        page = pages.get(row["wiki_title"]) or {}
        if page.get("poster"):
            row |= {"poster_path": page["poster"], "poster_source": "wikipedia"}
        row["updated_at"] = now
        if old is None:
            new.append({"poster_path": None, "poster_source": None, "ml_rating_count": 0, **row})
        else:
            changed.append({"id": old.id, **row})
    for i in range(0, len(new), 5000):
        db.execute(insert(Movie), new[i:i + 5000])
    # rows with the same columns are updated together
    groups: dict[tuple, list[dict]] = {}
    for row in changed + fill:
        groups.setdefault(tuple(sorted(row)), []).append(row)
    for rows in groups.values():
        for i in range(0, len(rows), 5000):
            db.execute(update(Movie), rows[i:i + 5000])
    stats["new"], stats["updated"] = len(new), len(changed)
    set_state(db, "world_sync", {"synced_at": now.isoformat(), "stats": stats, "lists_fetched_at": lists["fetched_at"]})
    db.commit()
    return stats


def download(f: Fetcher, refresh: bool = False, min_links: int = 1) -> None:
    """Facts for every film, and posters for new/upcoming films plus every film whose article exists in
    at least `min_links` Wikipedia languages, best-covered first.

    Wikidata and Wikipedia are separate services with separate limits, so both are used at once."""
    ids = fetch_ids(f)
    facts_path, images = f.dir / "facts.jsonl", f.dir / "images.jsonl"
    coverage: dict[str, float] = {}  # article title -> number of Wikipedia language editions

    def note_articles(facts: list[dict]) -> None:
        for r in facts:
            n = float((r.get("links") or [0])[0])
            if r.get("article") and n >= min_links:
                coverage[title_from_article(r["article"][0])] = n

    def poster_round(limit: int | None = None) -> int:
        have = {r["t"] for r in _read_jsonl(images)}
        todo = sorted((t for t in list(coverage) if t not in have), key=lambda t: -coverage[t])[:limit]
        if todo:
            fetch_posters(f, todo)
        return len(todo)

    if refresh:  # release dates and posters of listed films change, so fetch those again
        lists = fetch_lists(f, refresh=True)
        stale, stale_titles = set(lists["year"]) | set(lists["upcoming"]), set(lists["titles"].values())
        _write_jsonl(facts_path, [r for r in _read_jsonl(facts_path) if r["q"] not in stale])
        _write_jsonl(images, [r for r in _read_jsonl(images) if r["t"] not in stale_titles])
    note_articles(_read_jsonl(facts_path))
    with ThreadPoolExecutor(1) as pool:
        facts_job = pool.submit(fetch_facts, f, ids, on_facts=note_articles)
        facts_job.add_done_callback(lambda j: j.exception() and log.error("facts download failed: %r", j.exception()))
        lists = fetch_lists(f)
        fetch_posters(f, list(lists["titles"].values()))
        while not facts_job.done():
            if not poster_round(limit=1000):
                time.sleep(5)
        facts_job.result()
    fetch_facts(f, list(dict.fromkeys([*lists["year"], *lists["upcoming"]])), on_facts=note_articles)
    fetch_native_titles(f, _read_jsonl(facts_path))
    poster_round()


# ------------------------------------------------------------------ one film, on demand


def enrich(db: Session, m: Movie) -> None:
    """Fetch what the bulk import left out for one film: summary, poster and cast & crew.

    Called when a visitor opens the film. Tried once with short timeouts; a failure is logged and
    the page simply shows what is known."""
    try:
        if m.wiki_title and not (m.overview and m.poster_path):
            r = requests.get(WIKI_API, headers={"User-Agent": USER_AGENT}, timeout=6, params={
                "action": "query", "format": "json", "formatversion": 2, "redirects": 1, "titles": m.wiki_title,
                "prop": "pageimages|extracts|pageprops", "piprop": "original|thumbnail|name", "pithumbsize": 500,
                "pilicense": "any", "exintro": 1, "explaintext": 1, "exsentences": 3, "ppprop": "disambiguation"})
            r.raise_for_status()
            page = next((p for p in r.json().get("query", {}).get("pages", []) if not p.get("missing")), None)
            if page:
                if not m.overview and (text := summary_from_page(page)):
                    m.overview, m.overview_source = text, "wikipedia"
                if not m.poster_path and (poster := poster_from_page(page)):
                    m.poster_path, m.poster_source = poster, "wikipedia"
        if m.wikidata_id and not db.scalar(select(Credit.id).where(Credit.movie_id == m.id).limit(1)):
            rows = fetch_credits_by_qid([m.wikidata_id], client=_QuickCredits())
            db.add_all(Credit(movie_id=m.id, person_id=r.person_id, name=r.name, group=r.group, role=r.role,
                              rank=int(r.rank), sitelinks=int(r.sitelinks)) for r in rows.itertuples(index=False))
        m.details_synced_at = datetime.now(timezone.utc)
        db.commit()
    except (requests.RequestException, RuntimeError, ValueError, IntegrityError) as e:
        db.rollback()
        log.warning("details for %s not fetched: %s", m.wikidata_id, e)


class _QuickCredits:
    """Same interface as ml.credits.CreditsClient, but one short attempt instead of long retries."""

    def sparql(self, query: str) -> list[dict]:
        r = requests.get(SPARQL_URL, params={"query": query, "format": "json"}, headers={"User-Agent": USER_AGENT}, timeout=8)
        r.raise_for_status()
        return [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]
