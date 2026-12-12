"""Asian TV dramas from Wikidata + Wikipedia (free, no API key).

Which titles: live-action television series whose genre is a kind of drama, with an English
Wikipedia article, produced in East or Southeast Asia — South Korea (K-drama), China
(C-drama), Japan (J-drama), Taiwan, Hong Kong, the Philippines, Indonesia, Singapore,
Malaysia and Vietnam. Thailand is excluded on purpose: any series with Thailand as a
country of origin, or Thai as its original language, is dropped (also re-checked in Python).

Ranking: the most widely covered series first (number of Wikipedia language editions with an
article, Wikidata "sitelinks"), with a quota per country so K-dramas do not crowd out the rest.

Dramas have no MovieLens ratings, so the models cannot learn them from rating patterns. They
are placed in the trained content model's feature space (genres, Wikidata genre labels, start
decade and — new in v1.2 — cast & crew), exactly like the recent box-office films, and their
recommendations are labelled "content only".

Run:  python -m app.manage sync-dramas
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.models import Credit, Movie
from app.tmdb import set_state
from app.wiki import WikiClient, map_genres, poster_from_page, summary_from_page, title_from_article
from ml.credits import fetch_credits_by_qid

log = logging.getLogger(__name__)
DRAMA_COLLECTION = "asian_drama"
EXCLUDED_COUNTRIES = {"TH"}  # Thailand: excluded at the user's request
# country -> (display label, quota)
DRAMA_COUNTRIES: dict[str, tuple[str, int]] = {
    "KR": ("K-drama", 120),
    "CN": ("C-drama", 70),
    "JP": ("J-drama", 50),
    "TW": ("Taiwanese drama", 25),
    "HK": ("Hong Kong drama", 25),
    "PH": ("Filipino drama", 15),
    "ID": ("Indonesian drama", 6),
    "SG": ("Singaporean drama", 4),
    "MY": ("Malaysian drama", 4),
    "VN": ("Vietnamese drama", 4),
}
assert not EXCLUDED_COUNTRIES & set(DRAMA_COUNTRIES)
# Wikidata language item -> ISO 639-1 (for the "original language" field)
LANG_BY_COUNTRY = {"KR": "ko", "CN": "zh", "TW": "zh", "HK": "zh", "JP": "ja", "PH": "tl", "ID": "id", "SG": "zh", "MY": "ms", "VN": "vi"}

# Step 1 (one light query per country): live-action drama series with an English article.
CANDIDATE_QUERY = """
SELECT DISTINCT ?s ?l ?art WHERE {
  hint:Query hint:optimizer "None" .               # evaluate in the order written (cheapest first)
  ?country wdt:P297 "%s" .
  ?s wdt:P495 ?country ; wikibase:sitelinks ?l .
  FILTER(?l >= 3)
  ?s wdt:P136 ?dg . ?dg rdfs:label ?dgl FILTER(LANG(?dgl) = "en" && CONTAINS(LCASE(?dgl), "drama"))
  ?s wdt:P31 ?type . ?type wdt:P279* wd:Q5398426 .  # a kind of television series
  ?art schema:about ?s ; schema:isPartOf <https://en.wikipedia.org/> .
  FILTER NOT EXISTS { ?s wdt:P31 wd:Q581714 }      # animated series
  FILTER NOT EXISTS { ?s wdt:P31 wd:Q63952888 }    # anime television series
  FILTER NOT EXISTS { ?s wdt:P136 wd:Q1107 }       # anime
  FILTER NOT EXISTS { ?s wdt:P136 wd:Q581714 }
  FILTER NOT EXISTS { ?s wdt:P495 wd:Q869 }        # any Thai co-production
  FILTER NOT EXISTS { ?s wdt:P364 wd:Q9217 }       # Thai-language series
}
"""

# Step 2 (batches of chosen titles): details used for display and content features.
DETAILS_QUERY = """
SELECT ?s (SAMPLE(?label) AS ?name) (MIN(?start) AS ?first) (MAX(?eps) AS ?episodes)
       (GROUP_CONCAT(DISTINCT ?gl; separator="|") AS ?genres) (GROUP_CONCAT(DISTINCT ?lang; separator="|") AS ?langs)
       (GROUP_CONCAT(DISTINCT ?cc; separator="|") AS ?countries) (MAX(?anim) AS ?animated)
WHERE {
  VALUES ?s { %s }
  OPTIONAL { ?s rdfs:label ?label FILTER(LANG(?label) = "en") }
  OPTIONAL { ?s wdt:P580 ?start }
  OPTIONAL { ?s wdt:P1113 ?eps }
  OPTIONAL { ?s wdt:P136 ?g . ?g rdfs:label ?gl FILTER(LANG(?gl) = "en") }
  OPTIONAL { ?s wdt:P364 ?lg . ?lg wdt:P218 ?lang }
  OPTIONAL { ?s wdt:P495 ?c . ?c wdt:P297 ?cc }
  OPTIONAL { ?s wdt:P31|wdt:P136 ?a . ?a rdfs:label ?al FILTER(LANG(?al) = "en" && (CONTAINS(LCASE(?al), "anim") || CONTAINS(LCASE(?al), "cartoon"))) BIND(1 AS ?anim) }
}
GROUP BY ?s
"""


def _split(v: str | None) -> list[str]:
    return [x for x in (v or "").split("|") if x]


def fetch_dramas(client: WikiClient) -> list[dict]:
    """Candidate dramas, one per Wikidata item, each assigned to one country, quotas applied."""
    chosen: dict[str, dict] = {}
    for cc, (_, quota) in DRAMA_COUNTRIES.items():
        rows = client.sparql(CANDIDATE_QUERY % cc)
        best: dict[str, dict] = {}
        for r in rows:
            qid = r["s"].rsplit("/", 1)[1]
            links = int(float(r.get("l", 0)))
            if qid not in chosen and (qid not in best or links > best[qid]["sitelinks"]):
                best[qid] = {"qid": qid, "country": cc, "sitelinks": links, "article": title_from_article(r.get("art"))}
        # take extra candidates: some are dropped by the detail checks below
        for d in sorted(best.values(), key=lambda d: (-d["sitelinks"], d["qid"]))[: int(quota * 1.5) + 5]:
            chosen[d["qid"]] = d
    details: dict[str, dict] = {}
    qids = list(chosen)
    for i in range(0, len(qids), 60):
        for r in client.sparql(DETAILS_QUERY % " ".join(f"wd:{q}" for q in qids[i:i + 60])):
            details[r["s"].rsplit("/", 1)[1]] = r
    out = []
    for cc, (label_cc, quota) in DRAMA_COUNTRIES.items():
        items = []
        for d in sorted((d for d in chosen.values() if d["country"] == cc), key=lambda d: (-d["sitelinks"], d["qid"])):
            r = details.get(d["qid"], {})
            langs, countries = _split(r.get("langs")), _split(r.get("countries"))
            if EXCLUDED_COUNTRIES & set(countries) or "th" in langs or r.get("animated"):
                continue  # Thai co-production / Thai language / animated: never added
            article = d["article"]
            label = r.get("name") or (re.sub(r"\s*\([^)]*\)$", "", article) if article else None)
            if not label:
                continue
            first, eps = r.get("first"), r.get("episodes")
            genre_labels = _split(r.get("genres"))
            items.append({
                **d, "label": label,
                "year": int(first[:4]) if first and first[:4].isdigit() else None,
                "release_date": first[:10] if first else None,
                "episodes": int(float(eps)) if eps and 1 <= float(eps) <= 5000 else None,
                "genres": map_genres(genre_labels) or ["Drama"],
                "keywords": list(dict.fromkeys([label_cc.lower(), "tv series"]
                                               + [re.sub(r"\s+(television\s+)?(series|program|programme|film)$", "", g.lower())
                                                  for g in genre_labels]))[:12],
                "language": next((x for x in langs if x != "en"), None) or LANG_BY_COUNTRY.get(cc),
            })
            if len(items) == quota:
                break
        out += items
    return out


def sync_dramas(db: Session, client: WikiClient | None = None, with_credits: bool = True) -> dict:
    """Insert / update Asian dramas (kind="series") with posters, summaries and cast & crew. Idempotent."""
    client = client or WikiClient()
    dramas = fetch_dramas(client)
    pages = client.pages(sorted({d["article"] for d in dramas if d["article"]}))
    credits = fetch_credits_by_qid([d["qid"] for d in dramas]) if with_credits and dramas else None

    stats = {"candidates": len(dramas), "new": 0, "updated": 0, "posters": 0, "summaries": 0, "credits": 0}
    ids: list[int] = []
    for d in dramas:
        m = db.scalar(select(Movie).where(Movie.wikidata_id == d["qid"]))
        if m is not None and m.source != "wikidata":
            continue  # already a MovieLens/TMDB title with this Wikidata id — leave it alone
        if m is None:
            m = Movie(wikidata_id=d["qid"], source="wikidata", collections="", title=d["label"])
            db.add(m)
            stats["new"] += 1
        else:
            stats["updated"] += 1
        m.kind, m.country, m.title = "series", d["country"], d["label"]
        m.genres = "|".join(d["genres"])
        m.year, m.release_date, m.episodes = d["year"], d["release_date"], d["episodes"]
        m.wiki_sitelinks = d["sitelinks"]
        m.original_language = d["language"]
        m.keywords_json = json.dumps(d["keywords"])
        page = pages.get(d["article"]) if d["article"] else None
        if page is not None:
            m.wiki_title = page["title"]
            poster = poster_from_page(page)
            if poster:
                m.poster_path, m.poster_source = poster, "wikipedia"
                stats["posters"] += 1
            summary = summary_from_page(page)
            if summary:
                m.overview, m.overview_source = summary, "wikipedia"
                stats["summaries"] += 1
        db.flush()
        ids.append(m.id)

    if credits is not None:
        by_qid = {d["qid"]: mid for d, mid in zip(dramas, ids)}
        db.execute(delete(Credit).where(Credit.movie_id.in_(ids)))
        for r in credits.itertuples(index=False):
            mid = by_qid.get(r.qid)
            if mid is not None:
                db.add(Credit(movie_id=mid, person_id=r.person_id, name=r.name, group=r.group, role=r.role,
                              rank=int(r.rank), sitelinks=int(r.sitelinks)))
                stats["credits"] += 1
        for mid in ids:
            m = db.get(Movie, mid)
            directors = [c.name for c in db.scalars(select(Credit).where(Credit.movie_id == mid, Credit.group == "director").order_by(Credit.rank))]
            cast = [c.name for c in db.scalars(select(Credit).where(Credit.movie_id == mid, Credit.group == "cast").order_by(Credit.rank))]
            m.director = ", ".join(directors[:2]) or m.director
            m.cast_json = json.dumps(cast) if cast else m.cast_json

    for m in db.scalars(select(Movie).where(Movie.collections.like(f"%{DRAMA_COLLECTION}%"))):
        m.collections = "|".join(c for c in m.collections.split("|") if c and c != DRAMA_COLLECTION)
    for m in db.scalars(select(Movie).where(Movie.id.in_(ids))):
        m.collections = "|".join(sorted(set(filter(None, m.collections.split("|"))) | {DRAMA_COLLECTION}))
    # rail order: round-robin over countries (most-covered first in each), so the rail is mixed
    queues = {cc: [mid for d, mid in zip(dramas, ids) if d["country"] == cc] for cc in DRAMA_COUNTRIES}
    mixed: list[int] = []
    while any(queues.values()):
        for cc in DRAMA_COUNTRIES:
            if queues[cc]:
                mixed.append(queues[cc].pop(0))
    set_state(db, f"collection:{DRAMA_COLLECTION}", {
        "movie_ids": mixed, "synced_at": datetime.now(timezone.utc).isoformat(), "region": None, "source": "wikidata",
    })
    db.commit()
    stats["by_country"] = {cc: db.scalar(select(func.count()).select_from(Movie).where(Movie.kind == "series", Movie.country == cc))
                           for cc in DRAMA_COUNTRIES}
    return stats
