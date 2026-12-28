"""Cast & crew in the app database.

* MovieLens titles: loaded from data/processed/credits.csv (produced by `python -m ml.credits`,
  the same file the model is trained on), matched by MovieLens id.
* Titles outside MovieLens (recent box-office films, Asian dramas): fetched from Wikidata by
  their Wikidata id with the same roles, limits and ranking (ml.credits.fetch_credits_by_qid).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.models import Credit, Movie
from app.releases import latest, rankable, upcoming
from ml.credits import fetch_credits_by_qid

GROUP_ORDER = ["director", "cast", "writer", "producer", "casting", "composer", "crew", "studio"]
GROUP_LABELS = {
    "director": "Directed by", "cast": "Cast", "writer": "Written by", "producer": "Produced by",
    "casting": "Casting", "composer": "Music", "crew": "Camera & editing", "studio": "Production companies",
}


def _denormalise(db: Session, movie_ids: list[int]) -> None:
    """Keep Movie.director / cast_json (used by cards and search) in step with the credits table."""
    for mid in movie_ids:
        m = db.get(Movie, mid)
        rows = db.scalars(select(Credit).where(Credit.movie_id == mid).order_by(Credit.rank)).all()
        directors = [c.name for c in rows if c.group == "director"]
        cast = [c.name for c in rows if c.group == "cast"]
        if directors and m.source != "tmdb":
            m.director = ", ".join(directors[:2])
        if cast and not m.cast_json:
            m.cast_json = json.dumps(cast)


def load_credits_csv(db: Session, path: Path) -> dict:
    if not path.exists():
        return {"loaded": 0, "note": f"{path} missing; run python -m ml.credits"}
    df = pd.read_csv(path, dtype={"person_id": "string"})
    by_ml = dict(db.execute(select(Movie.movielens_id, Movie.id).where(Movie.movielens_id.is_not(None))).all())
    df = df[df["movieId"].isin(by_ml)]
    ids = sorted({by_ml[int(m)] for m in df["movieId"].unique()})
    for i in range(0, len(ids), 500):
        db.execute(delete(Credit).where(Credit.movie_id.in_(ids[i:i + 500])))
    db.bulk_insert_mappings(Credit, [
        {"movie_id": by_ml[int(r.movieId)], "person_id": r.person_id, "name": r.name, "group": r.group,
         "role": r.role, "rank": int(r.rank), "sitelinks": int(r.sitelinks)}
        for r in df.itertuples(index=False)
    ])
    db.flush()
    # director/cast text for cards: only fill what is missing, cheaply
    with_cast = set(db.scalars(select(Movie.id).where(Movie.id.in_(ids), Movie.cast_json.is_not(None))))
    names = df.sort_values(["movieId", "group", "rank"]).groupby(["movieId", "group"])["name"].apply(list)
    for (ml_id, group), people in names.items():
        mid = by_ml[int(ml_id)]
        m = db.get(Movie, mid)
        if group == "director" and m.source != "tmdb":
            m.director = ", ".join(people[:2])
        elif group == "cast" and mid not in with_cast:
            m.cast_json = json.dumps(people)
    db.commit()
    return {"loaded": int(len(df)), "titles": len(ids)}


def fetch_missing_credits(db: Session) -> dict:
    """Credits for non-MovieLens titles that have a Wikidata id but no credits yet."""
    have = select(Credit.movie_id).distinct()
    todo = db.execute(select(Movie.id, Movie.wikidata_id).where(
        Movie.movielens_id.is_(None), Movie.wikidata_id.is_not(None), Movie.id.not_in(have),
        # world films: only those that can be recommended or are new / upcoming (the rest load when opened)
        or_(rankable(), latest(), upcoming()))).all()
    if not todo:
        return {"fetched_for": 0, "credits": 0}
    by_qid = {q: mid for mid, q in todo}
    db.rollback()  # end the read transaction: the download is slow and the site may save credits meanwhile
    df = fetch_credits_by_qid(list(by_qid))
    # opening a film page stores that film's credits, so leave out films that got theirs during the download
    done = set(db.scalars(have))
    by_qid = {q: mid for q, mid in by_qid.items() if mid not in done}
    df = df[df["qid"].isin(set(by_qid))]
    db.bulk_insert_mappings(Credit, [
        {"movie_id": by_qid[r.qid], "person_id": r.person_id, "name": r.name, "group": r.group,
         "role": r.role, "rank": int(r.rank), "sitelinks": int(r.sitelinks)}
        for r in df.itertuples(index=False) if r.qid in by_qid
    ])
    db.flush()
    _denormalise(db, list(by_qid.values()))
    db.commit()
    return {"fetched_for": len(by_qid), "credits": int(len(df))}


def credits_for(db: Session, movie_id: int) -> list[dict]:
    rows = db.scalars(select(Credit).where(Credit.movie_id == movie_id)).all()
    groups: dict[str, list[dict]] = {}
    for c in sorted(rows, key=lambda c: c.rank):
        groups.setdefault(c.group, []).append({"id": c.person_id, "name": c.name, "role": c.role})
    return [{"group": g, "label": GROUP_LABELS[g], "people": groups[g]} for g in GROUP_ORDER if g in groups]


def people_by_group(db: Session, movie_id: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for g, pid in db.execute(select(Credit.group, Credit.person_id).where(Credit.movie_id == movie_id).order_by(Credit.rank)):
        out.setdefault(g, []).append(pid)
    return out


SHARED_PHRASES = [("director", "Same director: {}"), ("cast", "Also stars {}"), ("writer", "Same writer: {}"),
                  ("composer", "Music by {}"), ("producer", "Same producer: {}")]


def shared_people(db: Session, source_id: int, target_ids: list[int]) -> dict[int, str]:
    """For each target title, a short phrase naming the people it shares with the source title."""
    src = db.execute(select(Credit.group, Credit.person_id, Credit.name).where(Credit.movie_id == source_id)).all()
    if not src or not target_ids:
        return {}
    src_people = {(g, pid): name for g, pid, name in src}
    found: dict[int, dict[str, list[str]]] = {}
    q = select(Credit.movie_id, Credit.group, Credit.person_id).where(
        Credit.movie_id.in_(target_ids), Credit.person_id.in_({pid for _, pid in src_people})).order_by(Credit.rank)
    for mid, g, pid in db.execute(q):
        if (g, pid) in src_people:
            found.setdefault(mid, {}).setdefault(g, []).append(src_people[(g, pid)])
    out = {}
    for mid, groups in found.items():
        for g, phrase in SHARED_PHRASES:
            if g in groups:
                out[mid] = phrase.format(" & ".join(groups[g][:2]))
                break
    return out


def person_groups(db: Session, person_id: str) -> dict[str, list[str]]:
    """{group: [person_id]} for every role group this person has a credit in (for the model)."""
    groups = db.scalars(select(Credit.group).where(Credit.person_id == person_id).distinct()).all()
    return {g: [person_id] for g in groups}


def person_titles(db: Session, person_id: str) -> list[int]:
    return sorted(set(db.scalars(select(Credit.movie_id).where(Credit.person_id == person_id))))
