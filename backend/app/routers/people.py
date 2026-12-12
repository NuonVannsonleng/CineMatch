"""People (cast & crew from Wikidata): search, person pages and "if you like this person" picks."""
from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_engine, get_optional_user
from app.engine import Engine
from app.models import Credit, Movie, Rating, User
from app.people import person_groups
from app.schemas import Components, PersonDetail, PersonSummary, PersonTitle, RecItem, SimilarResponse
from app.services import card

router = APIRouter(prefix="/people", tags=["people"])
# Direct-lookup boost per shared collaborator (co-star, director, writer, composer) on a candidate
# title: score = cosine x (1 + 0.25 x shared), capped at 3 people. A fixed, transparent rule (not
# learned); multiplicative so the content similarity stays the main signal.
COLLAB_BOOST = 0.25
COLLAB_CAP = 3
COLLAB_GROUPS = ("cast", "director", "writer", "composer")
PID = Path(pattern=r"^Q\d{1,12}$", description="Wikidata id, e.g. Q41422")
ROLE_NAMES = {"cast": "Actor", "director": "Director", "writer": "Writer", "producer": "Producer", "studio": "Studio",
              "composer": "Composer", "crew": "Crew", "casting": "Casting director"}


@router.get("", response_model=list[PersonSummary])
def search_people(
    request: Request,
    q: str | None = Query(None, min_length=2, max_length=80),
    role: Literal["cast", "director", "writer", "producer", "studio", "composer", "crew", "casting"] | None = None,
    limit: int = Query(12, ge=1, le=50),
    db: Session = Depends(get_db),
):
    """Search by name; without `q`, the best-known people in the catalog (for onboarding)."""
    stmt = select(Credit.person_id, func.min(Credit.name), func.count(func.distinct(Credit.movie_id)).label("n"),
                  func.max(Credit.sitelinks).label("fame"), func.group_concat(func.distinct(Credit.group)))
    if q:
        stmt = stmt.where(Credit.name.ilike(f"%{q.strip()}%"))
    stmt = stmt.where(Credit.group != "studio") if role is None else stmt.where(Credit.group == role)
    stmt = stmt.group_by(Credit.person_id)
    if not q:
        stmt = stmt.having(func.count(func.distinct(Credit.movie_id)) >= 3)
    rows = db.execute(stmt.order_by(func.max(Credit.sitelinks).desc(), func.count(func.distinct(Credit.movie_id)).desc()).limit(limit)).all()
    eng = getattr(request.app.state, "engine", None)  # optional: search works without a trained model
    return [PersonSummary(id=pid, name=name, titles=n, roles=sorted({ROLE_NAMES[g] for g in (groups or "").split(",") if g}),
                          known_by_model=bool(eng and eng.rec and eng.knows_person(pid))) for pid, name, n, _, groups in rows]


@router.get("/{person_id}", response_model=PersonDetail)
def get_person(request: Request, person_id: str = PID, db: Session = Depends(get_db)):
    rows = db.execute(select(Credit, Movie).join(Movie, Movie.id == Credit.movie_id).where(Credit.person_id == person_id)).all()
    if not rows:
        raise HTTPException(404, "Person not found")
    eng = getattr(request.app.state, "engine", None)
    titles: dict[int, tuple[Movie, list[str]]] = {}
    roles: dict[str, int] = {}
    for c, m in rows:
        titles.setdefault(m.id, (m, []))[1].append(c.role)
        roles[ROLE_NAMES[c.group]] = roles.get(ROLE_NAMES[c.group], 0) + 1
    ordered = sorted(titles.values(), key=lambda t: (-(t[0].year or 0), -(t[0].ml_rating_count or 0)))
    return PersonDetail(id=person_id, name=rows[0][0].name, roles=dict(sorted(roles.items(), key=lambda x: -x[1])),
                        wikidata_url=f"https://www.wikidata.org/wiki/{person_id}", known_by_model=bool(eng and eng.rec and eng.knows_person(person_id)),
                        titles=[PersonTitle(movie=card(m, eng), roles=sorted(set(r))) for m, r in ordered])


@router.get("/{person_id}/recommendations", response_model=SimilarResponse)
def person_recommendations(
    person_id: str = PID,
    k: int = Query(12, ge=1, le=50),
    kind: Literal["movie", "series"] | None = None,
    db: Session = Depends(get_db),
    engine: Engine = Depends(get_engine),
    user: User | None = Depends(get_optional_user),
):
    """Titles similar to this person's work, from the trained content model. Their own titles
    (and anything the user already rated) are excluded — those are on the person page."""
    own = set(db.scalars(select(Credit.movie_id).where(Credit.person_id == person_id)))
    if not own:
        raise HTTPException(404, "Person not found")
    engine.attach_catalog(db)
    name = db.scalar(select(Credit.name).where(Credit.person_id == person_id).limit(1))
    vec = engine.person_vector(sorted(own), person_groups(db, person_id))
    if vec is None:
        raise HTTPException(404, "No content features for this person's titles")
    rec = engine.rec
    pool = (engine.movie_of_row >= 0) & ((rec.pop_count >= 1) | (rec.mf_col < 0))
    exclude = own | (set(db.scalars(select(Rating.movie_id).where(Rating.user_id == user.id))) if user else set())
    if kind:
        exclude |= set(db.scalars(select(Movie.id).where(Movie.kind != kind)))
    pool &= ~np.isin(engine.movie_of_row, list(exclude))
    cand = np.flatnonzero(pool)
    feats, _ = engine.person_space()
    cos = np.asarray(feats[cand] @ vec).ravel()
    # collaborators: everyone credited (in the main groups) on this person's titles, except them
    collab = dict(db.execute(select(Credit.person_id, Credit.name).where(
        Credit.movie_id.in_(own), Credit.person_id != person_id, Credit.group.in_(COLLAB_GROUPS))).all())
    shared: dict[int, list[str]] = {}
    if collab:
        for mid, pid in db.execute(select(Credit.movie_id, Credit.person_id).where(
                Credit.person_id.in_(list(collab)), Credit.movie_id.notin_(own), Credit.group.in_(COLLAB_GROUPS))):
            names = shared.setdefault(int(mid), [])
            if collab[pid] not in names:
                names.append(collab[pid])
    cand_mids = engine.movie_of_row[cand]
    n_shared = np.array([min(len(shared.get(int(m), ())), COLLAB_CAP) for m in cand_mids])
    sims = cos * (1 + COLLAB_BOOST * n_shared)
    top = np.argsort(-sims, kind="stable")[:k]
    mids = [int(engine.movie_of_row[cand[j]]) for j in top]
    movies = {m.id: m for m in db.scalars(select(Movie).where(Movie.id.in_(mids)))}
    known = engine.knows_person(person_id)
    basis = "cast & crew, genres and themes" if known else "genres and themes"

    def why(mid: int, j: int) -> str:
        people = shared.get(mid, [])
        base = f"Similar {basis} to {name}'s work (cosine similarity {cos[j]:.2f})"
        if not people:
            return base
        who = ", ".join(people[:2]) + (f" and {len(people) - 2} more" if len(people) > 2 else "")
        return f"Also with {who}, who worked with {name} · {base[0].lower()}{base[1:]}"

    items = [RecItem(rank=i + 1, movie=card(movies[mid], engine), score=round(float(sims[j]), 5), predicted_rating=None,
                     components=Components(content=round(float(cos[j]), 5), collaborative=None, popularity=None),
                     explanation=why(mid, j), fallback=False)
             for i, (mid, j) in enumerate(zip(mids, top))]
    return SimilarResponse(model_version=engine.version, source_movie_id=None, method="content-based: mean TF-IDF vector of the person's titles"
                           + (" + their cast & crew feature" if known else "")
                           + f"; x(1 + {COLLAB_BOOST} per shared collaborator, max {COLLAB_CAP})", items=items)
