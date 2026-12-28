"""Bridges the database catalog and the offline-trained Recommender.

* Loads trusted local artifacts ONCE at startup (clear error if missing).
* Every rankable DB title gets a catalog row (see app.releases.rankable). The long tail of the
  world catalog is searchable but only gets a row once a user rates it; "similar titles" for the
  rest are computed on the fly. MovieLens movies reuse their trained
  content vectors; titles outside MovieLens (TMDB-only films, recent box-office
  films, Asian dramas) are transformed with the FITTED content vectorizer
  (genres + keywords + year + cast & crew) and never receive collaborative scores.
* App users are never mapped to historical MovieLens users: their factors are
  folded in from their own ratings on every request.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import threading
from datetime import date
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from ml.recommend import MissingArtifactsError, PeopleSpace, RankResult, Recommender

from app.models import Credit, Movie, Rating
from app.releases import WORLD_SOURCE, rankable

log = logging.getLogger("cinematch.engine")

# Mood -> genre mapping. This is a transparent HEURISTIC used as a filter/profile hint,
# not emotion recognition.
MOODS: dict[str, dict] = {
    "feel-good": {"label": "Feel-good", "genres": ["Comedy", "Animation", "Children", "Musical", "Romance"]},
    "thrilling": {"label": "Edge of your seat", "genres": ["Thriller", "Action", "Crime"]},
    "mind-bending": {"label": "Mind-bending", "genres": ["Sci-Fi", "Mystery", "Thriller"]},
    "dark": {"label": "Dark & gritty", "genres": ["Crime", "Film-Noir", "Horror", "Thriller"]},
    "romantic": {"label": "Romantic", "genres": ["Romance", "Drama"]},
    "epic": {"label": "Epic adventure", "genres": ["Adventure", "Fantasy", "War", "Action"]},
    "thoughtful": {"label": "Thoughtful", "genres": ["Drama", "Documentary", "War"]},
    "scary": {"label": "Scary", "genres": ["Horror", "Thriller"]},
    "family": {"label": "Family night", "genres": ["Children", "Animation", "Comedy", "Adventure"]},
}


class Engine:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        self.base: Recommender | None = None
        self.rec: Recommender | None = None
        self.error: str | None = None
        self.row_of_movie: dict[int, int] = {}
        self.movie_of_row: np.ndarray = np.array([], dtype=int)
        self.titles: dict[int, str] = {}
        self._lock = threading.Lock()
        self._catalog_signature = None
        self.people_space: PeopleSpace | None = None
        self.people_features: sp.csr_matrix | None = None  # rows aligned with self.rec.features
        try:
            self.base = Recommender.load(self.artifacts_dir)
            self.rec = self.base
            try:
                self.people_space = PeopleSpace.load(self.artifacts_dir, self.base.catalog_ids)
            except Exception as e:  # optional: person features fall back to the main space
                log.warning("people-aware space not loaded: %s", e)
        except MissingArtifactsError as e:
            self.error = str(e)
            log.error(self.error)
        except Exception as e:  # corrupted artifacts etc.
            self.error = f"Failed to load artifacts: {e}"
            log.exception(self.error)

    @property
    def ready(self) -> bool:
        return self.rec is not None and len(self.row_of_movie) > 0

    @property
    def version(self) -> str:
        return self.base.version if self.base else "untrained"

    # ------------------------------------------------------------------ catalog
    def attach_catalog(self, db: Session, force: bool = False) -> None:
        """(Re)build DB-movie <-> catalog-row mappings. Cheap to call; only rebuilds on change."""
        if self.base is None:
            return
        sig = (db.execute(select(Movie.id).order_by(Movie.id.desc()).limit(1)).scalar(), db.query(Movie).count(),
               db.query(Credit).count(), date.today(),  # films become rankable on their release day
               db.scalar(select(func.count(func.distinct(Rating.movie_id))).join(Movie, Movie.id == Rating.movie_id)
                         .where(Movie.source == WORLD_SOURCE)))
        if sig == self._catalog_signature and not force:
            return
        with self._lock:
            base = self.base
            movies = db.execute(select(Movie.id, Movie.movielens_id, Movie.title, Movie.genres, Movie.keywords_json, Movie.year)
                                .where(or_(rankable(), Movie.id.in_(select(Rating.movie_id))))).all()
            extra_people: dict[int, dict[str, list[str]]] = {}
            if base.content_model.credit_groups or self.people_space is not None:  # only titles outside MovieLens need these
                q = (select(Credit.movie_id, Credit.group, Credit.person_id).join(Movie, Movie.id == Credit.movie_id)
                     .where(Movie.movielens_id.is_(None), rankable()).order_by(Credit.movie_id, Credit.rank))
                for mid, group, pid in db.execute(q):
                    extra_people.setdefault(mid, {}).setdefault(group, []).append(pid)
            row_of_movie: dict[int, int] = {}
            movie_of_row = np.full(len(base.catalog_ids), -1, dtype=int)
            extra_docs, extra_ids = [], []
            titles = {}
            for mid, ml_id, title, genres, kw_json, year in movies:
                titles[mid] = title
                r = base.row_of.get(int(ml_id)) if ml_id is not None else None
                if r is not None:
                    row_of_movie[mid] = r
                    movie_of_row[r] = mid
                else:  # TMDB-only movie: content features from the fitted vectorizer
                    extra_ids.append(mid)
                    extra_docs.append(self._doc(genres, kw_json, year, extra_people.get(mid, {})))
            ps = self.people_space
            people_features = None
            if ps is not None:
                people_features = (sp.vstack([ps.features, ps.content_model.transform(extra_docs)]).tocsr()
                                   if extra_docs else ps.features)
            if extra_docs:
                extra_X = base.content_model.transform(extra_docs)
                features = sp.vstack([base.features, extra_X]).tocsr()
                catalog_ids = np.concatenate([base.catalog_ids, -np.asarray(extra_ids)])  # negative pseudo-ids
                rec = dataclasses.replace(base, features=features, catalog_ids=catalog_ids)
                n0 = len(base.catalog_ids)
                movie_of_row = np.concatenate([movie_of_row, np.asarray(extra_ids)])
                for j, mid in enumerate(extra_ids):
                    row_of_movie[mid] = n0 + j
            else:
                rec = base
            self.rec, self.row_of_movie, self.movie_of_row, self.titles = rec, row_of_movie, movie_of_row, titles
            self.people_features = people_features
            self._catalog_signature = sig
            log.info("catalog attached: %d movies (%d content-only)", len(row_of_movie), len(extra_ids))

    @staticmethod
    def _doc(genres: str | None, kw_json: str | None, year: int | None, people: dict) -> dict:
        return {"genres": [g for g in (genres or "").split("|") if g], "tags": json.loads(kw_json) if kw_json else [],
                "year": year, "people": people}

    def content_vector(self, m: Movie) -> sp.csr_matrix:
        """Content features of a title that has no catalog row."""
        return sp.csr_matrix(self.base.content_model.transform([self._doc(m.genres, m.keywords_json, m.year, {})]))

    def person_vector(self, title_ids: list[int], groups: dict[str, list[str]], people_space: bool = True) -> np.ndarray | None:
        """A person's "taste vector" in the people-aware space (or the ranking space when that
        artifact is absent): mean content vector of their titles, plus the person's own cast & crew
        features when the vocabulary knows them. L2-normalised; use with self.person_space_features."""
        feats, model = self.person_space() if people_space else (self.rec.features, self.rec.content_model)
        rows = [r for r in self.rows(title_ids) if r >= 0]
        parts = []
        if rows:
            parts.append(np.asarray(feats[rows].mean(axis=0)).ravel())
        if model.credit_groups:
            v = np.asarray(model.people_vector(groups).todense()).ravel()
            if v.any():
                parts.append(v)
        if not parts:
            return None
        prof = np.sum(parts, axis=0)
        n = np.linalg.norm(prof)
        return prof / n if n > 0 else None

    def person_space(self):
        """(features, content model) used for person-driven similarity."""
        if self.people_features is not None and self.people_space is not None:
            return self.people_features, self.people_space.content_model
        return self.rec.features, self.rec.content_model

    def knows_person(self, pid: str) -> bool:
        _, model = self.person_space()
        return any(pid in v.vocabulary_ for v in model.credit_groups.values())

    def rows(self, movie_ids) -> np.ndarray:
        return np.array([self.row_of_movie.get(int(m), -1) for m in movie_ids], dtype=int)

    def in_model(self, movie_id: int) -> bool:
        r = self.row_of_movie.get(movie_id, -1)
        return r >= 0 and r < len(self.rec.mf_col) and self.rec.mf_col[r] >= 0

    # ------------------------------------------------------------------ explanations
    def explain(self, res: RankResult, i: int, hist_rows, hist_ratings, favorite_genres, content_only_fill=False,
                people_names: list[str] | None = None) -> str:
        rec = self.rec
        row = int(res.rows[i])
        used = res.mode_used
        count = int(rec.pop_count[row]) if row < len(rec.pop_count) else 0
        mean = rec.pop_mean[row] if row < len(rec.pop_mean) else np.nan

        def content_reason() -> str:
            anchor = rec.best_anchor(row, hist_rows, hist_ratings)
            if anchor and anchor[2] > 0.05:
                a_row, a_rating, _ = anchor
                title = self.titles.get(int(self.movie_of_row[a_row]), "a movie")
                return f"Similar genres and themes to {title}, which you rated {a_rating:g}★"
            if favorite_genres:
                mine = set(favorite_genres)
                movie_genres = rec.content_model.genre_vec.inverse_transform(rec.features[row, : len(rec.content_model.genre_vec.vocabulary_)])[0]
                overlap = [g for g in favorite_genres if g.lower().replace("-", "_") in set(movie_genres)]
                if overlap:
                    return f"Matches genres you chose: {', '.join(overlap[:3])}"
                return f"Closest match to genres you chose ({', '.join(sorted(mine)[:3])})"
            if people_names and not (np.asarray(hist_rows) >= 0).any():
                return f"Similar to the work of {', '.join(people_names[:3])}, your favourite people"
            return "Similar to movies you rated"

        if content_only_fill:
            return f"Not in the training data — ranked by content only. {content_reason()}"
        if used == "popularity":
            if count:
                return f"Popular among MovieLens users — {count} ratings, average {mean:.1f}★"
            return "Popular pick"
        if used == "content":
            return content_reason()
        pred = res.predicted_ratings[i] if res.predicted_ratings is not None else np.nan
        cf_text = f"Viewers with rating patterns like yours rate this highly (predicted {pred:.1f}★)"
        if used == "mf":
            return cf_text
        # hybrid: describe the component that contributed most to the score
        a = rec.alpha
        c, m = res.content[i], res.collab[i]
        c_part = a * (0 if np.isnan(c) else c)
        m_part = (1 - a) * (0 if np.isnan(m) else m)
        if c_part >= m_part:
            return f"{content_reason()} · predicted {pred:.1f}★"
        return cf_text
