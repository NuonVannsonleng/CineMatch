"""Inference engine shared by offline evaluation and the FastAPI backend.

The Recommender works in "catalog row" space: one row per MovieLens movie in
the content feature matrix. A subset of rows (the training catalog) also has
collaborative factors and popularity statistics.

Usage:
    rec = Recommender.load()            # loads trusted local artifacts
    result = rec.rank(hist_rows, hist_ratings, mode="hybrid", k=10)
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp

from ml.config import ARTIFACTS_DIR
from ml.models import ContentModel, MatrixFactorization, PopularityModel, hybrid_scores, minmax, top_k

MODES = ("popularity", "content", "mf", "hybrid")

ARTIFACT_FILES = {
    "content_model": "content_model.joblib",
    "content_features": "content_features.npz",
    "catalog": "catalog.npz",
    "mf": "mf_model.npz",
    "popularity": "popularity.npz",
    "manifest": "manifest.json",
}


class MissingArtifactsError(FileNotFoundError):
    pass


@dataclass
class RankResult:
    rows: np.ndarray  # catalog rows, best first
    scores: np.ndarray  # final relevance score (not a probability)
    content: np.ndarray  # normalised component scores (nan if unused)
    collab: np.ndarray
    popularity: np.ndarray
    mode_requested: str
    mode_used: str
    fallback: bool
    fallback_reason: str | None = None
    latency_ms: float = 0.0
    predicted_ratings: np.ndarray | None = None


@dataclass
class Recommender:
    content_model: ContentModel
    features: sp.csr_matrix  # (n_catalog, n_features), L2-normalised
    catalog_ids: np.ndarray  # MovieLens ids for each catalog row
    mf: MatrixFactorization
    pop: PopularityModel
    alpha: float
    foldin_lambda: float
    min_cf_ratings: int = 3
    min_support: int = 1  # personalised modes only recommend movies with >= this many training ratings
    pop_weight: float = 0.0  # share of the popularity score blended into hybrid scores (tuned on validation)
    default_mode: str = "hybrid"
    manifest: dict = field(default_factory=dict)

    def __post_init__(self):
        self.row_of = {int(m): r for r, m in enumerate(self.catalog_ids)}
        mf_index = {int(m): j for j, m in enumerate(self.pop.item_ids)}
        self.mf_col = np.array([mf_index.get(int(m), -1) for m in self.catalog_ids])
        self.train_rows = np.flatnonzero(self.mf_col >= 0)  # training catalog
        self.pop_score = np.full(len(self.catalog_ids), np.nan)
        self.pop_score[self.train_rows] = self.pop.scores[self.mf_col[self.train_rows]]
        self.pop_count = np.zeros(len(self.catalog_ids), dtype=int)
        self.pop_count[self.train_rows] = self.pop.counts[self.mf_col[self.train_rows]]
        self.pop_mean = np.full(len(self.catalog_ids), np.nan)
        self.pop_mean[self.train_rows] = self.pop.means[self.mf_col[self.train_rows]]
        # undecayed Bayesian item mean: the rating-prediction baseline
        self.pop_rating = np.full(len(self.catalog_ids), np.nan)
        self.pop_rating[self.train_rows] = self.pop.rating_scores[self.mf_col[self.train_rows]]

    # ------------------------------------------------------------ persistence
    def save(self, directory: Path = ARTIFACTS_DIR, extra_manifest: dict | None = None) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.content_model, directory / ARTIFACT_FILES["content_model"])
        sp.save_npz(directory / ARTIFACT_FILES["content_features"], self.features)
        np.savez(directory / ARTIFACT_FILES["catalog"], catalog_ids=self.catalog_ids)
        m = self.mf
        np.savez(
            directory / ARTIFACT_FILES["mf"],
            mu=m.mu, bu=m.bu, bi=m.bi, P=m.P, Q=m.Q,
            n_factors=m.n_factors, lr=m.lr, reg=m.reg, best_epoch=m.best_epoch, seed=m.seed,
        )
        p = self.pop
        extra = {}
        if p.w_counts is not None:
            extra = {"w_counts": p.w_counts, "w_means": p.w_means, "half_life_days": p.half_life_days}
        np.savez(
            directory / ARTIFACT_FILES["popularity"],
            item_ids=p.item_ids, counts=p.counts, means=p.means, global_mean=p.global_mean, min_votes=p.min_votes,
            min_votes_raw=p.min_votes_raw if p.min_votes_raw is not None else p.min_votes, **extra,
        )
        manifest = dict(self.manifest)
        manifest.update(extra_manifest or {})
        manifest.update(
            {
                "alpha": self.alpha,
                "foldin_lambda": self.foldin_lambda,
                "min_cf_ratings": self.min_cf_ratings,
                "min_support": self.min_support,
                "pop_weight": self.pop_weight,
                "default_mode": self.default_mode,
            }
        )
        manifest["file_sha256"] = {
            k: hashlib.sha256((directory / f).read_bytes()).hexdigest()
            for k, f in ARTIFACT_FILES.items()
            if k != "manifest"
        }
        (directory / ARTIFACT_FILES["manifest"]).write_text(json.dumps(manifest, indent=2, default=float))
        self.manifest = manifest
        return manifest

    @classmethod
    def load(cls, directory: Path = ARTIFACTS_DIR) -> "Recommender":
        missing = [f for f in ARTIFACT_FILES.values() if not (Path(directory) / f).exists()]
        if missing:
            raise MissingArtifactsError(
                f"Missing model artifacts in {directory}: {', '.join(missing)}. "
                "Run: python -m ml.train && python -m ml.evaluate"
            )
        directory = Path(directory)
        manifest = json.loads((directory / ARTIFACT_FILES["manifest"]).read_text())
        content_model = joblib.load(directory / ARTIFACT_FILES["content_model"])  # trusted local file
        features = sp.load_npz(directory / ARTIFACT_FILES["content_features"]).tocsr()
        catalog_ids = np.load(directory / ARTIFACT_FILES["catalog"])["catalog_ids"]
        z = np.load(directory / ARTIFACT_FILES["mf"])
        mf = MatrixFactorization(int(z["n_factors"]), float(z["lr"]), float(z["reg"]), seed=int(z["seed"]))
        mf.mu, mf.bu, mf.bi, mf.P, mf.Q, mf.best_epoch = float(z["mu"]), z["bu"], z["bi"], z["P"], z["Q"], int(z["best_epoch"])
        pz = np.load(directory / ARTIFACT_FILES["popularity"])
        has = lambda k: k in pz.files
        pop = PopularityModel(
            pz["item_ids"], pz["counts"], pz["means"], float(pz["global_mean"]), float(pz["min_votes"]),
            w_counts=pz["w_counts"] if has("w_counts") else None, w_means=pz["w_means"] if has("w_means") else None,
            half_life_days=float(pz["half_life_days"]) if has("half_life_days") else None,
            min_votes_raw=float(pz["min_votes_raw"]) if has("min_votes_raw") else None,
        )
        return cls(
            content_model=content_model,
            features=features,
            catalog_ids=catalog_ids,
            mf=mf,
            pop=pop,
            alpha=float(manifest["alpha"]),
            foldin_lambda=float(manifest["foldin_lambda"]),
            min_cf_ratings=int(manifest.get("min_cf_ratings", 3)),
            min_support=int(manifest.get("min_support", 1)),
            pop_weight=float(manifest.get("pop_weight", 0.0)),
            default_mode=manifest.get("default_mode", "hybrid"),
            manifest=manifest,
        )

    @property
    def version(self) -> str:
        return self.manifest.get("model_version", "untrained")

    # ------------------------------------------------------------ building blocks
    def rows_for(self, movie_ids) -> np.ndarray:
        return np.array([self.row_of.get(int(m), -1) for m in movie_ids], dtype=int)

    def profile(self, hist_rows, hist_ratings, favorite_genres=None, favorite_people=None, extra_vectors=None):
        hist_rows = np.asarray(hist_rows, dtype=int)
        hist_ratings = np.asarray(hist_ratings, dtype=float)
        ok = hist_rows >= 0
        prof = self.content_model.user_profile(self.features, hist_rows[ok], hist_ratings[ok], favorite_genres, favorite_people,
                                                extra_vectors)
        return prof

    def user_factors(self, hist_rows, hist_ratings):
        """Fold-in (b_u, p_u) from the user's ratings on training-catalog movies."""
        hist_rows = np.asarray(hist_rows, dtype=int)
        cols = self.mf_col[hist_rows[hist_rows >= 0]] if len(hist_rows) else np.array([], dtype=int)
        r = np.asarray(hist_ratings, dtype=float)[hist_rows >= 0] if len(hist_rows) else np.array([])
        keep = cols >= 0
        if keep.sum() < self.min_cf_ratings:
            return None
        return self.mf.fold_in(cols[keep], r[keep], self.foldin_lambda)

    def default_candidates(self, exclude_rows) -> np.ndarray:
        mask = np.zeros(len(self.catalog_ids), dtype=bool)
        mask[self.train_rows] = True
        ex = np.asarray(list(exclude_rows), dtype=int)
        mask[ex[ex >= 0]] = False
        return np.flatnonzero(mask)

    # ------------------------------------------------------------ ranking
    def rank(
        self,
        hist_rows,
        hist_ratings,
        mode: str | None = None,
        k: int = 10,
        candidate_rows: np.ndarray | None = None,
        favorite_genres: list[str] | None = None,
        favorite_people: dict[str, list[str]] | None = None,
        extra_vectors: list[np.ndarray] | None = None,
        user_factors: tuple[float, np.ndarray] | None = None,
        apply_min_support: bool = True,
    ) -> RankResult:
        """Rank candidates for one user.

        Candidates default to training-catalog movies the user has not rated.
        Rated movies are ALWAYS excluded. Falls back (and says so) when a model
        cannot score the user: no history -> content (if genres) -> popularity.
        Personalised modes apply the `min_support` hard filter (tuned on validation).
        """
        t0 = time.perf_counter()
        mode = mode or self.default_mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        hist_rows = np.asarray(hist_rows, dtype=int)
        hist_ratings = np.asarray(hist_ratings, dtype=float)
        rated = set(hist_rows[hist_rows >= 0].tolist())
        if candidate_rows is None:
            cand = self.default_candidates(rated)
        else:
            cand = np.asarray([c for c in candidate_rows if c not in rated and c >= 0], dtype=int)

        n = len(cand)
        nan = np.full(n, np.nan)
        content_n, collab_n = nan.copy(), nan.copy()
        pop_raw = self.pop_score[cand] if n else nan
        pop_filled = np.where(np.isnan(pop_raw), -np.inf, pop_raw)
        used, fallback, reason = mode, False, None
        predicted = None

        need_content = mode in ("content", "hybrid")
        need_cf = mode in ("mf", "hybrid")
        prof = self.profile(hist_rows, hist_ratings, favorite_genres, favorite_people, extra_vectors) if need_content or mode == "hybrid" else None
        uf = None
        if need_cf:
            uf = user_factors if user_factors is not None else self.user_factors(hist_rows, hist_ratings)

        has_cf = self.mf_col[cand] >= 0 if n else np.zeros(0, dtype=bool)

        if mode == "hybrid" and uf is None:
            if prof is not None:
                used, fallback, reason = "content", True, f"fewer than {self.min_cf_ratings} ratings on trained movies"
            else:
                used, fallback, reason = "popularity", True, "no ratings or preferences yet"
        elif mode == "mf" and uf is None:
            used, fallback, reason = "popularity", True, f"fewer than {self.min_cf_ratings} ratings on trained movies"
        elif mode == "content" and prof is None:
            used, fallback, reason = "popularity", True, "no liked movies, favourite genres or favourite people yet"
        elif mode == "hybrid" and prof is None:
            used, fallback, reason = "mf", True, "no content profile available"

        if used != "popularity" and apply_min_support and self.min_support > 1 and n:
            keep = self.pop_count[cand] >= self.min_support
            cand, pop_raw, pop_filled, has_cf = cand[keep], pop_raw[keep], pop_filled[keep], has_cf[keep]
            n = len(cand)
            nan = np.full(n, np.nan)
            content_n, collab_n = nan.copy(), nan.copy()

        if used == "popularity":
            scores = pop_filled
            finite = np.isfinite(pop_filled)
            popularity_n = np.zeros(n)
            popularity_n[finite] = minmax(pop_filled[finite])
        else:
            popularity_n = nan.copy()
            c_raw = np.asarray(self.features[cand] @ prof).ravel() if used in ("content", "hybrid") else None
            if used in ("mf", "hybrid"):
                m_raw = np.full(n, -np.inf)
                bu, p = uf
                m_raw[has_cf] = self.mf.item_scores(bu, p, self.mf_col[cand[has_cf]])
                predicted = np.where(has_cf, np.clip(m_raw, 0.5, 5.0), np.nan)
            if used == "content":
                scores = c_raw
                content_n = minmax(c_raw)
            elif used == "mf":
                # movies without trained factors cannot be scored collaboratively -> excluded
                keep = has_cf
                cand, m_raw, predicted = cand[keep], m_raw[keep], predicted[keep]
                pop_raw, content_n = pop_raw[keep], content_n[keep]
                popularity_n = popularity_n[keep]
                scores = m_raw
                collab_n = minmax(m_raw)
            else:  # hybrid on candidates that have BOTH signals
                keep = has_cf
                cand, c_raw, m_raw, predicted = cand[keep], c_raw[keep], m_raw[keep], predicted[keep]
                content_n, collab_n = minmax(c_raw), minmax(m_raw)
                scores = hybrid_scores(c_raw, m_raw, self.alpha)
                if self.pop_weight > 0:
                    popularity_n = minmax(self.pop_score[cand])
                    scores = (1.0 - self.pop_weight) * scores + self.pop_weight * popularity_n
                else:
                    popularity_n = popularity_n[keep]

        order = (
            top_k(np.asarray(scores, dtype=float), self.catalog_ids[cand], k, tiebreak=self.pop_count[cand])
            if len(cand)
            else np.array([], dtype=int)
        )
        return RankResult(
            rows=cand[order],
            scores=np.asarray(scores, dtype=float)[order],
            content=content_n[order] if len(content_n) else content_n,
            collab=collab_n[order] if len(collab_n) else collab_n,
            popularity=popularity_n[order] if len(popularity_n) else popularity_n,
            mode_requested=mode,
            mode_used=used,
            fallback=fallback,
            fallback_reason=reason,
            latency_ms=(time.perf_counter() - t0) * 1000,
            predicted_ratings=predicted[order] if predicted is not None and len(order) else None,
        )

    # ------------------------------------------------------------ item-to-item
    def similar(self, row: int, k: int = 12, vector: sp.csr_matrix | None = None, candidate_rows=None,
                weights: np.ndarray | None = None):
        """Content-based cosine similarity to one movie (or an external vector).

        `weights` (one per catalog row) scales the ranking only; the returned values stay cosines."""
        q = vector if vector is not None else self.features[row]
        sims = np.asarray((self.features @ q.T).todense()).ravel()
        cand = np.arange(len(sims)) if candidate_rows is None else np.asarray(candidate_rows, dtype=int)
        if row is not None and row >= 0:
            cand = cand[cand != row]
        s = sims[cand]
        ranked = s if weights is None else s * weights[cand]
        order = top_k(ranked, self.catalog_ids[cand], k, tiebreak=self.pop_count[cand])
        return cand[order], s[order]

    def best_anchor(self, row: int, hist_rows, hist_ratings) -> tuple[int, float, float] | None:
        """Which liked movie is most similar to `row`? Used for honest explanations."""
        hist_rows = np.asarray(hist_rows, dtype=int)
        hist_ratings = np.asarray(hist_ratings, dtype=float)
        ok = (hist_rows >= 0) & (hist_ratings >= self.content_model.like_threshold)
        if not ok.any():
            return None
        hr, rr = hist_rows[ok], hist_ratings[ok]
        sims = np.asarray((self.features[hr] @ self.features[row].T).todense()).ravel()
        j = int(np.argmax(sims))
        return int(hr[j]), float(rr[j]), float(sims[j])


# ====================================================================== people-aware space

PEOPLE_SPACE_FILES = {
    "content_model": "people_content_model.joblib",
    "features": "people_features.npz",
    "manifest": "people_space.json",
}


@dataclass
class PeopleSpace:
    """A second content space that always includes cast & crew (fixed weight, NOT tuned on
    ratings). It powers person-driven features only — "If you like <person>", per-person rails —
    where the question is "who made it", not "what will this user rate highly". The validated
    ranking (Recommender.features) is unchanged by it. Rows are aligned with catalog_ids."""

    content_model: ContentModel
    features: sp.csr_matrix
    catalog_ids: np.ndarray
    manifest: dict = field(default_factory=dict)

    def save(self, directory: Path = ARTIFACTS_DIR, extra: dict | None = None) -> dict:
        directory = Path(directory)
        joblib.dump(self.content_model, directory / PEOPLE_SPACE_FILES["content_model"])
        sp.save_npz(directory / PEOPLE_SPACE_FILES["features"], self.features)
        man = {**(extra or {}), "catalog_ids_sha256": hashlib.sha256(np.asarray(self.catalog_ids).tobytes()).hexdigest(),
               "file_sha256": {k: hashlib.sha256((directory / f).read_bytes()).hexdigest()
                               for k, f in PEOPLE_SPACE_FILES.items() if k != "manifest"}}
        (directory / PEOPLE_SPACE_FILES["manifest"]).write_text(json.dumps(man, indent=2, default=float))
        self.manifest = man
        return man

    @classmethod
    def load(cls, directory: Path, catalog_ids: np.ndarray) -> "PeopleSpace | None":
        """None if absent or not built for this catalog (the app then falls back to the main space)."""
        directory = Path(directory)
        if not all((directory / f).exists() for f in PEOPLE_SPACE_FILES.values()):
            return None
        man = json.loads((directory / PEOPLE_SPACE_FILES["manifest"]).read_text())
        if man.get("catalog_ids_sha256") != hashlib.sha256(np.asarray(catalog_ids).tobytes()).hexdigest():
            return None
        for k, f in PEOPLE_SPACE_FILES.items():
            if k != "manifest" and hashlib.sha256((directory / f).read_bytes()).hexdigest() != man["file_sha256"][k]:
                raise ValueError(f"{f} does not match its recorded checksum")
        model = joblib.load(directory / PEOPLE_SPACE_FILES["content_model"])  # trusted local file
        return cls(model, sp.load_npz(directory / PEOPLE_SPACE_FILES["features"]).tocsr(), np.asarray(catalog_ids), man)
