"""The four CineMatch recommenders.

A. PopularityModel   – Bayesian weighted rating from training counts/means.
B. ContentModel      – TF-IDF features (genres, training-period tags, decade) + cosine.
C. MatrixFactorization – explicit biased MF trained with NumPy SGD (real training loop).
D. hybrid scoring    – alpha * content + (1 - alpha) * collaborative, per-user min-max normalised.

All models are independent of the web app and can be trained/evaluated from the CLI.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ml.config import RATING_MAX, RATING_MIN

# ====================================================================== A. popularity


@dataclass
class PopularityModel:
    """WR(i) = v/(v+m) * R_i + m/(v+m) * C

    v = number of training ratings for movie i, R_i = its mean training rating,
    C = global mean training rating, m = min_votes (quantile of training counts).
    A movie with few ratings is pulled toward C, so a single 5-star vote cannot
    beat a movie with hundreds of 4.3-star votes.

    Optional time decay (ranking only): each rating gets weight 0.5 ** (age / half_life),
    age measured back from the end of the training window, so v and R_i become a
    decayed count and a decayed mean — recent attention counts more. `counts`/`means`
    always stay the raw values (used for display, support filters and the
    rating-prediction baseline `rating_scores`, which never decays).
    """

    item_ids: np.ndarray
    counts: np.ndarray
    means: np.ndarray
    global_mean: float
    min_votes: float
    w_counts: np.ndarray | None = None
    w_means: np.ndarray | None = None
    half_life_days: float | None = None
    min_votes_raw: float | None = None
    scores: np.ndarray = field(init=False)
    rating_scores: np.ndarray = field(init=False)

    def __post_init__(self):
        C = self.global_mean
        v = (self.w_counts if self.w_counts is not None else self.counts).astype(float)
        R = self.w_means if self.w_means is not None else self.means
        m = float(self.min_votes)
        self.scores = v / (v + m) * R + m / (v + m) * C
        v0, m0 = self.counts.astype(float), float(self.min_votes_raw if self.min_votes_raw is not None else self.min_votes)
        self.rating_scores = v0 / (v0 + m0) * self.means + m0 / (v0 + m0) * C

    @staticmethod
    def decay_weights(timestamps: np.ndarray, ref_ts: float, half_life_days: float) -> np.ndarray:
        age_days = np.maximum(ref_ts - np.asarray(timestamps, dtype=float), 0.0) / 86400.0
        return np.power(0.5, age_days / half_life_days)

    @classmethod
    def fit(cls, train: pd.DataFrame, item_ids: np.ndarray, min_votes_quantile: float,
            half_life_days: float | None = None, ref_ts: float | None = None) -> "PopularityModel":
        g = train.groupby("movieId")["rating"].agg(["count", "mean"]).reindex(item_ids)
        counts = g["count"].to_numpy()
        min_votes_raw = float(np.quantile(counts, min_votes_quantile))
        w_counts = w_means = None
        min_votes = min_votes_raw
        if half_life_days:
            ref = float(train["timestamp"].max()) if ref_ts is None else float(ref_ts)
            w = cls.decay_weights(train["timestamp"].to_numpy(), ref, half_life_days)
            tmp = pd.DataFrame({"movieId": train["movieId"].to_numpy(), "w": w, "wr": w * train["rating"].to_numpy()})
            agg = tmp.groupby("movieId")[["w", "wr"]].sum().reindex(item_ids)
            w_counts = agg["w"].to_numpy()
            w_means = agg["wr"].to_numpy() / np.maximum(w_counts, 1e-300)
            min_votes = float(np.quantile(w_counts, min_votes_quantile))
        return cls(
            item_ids=item_ids,
            counts=counts,
            means=g["mean"].to_numpy(),
            global_mean=float(train["rating"].mean()),
            min_votes=min_votes,
            w_counts=w_counts,
            w_means=w_means,
            half_life_days=half_life_days,
            min_votes_raw=min_votes_raw,
        )

    def predict_rating(self, item_idx: np.ndarray) -> np.ndarray:
        return self.scores[item_idx]


# ====================================================================== B. content


def _genre_tokens(doc: dict) -> list[str]:
    return [g.lower().replace(" ", "_").replace("-", "_") for g in doc.get("genres", []) if g]


def _tag_tokens(doc: dict) -> list[str]:
    return [t.lower().strip().replace(" ", "_") for t in doc.get("tags", []) if t and t.strip()]


def _year_tokens(doc: dict) -> list[str]:
    y = doc.get("year")
    if y is None or (isinstance(y, float) and math.isnan(y)):
        return []
    y = int(y)
    return [f"decade_{y // 10 * 10}", f"era_{'classic' if y < 1980 else 'modern' if y < 2005 else 'recent'}"]


def _identity(x):
    return x


# Cast & crew feature blocks (ml/credits.py). Relative weights are a fixed prior (who shapes a
# film's feel most: lead cast and director); one overall multiplier is tuned on validation.
CREDIT_GROUP_WEIGHTS: dict[str, float] = {
    "cast": 1.0, "director": 1.0, "writer": 0.6, "producer": 0.4, "studio": 0.3, "composer": 0.4, "crew": 0.3,
}


def _credit_tokens(doc: dict, group: str) -> list[str]:
    return [p for p in (doc.get("people") or {}).get(group, []) if p]


@dataclass
class ContentModel:
    """Item features = [w_g * tfidf(genres) | w_t * tfidf(tags) | w_y * tfidf(decade) | w_c * w_r * tfidf(people in role r) ...],
    L2-normalised.

    People are Wikidata IDs (never names), one TF-IDF block per role group (cast, director,
    writer, producer, studio, composer, crew). A person must appear on >= min_person_df
    training-catalog movies to enter a vocabulary. w_c = 0 reproduces the v1.1 model exactly.

    "Training" here is feature fitting (vocabularies + IDF weights), not rating prediction.
    The vectorizers are fitted on training-catalog movies only, then used to transform
    any movie — including movies the collaborative model has never seen.
    """

    genre_vec: TfidfVectorizer
    tag_vec: TfidfVectorizer
    year_vec: TfidfVectorizer
    weights: tuple[float, float, float]
    like_threshold: float
    credit_vecs: dict | None = None  # group -> TfidfVectorizer (None in v1.0/v1.1 artifacts)
    credit_weight: float = 0.0

    @staticmethod
    def build_docs(movies: pd.DataFrame, tags: pd.DataFrame | None, credits: pd.DataFrame | None = None) -> list[dict]:
        tag_map: dict[int, list[str]] = {}
        if tags is not None and len(tags):
            tag_map = tags.groupby("movieId")["tag"].apply(list).to_dict()
        people_map: dict[int, dict[str, list[str]]] = {}
        if credits is not None and len(credits):
            c = credits[credits["group"].isin(CREDIT_GROUP_WEIGHTS)]
            for (mid, group), ids in c.groupby(["movieId", "group"])["person_id"]:
                people_map.setdefault(int(mid), {})[group] = list(ids)
        docs = []
        for row in movies.itertuples(index=False):
            genres = row.genres.split("|") if isinstance(row.genres, str) and row.genres else []
            year = None if pd.isna(row.year) else int(row.year)
            docs.append({"genres": genres, "tags": tag_map.get(row.movieId, []), "year": year,
                         "people": people_map.get(int(row.movieId), {})})
        return docs

    @classmethod
    def fit(cls, train_docs: list[dict], genre_w: float, tag_w: float, year_w: float, min_tag_df: int, like_threshold: float,
            credit_weight: float = 0.0, min_person_df: int = 2):
        kw = dict(analyzer=_identity, lowercase=False, sublinear_tf=True, norm="l2")
        genre_vec = TfidfVectorizer(**kw).fit([_genre_tokens(d) for d in train_docs])
        tag_vec = TfidfVectorizer(min_df=min_tag_df, **kw)
        tag_docs = [_tag_tokens(d) for d in train_docs]
        try:
            tag_vec.fit(tag_docs)
        except ValueError:  # no tag survives min_df
            tag_vec = TfidfVectorizer(**kw).fit([["__none__"]])
        year_vec = TfidfVectorizer(**kw).fit([_year_tokens(d) for d in train_docs])
        credit_vecs = None
        if credit_weight > 0:
            credit_vecs = {}
            for group in CREDIT_GROUP_WEIGHTS:
                docs = [_credit_tokens(d, group) for d in train_docs]
                try:
                    credit_vecs[group] = TfidfVectorizer(min_df=min_person_df, **kw).fit(docs)
                except ValueError:  # nobody in this role appears on enough training movies
                    pass
        return cls(genre_vec, tag_vec, year_vec, (genre_w, tag_w, year_w), like_threshold, credit_vecs, credit_weight)

    @property
    def credit_groups(self) -> dict:
        return getattr(self, "credit_vecs", None) or {}

    def transform(self, docs: list[dict]) -> sp.csr_matrix:
        wg, wt, wy = self.weights
        blocks = [
            wg * self.genre_vec.transform([_genre_tokens(d) for d in docs]),
            wt * self.tag_vec.transform([_tag_tokens(d) for d in docs]),
            wy * self.year_vec.transform([_year_tokens(d) for d in docs]),
        ]
        wc = getattr(self, "credit_weight", 0.0)
        for group, vec in self.credit_groups.items():
            blocks.append(wc * CREDIT_GROUP_WEIGHTS[group] * vec.transform([_credit_tokens(d, group) for d in docs]))
        return normalize(sp.hstack(blocks).tocsr(), norm="l2")

    def genre_vector(self, genres: list[str]) -> sp.csr_matrix:
        return self.transform([{"genres": genres, "tags": [], "year": None}])

    def people_vector(self, people: dict[str, list[str]]) -> sp.csr_matrix:
        """Feature vector of a set of people, e.g. {"cast": ["Q2263"], "director": ["Q41422"]}."""
        return self.transform([{"genres": [], "tags": [], "year": None, "people": people}])

    def block_slices(self) -> dict[str, slice]:
        """Column range of each feature block, in transform() order."""
        out, start = {}, 0
        sizes = [("genres", len(self.genre_vec.vocabulary_)), ("tags", len(self.tag_vec.vocabulary_)),
                 ("years", len(self.year_vec.vocabulary_))]
        sizes += [(g, len(v.vocabulary_)) for g, v in self.credit_groups.items()]
        for name, n in sizes:
            out[name] = slice(start, start + n)
            start += n
        return out

    def known_people(self) -> dict[str, set[str]]:
        return {g: set(v.vocabulary_) for g, v in self.credit_groups.items()}

    @property
    def n_features(self) -> int:
        return (len(self.genre_vec.vocabulary_) + len(self.tag_vec.vocabulary_) + len(self.year_vec.vocabulary_)
                + sum(len(v.vocabulary_) for v in self.credit_groups.values()))

    def user_profile(
        self,
        features: sp.csr_matrix,
        rated_rows: np.ndarray,
        ratings: np.ndarray,
        favorite_genres: list[str] | None = None,
        favorite_people: dict[str, list[str]] | None = None,
        extra_vectors: list[np.ndarray] | None = None,
    ) -> np.ndarray | None:
        """Weighted mean of liked-movie vectors, then L2 normalised.

        weight = rating - like_threshold + 1  (4 -> 1, 4.5 -> 1.5, 5 -> 2)
        If the user liked nothing yet, their highest-rated movies are used instead.
        Favourite genres from onboarding count like one extra liked movie; so do favourite
        people (actors, directors, ...), when the model has cast & crew features. Each of
        `extra_vectors` (e.g. a favourite person's mean title vector) also counts as one liked movie.
        """
        vecs = []
        if len(rated_rows):
            ratings = np.asarray(ratings, dtype=float)
            liked = ratings >= self.like_threshold
            if not liked.any():
                liked = ratings >= ratings.max()
                w = np.ones(liked.sum())
            else:
                w = ratings[liked] - self.like_threshold + 1.0
            m = features[np.asarray(rated_rows)[liked]]
            vecs.append(np.asarray(m.T @ w).ravel())
        if favorite_genres:
            vecs.append(np.asarray(self.genre_vector(favorite_genres).todense()).ravel())
        if favorite_people and self.credit_groups:
            v = np.asarray(self.people_vector(favorite_people).todense()).ravel()
            if v.any():
                vecs.append(v)
        vecs += [np.asarray(v, dtype=float).ravel() for v in (extra_vectors or []) if v is not None]
        if not vecs:
            return None
        prof = np.sum(vecs, axis=0)
        n = np.linalg.norm(prof)
        return prof / n if n > 0 else None


# ====================================================================== C. matrix factorization


@dataclass
class MatrixFactorization:
    """Explicit biased matrix factorization.

        r_hat(u, i) = mu + b_u + b_i + P[u] . Q[i]

    Trained with stochastic gradient descent on OBSERVED ratings only (missing
    ratings are never treated as zero). Loss per rating:
        (r - r_hat)^2 + reg * (b_u^2 + b_i^2 + |P[u]|^2 + |Q[i]|^2)
    """

    n_factors: int
    lr: float
    reg: float
    max_epochs: int = 40
    patience: int = 3
    init_std: float = 0.1
    seed: int = 42
    mu: float = 0.0
    bu: np.ndarray | None = None
    bi: np.ndarray | None = None
    P: np.ndarray | None = None
    Q: np.ndarray | None = None
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0

    def predict(self, u_idx: np.ndarray, i_idx: np.ndarray, clip: bool = True) -> np.ndarray:
        pred = self.mu + self.bu[u_idx] + self.bi[i_idx] + np.einsum("ij,ij->i", self.P[u_idx], self.Q[i_idx])
        return np.clip(pred, RATING_MIN, RATING_MAX) if clip else pred

    def _rmse(self, u, i, r):
        return float(np.sqrt(np.mean((self.predict(u, i) - r) ** 2))) if len(r) else float("nan")

    def fit(self, n_users, n_items, u, i, r, val=None, verbose=False) -> "MatrixFactorization":
        rng = np.random.default_rng(self.seed)
        self.mu = float(r.mean())
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        self.P = rng.normal(0, self.init_std, (n_users, self.n_factors))
        self.Q = rng.normal(0, self.init_std, (n_items, self.n_factors))
        lr, reg = self.lr, self.reg
        best = (np.inf, None)
        bad_epochs = 0
        u_l, i_l, r_l = u.tolist(), i.tolist(), r.tolist()
        mu, bu, bi, P, Q = self.mu, self.bu, self.bi, self.P, self.Q
        for epoch in range(1, self.max_epochs + 1):
            t0 = time.perf_counter()
            order = rng.permutation(len(r_l))  # shuffled epoch
            sq_err = 0.0
            for idx in order.tolist():
                uu, ii, rr = u_l[idx], i_l[idx], r_l[idx]
                pu = P[uu].copy()
                qi = Q[ii]
                err = rr - (mu + bu[uu] + bi[ii] + pu.dot(qi))
                sq_err += err * err
                bu[uu] += lr * (err - reg * bu[uu])
                bi[ii] += lr * (err - reg * bi[ii])
                P[uu] += lr * (err * qi - reg * pu)
                Q[ii] += lr * (err * pu - reg * qi)
            train_rmse = self._rmse(u, i, r)
            reg_term = reg * (np.sum(bu**2) + np.sum(bi**2) + np.sum(P**2) + np.sum(Q**2))
            rec = {
                "epoch": epoch,
                "train_rmse": train_rmse,
                "sgd_running_rmse": math.sqrt(sq_err / len(r_l)),
                "train_objective": float(np.sum((self.predict(u, i, clip=False) - r) ** 2) + reg_term),
                "seconds": time.perf_counter() - t0,
            }
            if val is not None:
                rec["val_rmse"] = self._rmse(*val)
                rec["val_mae"] = float(np.mean(np.abs(self.predict(val[0], val[1]) - val[2])))
            self.history.append(rec)
            if verbose:
                print(
                    f"  epoch {epoch:2d} train_rmse={train_rmse:.4f} val_rmse={rec.get('val_rmse', float('nan')):.4f} ({rec['seconds']:.1f}s)"
                )
            if val is not None:
                if rec["val_rmse"] < best[0] - 1e-5:
                    best = (rec["val_rmse"], (bu.copy(), bi.copy(), P.copy(), Q.copy(), epoch))
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= self.patience:
                        break
        if val is not None and best[1] is not None:  # restore best epoch (early stopping)
            self.bu, self.bi, self.P, self.Q, self.best_epoch = best[1]
        else:
            self.best_epoch = len(self.history)
        return self

    # -------------------------------------------------- fold-in for new/app users
    def fold_in(self, item_idx: np.ndarray, ratings: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
        """Infer (b_u, p_u) for a user NOT in training with item parameters FIXED.

        Solves the regularised least-squares problem
            min sum_j (r_j - mu - b_j - b_u - p.q_j)^2 + lam * (b_u^2 + |p|^2)
        in closed form: x = (A^T A + lam I)^-1 A^T y, where A = [1, Q_j].
        """
        item_idx = np.asarray(item_idx, dtype=int)
        if len(item_idx) == 0:
            return 0.0, np.zeros(self.n_factors)
        y = np.asarray(ratings, dtype=float) - self.mu - self.bi[item_idx]
        A = np.hstack([np.ones((len(item_idx), 1)), self.Q[item_idx]])
        x = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
        return float(x[0]), x[1:]

    def item_scores(self, bu: float, p: np.ndarray, item_idx: np.ndarray | None = None) -> np.ndarray:
        """Predicted (unclipped) ratings for ranking."""
        Q, bi = (self.Q, self.bi) if item_idx is None else (self.Q[item_idx], self.bi[item_idx])
        return self.mu + bu + bi + Q @ p


# ====================================================================== D. hybrid


def minmax(x: np.ndarray) -> np.ndarray:
    """Per-user min-max normalisation to [0, 1]. Constant scores -> all zeros
    (they carry no ranking information, so the other component decides)."""
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(initial=np.inf), x.max(initial=-np.inf)
    if not np.isfinite(lo) or hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def hybrid_scores(content: np.ndarray, collab: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * minmax(content) + (1.0 - alpha) * minmax(collab)


def top_k(scores: np.ndarray, candidate_ids: np.ndarray, k: int, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """Deterministic ranking: score descending; ties broken by `tiebreak` descending
    (e.g. training rating count), then by ascending movie id."""
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=-np.inf)
    keys = [candidate_ids]
    if tiebreak is not None:
        keys.append(-np.asarray(tiebreak, dtype=float))
    keys.append(-scores)
    order = np.lexsort(tuple(keys))
    return order[:k]
