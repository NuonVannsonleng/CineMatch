"""Unit tests for the ML pipeline: leakage, exclusion, normalisation, fold-in, metrics, determinism."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.config import PROCESSED_DIR
from ml.metrics import ndcg_at_k, precision_at_k, recall_at_k, rmse
from ml.models import ContentModel, MatrixFactorization, PopularityModel, hybrid_scores, minmax, top_k
from ml.preprocess import chronological_split, parse_title, validate_ratings
from ml.recommend import Recommender


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tiny():
    """Synthetic catalog with two taste clusters: sci-fi fans and romance fans."""
    rng = np.random.default_rng(0)
    movies = pd.DataFrame(
        {
            "movieId": np.arange(1, 13),
            "genres": ["Sci-Fi|Action"] * 4 + ["Romance|Drama"] * 4 + ["Comedy"] * 3 + ["Sci-Fi|Thriller"],
            "year": [1999, 2010, 2014, 1982, 1997, 2004, 1995, 2016, 1990, 2001, 2011, 2019],
        }
    )
    rows = []
    for u in range(1, 31):
        fan = "scifi" if u <= 15 else "romance"
        for m in range(1, 12):
            if rng.random() < 0.7:
                like = (m <= 4 and fan == "scifi") or (5 <= m <= 8 and fan == "romance")
                r = float(np.clip(np.round((4.5 if like else 2.0) + rng.normal(0, 0.5)) * 2 / 2, 0.5, 5))
                rows.append((u, m, r, 1000 + len(rows)))
    train = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    item_ids = np.sort(train["movieId"].unique())
    user_ids = np.sort(train["userId"].unique())
    uidx = {u: i for i, u in enumerate(user_ids)}
    iidx = {m: i for i, m in enumerate(item_ids)}
    docs = ContentModel.build_docs(movies, None)
    content = ContentModel.fit(docs, 1.0, 0.6, 0.25, 1, 4.0)
    feats = content.transform(docs)
    mf = MatrixFactorization(4, 0.02, 0.02, max_epochs=30, seed=1)
    mf.fit(len(user_ids), len(item_ids), train.userId.map(uidx).to_numpy(), train.movieId.map(iidx).to_numpy(), train.rating.to_numpy())
    pop = PopularityModel.fit(train, item_ids, 0.5)
    rec = Recommender(content, feats, movies["movieId"].to_numpy(), mf, pop, alpha=0.5, foldin_lambda=1.0, min_cf_ratings=2)
    return {"rec": rec, "train": train, "movies": movies, "mf": mf, "uidx": uidx, "iidx": iidx}


# ---------------------------------------------------------------- preprocessing
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Matrix, The (1999)", ("The Matrix", None, 1999)),
        ("2001: A Space Odyssey (1968)", ("2001: A Space Odyssey", None, 1968)),
        ("Spirited Away (Sen to Chihiro no kamikakushi) (2001)", ("Spirited Away", "Sen to Chihiro no kamikakushi", 2001)),
        ("Babylon 5", ("Babylon 5", None, None)),
        ("Stranger Things (2016-)", ("Stranger Things", None, 2016)),
        ("1984 (1984)", ("1984", None, 1984)),
    ],
)
def test_parse_title(raw, expected):
    assert parse_title(raw) == expected


def test_validate_ratings_keeps_latest_duplicate_and_drops_invalid():
    df = pd.DataFrame(
        {"userId": [1, 1, 1, 2, 2], "movieId": [10, 10, 11, 10, 12], "rating": [3.0, 4.5, 4.2, 6.0, 5.0], "timestamp": [5, 9, 3, 4, 2]}
    )
    report, out = validate_ratings(df)
    assert report["duplicate_user_movie_rows"] == 2
    assert report["invalid_rating_values"] == 2  # 4.2 is not a half star, 6.0 out of range
    assert out[(out.userId == 1) & (out.movieId == 10)].rating.item() == 4.5  # latest kept
    assert len(out) == 2


def test_chronological_split_has_no_time_leakage():
    ts = np.arange(1000)
    df = pd.DataFrame({"userId": ts % 7, "movieId": ts % 13, "rating": 4.0, "timestamp": ts})
    out, info = chronological_split(df, 0.8, 0.1)
    tr, va, te = (out[out.split == s].timestamp for s in ("train", "val", "test"))
    assert tr.max() < va.min() and va.max() < te.min()
    assert info["train"]["ratings"] == 800 and info["val"]["ratings"] == 100 and info["test"]["ratings"] == 100


@pytest.mark.skipif(not (PROCESSED_DIR / "ratings_split.csv").exists(), reason="processed data not generated")
def test_real_split_and_tags_respect_cutoff():
    import json

    r = pd.read_csv(PROCESSED_DIR / "ratings_split.csv")
    rep = json.loads((PROCESSED_DIR / "preprocess_report.json").read_text())
    t1, t2 = rep["split"]["train_cutoff_ts"], rep["split"]["val_cutoff_ts"]
    assert (r[r.split == "train"].timestamp < t1).all()
    assert r[r.split == "val"].timestamp.between(t1, t2 - 1).all()
    assert (r[r.split == "test"].timestamp >= t2).all()
    assert not r.duplicated(["userId", "movieId"]).any()
    tags = pd.read_csv(PROCESSED_DIR / "tags.csv")
    assert (tags[tags.train_eligible].timestamp < t1).all()


# ---------------------------------------------------------------- models
def test_minmax_and_constant_scores():
    assert np.allclose(minmax(np.array([2.0, 4.0, 3.0])), [0, 1, 0.5])
    assert np.allclose(minmax(np.array([3.0, 3.0])), [0, 0])  # constant -> no information
    assert minmax(np.array([])).size == 0
    h = hybrid_scores(np.array([1.0, 1.0]), np.array([0.0, 2.0]), alpha=0.5)
    assert np.allclose(h, [0.0, 0.5])


def test_top_k_is_deterministic_with_tiebreaks():
    scores = np.array([0.5, 0.9, 0.5, 0.5])
    ids = np.array([40, 10, 30, 20])
    assert top_k(scores, ids, 4).tolist() == [1, 3, 2, 0]  # ties -> ascending id
    assert top_k(scores, ids, 4, tiebreak=np.array([1, 0, 5, 1])).tolist() == [1, 2, 3, 0]


def test_popularity_bayesian_formula():
    train = pd.DataFrame({"userId": [1, 2, 3, 1], "movieId": [1, 1, 1, 2], "rating": [4.0, 4.0, 4.0, 5.0]})
    p = PopularityModel.fit(train, np.array([1, 2]), 0.0)
    p.min_votes = 2
    p.__post_init__()
    C = train.rating.mean()
    assert p.scores[0] == pytest.approx(3 / 5 * 4 + 2 / 5 * C)
    assert p.scores[1] == pytest.approx(1 / 3 * 5 + 2 / 3 * C)


def test_popularity_time_decay_favours_recent_ratings():
    day = 86400
    # movie 1: many OLD ratings; movie 2: fewer but RECENT ratings (same average)
    # movie 3: low-rated filler so the global mean sits below 4 and vote counts matter
    rows = ([(u, 1, 4.0, 0) for u in range(10)] + [(u, 2, 4.0, 1000 * day) for u in range(10, 16)]
            + [(u, 3, 2.0, 500 * day) for u in range(16, 20)])
    train = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    ids = np.array([1, 2, 3])
    plain = PopularityModel.fit(train, ids, 0.5)
    decayed = PopularityModel.fit(train, ids, 0.5, half_life_days=90, ref_ts=1000 * day)
    assert plain.scores[0] > plain.scores[1]  # without decay the older, larger count wins
    assert decayed.w_counts[1] == pytest.approx(6.0)  # recent ratings keep full weight
    assert decayed.w_counts[0] == pytest.approx(10 * 0.5 ** (1000 / 90))
    assert decayed.scores[1] > decayed.scores[0]  # with decay the recent movie wins
    # raw counts and the rating-prediction baseline are untouched by decay
    assert decayed.counts.tolist() == [10, 6, 4]
    np.testing.assert_allclose(decayed.rating_scores, plain.rating_scores)


def test_hybrid_popularity_blend_and_roundtrip(tiny, tmp_path):
    rec = tiny["rec"]
    hist = (rec.rows_for([1, 2]), np.array([5.0, 5.0]))
    base = rec.rank(*hist, mode="hybrid", k=8)
    rec.pop_weight = 1.0  # all popularity: hybrid order must follow the popularity score
    try:
        full = rec.rank(*hist, mode="hybrid", k=8)
        pop_order = full.rows[np.argsort(-rec.pop_score[full.rows], kind="stable")]
        assert rec.pop_score[full.rows].tolist() == rec.pop_score[pop_order].tolist()
        rec.save(tmp_path, {"model_version": "test"})
        again = Recommender.load(tmp_path).rank(*hist, mode="hybrid", k=8)
        assert again.rows.tolist() == full.rows.tolist()
    finally:
        rec.pop_weight = 0.0
    assert rec.rank(*hist, mode="hybrid", k=8).rows.tolist() == base.rows.tolist()


def test_mf_training_reduces_loss_and_is_seeded(tiny):
    h = tiny["mf"].history
    assert h[-1]["train_rmse"] < h[0]["train_rmse"]
    t = tiny["train"]
    u = t.userId.map(tiny["uidx"]).to_numpy()
    i = t.movieId.map(tiny["iidx"]).to_numpy()
    a = MatrixFactorization(4, 0.02, 0.02, max_epochs=3, seed=7).fit(30, 11, u, i, t.rating.to_numpy())
    b = MatrixFactorization(4, 0.02, 0.02, max_epochs=3, seed=7).fit(30, 11, u, i, t.rating.to_numpy())
    assert np.array_equal(a.P, b.P) and np.array_equal(a.Q, b.Q)


def test_fold_in_solves_regularised_least_squares(tiny):
    mf = tiny["mf"]
    cols = np.array([0, 1, 2, 3, 5])
    r = np.array([5.0, 4.5, 5.0, 4.0, 1.5])
    lam = 1.0
    bu, p = mf.fold_in(cols, r, lam)
    # gradient of the objective must be ~0 at the solution
    resid = r - (mf.mu + mf.bi[cols] + bu + mf.Q[cols] @ p)
    assert abs(-resid.sum() + lam * bu) < 1e-8
    assert np.allclose(-(mf.Q[cols].T @ resid) + lam * p, 0, atol=1e-8)
    # a sci-fi lover's folded-in factors rank sci-fi above romance
    scores = mf.item_scores(bu, p)
    assert scores[[0, 1, 2, 3]].mean() > scores[[4, 5, 6, 7]].mean()


def test_rank_excludes_rated_items_in_every_mode(tiny):
    rec = tiny["rec"]
    hist = rec.rows_for([1, 2, 5])
    for mode in ("popularity", "content", "mf", "hybrid"):
        res = rec.rank(hist, [5.0, 4.5, 1.0], mode=mode, k=20)
        got = set(rec.catalog_ids[res.rows].tolist())
        assert not got & {1, 2, 5}, mode
        assert not res.fallback, mode
        assert len(got) == len(res.rows)


def test_rank_fallbacks_are_flagged(tiny):
    rec = tiny["rec"]
    res = rec.rank([], [], mode="hybrid", k=5)
    assert res.fallback and res.mode_used == "popularity"
    res = rec.rank([], [], mode="hybrid", k=5, favorite_genres=["Romance"])
    assert res.fallback and res.mode_used == "content"
    top = rec.catalog_ids[res.rows[:4]].tolist()
    assert set(top) == {5, 6, 7, 8}
    res = rec.rank(rec.rows_for([1]), [5.0], mode="mf", k=5)  # 1 rating < min_cf_ratings=2
    assert res.fallback and res.mode_used == "popularity"


def test_content_model_handles_new_movie(tiny):
    rec = tiny["rec"]
    vec = rec.content_model.transform([{"genres": ["Sci-Fi", "Action"], "tags": ["never-seen-tag"], "year": 2024}])
    assert vec.shape[1] == rec.features.shape[1]
    assert np.isclose(np.sqrt(vec.multiply(vec).sum()), 1.0)
    rows, sims = rec.similar(-1, k=3, vector=vec)
    assert set(rec.catalog_ids[rows].tolist()) <= {1, 2, 3, 4, 12}


def test_ranking_is_reproducible(tiny):
    rec = tiny["rec"]
    a = rec.rank(rec.rows_for([1, 6]), [5.0, 2.0], mode="hybrid", k=8)
    b = rec.rank(rec.rows_for([1, 6]), [5.0, 2.0], mode="hybrid", k=8)
    assert a.rows.tolist() == b.rows.tolist()


def test_save_and_load_roundtrip(tiny, tmp_path):
    rec = tiny["rec"]
    rec.save(tmp_path, {"model_version": "test"})
    rec2 = Recommender.load(tmp_path)
    a = rec.rank(rec.rows_for([1, 2]), [5, 5], mode="hybrid", k=5)
    b = rec2.rank(rec2.rows_for([1, 2]), [5, 5], mode="hybrid", k=5)
    assert a.rows.tolist() == b.rows.tolist()


def test_missing_artifacts_reported(tmp_path):
    from ml.recommend import MissingArtifactsError

    with pytest.raises(MissingArtifactsError, match="python -m ml.train"):
        Recommender.load(tmp_path)


# ---------------------------------------------------------------- metrics
def test_ranking_metrics_by_hand():
    rec = [1, 2, 3, 4, 5]
    rel = {2, 5, 9}
    assert precision_at_k(rec, rel, 5) == pytest.approx(2 / 5)
    assert precision_at_k([2], rel, 5) == pytest.approx(1 / 5)  # short list still divided by K
    assert recall_at_k(rec, rel, 5) == pytest.approx(2 / 3)
    dcg = 1 / np.log2(3) + 1 / np.log2(6)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert ndcg_at_k(rec, rel, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k([2, 5, 9], rel, 3) == pytest.approx(1.0)
    assert rmse(np.array([1.0, 3.0]), np.array([2.0, 3.0])) == pytest.approx(np.sqrt(0.5))


# ---------------------------------------------------------------- cast & crew features
def _credit_catalog():
    movies = pd.DataFrame({"movieId": [1, 2, 3, 4], "genres": ["Drama"] * 4, "year": [2000, 2001, 2002, 2003]})
    credits = pd.DataFrame([
        (1, "director", "Q1"), (2, "director", "Q1"), (3, "director", "Q2"), (4, "director", "Q3"),
        (1, "cast", "Q10"), (2, "cast", "Q10"), (3, "cast", "Q11"), (4, "cast", "Q12"),
    ], columns=["movieId", "group", "person_id"])
    return movies, credits


def test_credit_weight_zero_matches_v11_features():
    movies, credits = _credit_catalog()
    plain = ContentModel.fit(ContentModel.build_docs(movies, None), 1.0, 0.6, 0.25, 1, 4.0)
    docs = ContentModel.build_docs(movies, None, credits)
    zero = ContentModel.fit(docs, 1.0, 0.6, 0.25, 1, 4.0, credit_weight=0.0)
    assert zero.credit_groups == {}
    assert np.allclose(plain.transform(docs).toarray(), zero.transform(docs).toarray())


def test_shared_director_and_cast_raise_similarity():
    movies, credits = _credit_catalog()
    docs = ContentModel.build_docs(movies, None, credits)
    model = ContentModel.fit(docs, 1.0, 0.6, 0.25, 1, 4.0, credit_weight=1.0, min_person_df=2)
    # only people on >= 2 training movies enter the vocabulary: Q1 (director) and Q10 (cast)
    assert model.known_people() == {"director": {"Q1"}, "cast": {"Q10"}}
    X = model.transform(docs).toarray()
    sim = X @ X.T
    assert sim[0, 1] > sim[0, 2] and sim[0, 1] > sim[0, 3]  # films 1 and 2 share director + lead actor
    # a favourite person pulls the profile towards their films
    prof = model.user_profile(model.transform(docs), np.array([], dtype=int), np.array([]),
                              favorite_people={"director": ["Q1"]})
    scores = X @ prof
    assert scores[0] > scores[2] and scores[1] > scores[3]
    assert set(model.block_slices()) == {"genres", "tags", "years", "director", "cast"}


def test_people_space_round_trip_and_catalog_guard(tmp_path):
    from ml.recommend import PeopleSpace

    movies, credits = _credit_catalog()
    docs = ContentModel.build_docs(movies, None, credits)
    model = ContentModel.fit(docs, 1.0, 0.6, 0.25, 1, 4.0, credit_weight=1.0, min_person_df=2)
    ids = movies["movieId"].to_numpy()
    PeopleSpace(model, model.transform(docs), ids).save(tmp_path, {"credit_weight": 1.0})
    loaded = PeopleSpace.load(tmp_path, ids)
    assert loaded is not None and loaded.features.shape == model.transform(docs).shape
    assert PeopleSpace.load(tmp_path, ids[::-1].copy()) is None  # built for another catalog -> not used
    (tmp_path / "people_features.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        PeopleSpace.load(tmp_path, ids)
