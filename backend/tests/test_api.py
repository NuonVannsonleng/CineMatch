"""API tests against a migrated, seeded database and the real trained artifacts."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from conftest import movie_id

API = "/api/v1"


# ---------------------------------------------------------------- health / metrics
def test_health_and_metrics(client):
    h = client.get(f"{API}/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["catalog_movies"] >= 9000
    m = client.get(f"{API}/metrics").json()
    assert m["trained"] and m["evaluated"]
    assert set(m["evaluation"]["test"]["warm"]) == {"popularity", "content", "mf", "hybrid"}
    assert "mf_loss_curve.png" in m["figures"]
    assert client.get(f"{API}/figures/mf_loss_curve.png").status_code == 200


def test_migration_creates_schema():
    import os

    db = os.environ["DATABASE_URL"].replace("sqlite:///", "")
    tables = {r[0] for r in sqlite3.connect(db).execute("select name from sqlite_master where type='table'")}
    assert {"users", "movies", "ratings", "watchlist", "preferences", "sync_state", "alembic_version"} <= tables


# ---------------------------------------------------------------- auth
def test_register_login_and_errors(client):
    r = client.post(f"{API}/auth/register", json={"email": "Dup@Example.com", "password": "longenough1"})
    assert r.status_code == 201
    assert client.post(f"{API}/auth/register", json={"email": "dup@example.com", "password": "longenough1"}).status_code == 409
    assert client.post(f"{API}/auth/register", json={"email": "bad", "password": "longenough1"}).status_code == 422
    assert client.post(f"{API}/auth/register", json={"email": "s@example.com", "password": "short"}).status_code == 422
    assert client.post(f"{API}/auth/login", json={"email": "dup@example.com", "password": "wrong-pass"}).status_code == 401
    tok = client.post(f"{API}/auth/login", json={"email": "dup@example.com", "password": "longenough1"}).json()["access_token"]
    me = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {tok}"}).json()
    assert me["email"] == "dup@example.com" and "password_hash" not in me


def test_protected_routes_require_auth(client):
    for method, path in [("get", "/recommendations/me"), ("get", "/ratings"), ("put", "/ratings/1"), ("get", "/watchlist"), ("get", "/preferences")]:
        assert client.request(method.upper(), f"{API}{path}", json={"rating": 4}).status_code == 401
    assert client.get(f"{API}/ratings", headers={"Authorization": "Bearer garbage"}).status_code == 401


# ---------------------------------------------------------------- catalog
def test_search_filters_and_pagination(client):
    r = client.get(f"{API}/movies", params={"q": "matrix"}).json()
    assert any(m["title"] == "The Matrix" and m["year"] == 1999 for m in r["items"])
    r = client.get(f"{API}/movies", params={"genre": ["Animation", "Children"], "year_min": 2000, "sort": "rating", "page_size": 10}).json()
    assert r["total"] > 10 and r["pages"] > 1
    assert all({"Animation", "Children"} <= set(m["genres"]) and m["year"] >= 2000 for m in r["items"])
    ratings = [m["community_rating"] or 0 for m in r["items"]]
    assert ratings == sorted(ratings, reverse=True)
    p2 = client.get(f"{API}/movies", params={"genre": ["Animation", "Children"], "year_min": 2000, "sort": "rating", "page_size": 10, "page": 2}).json()
    assert not {m["id"] for m in p2["items"]} & {m["id"] for m in r["items"]}
    assert client.get(f"{API}/movies", params={"genre": "NotAGenre"}).status_code == 422
    assert client.get(f"{API}/movies", params={"year_min": 2010, "year_max": 2000}).status_code == 422
    assert client.get(f"{API}/movies", params={"q": "zzzzqqqxxnotamovie"}).json()["total"] == 0


def test_famous_films_resolve(client):
    for title, year in [("Interstellar", 2014), ("Inception", 2010), ("The Shawshank Redemption", 1994), ("Spirited Away", 2001), ("3 Idiots", 2009)]:
        items = client.get(f"{API}/movies", params={"q": title}).json()["items"]
        assert any(m["title"] == title and m["year"] == year for m in items), title


def test_movie_detail_and_similar(client):
    mid = movie_id(client, "Inception")
    d = client.get(f"{API}/movies/{mid}").json()
    assert d["title"] == "Inception" and d["in_model"] is True and d["user_rating"] is None
    s = client.get(f"{API}/movies/{mid}/similar", params={"k": 6}).json()
    assert len(s["items"]) == 6 and all(i["movie"]["id"] != mid for i in s["items"])
    assert s["items"][0]["score"] >= s["items"][-1]["score"]
    assert client.get(f"{API}/movies/99999999").status_code == 404


# ---------------------------------------------------------------- core user journey
def test_cold_start_to_personalised(client, auth):
    guest = client.get(f"{API}/recommendations/popular", params={"k": 5}).json()
    assert guest["mode_used"] == "popularity" and len(guest["items"]) == 5

    r = client.get(f"{API}/recommendations/me", headers=auth).json()
    assert r["fallback"] and r["mode_used"] == "popularity"

    client.put(f"{API}/preferences", json={"favorite_genres": ["Sci-Fi"], "onboarding_completed": True}, headers=auth)
    r = client.get(f"{API}/recommendations/me", params={"mode": "hybrid"}, headers=auth).json()
    assert r["fallback"] and r["mode_used"] == "content"

    rated = {}
    for t, v in [("Interstellar", 5), ("Inception", 5), ("The Matrix", 4.5), ("Alien", 4), ("Toy Story", 2)]:
        mid = movie_id(client, t)
        rated[mid] = v
        res = client.put(f"{API}/ratings/{mid}", json={"rating": v}, headers=auth)
        assert res.status_code == 200
    assert res.json()["collaborative_ready"] is True and res.json()["total_ratings"] == 5

    r = client.get(f"{API}/recommendations/me", params={"mode": "hybrid", "k": 12}, headers=auth).json()
    assert r["mode_used"] == "hybrid" and not r["fallback"] and r["alpha"] is not None
    ids = [i["movie"]["id"] for i in r["items"]]
    assert len(ids) == 12 and not set(ids) & set(rated)
    assert all(i["explanation"] for i in r["items"])
    assert [i["rank"] for i in r["items"]] == list(range(1, 13))

    # changing a rating changes the profile and therefore the ranking
    client.put(f"{API}/ratings/{movie_id(client, 'Interstellar')}", json={"rating": 0.5}, headers=auth)
    client.put(f"{API}/ratings/{movie_id(client, 'Inception')}", json={"rating": 0.5}, headers=auth)
    r2 = client.get(f"{API}/recommendations/me", params={"mode": "hybrid", "k": 12}, headers=auth).json()
    assert [i["movie"]["id"] for i in r2["items"]] != ids


def test_rating_upsert_validation_and_ownership(client, auth):
    mid = movie_id(client, "Titanic")
    assert client.put(f"{API}/ratings/{mid}", json={"rating": 3.5}, headers=auth).status_code == 200
    assert client.put(f"{API}/ratings/{mid}", json={"rating": 4.0}, headers=auth).status_code == 200
    mine = client.get(f"{API}/ratings", headers=auth).json()
    assert [r["rating"] for r in mine if r["movie"]["id"] == mid] == [4.0]  # unique (user, movie)
    for bad in (0, 5.5, 3.3):
        assert client.put(f"{API}/ratings/{mid}", json={"rating": bad}, headers=auth).status_code == 422
    assert client.put(f"{API}/ratings/99999999", json={"rating": 3}, headers=auth).status_code == 404

    other = client.post(f"{API}/auth/register", json={"email": "other-owner@example.com", "password": "longenough1"}).json()
    oh = {"Authorization": f"Bearer {other['access_token']}"}
    assert client.get(f"{API}/ratings", headers=oh).json() == []
    assert client.delete(f"{API}/ratings/{mid}", headers=oh).status_code == 404
    assert client.delete(f"{API}/ratings/{mid}", headers=auth).status_code == 204


def test_watchlist(client, auth):
    mid = movie_id(client, "Spirited Away")
    assert client.put(f"{API}/watchlist/{mid}", headers=auth).status_code == 200
    assert client.put(f"{API}/watchlist/{mid}", headers=auth).status_code == 200  # idempotent
    wl = client.get(f"{API}/watchlist", headers=auth).json()
    assert [w["movie"]["id"] for w in wl] == [mid]
    assert client.get(f"{API}/movies/{mid}", headers=auth).json()["in_watchlist"] is True
    assert client.delete(f"{API}/watchlist/{mid}", headers=auth).status_code == 204
    assert client.delete(f"{API}/watchlist/{mid}", headers=auth).status_code == 404


def test_discover_filters_and_validation(client, auth):
    body = {"genres": ["Horror"], "year_min": 2000, "min_rating": 3.0, "k": 8}
    r = client.post(f"{API}/recommendations/discover", json=body).json()
    assert r["items"] and all("Horror" in i["movie"]["genres"] and i["movie"]["year"] >= 2000 for i in r["items"])
    assert all(i["movie"]["community_rating"] >= 3.0 for i in r["items"])
    r = client.post(f"{API}/recommendations/discover", json={"mood": "family", "k": 5}).json()
    assert any("heuristic" in n for n in r["notes"])
    assert client.post(f"{API}/recommendations/discover", json={"mood": "angry"}).status_code == 422
    assert client.post(f"{API}/recommendations/discover", json={"genres": ["Nope"]}).status_code == 422
    r = client.post(f"{API}/recommendations/discover", json={"genres": ["Western"], "year_min": 2099}).json()
    assert r["items"] == [] and "No movies match" in r["notes"][-1]


# ---------------------------------------------------------------- TMDB merge / new-film fallback
def test_catalog_deduplication_and_new_film_fallback(client, auth):
    from app.db import SessionLocal
    from app.models import Movie
    from app.tmdb import upsert_from_tmdb

    with SessionLocal() as db:
        # an existing MovieLens movie (Inception, tmdb 27205) must be merged, not duplicated
        before = db.query(Movie).count()
        upsert_from_tmdb(db, {"id": 27205, "title": "Inception", "poster_path": "/p.jpg", "genre_ids": [28, 878]})
        upsert_from_tmdb(db, {"id": 990001, "title": "Future Space Saga", "release_date": "2026-05-01", "genre_ids": [878, 12], "overview": "x"})
        upsert_from_tmdb(db, {"id": 990001, "title": "Future Space Saga", "release_date": "2026-05-01", "genre_ids": [878, 12]})
        upsert_from_tmdb(db, {"id": 990002, "title": "Adult", "adult": True})
        db.commit()
        assert db.query(Movie).count() == before + 1
        new = db.query(Movie).filter_by(tmdb_id=990001).one()
        assert new.movielens_id is None and new.genres == "Sci-Fi|Adventure" and new.year == 2026
        incep = db.query(Movie).filter_by(tmdb_id=27205).one()
        assert incep.movielens_id is not None and incep.poster_path == "/p.jpg"
        new_id = new.id

    client.app.state.engine.attach_catalog(SessionLocal())
    d = client.get(f"{API}/movies/{new_id}").json()
    assert d["in_model"] is False
    sim = client.get(f"{API}/movies/{new_id}/similar", params={"k": 5}).json()
    assert len(sim["items"]) == 5  # content vector from the fitted vectorizer

    for t in ("Interstellar", "Inception", "The Matrix"):
        client.put(f"{API}/ratings/{movie_id(client, t)}", json={"rating": 5}, headers=auth)
    r = client.post(f"{API}/recommendations/discover", json={"genres": ["Sci-Fi"], "year_min": 2026, "k": 5}, headers=auth).json()
    item = next(i for i in r["items"] if i["movie"]["id"] == new_id)
    assert item["fallback"] and item["components"]["collaborative"] is None
    assert "content only" in item["explanation"]


def test_international_filter_uses_tmdb_language(client):
    from app.db import SessionLocal
    from app.models import Movie

    r = client.get(f"{API}/movies", params={"international": True, "page_size": 60}).json()
    before = {m["id"] for m in r["items"]}
    with SessionLocal() as db:
        spirited = db.query(Movie).filter_by(tmdb_id=129).one()  # Spirited Away
        inception = db.query(Movie).filter_by(tmdb_id=27205).one()
        spirited.original_language, inception.original_language = "ja", "en"
        sid, iid = spirited.id, inception.id
        db.commit()
    ids = {m["id"] for m in client.get(f"{API}/movies", params={"international": True, "page_size": 60}).json()["items"]}
    assert sid in ids and iid not in ids and sid not in before


def test_missing_artifacts_gives_clear_503(client, tmp_path: Path):
    from app.engine import Engine

    eng = Engine(tmp_path)
    assert not eng.ready and "python -m ml.train" in eng.error
    original = client.app.state.engine
    client.app.state.engine = eng
    try:
        r = client.post(f"{API}/recommendations/discover", json={})
        assert r.status_code == 503 and "ml.train" in r.json()["detail"]
        assert client.get(f"{API}/health").json()["status"] == "degraded"
    finally:
        client.app.state.engine = original
