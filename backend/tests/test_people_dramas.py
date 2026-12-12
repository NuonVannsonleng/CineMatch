"""Cast & crew (people) endpoints, favourite people, and the Asian drama sync (fake client, no network)."""
from __future__ import annotations

import re

import pandas as pd

from app import dramas

API = "/api/v1"
HANKS = "Q2263"


def test_people_search_and_person_page(client):
    r = client.get(f"{API}/people", params={"q": "Tom Hanks"})
    assert r.status_code == 200
    hits = r.json()
    assert hits and hits[0]["id"] == HANKS and "Actor" in hits[0]["roles"] and hits[0]["titles"] >= 10
    p = client.get(f"{API}/people/{HANKS}").json()
    assert p["name"] == "Tom Hanks" and p["wikidata_url"].endswith(HANKS)
    titles = {t["movie"]["title"] for t in p["titles"]}
    assert {"Forrest Gump", "Toy Story"} <= titles
    assert client.get(f"{API}/people/Q999999999999").status_code == 404
    assert client.get(f"{API}/people/not-an-id").status_code == 422
    # onboarding suggestions: well-known people, no query
    assert len(client.get(f"{API}/people", params={"limit": 5}).json()) == 5


def test_movie_detail_has_grouped_credits_and_person_filter(client):
    from conftest import movie_id

    mid = movie_id(client, "Forrest Gump")
    d = client.get(f"{API}/movies/{mid}").json()
    groups = {g["group"]: g for g in d["credits"]}
    assert "director" in groups and "cast" in groups
    assert any(x["id"] == HANKS for x in groups["cast"]["people"])
    assert len(groups["cast"]["people"]) <= 8
    page = client.get(f"{API}/movies", params={"person": HANKS, "page_size": 60}).json()
    assert page["total"] >= 10 and any(m["title"] == "Forrest Gump" for m in page["items"])
    # text search also matches cast names
    assert client.get(f"{API}/movies", params={"q": "Tom Hanks"}).json()["total"] >= 10


def test_person_recommendations_exclude_own_titles(client):
    r = client.get(f"{API}/people/{HANKS}/recommendations", params={"k": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    own = {t["movie"]["id"] for t in client.get(f"{API}/people/{HANKS}").json()["titles"]}
    assert len(body["items"]) == 10 and not own & {i["movie"]["id"] for i in body["items"]}
    assert all("Tom Hanks" in i["explanation"] for i in body["items"])


def test_favorite_people_saved_validated_and_used(client, auth):
    bad = client.put(f"{API}/preferences", json={"favorite_genres": [], "favorite_people": [{"id": "Q999999999999", "name": "x"}]}, headers=auth)
    assert bad.status_code == 422
    ok = client.put(f"{API}/preferences", json={"favorite_genres": [], "favorite_people": [{"id": HANKS, "name": "spoofed"}]}, headers=auth)
    assert ok.status_code == 200 and ok.json()["favorite_people"] == [{"id": HANKS, "name": "Tom Hanks", "role": None}]
    rec = client.get(f"{API}/recommendations/me", params={"mode": "content", "k": 20}, headers=auth).json()
    assert rec["mode_used"] == "content"
    assert rec["items"] and all("Tom Hanks" in i["explanation"] for i in rec["items"])
    # omitting favorite_people keeps them
    keep = client.put(f"{API}/preferences", json={"favorite_genres": ["Drama"]}, headers=auth).json()
    assert keep["favorite_people"][0]["id"] == HANKS


# ---------------------------------------------------------------- Asian dramas (no network)
class FakeDramaClient:
    def __init__(self, candidates: dict[str, list[dict]], details: dict[str, dict]):
        self.candidates, self.details = candidates, details

    def sparql(self, query: str):
        m = re.search(r'wdt:P297 "([A-Z]{2})"', query)
        if m and "CONTAINS(LCASE(?dgl)" in query:
            return self.candidates.get(m.group(1), [])
        qids = re.findall(r"wd:(Q\d+)", query.split("VALUES ?s {")[1].split("}")[0]) if "VALUES ?s {" in query else []
        return [{"s": f"http://www.wikidata.org/entity/{q}", **self.details[q]} for q in qids if q in self.details]

    def pages(self, titles):
        return {t: {"title": t, "extract": f"{t} is a television drama.",
                    "thumbnail": {"source": f"https://upload.wikimedia.org/{t}.jpg", "width": 220, "height": 326}} for t in titles}


def _cand(qid, links, article):
    return {"s": f"http://www.wikidata.org/entity/{qid}", "l": str(links), "art": f"https://en.wikipedia.org/wiki/{article}"}


def _detail(name, countries="KR", langs="ko", genres="romantic comedy|television drama", animated=None):
    d = {"name": name, "first": "2019-12-14T00:00:00Z", "episodes": "16", "genres": genres, "langs": langs, "countries": countries}
    if animated:
        d["animated"] = "1"
    return d


def test_fetch_dramas_excludes_thailand_and_animation():
    client = FakeDramaClient(
        {"KR": [_cand("Q1", 90, "Crash_Landing_on_You"), _cand("Q2", 50, "Thai_Remake"), _cand("Q5", 40, "Some_Cartoon")],
         "CN": [_cand("Q3", 60, "The_Untamed"), _cand("Q1", 10, "Crash_Landing_on_You")],
         "TH": [_cand("Q4", 99, "Thai_Drama")]},
        {"Q1": _detail("Crash Landing on You"), "Q2": _detail("Thai Remake", countries="KR|TH"),
         "Q3": _detail("The Untamed", countries="CN", langs="zh", genres="xianxia|television drama"),
         "Q4": _detail("Thai Drama", countries="TH", langs="th"), "Q5": _detail("Some Cartoon", animated=True)},
    )
    out = dramas.fetch_dramas(client)
    by_q = {d["qid"]: d for d in out}
    assert set(by_q) == {"Q1", "Q3"}  # Thai co-production, Thai series and cartoon dropped
    assert "TH" not in dramas.DRAMA_COUNTRIES and all(d["country"] != "TH" for d in out)
    assert by_q["Q1"]["country"] == "KR"  # one country per title (first in quota order)
    assert by_q["Q1"]["genres"] == ["Comedy", "Romance", "Drama"] and "k-drama" in by_q["Q1"]["keywords"]
    assert by_q["Q3"]["language"] == "zh" and by_q["Q1"]["episodes"] == 16 and by_q["Q1"]["year"] == 2019


def test_sync_dramas_inserts_series_with_credits(client, monkeypatch):
    from app.db import SessionLocal
    from app.models import Credit, Movie

    fake = FakeDramaClient({"KR": [_cand("Q900001", 90, "Fake_K_Drama")]}, {"Q900001": _detail("Fake K-Drama")})
    credits = pd.DataFrame([{"qid": "Q900001", "group": "cast", "role": "Cast", "person_id": "Q900002", "name": "Fake Actor",
                             "sitelinks": 5, "rank": 0}])
    monkeypatch.setattr(dramas, "fetch_credits_by_qid", lambda qids: credits)
    with SessionLocal() as db:
        stats = dramas.sync_dramas(db, fake)
        assert stats["new"] == 1 and stats["credits"] == 1 and stats["by_country"]["KR"] >= 1
        m = db.query(Movie).filter_by(wikidata_id="Q900001").one()
        assert m.kind == "series" and m.country == "KR" and "asian_drama" in m.collections and m.poster_source == "wikipedia"
        assert db.query(Credit).filter_by(movie_id=m.id).one().name == "Fake Actor"
        assert dramas.sync_dramas(db, fake)["new"] == 0  # idempotent
    series = client.get(f"{API}/movies", params={"kind": "series", "country": "KR"}).json()
    assert any(x["title"] == "Fake K-Drama" and x["kind"] == "series" for x in series["items"])
    home = client.get(f"{API}/catalog/home").json()
    assert "asian_drama" in home["collections"] and {"code": "KR", "label": "K-drama", "count": 1} in home["drama_countries"]
    assert client.get(f"{API}/people/Q900002").json()["titles"][0]["movie"]["kind"] == "series"
