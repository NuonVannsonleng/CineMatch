"""World catalog: import rules, Thailand exclusion, release status, search and ranking scope."""
from __future__ import annotations

import json
from datetime import date, timedelta

import pytest
from sqlalchemy import select

from app import releases, wiki, world
from app.models import Movie

API = "/api/v1"
TODAY = date.today()
SOON = (TODAY + timedelta(days=40)).isoformat()
RECENT = (TODAY - timedelta(days=30)).isoformat()


def fact(q: str, title: str, **kw) -> dict:
    return {"q": q, "label": [title], "type": ["Q11424"], "links": ["9"], "genre": ["QDRAMA"], "country": ["FR"], "lang": ["fr"],
            "article": [f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"], **kw}


FACTS = [
    fact("Q900001", "Zzworld Released Hit", date=[f"{RECENT}T00:00:00Z|11"]),
    fact("Q900002", "Zzworld Coming Film", date=[f"{SOON}T00:00:00Z|11"]),
    fact("Q900003", "Zzworld Obscure Film", links=["1"], date=["1987-01-01T00:00:00Z|9"], article=[]),
    fact("Q900004", "Zzworld Thai By Country", country=["US", "TH"]),
    fact("Q900005", "Zzworld Thai By Language", lang=["th"]),
    fact("Q900006", "Zzworld Thai By Category"),
    fact("Q900007", "Zzworld Short", type=["Q11424", "Q24862"]),
    fact("Q900008", "Zzworld Adult", genre=["QPORN"]),
    fact("Q900009", "Zzworld Toy Story Copy", imdb=["tt0114709"]),  # same IMDb id as MovieLens' Toy Story
    fact("Q900010", "Zzworld Undated Upcoming", date=[]),
]
LISTS = {"year": {"Q900010": TODAY.year}, "upcoming": ["Q900010"], "thai": ["Q900006"], "fetched_at": "2026-12-28T00:00:00+00:00"}


@pytest.fixture(scope="module")
def imported(client, tmp_path_factory):
    from app.db import SessionLocal

    f = world.Fetcher(cache_dir=tmp_path_factory.mktemp("world"), http=object())  # any network call would fail
    (f.dir / "lists.json").write_text(json.dumps(LISTS), encoding="utf-8")
    (f.dir / "genres.json").write_text(json.dumps({"QDRAMA": "drama film", "QPORN": "pornographic film"}), encoding="utf-8")
    world._write_jsonl(f.dir / "facts.jsonl", FACTS)
    world._write_jsonl(f.dir / "images.jsonl", [
        {"t": f"Zzworld {n}", "poster": f"https://upload.wikimedia.org/{i}.jpg"}
        for i, n in enumerate(["Released Hit", "Coming Film", "Undated Upcoming"])])
    with SessionLocal() as db:
        stats = world.import_world(db, f)
        again = world.import_world(db, f)
    yield stats, again
    with SessionLocal() as db:
        db.query(Movie).filter(Movie.source == world.WORLD_SOURCE).delete()
        db.commit()


def search(client, **params) -> list[str]:
    return [m["title"] for m in client.get(f"{API}/movies", params={"q": "zzworld", "page_size": 50, **params}).json()["items"]]


def test_import_rules_and_idempotence(client, imported):
    stats, again = imported
    assert stats["new"] == 4 and stats["already_in_catalog"] == 1
    assert stats["skipped"] == {"thai": 3, "short film": 1, "adult": 1}
    assert again["new"] == 0 and again["updated"] == 4
    assert sorted(search(client)) == ["Zzworld Coming Film", "Zzworld Obscure Film", "Zzworld Released Hit", "Zzworld Undated Upcoming"]


def test_release_filters(client, imported):
    assert sorted(search(client, release="upcoming")) == ["Zzworld Coming Film", "Zzworld Undated Upcoming"]
    assert search(client, release="latest") == ["Zzworld Released Hit"]
    assert "Zzworld Coming Film" not in search(client, sort="year")
    card = next(m for m in client.get(f"{API}/movies", params={"q": "zzworld coming"}).json()["items"])
    assert card["upcoming"] is True and card["release_date"] == SOON
    assert client.get(f"{API}/movies", params={"release": "someday"}).status_code == 422
    # 4 new films + Toy Story, whose empty country was filled in
    assert {"code": "FR", "count": 5} in client.get(f"{API}/movies/countries", params={"min_titles": 4}).json()


def test_only_released_known_films_are_recommended(client, imported):
    from app.db import SessionLocal

    with SessionLocal() as db:
        titles = set(db.scalars(select(Movie.title).where(releases.rankable())))
    assert "Zzworld Released Hit" in titles
    assert not titles & {"Zzworld Coming Film", "Zzworld Obscure Film", "Zzworld Undated Upcoming"}


def test_unranked_film_still_gets_similar_titles(client, imported, monkeypatch):
    monkeypatch.setattr(world, "enrich", lambda db, m: None)  # no network
    mid = next(m["id"] for m in client.get(f"{API}/movies", params={"q": "zzworld obscure"}).json()["items"])
    assert client.get(f"{API}/movies/{mid}").json()["title"] == "Zzworld Obscure Film"
    items = client.get(f"{API}/movies/{mid}/similar", params={"k": 5}).json()["items"]
    assert len(items) == 5 and all("Drama" in i["movie"]["genres"] for i in items)
    assert all(not i["movie"]["upcoming"] for i in items)


def test_unrated_titles_must_match_clearly_better(client, imported):
    """A genre-only drama ties at cosine ~1 with many films; rated films come first on a rated film's page."""
    mid = client.get(f"{API}/movies", params={"q": "Titanic", "year_min": 1997, "year_max": 1997}).json()["items"][0]["id"]
    items = client.get(f"{API}/movies/{mid}/similar", params={"k": 12}).json()["items"]
    assert all(i["movie"]["movielens_id"] is not None for i in items[:5])
    assert all(0 <= i["score"] <= 1 for i in items)


def test_enrich_failure_keeps_page_working(client, imported, monkeypatch):
    def offline(*a, **k):
        raise world.requests.ConnectionError("offline")

    monkeypatch.setattr(world.requests, "get", offline)
    mid = next(m["id"] for m in client.get(f"{API}/movies", params={"q": "zzworld released"}).json()["items"])
    r = client.get(f"{API}/movies/{mid}")
    assert r.status_code == 200 and r.json()["overview"] is None and r.json()["credits"] == []


def test_exact_title_first(client, imported):
    assert client.get(f"{API}/movies", params={"q": "Heat"}).json()["items"][0]["title"] == "Heat"


def test_parse_date_keeps_known_precision():
    assert world.parse_date(["2027-03-05T00:00:00Z|11", "2027-04-01T00:00:00Z|11"]) == "2027-03-05"
    assert world.parse_date(["2027-01-01T00:00:00Z|9"]) == "2027"
    assert world.parse_date(["2027-01-01T00:00:00Z|9", "2027-05-01T00:00:00Z|10"]) == "2027-05"
    assert world.parse_date(["1900-01-01T00:00:00Z|7", "t123"]) is None


def test_tvmaze_poster_by_id_only(monkeypatch):
    class R:
        def __init__(self, code, body):
            self.status_code, self._b = code, body

        def json(self):
            return self._b

    monkeypatch.setattr(wiki.time, "sleep", lambda s: None)
    monkeypatch.setattr(wiki.requests, "get", lambda url, params, **k: R(200, {"image": {"medium": "https://static.tvmaze.com/x.jpg"}})
                        if params == {"imdb": "tt1"} else R(404, None))
    assert wiki.tvmaze_poster("imdb", "tt1") == "https://static.tvmaze.com/x.jpg"
    assert wiki.tvmaze_poster("thetvdb", "2") is None


def test_cut_off_answer_is_split_not_trusted(tmp_path):
    """Wikidata can answer 200 with partial rows followed by a stack trace."""
    ent = "http://www.wikidata.org/entity/"

    class R:
        status_code, headers = 200, {}

        def __init__(self, text):
            self.content = text.encode()

    class Http:
        calls = 0

        def request(self, method, url, data=None, **kw):
            Http.calls += 1
            ids = world.re.findall(r"wd:(Q9\d+)", data["query"])
            rows = "f,p,v\r\n" + "".join(f"{ent}{q},label,Film {q}\r\n" for q in ids)
            return R(rows + "java.util.concurrent.ExecutionException: x\n\tat com.bigdata.Foo(Foo.java:1)\n" if len(ids) > 30 else rows)

    f = world.Fetcher(cache_dir=tmp_path, http=Http(), gap=0)
    world.fetch_facts(f, [f"Q9{i:03d}" for i in range(50)])
    got = world._read_jsonl(f.dir / "facts.jsonl")
    assert len(got) == 50 and all(r["label"] == [f"Film {r['q']}"] for r in got) and Http.calls == 3


def test_title_in_own_language_when_no_english_one():
    labels = {"cy": "Drysau Caeedig", "it": "Porte chiuse", "nl": "Gesloten deuren", "ru": "Дверь"}
    assert world.pick_title(labels, ["ru"]) == "Дверь"
    assert world.pick_title(labels, []) == "Porte chiuse"
    assert world.pick_title({"cy": "X", "te": "Y"}, []) == "Y"
    assert world.pick_title({}, ["fr"]) is None
    row, why = world.to_row({"q": "Q1", "type": ["Q11424"]}, {}, {"year": {}, "_upcoming": set(), "_thai": set()}, {"Q1": "Porte chiuse"})
    assert why is None and row["title"] == "Porte chiuse"


def test_shelved_film_loses_its_old_planned_date():
    lists = {"year": {}, "_upcoming": {"Q1"}, "_thai": set()}
    row, _ = world.to_row(fact("Q1", "Shelved", date=["2017-05-01T00:00:00Z|10"]), {}, lists)
    assert row["release_date"] is None and row["year"] is None and row["collections"] == "upcoming"
