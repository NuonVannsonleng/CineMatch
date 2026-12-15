"""Wikipedia/Wikidata provider: mapping rules and ID-only merging, with a fake client (no network)."""
from __future__ import annotations

import re

from app import wiki

API = "/api/v1"
POSTER = "https://upload.wikimedia.org/wikipedia/en/x/xx/Poster.jpg"


def test_mapping_helpers():
    assert wiki.imdb_tt("245429") == "tt0245429" and wiki.imdb_tt("tt10872600") == "tt10872600" and wiki.imdb_tt("") is None
    assert wiki.map_genres(["superhero film", "science fiction film", "comedy-drama"]) == ["Action", "Adventure", "Sci-Fi", "Comedy", "Drama"]
    assert wiki.pick_language(["ja"]) == "ja"
    assert wiki.pick_language(["en", "de"], ["US", "DE"]) == "en"  # tie -> English
    assert wiki.pick_language(["zh", "en"], ["TW", "HK", "CN", "US"]) == "zh"  # mostly non-English production
    assert wiki.pick_language(["cmn"]) == "zh"
    assert wiki.title_from_article("https://en.wikipedia.org/wiki/Am%C3%A9lie") == "Amélie"
    portrait = {"thumbnail": {"source": POSTER + "?utm_source=x", "width": 220, "height": 326}}
    uk_quad = {"pageimage": "GoldenEye_-_UK_cinema_poster.jpg", "thumbnail": {"source": POSTER, "width": 369, "height": 270}}
    drama_logo = {"pageimage": "Squid_Game_2021_vector_logo_english.svg", "thumbnail": {"source": POSTER, "width": 500, "height": 259}}
    random_wide = {"pageimage": "Random_location_still.jpg", "thumbnail": {"source": "https://upload.wikimedia.org/wikipedia/commons/x/xx/Random_location_still.jpg", "width": 400, "height": 225}}
    bad_flag = {"pageimage": "Flag_of_France.svg", "thumbnail": {"source": "https://upload.wikimedia.org/wikipedia/commons/x/xx/Flag_of_France.svg", "width": 300, "height": 200}}
    assert wiki.poster_from_page(portrait) == POSTER
    assert wiki.poster_from_page(uk_quad) == POSTER
    assert wiki.poster_from_page(drama_logo) == POSTER
    assert wiki.poster_from_page(random_wide) is None
    assert wiki.poster_from_page(bad_flag) is None


class FakeClient:
    """Answers the two SPARQL queries and the Wikipedia page lookup from fixed data."""

    def __init__(self, facts: dict[str, dict], box: list[tuple[str, float]], pages: dict[str, dict]):
        self.facts, self.box, self._pages = facts, box, pages

    def sparql(self, query: str):
        if "quantityAmount" in query:
            return [{"film": f"http://www.wikidata.org/entity/Q{tt}", "imdb": tt, "bo": str(bo), "first": "2019-01-01"} for tt, bo in self.box]
        wanted = re.findall(r'"(tt\d+)"', query)
        return [{"imdb": tt, **self.facts[tt]} for tt in wanted if tt in self.facts]

    def pages(self, titles):
        return {t: self._pages[t] for t in titles if t in self._pages}


def _fact(qid, label, article, langs="en", genres="", date="2001-07-20", tmdb=None):
    row = {"film": f"http://www.wikidata.org/entity/{qid}", "name": label, "art": f"https://en.wikipedia.org/wiki/{article}",
           "langs": langs, "countries": "", "directors": "Some Director", "genres": genres, "duration": "125", "first": date + "T00:00:00Z"}
    if tmdb:
        row["tmdbid"] = str(tmdb)
    return row


def _page(title, extract):
    return {"title": title, "extract": extract, "thumbnail": {"source": POSTER, "width": 220, "height": 326}}


def test_sync_enriches_by_id_keeps_tmdb_and_adds_new_films(client):
    from app.db import SessionLocal
    from app.models import Movie

    with SessionLocal() as db:
        inception = db.query(Movie).filter_by(tmdb_id=27205).one()
        inception.poster_path, inception.poster_source = "/tmdb.jpg", "tmdb"  # TMDB art must win
        db.commit()
        before = db.query(Movie).count()

    fake = FakeClient(
        facts={
            "tt0245429": _fact("Q155653", "Spirited Away", "Spirited_Away", langs="ja", genres="animated film|fantasy film"),
            "tt1375666": _fact("Q25188", "Inception", "Inception", genres="science fiction film"),
            "tt9990001": _fact("Q990001", "Future Space Saga", "Future_Space_Saga", genres="science fiction film|adventure film", date="2024-05-01"),
        },
        box=[("tt9990001", 1.5e9), ("tt0245429", 3.95e8)],  # a new film + one already in MovieLens
        pages={
            "Spirited Away": _page("Spirited Away", "Spirited Away is a 2001 Japanese animated fantasy film."),
            "Inception": _page("Inception", "Inception is a 2010 science fiction action film."),
            "Future Space Saga": _page("Future Space Saga", "A film."),
        },
    )
    with SessionLocal() as db:
        stats = wiki.sync(db, client=fake, recent=2)
    assert stats["new_movies"] == 1 and stats["box_office"] == 2

    with SessionLocal() as db:
        assert db.query(Movie).count() == before + 1  # Spirited Away merged by IMDb id, not duplicated
        sa = db.query(Movie).filter_by(imdb_id="245429").one()
        assert (sa.poster_path, sa.poster_source, sa.original_language, sa.wikidata_id) == (POSTER, "wikipedia", "ja", "Q155653")
        assert sa.overview_source == "wikipedia" and sa.runtime and sa.movielens_id is not None
        inc = db.query(Movie).filter_by(tmdb_id=27205).one()
        assert inc.poster_path == "/tmdb.jpg" and inc.poster_source == "tmdb"
        new = db.query(Movie).filter_by(wikidata_id="Q990001").one()
        assert new.source == "wikidata" and new.year == 2024 and new.genres == "Sci-Fi|Adventure" and new.movielens_id is None

    client.app.state.engine.attach_catalog(SessionLocal())
    home = client.get(f"{API}/catalog/home").json()
    rail = home["collections"]["box_office"]
    assert rail["source"] == "wikidata" and [m["title"] for m in rail["items"]][:2] == ["Future Space Saga", "Spirited Away"]
    d = client.get(f"{API}/movies/{rail['items'][1]['id']}").json()
    assert d["wikipedia_url"].endswith("/wiki/Spirited_Away") and d["overview_source"] == "wikipedia" and d["poster_url"] == POSTER
    intl = client.get(f"{API}/movies", params={"international": True, "page_size": 60}).json()["items"]
    assert any(m["title"] == "Spirited Away" for m in intl)
    bo = client.get(f"{API}/movies", params={"collection": "box_office", "sort": "box_office"}).json()["items"]
    assert [m["title"] for m in bo] == ["Future Space Saga", "Spirited Away"]


def test_fill_missing_posters_recovers_quad_tmdb_and_non_en_wiki(client):
    from app.db import SessionLocal
    from app.models import Movie

    class FakeFillClient:
        def pages(self, titles, api_url=wiki.WIKI_API):
            out = {}
            for t in titles:
                if t == "UK Quad Film":
                    out[t] = {"title": t, "pageimage": "UK_Quad_poster.jpg",
                              "thumbnail": {"source": "https://upload.wikimedia.org/en/quad.jpg", "width": 365, "height": 273}}
                elif t == "TMDB Matched Film":
                    out[t] = {"title": t, "extract": "Matched via TMDB id.",
                              "thumbnail": {"source": "https://upload.wikimedia.org/en/tmdb_match.jpg", "width": 220, "height": 326}}
            return out

        def page_images(self, titles, api_url=wiki.WIKI_API):
            if "fr.wikipedia.org" in api_url and "Film Français" in titles:
                return {"Film Français": {"title": "Film Français",
                                          "thumbnail": {"source": "https://upload.wikimedia.org/fr/affiche.jpg", "width": 220, "height": 320}}}
            return {}

        def sparql(self, query):
            if "wdt:P4947" in query:
                return [{"tmdb": "999991", "film": "http://www.wikidata.org/entity/Q999991", "name": "TMDB Matched Film",
                         "art": "https://en.wikipedia.org/wiki/TMDB_Matched_Film", "langs": "en", "countries": "US",
                         "directors": "", "genres": "drama film", "first": "2010-01-01T00:00:00Z"}]
            if "wdt:P3383" in query:
                return [
                    {"film": "http://www.wikidata.org/entity/Q999992",
                     "commons_poster": "http://commons.wikimedia.org/wiki/Special:FilePath/CommonsPoster.jpg", "sitelinks": ""},
                    {"film": "http://www.wikidata.org/entity/Q999993",
                     "sitelinks": "https://fr.wikipedia.org/wiki/Film_Fran%C3%A7ais"},
                ]
            return []

    with SessionLocal() as db:
        m1 = Movie(title="UK Quad Film", source="movielens", collections="", genres="Action", wiki_title="UK Quad Film")
        m2 = Movie(title="TMDB Matched Film", source="movielens", collections="", genres="Drama", tmdb_id=999991)
        m3 = Movie(title="Commons Film", source="movielens", collections="", genres="Drama", wikidata_id="Q999992")
        m4 = Movie(title="French Film", source="movielens", collections="", genres="Drama", wikidata_id="Q999993")
        db.add_all([m1, m2, m3, m4])
        db.commit()
        ids = [m1.id, m2.id, m3.id, m4.id]

        stats = wiki.fill_missing_posters(db, client=FakeFillClient())
        assert stats["from_enwiki"] >= 1 and stats["from_tmdb_match"] == 1
        assert stats["from_commons"] == 1 and stats["from_other_wiki"] == 1
        assert db.get(Movie, ids[0]).poster_path == "https://upload.wikimedia.org/en/quad.jpg"
        assert db.get(Movie, ids[1]).poster_path == "https://upload.wikimedia.org/en/tmdb_match.jpg"
        assert db.get(Movie, ids[2]).poster_path == "https://commons.wikimedia.org/wiki/Special:FilePath/CommonsPoster.jpg"
        assert db.get(Movie, ids[3]).poster_path == "https://upload.wikimedia.org/fr/affiche.jpg"
