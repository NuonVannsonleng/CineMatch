"""Test setup: a fresh migrated SQLite database seeded with the real processed catalog.

Tests that need trained artifacts are skipped (with a clear reason) if they are missing.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="cinematch-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["JWT_SECRET"] = "test-secret-" + "x" * 40
os.environ["TMDB_API_TOKEN"] = ""  # never call the real TMDB from tests

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

ARTIFACTS = ROOT / "artifacts" / "manifest.json"
PROCESSED = ROOT / "data" / "processed" / "movies.csv"
needs_model = pytest.mark.skipif(not (ARTIFACTS.exists() and PROCESSED.exists()), reason="run ml.preprocess + ml.train first")


@pytest.fixture(scope="session")
def client():
    if not (ARTIFACTS.exists() and PROCESSED.exists()):
        pytest.skip("trained artifacts / processed data missing")
    from fastapi.testclient import TestClient

    from app.manage import migrate, seed

    migrate(os.environ["DATABASE_URL"])
    seed()
    from app.main import app

    with TestClient(app) as c:
        yield c


_counter = iter(range(10_000))


@pytest.fixture
def auth(client):
    """Register a fresh user and return auth headers."""
    email = f"user{next(_counter)}@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "correct-horse-1"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def movie_id(client, title: str) -> int:
    r = client.get("/api/v1/movies", params={"q": title, "page_size": 5})
    items = [m for m in r.json()["items"] if m["title"].lower() == title.lower()] or r.json()["items"]
    return items[0]["id"]
