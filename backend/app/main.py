"""CineMatch FastAPI application.

Run from the project root:
    python -m uvicorn app.main:app --app-dir backend --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import services
from app.config import get_settings
from app.db import SessionLocal
from app.engine import Engine
from app.routers import auth, meta, movies, people, recommendations, user_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cinematch")


def load_engine(app: FastAPI) -> Engine:
    s = get_settings()
    engine = Engine(s.artifacts_dir)
    with SessionLocal() as db:
        try:
            engine.attach_catalog(db)
        except Exception as e:  # e.g. database not migrated yet
            engine.error = engine.error or f"Catalog not available: {e}. Run: python -m app.manage init"
            log.error(engine.error)
    app.state.engine = engine
    if s.tmdb_enabled:
        try:
            from app.tmdb import TMDBClient

            services.IMAGE_BASE = TMDBClient(s).image_base()
        except Exception as e:
            log.warning("TMDB configuration unavailable, using default image base: %s", e)
    return engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_engine(app)
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="CineMatch API", version="1.0.0", lifespan=lifespan,
                  description="Movie recommendations from our own trained hybrid engine.")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    api = APIRouter(prefix="/api/v1")
    for r in (auth.router, movies.router, people.router, recommendations.router, user_data.router, meta.router):
        api.include_router(r)
    app.include_router(api)
    figures = s.reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    app.mount("/api/v1/figures", StaticFiles(directory=figures), name="figures")
    return app


app = create_app()
