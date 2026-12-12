"""Health, real evaluation metrics, and catalog collections for the home page."""
import json
from pathlib import Path

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.models import Movie
from app.services import card
from app.tmdb import COLLECTIONS, get_state
from app.dramas import DRAMA_COLLECTION, DRAMA_COUNTRIES
from app.wiki import BOX_OFFICE_COLLECTION

router = APIRouter(tags=["meta"])


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@router.get("/health")
def health(request: Request, db: Session = Depends(get_db)):
    engine = getattr(request.app.state, "engine", None)
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
        movies = db.scalar(select(func.count()).select_from(Movie))
        with_posters = db.scalar(select(func.count()).select_from(Movie).where(Movie.poster_path.is_not(None)))
    except Exception:
        db_ok, movies, with_posters = False, 0, 0
    ready = bool(db_ok and engine is not None and engine.rec is not None and movies)
    return {
        "status": "ok" if ready else "degraded",
        "database": db_ok,
        "catalog_movies": movies,
        "movies_with_posters": with_posters,
        "model_loaded": bool(engine and engine.rec is not None),
        "model_version": engine.version if engine else "untrained",
        "model_error": engine.error if engine else "engine not initialised",
        "tmdb_configured": get_settings().tmdb_enabled,
    }


@router.get("/metrics")
def metrics(request: Request):
    s = get_settings()
    manifest = _read_json(s.artifacts_dir / "manifest.json")
    evaluation = _read_json(s.reports_dir / "metrics" / "evaluation.json")
    training_log = _read_json(s.artifacts_dir / "training_log.json")
    figures_dir = s.reports_dir / "figures"
    figures = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.exists() else []
    if manifest is None:
        return {"trained": False, "message": "Model not trained. Run: python -m ml.train && python -m ml.evaluate", "figures": figures}
    training = None
    if training_log:
        sel = training_log["selected"]
        training = {
            "selected": {k: sel[k] for k in ("run_id", "n_factors", "lr", "reg", "best_epoch", "best_val_rmse", "epochs_run")},
            "history": sel["history"],
            "grid": [{k: r[k] for k in ("run_id", "n_factors", "lr", "reg", "best_epoch", "best_val_rmse", "epochs_run", "seconds")} for r in training_log["runs"].values()],
            "foldin_lambda_val_rmse": training_log.get("foldin_lambda_val_rmse"),
            "popularity_grid": training_log.get("popularity_grid"),
            "popularity_selected": training_log.get("popularity_selected"),
            "final_refit": training_log.get("final_refit"),
            "credit_grid": training_log.get("credit_grid"),
            "credit_selected": training_log.get("credit_selected"),
            "alpha_curve": training_log.get("alpha_curve"),
            "hybrid_grid": training_log.get("hybrid_grid"),
        }
    return {
        "trained": True,
        "evaluated": evaluation is not None,
        "model_version": manifest.get("model_version"),
        "manifest": {k: v for k, v in manifest.items() if k not in ("file_sha256", "evaluation")},
        "evaluation": evaluation,
        "training": training,
        "eda": _read_json(s.reports_dir / "metrics" / "eda_summary.json"),
        "preprocess": _read_json(s.artifacts_dir.parent / "data" / "processed" / "preprocess_report.json"),
        "figures": figures,
        "figures_base_url": "/api/v1/figures/",
    }


@router.get("/catalog/home")
def home(request: Request, limit: int = Query(20, ge=1, le=40), db: Session = Depends(get_db)):
    """Provider collections (TMDB, if synced) + featured movies for the hero."""
    engine = getattr(request.app.state, "engine", None)
    collections = {}
    for name in [*COLLECTIONS, BOX_OFFICE_COLLECTION, DRAMA_COLLECTION]:
        st = get_state(db, f"collection:{name}")
        if not st:
            continue
        if "movie_ids" in st:  # Wikidata collections store internal ids
            ids = st["movie_ids"][:limit]
            movies = {m.id: m for m in db.scalars(select(Movie).where(Movie.id.in_(ids)))}
        else:  # TMDB collections store tmdb ids
            ids = st["tmdb_ids"][:limit]
            movies = {m.tmdb_id: m for m in db.scalars(select(Movie).where(Movie.tmdb_id.in_(ids)))}
        collections[name] = {
            "synced_at": st["synced_at"],
            "region": st.get("region"),
            "source": st.get("source", "tmdb"),
            "items": [card(movies[i], engine) for i in ids if i in movies],
        }
    featured_q = select(Movie).where(Movie.backdrop_path.is_not(None), Movie.overview.is_not(None))
    featured = db.scalars(featured_q.order_by(Movie.ml_rating_count.desc(), Movie.tmdb_popularity.desc().nulls_last()).limit(6)).all()
    if not featured:
        # No backdrops (TMDB not synced): feature films that have a poster and a summary —
        # the two biggest recent box-office hits, then the most-rated MovieLens titles.
        with_art = select(Movie).where(Movie.poster_path.is_not(None), Movie.overview.is_not(None))
        recent = db.scalars(with_art.where(Movie.box_office_usd.is_not(None), Movie.movielens_id.is_(None))
                            .order_by(Movie.box_office_usd.desc()).limit(2)).all()
        classics = db.scalars(with_art.where(Movie.movielens_id.is_not(None)).order_by(Movie.ml_rating_count.desc(), Movie.id).limit(6 - len(recent))).all()
        featured = [*recent, *classics]
    if not featured:  # no artwork at all: the most-rated MovieLens titles
        featured = db.scalars(select(Movie).order_by(Movie.ml_rating_count.desc(), Movie.id).limit(6)).all()
    return {
        "featured": [
            {**card(m, engine).model_dump(), "overview": m.overview, "tagline": m.tagline}
            for m in featured
        ],
        "collections": collections,
        "tmdb_configured": get_settings().tmdb_enabled,
        "attribution": "This product uses the TMDB API but is not endorsed or certified by TMDB.",
        "drama_countries": [
            {"code": cc, "label": label, "count": n}
            for cc, (label, _) in DRAMA_COUNTRIES.items()
            if (n := db.scalar(select(func.count()).select_from(Movie).where(Movie.kind == "series", Movie.country == cc)))
        ],
        "wiki_synced": any(m.poster_source == "wikipedia" for m in featured) or BOX_OFFICE_COLLECTION in collections,
    }
