# CineMatch

A full-stack movie recommender built on **MovieLens latest-small** with four real, trained and evaluated models — Bayesian popularity, TF-IDF content-based, biased matrix factorization (NumPy SGD) and a validated hybrid — served by a FastAPI backend and a React + TypeScript web app.

Every number in the app and in [`reports/REPORT.md`](reports/REPORT.md) is produced by the pipeline in this repository. No recommendation lists or metrics are hardcoded.

```
MovieLens zip ─► ml.download ─► ml.preprocess ─► ml.eda
                                     │
                                     ▼
                ml.train (tune on validation) ─► artifacts/ ─► ml.evaluate (locked test) ─► ml.report
                                                     │
                       backend (FastAPI + SQLite) ◄──┘ ◄── optional TMDB sync (posters, cast, trailers)
                                     │  /api/v1
                                     ▼
                       frontend (React + Vite + Tailwind + Motion)
```

## Contents

| Path | What it is |
|---|---|
| `ml/` | Data pipeline, models, metrics, training, evaluation, report generator, tests |
| `notebooks/` | `01_data_preprocessing_eda.ipynb`, `02_model_training_evaluation.ipynb` (executed, real outputs) |
| `artifacts/` | Trained model files + `manifest.json` (version, checksum, selected hyperparameters, metrics) |
| `reports/` | `REPORT.md`, `figures/*.png`, `metrics/*.json|csv`, training/evaluation logs |
| `backend/` | FastAPI app, SQLAlchemy models, Alembic migration, TMDB client, management CLI, tests |
| `frontend/` | React 19 + TypeScript app: Home, Explore, Movie details, Find My Next Movie, Profile/onboarding, Model dashboard |
| `scripts/` | `run_pipeline.ps1/.sh`, `dev.ps1/.sh`, `build_notebooks.py` |
| `docker/`, `docker-compose.yml` | Optional containers |

## Requirements

* Python **3.11+** (developed on 3.14), Node.js **20+** (developed on 24), Git.
* ~300 MB disk for the virtual environment and node modules. No GPU required.

## Quick start — Windows (PowerShell)

```powershell
cd CineMatch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env        # then edit JWT_SECRET (and optionally TMDB_API_TOKEN)
```

Run the whole ML pipeline (download → preprocess → EDA → train → evaluate → report → seed the database), about 6 minutes:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1
```

Start the API and the web app (two terminals):

```powershell
python -m uvicorn app.main:app --app-dir backend --port 8000
```

```powershell
cd frontend; npm install; npm run dev
```

Open http://localhost:5173 (API docs: http://localhost:8000/docs). `scripts\dev.ps1` opens both servers in new windows.

## Quick start — macOS / Linux

```bash
cd CineMatch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then edit JWT_SECRET (and optionally TMDB_API_TOKEN)
bash scripts/run_pipeline.sh       # full pipeline, ~3 min (add --quick for a tiny smoke-test grid)
python -m uvicorn app.main:app --app-dir backend --port 8000 &
(cd frontend && npm install && npm run dev)
```

`bash scripts/dev.sh` starts both servers in one terminal.

### Pipeline steps individually

```bash
python -m ml.download      # fetch ml-latest-small, verify SHA-256, write data/raw/dataset_manifest.json
python -m ml.preprocess    # validate, clean, parse titles, global chronological 80/10/10 split
python -m ml.eda           # EDA charts → reports/figures, summary → reports/metrics/eda_summary.json
python -m ml.train         # tune on validation only, save artifacts/
python -m ml.evaluate      # locked test-set evaluation, charts, evaluation.json
python -m ml.report        # render reports/REPORT.md from the JSON outputs
cd backend && python -m app.manage init     # migrate DB + seed catalog with MovieLens stats
```

Rebuild and execute the notebooks: `python scripts/build_notebooks.py`.

## Tests

```powershell
python -m pytest                    # 34 tests: ML (leakage, split, metrics, MF, fold-in, …) + API
cd frontend; npm test               # Vitest + Testing Library
cd frontend; npm run typecheck
```

## Models (summary — see [REPORT.md](reports/REPORT.md))

| Model | How it works | Selected on validation |
|---|---|---|
| Popularity | Bayesian weighted rating `WR = v/(v+m)·R + m/(v+m)·C`, with recent ratings weighted more (time decay) | m = quantile 0.999, half-life 1,460 days |
| Content-based | TF-IDF over genres, tags, decade/era; cosine similarity; profile = rating-weighted mean of liked movies | 416 features |
| Matrix factorization | Biased MF, per-sample NumPy SGD, early stopping on validation RMSE (27-run grid); new users folded in by regularised least squares | k=16, lr=0.02, reg=0.02, best epoch 9, λ=20 |
| Hybrid | (1−β)·[α·content + (1−α)·MF] + β·popularity after per-user min-max normalisation | α=0.5, β=0.5, support ≥1 (one-SE rule) |

Every setting is chosen on validation with models fitted on the training split; the served model is then refit on training + validation (90,752 ratings) and scored once on the test split.

**Locked test set, warm users (n=25)** — NDCG@10: hybrid 0.172, popularity 0.136, MF 0.044, content 0.035. Rating prediction (test RMSE): MF 0.834, Bayesian item mean 0.890, global mean 0.908; 81.5% of MF predictions are within one star.

**Before vs after the v1.1 improvements** (same 1,142 test ratings, same 25 warm users): MF RMSE 0.843 → 0.836, within ±1★ 80.6% → 81.7%, like/dislike accuracy 61.2% → 65.2%, hybrid NDCG@10 0.065 → 0.173, popularity NDCG@10 0.108 → 0.136. The v1.0 files are kept in `reports/baseline_v1/`.

These are honest, small-sample results: only 25 test users had earlier history. Popularity was the strongest ranker on validation, so it stays the default ranker and cold-start fallback (it is not switched because the hybrid won on test); the validated hybrid drives the personalised rails. Explanations in the UI come from the model's actual inputs (for example "because you rated X"). No invented match percentages are shown.

## API (`/api/v1`)

| Method | Path | Notes |
|---|---|---|
| GET | `/health`, `/metrics`, `/catalog/home` | Model status, evaluation metrics, home rails |
| POST | `/auth/register`, `/auth/login`; GET `/auth/me` | Argon2 password hashing, JWT bearer tokens |
| GET | `/movies?q=&genre=&year_min=&min_rating=&…&page=` , `/movies/genres` | Search and filters (live TMDB search when a token is set) |
| GET | `/movies/{id}`, `/movies/{id}/similar` | Details, content-based similar titles |
| GET | `/recommendations/me?mode=hybrid|content|mf|popularity` | Personalised results with fallback flags and explanations |
| GET | `/recommendations/popular`, `/recommendations/moods`; POST `/recommendations/discover` | "Find My Next Movie" (anchor titles, mood, filters) |
| GET/PUT/DELETE | `/ratings[/{id}]`, `/watchlist[/{id}]`; GET/PUT `/preferences` | Per-user data (ownership enforced) |

CORS is restricted to `CORS_ORIGINS`. If artifacts are missing, recommendation endpoints return **503** with the command to run (`python -m ml.train`).

## Posters, summaries and recent films (Wikipedia + Wikidata, no key needed)

```powershell
cd backend; ..\.venv\Scripts\python -m app.manage sync-wiki --recent 150; cd ..
```

This matches every MovieLens film to Wikidata **by IMDb id** and fills in:
* the Wikipedia infobox **poster** (only portrait images are accepted) and a 3-sentence **summary**;
* **original language** (used by "Discover international cinema"), director and runtime;
* the **150 highest-grossing films released after the MovieLens data ends** (Oct 2018 onward), added as new catalog entries with genres mapped from Wikidata. They appear in the "Box-office hits since 2018" rail.

New films have no MovieLens ratings, so CineMatch ranks them by content similarity only and labels them that way. Restart the API afterwards so the recommender attaches the new films. Responses are cached in `data/cache/wiki/` (14 days). TMDB data, if you add it later, takes precedence over Wikipedia posters and summaries.

Credits: summaries © Wikipedia contributors, CC BY-SA 4.0. Film facts from Wikidata, CC0. Poster images are © their studios and distributors and are hot-linked from Wikimedia for identification in a non-commercial educational project.

## Cast & crew and Asian dramas (Wikidata, no key needed)

```powershell
.\.venv\Scripts\python -m ml.credits                        # cast & crew for every MovieLens film -> data/processed/credits.csv
cd backend; ..\.venv\Scripts\python -m app.manage migrate; cd ..
cd backend; ..\.venv\Scripts\python -m app.manage sync-credits; cd ..   # load credits into the app (plus recent films)
cd backend; ..\.venv\Scripts\python -m app.manage sync-dramas; cd ..    # Asian TV dramas, no Thai titles
```

* **Cast & crew** (up to 8 actors, directors, writers, producers, studios, composers, camera/editing crew; casting directors where Wikidata has them) are matched by IMDb id. `ml.train` tunes their weight in the content model **on validation**; on MovieLens no non-zero weight helped, so the served ranking uses weight 0 (see the report). A separate, untuned *people-aware space* (`artifacts/people_*`, rebuild with `python -m ml.train --people-space-only`) powers the person pages.
* In the app: cast & crew on every title, a page per person (`/person/Q…`) with "If you like …" picks (content similarity, boosted ×1.25 per shared collaborator, max 3), **favourite people** on the profile (each counts like one liked film), and search by actor or director name.
* **Asian dramas**: live-action TV series whose genre is drama, with an English Wikipedia article, from South Korea, China, Japan, Taiwan, Hong Kong, the Philippines, Indonesia, Singapore, Malaysia and Vietnam (per-country quotas, best known first). Thailand is excluded by country and by Thai original language; animation and anime are excluded. They have no ratings, so they are ranked by content similarity only.

Restart the API after these syncs.

## TMDB (optional, recommended for the full visual design)

Without a token the app is fully functional with MovieLens data plus the Wikipedia/Wikidata sync above. TMDB adds wide backdrops, cast, verified trailers and live trending/now-playing lists.

To enable posters, backdrops, cast, verified official trailers, trending/now-playing rails and live search of new releases:

1. Create a free account at https://www.themoviedb.org/ → Settings → API → request a key.
2. Copy the **API Read Access Token** into `.env`: `TMDB_API_TOKEN=...` (it stays on the server and is never sent to the browser).
3. Sync and restart the API:
   ```powershell
   cd backend; python -m app.manage sync-tmdb --pages 5 --details 1000; cd ..
   ```
   Movies are merged **by TMDB id only** (from MovieLens `links.csv`), never by title. Responses are cached on disk (`data/cache/`, TTL `TMDB_CACHE_TTL_HOURS`). New TMDB-only films get content-based recommendations until the model is retrained.

> This product uses the TMDB API but is not endorsed or certified by TMDB. MovieLens data © GroupLens Research, University of Minnesota (non-commercial licence; cite Harper & Konstan, 2015).

## Docker (optional, not yet verified)

```bash
bash scripts/run_pipeline.sh    # artifacts must exist before building
docker compose up --build       # web http://localhost:8080, API http://localhost:8000
```

The Dockerfiles and `docker-compose.yml` pass `docker compose config` validation. The images have not been built in this environment because the Docker daemon was not running.

## Demo walkthrough

1. **Home**: a hero, an "Iconic movies to discover" rail and "Best of <genre>" rails, ranked by the trained Bayesian popularity model. TMDB trending and now-playing rails appear after a TMDB sync.
2. **Register** with any email and password (min 8 chars). **Profile → onboarding**: pick favourite genres and rate at least 5 movies.
3. The **Recommended for you** rail switches from popularity to the hybrid model as soon as you have rated enough movies. Your new user vector is folded in at request time, and changing a rating refreshes results. Use the mode switch to compare hybrid, content, MF and popularity side by side.
4. **Find My Next Movie**: pick up to 3 movies you love plus a mood and filters to get explained recommendations.
5. **Movie details**: rate, add to watchlist, see "More like this".
6. **Model dashboard**: dataset facts, split, real training curves, test metrics and charts from `reports/`.

## Limitations

* Small evaluation cohorts (21 warm validation users, 25 warm test users), so differences between models have wide confidence intervals.
* The served model is the evaluated one: every setting is chosen on validation with models fitted on the training split, then the model is refit on training + validation and scored once on the test split. Ratings from app users are used at request time through fold-in, not for retraining.
* Mood → genre mapping is a hand-written heuristic. Content features do not include plot overviews.
* SQLite is the default; PostgreSQL works via `DATABASE_URL`, but has not been exercised in tests.
