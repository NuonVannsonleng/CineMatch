# 🎬 CineMatch

**A movie and Asian-drama recommender with real, trained machine-learning models, a FastAPI backend and a React web app.**

CineMatch learns from 100,836 real MovieLens ratings to suggest what to watch next. It trains and compares four recommendation models, tests them honestly on ratings from a later time period, and explains every suggestion in plain words. Every number in this README, the app and the report comes from the code in this repository. No metrics or recommendation lists are hardcoded. The app also has a catalog of 386,617 titles from around the world, including this year's releases and films that are still to come.

*Course project for Introduction to AI and Machine Learning.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.167-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-7-3178C6?logo=typescript&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-61%20Python%20%2B%2016%20frontend-2ea44f)

![CineMatch home page](docs/screenshots/home.jpg)

---

## Contents

- [Features](#features)
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Optional: TMDB](#optional-tmdb)
- [Limitations](#limitations)
- [Data sources and credits](#data-sources-and-credits)

## Features

**Machine learning**
- Four models trained from scratch: **popularity** (Bayesian, recent ratings weighted more), **content-based** (TF-IDF), **matrix factorization** (NumPy SGD with early stopping), and a **hybrid** of all three.
- A **time-based split**: the models learn from older ratings and are tested on later ones they never saw.
- Every setting is tuned on the **validation** set only. The **test** set was used once, for the final scores.
- New users get personal results right away: their ratings are folded into the trained model when they ask for recommendations, with no retraining needed.

**Web app**
- A Netflix-style home page with a featured film, "Iconic blockbusters", "Latest releases", "Coming soon" (with release dates), "Discover international cinema", "Box-office hits since 2018" and an **Asian dramas** row with a chip per country.
- **Explore**: search every title by name, actor or director, and filter by country, genre and year.
- **Find My Next Movie**: pick films you love, a mood and filters, and get explained recommendations.
- **Movie pages**: poster, Wikipedia summary, cast & crew, rating, watchlist and "More like this".
- **Person pages** for every actor and director, with an "If you like …" row that names shared collaborators.
- **Profile**: sign up, rate films, choose favourite genres and favourite people.
- **Model dashboard**: the real training curves and test results, read straight from the evaluation files.

**Catalog**
- **386,617 titles from 195 countries and territories** (December 2026): the 9,742 MovieLens films the models learn from, 150 box-office hits since 2018, 316 Asian TV dramas, and 376,409 films collected from Wikidata and Wikipedia. That includes 3,902 films from 2026 and 624 that are not out yet.
- The extra films have no ratings, so they never affect training or the test scores. The better-known ones can be recommended by content similarity; the rest can be searched and opened.
- 98% of the MovieLens films have real posters. Posters for the world films are downloaded best-known first, and Explore hides titles without one unless you search or ask for them.
- The Asian TV dramas come from South Korea, China, Japan, Taiwan, Hong Kong, the Philippines, Indonesia, Singapore, Malaysia and Vietnam (311 of 316 have real posters).
- Thai titles are deliberately left out of everything collected for this project, by country and by language.
- 204,945 cast & crew credits for 54,402 people, from Wikidata.

| Movie page | Asian drama page |
|---|---|
| ![Interstellar movie page](docs/screenshots/movie.jpg) | ![Crash Landing on You drama page](docs/screenshots/drama.jpg) |

| Person page | Model dashboard |
|---|---|
| ![Hyun Bin person page](docs/screenshots/person.jpg) | ![Model evaluation dashboard](docs/screenshots/dashboard.jpg) |

## Results

All scores are on the locked **test set**: ratings from June 2017 to September 2018 that no model saw during training or tuning.

**Predicting star ratings** (1,290 test ratings from 27 users)

| Predictor | RMSE (stars) ↓ | Within ±1★ ↑ | Like/dislike accuracy ↑ |
|---|---|---|---|
| Always predict the average rating | 0.908 | 78.2% | 40.8% |
| Predict the movie's average rating | 0.890 | 76.9% | 42.4% |
| **Matrix factorization (trained)** | **0.834** | **81.5%** | **64.9%** |

RMSE is the typical error in stars. The trained model's error is 8.1% lower than always guessing the average. Always guessing the more common answer (like or dislike) would score 59.2%.

**Top-10 recommendation lists** (25 test users who already had rating history)

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularity | 0.112 | 0.058 | 0.136 |
| Content-based | 0.024 | 0.014 | 0.035 |
| Matrix factorization | 0.040 | 0.017 | 0.044 |
| **Hybrid** | **0.148** | **0.062** | **0.172** |

**Training:** matrix factorization was trained with stochastic gradient descent. The best of 27 settings (16 factors, learning rate 0.02) reached its best validation score at epoch 9, and early stopping ended the run at epoch 14. The final model was then refit on training + validation data.

**Improvements (v1.0 → v1.1)**, scored on the same test ratings: RMSE 0.843 → 0.836, within ±1★ 80.6% → 81.7%, like/dislike 61.2% → 65.2%, hybrid NDCG@10 0.065 → 0.173.

**Cast & crew as features (v1.2):** actors, directors, writers, producers, studios and composers were added to the content model and their weight was tuned on validation. No weight beat leaving them out, so the ranking model doesn't use them. They power the person pages and favourite people instead.

📄 The full write-up is in [`reports/REPORT.md`](reports/REPORT.md). The epoch-by-epoch training and accuracy tables are in [`notebooks/03_training_results_presentation.ipynb`](notebooks/03_training_results_presentation.ipynb), and a standalone interactive data & results viewer is in [`docs/data-explorer.html`](docs/data-explorer.html).

## How it works

```
MovieLens ratings ─► download ─► preprocess ─► EDA
                                      │  time-based split: 80% train / 10% validation / 10% test
                                      ▼
            train 4 models (tuned on validation) ─► artifacts/ ─► evaluate once on test ─► REPORT.md
                                      │
   Wikipedia + Wikidata ──► FastAPI backend (SQLite) ◄── trained models
   (posters, summaries,               │  REST API at /api/v1
    cast & crew, dramas)              ▼
                         React + TypeScript web app
```

| Model | How it works |
|---|---|
| Popularity | Bayesian weighted rating, so films with few votes aren't over-ranked, with recent ratings counting more (half-life 4 years). Used for new users and as the default ranker. |
| Content-based | TF-IDF features from genres, user tags and era. Finds films similar to ones you liked. |
| Matrix factorization | Learns hidden "taste" factors for users and films from the rating matrix (16 factors, SGD, early stopping). |
| Hybrid | Blends the three after normalising each user's scores. Powers "Recommended for you" once you've rated 5 films. |

## Quick start

**You need:** Python 3.11 or newer, Node.js 20 or newer, and an internet connection for the first setup. The trained models are already in `artifacts/`, so you don't need to retrain anything.

### 1. Install

Windows (PowerShell):
```powershell
git clone https://github.com/NuonVannsonleng/CineMatch.git
cd CineMatch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
cd frontend; npm install; cd ..
```

macOS / Linux:
```bash
git clone https://github.com/NuonVannsonleng/CineMatch.git
cd CineMatch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
(cd frontend && npm install)
```

Then open `.env` and set `JWT_SECRET` to any long random string.

### 2. Create the database

```bash
cd backend
python -m app.manage init           # create the database and load the MovieLens catalog
python -m app.manage sync-wiki      # posters, summaries and recent films from Wikipedia
python -m app.manage sync-world     # optional: the world catalog, 2026 and upcoming films (several hours, resumable)
python -m app.manage sync-credits   # cast & crew
python -m app.manage sync-dramas    # Asian TV dramas (no Thai titles)
python -m app.manage fill-posters   # recover UK quad, drama, TMDB-ID and non-English wiki posters
cd ..
```

Only `init` is required. The sync commands download from Wikipedia and Wikidata. Most take several minutes; `sync-world` gets the film details in about half an hour, then spends about six hours on posters because Wikipedia limits how fast they can be fetched. You can stop it and run it again, and `sync-world --step import` loads whatever has arrived so far. Run `sync-world --refresh` later to pick up newly announced films; without them the app still works, but shows placeholder art instead of posters.

### 3. Run

```bash
python -m uvicorn app.main:app --app-dir backend --port 8000     # terminal 1: API
cd frontend && npm run dev                                        # terminal 2: web app
```

Open **http://localhost:5173**. The interactive API docs are at http://localhost:8000/docs.

On Windows, `powershell -ExecutionPolicy Bypass -File scripts\dev.ps1` opens both in new windows. On macOS/Linux, use `bash scripts/dev.sh`.

### Retrain from scratch (optional)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1      # Windows
```
```bash
bash scripts/run_pipeline.sh                                           # macOS / Linux
```

This runs download → preprocess → EDA → cast & crew → train → evaluate → report → database seed. It takes several minutes and needs internet. The random seed is fixed, so you get the same numbers. Restart the API afterwards.

<details>
<summary><b>Pipeline steps one by one</b></summary>

```bash
python -m ml.download      # fetch MovieLens latest-small and verify its checksum
python -m ml.preprocess    # clean, parse titles, chronological 80/10/10 split
python -m ml.eda           # charts -> reports/figures
python -m ml.credits       # cast & crew from Wikidata -> data/processed/credits.csv
python -m ml.train         # tune on validation, save artifacts/
python -m ml.evaluate      # score once on the locked test set
python -m ml.report        # write reports/REPORT.md
python scripts/build_notebooks.py   # rebuild and run the notebooks
```
</details>

<details>
<summary><b>API endpoints</b> (<code>/api/v1</code>)</summary>

| Method | Path | What it does |
|---|---|---|
| GET | `/health`, `/metrics`, `/catalog/home` | Model status, evaluation results, home-page rows |
| POST | `/auth/register`, `/auth/login` · GET `/auth/me` | Accounts (Argon2 password hashing, JWT tokens) |
| GET | `/movies?q=&kind=&country=&genre=&release=latest\|upcoming&sort=&page=` | Search by title or person, with filters |
| GET | `/movies/countries` | Countries for the filter, with film counts |
| GET | `/movies/{id}`, `/movies/{id}/similar` | Title details and similar titles |
| GET | `/people?q=`, `/people/{id}`, `/people/{id}/recommendations` | People search, filmography, "If you like …" |
| GET | `/recommendations/me?mode=hybrid\|content\|mf\|popularity` | Personal recommendations with explanations |
| POST | `/recommendations/discover` | "Find My Next Movie" |
| GET/PUT/DELETE | `/ratings`, `/watchlist`, `/preferences` | Your own ratings, list and preferences |

If the model files are missing, recommendation endpoints return **503** with the command to run.
</details>

## Project structure

| Path | Contents |
|---|---|
| [`ml/`](ml) | Data pipeline, the four models, metrics, training, evaluation, report generator and tests |
| [`artifacts/`](artifacts) | Trained model files and `manifest.json` (version, checksums, chosen settings) |
| [`notebooks/`](notebooks) | 01 data & EDA · 02 training & evaluation · 03 results for the presentation (all already run) |
| [`reports/`](reports) | `REPORT.md`, charts, metrics, training logs, and the earlier v1.0 / v1.1 results for comparison |
| [`backend/`](backend) | FastAPI app, database models and migrations, Wikipedia/Wikidata/TVmaze/TMDB sync, tests |
| [`frontend/`](frontend) | React 19 + TypeScript + Vite + Tailwind web app and tests |
| [`presentation/`](presentation) | The slides as PowerPoint (editable charts, speaker notes) and PDF |
| [`docs/`](docs) | Screenshots and the standalone interactive [`data-explorer.html`](docs/data-explorer.html) viewer |
| [`scripts/`](scripts) | Pipeline and dev-server scripts for Windows and macOS/Linux |
| [`data/`](data) | MovieLens data and processed files (the app database is created locally and not committed) |

## Tests

```bash
python -m pytest                          # 61 tests: data leakage, split, metrics, models, API
cd frontend && npm test                   # 16 component tests (Vitest + Testing Library)
cd frontend && npm run typecheck
```

## Optional: TMDB

The app works fully without TMDB. Adding a free [TMDB](https://www.themoviedb.org/) token adds wide backdrop images, verified trailers and live trending lists:

1. Create an account, go to Settings → API, and copy the **API Read Access Token**.
2. Put it in `.env` as `TMDB_API_TOKEN=...`. It stays on the server and is never sent to the browser.
3. Run `cd backend && python -m app.manage sync-tmdb`, then restart the API.

## Limitations

- **Small test groups.** Only 25 test users had earlier rating history, so the differences in top-10 scores are uncertain. The star-rating results, based on 1,290 ratings, are more reliable.
- **Popularity is a strong baseline.** On validation it beat the personalised models for top-10 lists, so it stays the default ranker. It wasn't swapped for the hybrid just because the hybrid scored higher on test, since that would be tuning on the test set.
- **Titles with no ratings** (world films, recent films and the dramas) are ranked by content similarity only, and the app labels them that way.
- **No source lists every film ever made.** The catalog holds the films Wikidata and Wikipedia know about. Shorts, adult films and entries without a title are left out, and many obscure films have few details or no poster.
- **App users' ratings aren't used for retraining.** They personalise results at request time only.
- The Docker files pass a config check but haven't been built and tested.

## Data sources and credits

- **MovieLens latest-small** © GroupLens Research, University of Minnesota. F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4). Used under its non-commercial research licence.
- **Wikidata** (CC0): film and drama lists, release dates, cast & crew, languages and countries, matched by ID, never by title.
- **Wikipedia** (CC BY-SA 4.0): film summaries, credited on every page, and the lists of new and upcoming films.
- **TVmaze** (CC BY-SA): posters for a few TV dramas.
- **Posters** © their studios and distributors. They are loaded from Wikimedia and TVmaze for identification only, in a non-commercial educational project.
- **TMDB**, if enabled: this product uses the TMDB API but is not endorsed or certified by TMDB.
