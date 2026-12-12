# CineMatch — Model Report

_Generated from measured outputs. Model `1.2.0+696d65a3.s42`, trained 2026-12-11T13:22:50+00:00, evaluated 2026-12-11T13:24:18+00:00._

## 1. Data

* Source: MovieLens **ml-latest-small** (https://files.grouplens.org/datasets/movielens/ml-latest-small.zip), downloaded 2026-12-11T08:29:52+00:00, SHA-256 `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436`.
* 100,836 ratings · 610 users · 9,742 movies · 3,683 tags · 9,742 links.
* Validation: 0 missing values, 0 invalid ratings, 0 duplicate user–movie rows (rule: keep the latest timestamp).
* Movies without a year: 12; without genres: 34; without TMDB id: 8; duplicate TMDB ids resolved: 2 rows.
* Matrix density 1.7000% (sparsity 98.30%).
* Usage terms: MovieLens data is provided by GroupLens Research (University of Minnesota). It may be redistributed (including transformations) only under the same license conditions, and may not be used for commercial or revenue-bearing purposes without permission from GroupLens. Publications must cite: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4: 19:1-19:19. Full terms: README.txt.

### Chronological split (global cutoffs)

| Split | Ratings | Share | Users | From | To | Cold-start users | Ratings on items unseen in train |
|---|---:|---:|---:|---|---|---:|---:|
| train | 80,668 | 80.0% | 522 | 1996-03-29 | 2016-03-22 | — | — |
| val | 10,084 | 10.0% | 62 | 2016-03-22 | 2017-06-21 | 41 | 1015 |
| test | 10,084 | 10.0% | 74 | 2017-06-21 | 2018-09-24 | 47 | 2029 |

Cutoffs: train < 2016-03-22T08:26:11+00:00 ≤ validation < 2017-06-21T07:17:30+00:00 ≤ test. Mappings, popularity statistics, TF-IDF vocabularies and tags use training data only.

## 2. Models and selected hyperparameters

* **Popularity** — WR = v/(v+m)·R + m/(v+m)·C with time decay with a **1460-day half-life** (a rating's weight halves every 1460 days before the end of the training window); m = 67.2 (decayed) votes (quantile 0.999 of the counts); prior strength and half-life chosen together on validation NDCG@10 from half-lives [None, 90.0, 180.0, 365.0, 730.0, 1460.0] (None = no decay); C = 3.519. The rating-prediction baseline (Bayesian item mean) never uses decay.
* **Content-based** — TF-IDF on genres (w=1.0), training-period tags (w=0.6, min df 2) and decade/era tokens (w=0.25); 416 features; cosine similarity; user profile = rating-weighted mean of liked (≥4★) movies.
* **Matrix factorization** — biased MF, NumPy SGD, seed 42. Grid: factors [16, 32, 64], lr [0.005, 0.01, 0.02], reg [0.02, 0.05, 0.1], ≤60 epochs, patience 5. Selected **k=16, lr=0.02, reg=0.02**, best epoch 9 (validation RMSE 0.9411).
* **Fold-in** for new users: regularised least squares with item factors fixed, λ = 20.0 (chosen on validation RMSE).
* **Hybrid** — (1−β)·[α·content + (1−α)·MF] + β·popularity after per-user min-max normalisation; **α = 0.5**, **popularity blend β = 0.5**, minimum support = 1 training ratings. Rule: one-standard-error rule on validation NDCG@10 (warm users); prefer alpha nearest 0.5, then smallest min_support, then smallest popularity blend. Best raw setting was α=0.25, β=0.5, support=10 (NDCG@10 0.0741 ± 0.0264); 29 settings were within one SE.
* Default ranker: **popularity**; default personalised ranker (For-You rail): **hybrid**. default mode = highest validation NDCG@10 on warm users (ties prefer hybrid); default personalized mode = best of content/mf/hybrid on the same metric; test set unused.

### Final refit on train + validation

Every setting above was chosen on validation with models fitted on the training window only. The served model was then refit on **90,752 ratings** (train + validation, up to 2017-06-21; 563 users, 8,586 movies) for exactly **9 epochs** (the selected best epoch), with no further tuning. Content vocabularies (416 features) and popularity statistics were refit on the same window. Validation metrics below come from the selection model; test metrics come from the refit model. Refit training RMSE after the last epoch: 0.6734.

### MF grid search (validation)

| factors | lr | reg | best epoch | epochs run | val RMSE | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.005 | 0.02 | 12 | 17 | 0.9720 | 9.5 |
| 16 | 0.005 | 0.05 | 12 | 17 | 0.9760 | 9.4 |
| 16 | 0.005 | 0.1 | 12 | 17 | 0.9816 | 9.5 |
| 16 | 0.01 | 0.02 | 23 | 28 | 0.9428 | 15.5 |
| 16 | 0.01 | 0.05 | 23 | 28 | 0.9434 | 15.4 |
| 16 | 0.01 | 0.1 | 9 | 14 | 0.9720 | 7.7 |
| 16 | 0.02 | 0.02 | 9 | 14 | 0.9411 | 7.9 |
| 16 | 0.02 | 0.05 | 13 | 18 | 0.9467 | 10.0 |
| 16 | 0.02 | 0.1 | 9 | 14 | 0.9583 | 7.8 |
| 32 | 0.005 | 0.02 | 12 | 17 | 0.9771 | 9.7 |
| 32 | 0.005 | 0.05 | 22 | 27 | 0.9671 | 15.5 |
| 32 | 0.005 | 0.1 | 22 | 27 | 0.9681 | 15.4 |
| 32 | 0.01 | 0.02 | 6 | 11 | 0.9772 | 6.3 |
| 32 | 0.01 | 0.05 | 6 | 11 | 0.9776 | 6.4 |
| 32 | 0.01 | 0.1 | 6 | 11 | 0.9800 | 6.2 |
| 32 | 0.02 | 0.02 | 6 | 11 | 0.9666 | 6.2 |
| 32 | 0.02 | 0.05 | 6 | 11 | 0.9643 | 6.2 |
| 32 | 0.02 | 0.1 | 6 | 11 | 0.9649 | 6.4 |
| 64 | 0.005 | 0.02 | 28 | 33 | 0.9626 | 20.1 |
| 64 | 0.005 | 0.05 | 34 | 39 | 0.9572 | 23.7 |
| 64 | 0.005 | 0.1 | 20 | 25 | 0.9765 | 15.2 |
| 64 | 0.01 | 0.02 | 12 | 17 | 0.9616 | 10.1 |
| 64 | 0.01 | 0.05 | 20 | 25 | 0.9567 | 15.0 |
| 64 | 0.01 | 0.1 | 20 | 25 | 0.9628 | 14.9 |
| 64 | 0.02 | 0.02 | 7 | 12 | 0.9675 | 7.2 |
| 64 | 0.02 | 0.05 | 12 | 17 | 0.9542 | 10.1 |
| 64 | 0.02 | 0.1 | 15 | 20 | 0.9508 | 12.1 |

## 3. Results

Validation: 62 eligible users (21 warm, 41 cold). Test: 72 eligible users (25 warm, 47 cold; 2 excluded with no relevant training-catalog item).

### Test — warm users (n=25)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.1280 | 0.1120 | 0.0379 | 0.0577 | **0.1358** | 0.8% | 0% | 0.81 |
| Content-based (TF-IDF) | 0.0320 | 0.0240 | 0.0129 | 0.0141 | **0.0348** | 1.8% | 0% | 1.24 |
| Matrix factorization (SGD) | 0.0560 | 0.0400 | 0.0089 | 0.0171 | **0.0436** | 1.2% | 0% | 1.20 |
| Hybrid | 0.2000 | 0.1480 | 0.0482 | 0.0619 | **0.1724** | 1.0% | 0% | 1.63 |

### Test — all users (n=72)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.3167 | 0.2736 | 0.0516 | 0.0838 | **0.3100** | 0.8% | 0% | 0.80 |
| Content-based (TF-IDF) | 0.2833 | 0.2431 | 0.0429 | 0.0687 | **0.2750** | 1.9% | 65% | 0.94 |
| Matrix factorization (SGD) | 0.2917 | 0.2486 | 0.0415 | 0.0697 | **0.2780** | 1.3% | 65% | 0.94 |
| Hybrid | 0.3417 | 0.2861 | 0.0551 | 0.0853 | **0.3228** | 1.0% | 65% | 1.09 |

### Validation — warm users (n=21)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.0667 | 0.0619 | 0.0399 | 0.0494 | **0.0794** | 0.7% | 0% | 0.70 |
| Content-based (TF-IDF) | 0.0095 | 0.0095 | 0.0003 | 0.0071 | **0.0151** | 2.1% | 0% | 1.06 |
| Matrix factorization (SGD) | 0.0190 | 0.0095 | 0.0024 | 0.0024 | **0.0107** | 1.1% | 0% | 0.92 |
| Hybrid | 0.0762 | 0.0571 | 0.0392 | 0.0442 | **0.0645** | 1.0% | 0% | 1.37 |

### Validation — all users (n=62)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.3226 | 0.2871 | 0.0430 | 0.0683 | **0.3197** | 0.7% | 0% | 0.71 |
| Content-based (TF-IDF) | 0.3032 | 0.2694 | 0.0296 | 0.0540 | **0.2980** | 2.2% | 66% | 0.83 |
| Matrix factorization (SGD) | 0.3065 | 0.2694 | 0.0303 | 0.0524 | **0.2964** | 1.1% | 66% | 0.79 |
| Hybrid | 0.3258 | 0.2855 | 0.0427 | 0.0666 | **0.3147** | 1.0% | 66% | 0.94 |

Ablation (test, warm, no minimum-support filter): NDCG@10 content 0.0348, MF 0.0436, hybrid 0.1724.

### Rating prediction (known users, training-catalog movies; clipped to 0.5–5)

| Predictor | Val RMSE | Val MAE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Global mean | 1.2741 | 1.0002 | 0.9080 | 0.7248 |
| Bayesian item mean | 1.2598 | 0.9871 | 0.8902 | 0.7116 |
| Matrix factorization | 0.9411 | 0.6848 | 0.8342 | 0.6222 |

Test set: 1,290 ratings from 27 users; validation: 710 ratings from 21 users.

## 4. Interpretation

* On the locked test set the strongest top-K ranker for warm users is **Hybrid** (NDCG@10 0.1724). Hybrid scores 0.1724, content 0.0348, MF 0.0436.
* Matrix factorization is the best *rating predictor* (test RMSE 0.8342 vs 0.9080 for the global mean), but ranking by predicted rating favours niche titles, which hurts top-K hit rates; the hybrid recovers part of that gap by mixing in content similarity.
* Popularity is a notoriously strong baseline on MovieLens because users in a time window tend to rate widely-seen films. CineMatch keeps it as the default ranker and as the cold-start fallback, and uses the validated hybrid for personalised rails.
* On test, Hybrid beats the default ranker (Popularity (Bayesian)), but the default was chosen on validation (warm NDCG@10 there: Hybrid 0.0645, Popularity (Bayesian) 0.0794). Switching it because of the test result would be tuning on the test set, so the default is unchanged; the hybrid already drives the personalised rails.
* The popularity blend drives most of the hybrid's gain. On validation (α = 0.5, support 1), hybrid NDCG@10 was 0.021 at β = 0.0, 0.040 at β = 0.25, 0.065 at β = 0.5. Personalised scores alone over-rank niche titles; the popularity share pulls widely-liked films back up.

### Cast & crew as features (v1.2)

Cast (top 8 by fame), directors, writers, producers, production companies, composers and camera/editing crew were taken from Wikidata, matched by IMDb id (`ml/credits.py`). Each role group is its own TF-IDF block with a fixed relative weight (cast 1.0, director 1.0, writer 0.6, producer 0.4, studio 0.3, composer 0.4, crew 0.3); a person enters a vocabulary only if credited on 2+ training movies. The overall weight was chosen on validation: highest validation NDCG@10 of the content model (warm users); ties prefer the smaller weight. Casting directors are on Wikidata for only ~100 films, so they are shown in the app but are not a feature.

| Cast & crew weight | Content NDCG@10 (val, selection) | ± SE | Hybrid NDCG@10 (val, information only) | People features |
|---:|---:|---:|---:|---:|
| 0.0 **(selected)** | 0.0151 | 0.0113 | 0.0645 | 0 |
| 0.05 | 0.0148 | 0.0111 | 0.0645 | 16,072 |
| 0.1 | 0.0148 | 0.0111 | 0.0648 | 16,072 |
| 0.25 | 0.0105 | 0.0105 | 0.0619 | 16,072 |
| 0.5 | 0.0000 | 0.0000 | 0.0633 | 16,072 |
| 1.0 | 0.0000 | 0.0000 | 0.0736 | 16,072 |

Validation did **not** support cast & crew for ranking: every non-zero weight scored lower, so the served model keeps them out of the ranking features (weight 0 reproduces the v1.1 features exactly). They still power the app's person pages, favourite people (each counts like one liked film, via the mean content vector of their titles) and the "Same director / Also stars" explanations, which are lookups rather than learned scores.
The hybrid column is information only: it peaked at weight 1.0 (0.0736 vs 0.0645 at weight 0), but the selection rule was fixed in advance on the content model, and a gap that small on 21 warm validation users is not reliable evidence, so it was not used to switch afterwards.

**People-aware space (person features only).** A second content space with cast & crew at a fixed weight of 1.0 (17,641 features, 17,225 people) is fitted on the same training window and saved next to the model. It answers "who made it" questions only (the "If you like <person>" rail on person pages); it is not tuned on ratings and never used for the validated ranking above.

### Before vs after the improvements (locked test set, like-for-like)

Before = the original model `1.0.0+696d65a3.s42` (trained on the training window only, 12-run MF search, no time decay). After = `1.2.0+696d65a3.s42`: 27-run MF search (lr up to 0.02, reg up to 0.1, patience 5), time-decayed popularity with a tuned popularity blend in the hybrid, and the final refit on train + validation. Every change was selected on validation; the test set was scored once. Both models are scored on the **same 1,142 test ratings** (26 users) and the **same 25 warm users** (relevant items from the original, smaller catalog). Old files are kept in `reports/baseline_v1/`.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| MF RMSE, stars (lower is better) | 0.8433 | 0.8363 | -0.0069 |
| MF MAE, stars (lower is better) | 0.6407 | 0.6175 | -0.0231 |
| Predictions within ±0.5★ | 50.4% | 51.8% | +1.5 pts |
| Predictions within ±1★ | 80.6% | 81.7% | +1.1 pts |
| Like/dislike accuracy | 61.2% | 65.2% | +4.0 pts |
| Popularity (Bayesian) NDCG@10 (warm users) | 0.1076 | 0.1361 | +0.0286 |
| Content-based (TF-IDF) NDCG@10 (warm users) | 0.0320 | 0.0348 | +0.0027 |
| Matrix factorization (SGD) NDCG@10 (warm users) | 0.0311 | 0.0459 | +0.0149 |
| Hybrid NDCG@10 (warm users) | 0.0648 | 0.1731 | +0.1083 |
| Popularity (Bayesian) Precision@10 (warm users) | 0.0960 | 0.1120 | +0.0160 |
| Hybrid Precision@10 (warm users) | 0.0680 | 0.1480 | +0.0800 |

Reference on the same ratings: global mean RMSE 0.9072; majority-class like/dislike guess 59.4%. With only 25 warm users, NDCG differences of a few hundredths are within noise; the rating metrics use 1,142 ratings and are more reliable.

## 5. Figures

![Rating distribution](figures/rating_distribution.png)
![User–item sparsity](figures/sparsity.png)
![Activity over time by split](figures/activity_over_time.png)
![MF train/validation loss](figures/mf_loss_curve.png)
![RMSE/MAE comparison](figures/rating_error_comparison.png)
![Top-K metrics (test)](figures/topk_metrics_test.png)
![Precision/recall at K](figures/precision_recall_at_k.png)
![Coverage, latency, fallback](figures/coverage_latency.png)
![Hybrid α tuning](figures/hybrid_alpha_tuning.png)

## 6. Limitations

* Small evaluation cohorts (21 warm validation and 25 warm test users) — differences between models have wide confidence intervals; hyperparameters were chosen with a one-standard-error rule to avoid over-fitting validation noise.
* Most users active after the cutoffs are new users; for them all models reduce to the popularity fallback.
* The deployed model is exactly the evaluated one (refit on train + validation). Its validation numbers describe the selection model, because the refit model has seen the validation ratings. Ratings after the validation cutoff and movies added from Wikidata/TMDB are only reachable through content features until the model is retrained.
* Content features are genres, tags and era; with a TMDB token, keywords are also used for TMDB-only movies. Overviews are not embedded.
* Mood → genre mapping is a hand-written heuristic. TMDB popularity/votes are provider metadata and never used as training labels.
* Reproducibility: same seed and configuration give identical factors on the same machine; floating-point differences across platforms may change metrics in the 4th decimal.
