# CineMatch — Model Report

_Generated from measured outputs. Model `1.0.0+696d65a3.s42`, trained 2026-12-11T08:44:17+00:00, evaluated 2026-12-11T08:44:19+00:00._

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

* **Popularity** — WR = v/(v+m)·R + m/(v+m)·C, m = 201 votes (quantile 0.999 of training counts, chosen on validation NDCG@10; C = 3.508).
* **Content-based** — TF-IDF on genres (w=1.0), training-period tags (w=0.6, min df 2) and decade/era tokens (w=0.25); 402 features; cosine similarity; user profile = rating-weighted mean of liked (≥4★) movies.
* **Matrix factorization** — biased MF, NumPy SGD, seed 42. Grid: factors [16, 32, 64], lr [0.005, 0.01], reg [0.02, 0.05], ≤40 epochs, patience 3. Selected **k=16, lr=0.01, reg=0.02**, best epoch 19 (validation RMSE 0.9453).
* **Fold-in** for new users: regularised least squares with item factors fixed, λ = 20.0 (chosen on validation RMSE).
* **Hybrid** — α·content + (1−α)·MF after per-user min-max normalisation; **α = 0.5**, minimum support = 10 training ratings. Rule: one-standard-error rule on validation NDCG@10 (warm users); prefer alpha nearest 0.5, then smallest min_support. Best raw setting was α=0.0, support=50 (NDCG@10 0.0438 ± 0.0227); 11 settings were within one SE.
* Default ranker: **popularity**; default personalised ranker (For-You rail): **hybrid**. default mode = highest validation NDCG@10 on warm users (ties prefer hybrid); default personalized mode = best of content/mf/hybrid on the same metric; test set unused.

### MF grid search (validation)

| factors | lr | reg | best epoch | epochs run | val RMSE | seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.005 | 0.02 | 12 | 15 | 0.9720 | 12.4 |
| 16 | 0.005 | 0.05 | 12 | 15 | 0.9760 | 8.0 |
| 16 | 0.01 | 0.02 | 19 | 22 | 0.9453 | 11.5 |
| 16 | 0.01 | 0.05 | 9 | 12 | 0.9674 | 6.3 |
| 32 | 0.005 | 0.02 | 12 | 15 | 0.9771 | 8.1 |
| 32 | 0.005 | 0.05 | 12 | 15 | 0.9777 | 8.0 |
| 32 | 0.01 | 0.02 | 6 | 9 | 0.9772 | 4.8 |
| 32 | 0.01 | 0.05 | 6 | 9 | 0.9776 | 4.8 |
| 64 | 0.005 | 0.02 | 7 | 10 | 0.9816 | 5.6 |
| 64 | 0.005 | 0.05 | 7 | 10 | 0.9850 | 5.7 |
| 64 | 0.01 | 0.02 | 12 | 15 | 0.9616 | 8.4 |
| 64 | 0.01 | 0.05 | 15 | 18 | 0.9569 | 10.1 |

## 3. Results

Validation: 62 eligible users (21 warm, 41 cold). Test: 72 eligible users (25 warm, 47 cold; 2 excluded with no relevant training-catalog item).

### Test — warm users (n=25)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.1200 | 0.0960 | 0.0339 | 0.0517 | **0.1076** | 0.9% | 0% | 0.59 |
| Content-based (TF-IDF) | 0.0320 | 0.0240 | 0.0037 | 0.0045 | **0.0320** | 1.7% | 0% | 0.60 |
| Matrix factorization (SGD) | 0.0240 | 0.0280 | 0.0023 | 0.0183 | **0.0311** | 0.9% | 0% | 0.47 |
| Hybrid | 0.0640 | 0.0680 | 0.0062 | 0.0171 | **0.0648** | 1.5% | 0% | 0.71 |

### Test — all users (n=72)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.3111 | 0.2667 | 0.0510 | 0.0879 | **0.2950** | 0.9% | 0% | 0.59 |
| Content-based (TF-IDF) | 0.2806 | 0.2417 | 0.0405 | 0.0715 | **0.2688** | 1.8% | 65% | 0.58 |
| Matrix factorization (SGD) | 0.2778 | 0.2431 | 0.0400 | 0.0763 | **0.2684** | 1.0% | 65% | 0.55 |
| Hybrid | 0.2917 | 0.2569 | 0.0414 | 0.0759 | **0.2801** | 1.6% | 65% | 0.62 |

### Validation — warm users (n=21)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.0381 | 0.0333 | 0.0371 | 0.0438 | **0.0446** | 0.8% | 0% | 0.57 |
| Content-based (TF-IDF) | 0.0095 | 0.0190 | 0.0003 | 0.0056 | **0.0205** | 1.7% | 0% | 0.58 |
| Matrix factorization (SGD) | 0.0190 | 0.0143 | 0.0024 | 0.0037 | **0.0129** | 1.1% | 0% | 0.37 |
| Hybrid | 0.0286 | 0.0238 | 0.0027 | 0.0042 | **0.0258** | 1.5% | 0% | 0.61 |

### Validation — all users (n=62)

| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (Bayesian) | 0.3226 | 0.2952 | 0.0406 | 0.0679 | **0.3165** | 0.8% | 0% | 0.58 |
| Content-based (TF-IDF) | 0.3129 | 0.2903 | 0.0282 | 0.0549 | **0.3084** | 1.8% | 66% | 0.57 |
| Matrix factorization (SGD) | 0.3161 | 0.2887 | 0.0289 | 0.0543 | **0.3058** | 1.2% | 66% | 0.50 |
| Hybrid | 0.3194 | 0.2919 | 0.0290 | 0.0545 | **0.3102** | 1.6% | 66% | 0.59 |

Ablation (test, warm, no minimum-support filter): NDCG@10 content 0.0338, MF 0.0278, hybrid 0.0495.

### Rating prediction (known users, training-catalog movies; clipped to 0.5–5)

| Predictor | Val RMSE | Val MAE | Test RMSE | Test MAE |
|---|---:|---:|---:|---:|
| Global mean | 1.2741 | 1.0002 | 0.9103 | 0.7256 |
| Bayesian item mean | 1.2598 | 0.9871 | 0.8922 | 0.7136 |
| Matrix factorization | 0.9453 | 0.6863 | 0.8433 | 0.6407 |

Test set: 1,142 ratings from 26 users; validation: 710 ratings from 21 users.

## 4. Interpretation

* On the locked test set the strongest top-K ranker for warm users is **Popularity (Bayesian)** (NDCG@10 0.1076). Hybrid scores 0.0648, content 0.0320, MF 0.0311.
* Matrix factorization is the best *rating predictor* (test RMSE 0.8433 vs 0.9103 for the global mean), but ranking by predicted rating favours niche titles, which hurts top-K hit rates; the hybrid recovers part of that gap by mixing in content similarity.
* Popularity is a notoriously strong baseline on MovieLens because users in a time window tend to rate widely-seen films. CineMatch keeps it as the default ranker and as the cold-start fallback, and uses the validated hybrid for personalised rails.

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
* The deployed model is exactly the evaluated one (trained on the training split). Ratings after the training cutoff and new TMDB movies are only reachable through content features until the model is retrained.
* Content features are genres, tags and era; with a TMDB token, keywords are also used for TMDB-only movies. Overviews are not embedded.
* Mood → genre mapping is a hand-written heuristic. TMDB popularity/votes are provider metadata and never used as training labels.
* Reproducibility: same seed and configuration give identical factors on the same machine; floating-point differences across platforms may change metrics in the 4th decimal.
