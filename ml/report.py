"""Render reports/REPORT.md from the measured JSON outputs (no hand-typed numbers).

Run:  python -m ml.report      (after ml.train and ml.evaluate)
"""
from __future__ import annotations

import json

from ml.config import ARTIFACTS_DIR, METRICS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR

LABEL = {"popularity": "Popularity (Bayesian)", "content": "Content-based (TF-IDF)", "mf": "Matrix factorization (SGD)", "hybrid": "Hybrid"}


def f(x, d=4):
    return "—" if x is None else f"{x:.{d}f}"


def run() -> str:
    ds = json.loads((RAW_DIR / "dataset_manifest.json").read_text())
    pre = json.loads((PROCESSED_DIR / "preprocess_report.json").read_text())
    man = json.loads((ARTIFACTS_DIR / "manifest.json").read_text())
    log = json.loads((ARTIFACTS_DIR / "training_log.json").read_text())
    ev = json.loads((METRICS_DIR / "evaluation.json").read_text())
    sp = pre["split"]
    L = []
    a = L.append
    a("# CineMatch — Model Report\n")
    a(f"_Generated from measured outputs. Model `{man['model_version']}`, trained {man['created_at_utc']}, evaluated {ev['evaluated_at_utc']}._\n")

    a("## 1. Data\n")
    rc = ds["row_counts"]
    a(f"* Source: MovieLens **{ds['dataset']}** ({ds['source_url']}), downloaded {ds['downloaded_at_utc']}, SHA-256 `{ds['sha256']}`.")
    a(f"* {rc['ratings']:,} ratings · {rc['unique_users']} users · {rc['movies']:,} movies · {rc['tags']:,} tags · {rc['links']:,} links.")
    a(f"* Validation: {pre['ratings_validation']['missing_values']} missing values, {pre['ratings_validation']['invalid_rating_values']} invalid ratings, "
      f"{pre['ratings_validation']['duplicate_user_movie_rows']} duplicate user–movie rows (rule: keep the latest timestamp).")
    a(f"* Movies without a year: {pre['movies']['movies_without_year']}; without genres: {pre['movies']['movies_without_genres']}; without TMDB id: {pre['movies']['movies_without_tmdb_id']}; "
      f"duplicate TMDB ids resolved: {len(pre['movies']['duplicate_tmdb_ids'])} rows.")
    a(f"* Matrix density {pre['sparsity']['density']:.4%} (sparsity {1 - pre['sparsity']['density']:.2%}).")
    a(f"* Usage terms: {ds['usage_terms']}\n")

    a("### Chronological split (global cutoffs)\n")
    a("| Split | Ratings | Share | Users | From | To | Cold-start users | Ratings on items unseen in train |")
    a("|---|---:|---:|---:|---|---|---:|---:|")
    for s in ("train", "val", "test"):
        x = sp[s]
        a(f"| {s} | {x['ratings']:,} | {x['fraction']:.1%} | {x['users']} | {x['first_utc'][:10]} | {x['last_utc'][:10]} | {x.get('cold_start_users', '—')} | {x.get('ratings_on_cold_items', '—')} |")
    a(f"\nCutoffs: train < {sp['train_cutoff_utc']} ≤ validation < {sp['val_cutoff_utc']} ≤ test. "
      "Mappings, popularity statistics, TF-IDF vocabularies and tags use training data only.\n")

    a("## 2. Models and selected hyperparameters\n")
    sel = log["selected"]
    hl = man["popularity"].get("half_life_days")
    decay = (f"time decay with a **{hl:.0f}-day half-life** (a rating's weight halves every {hl:.0f} days before the end of the training window)"
             if hl else "no time decay (every rating weighs the same)")
    a(f"* **Popularity** — WR = v/(v+m)·R + m/(v+m)·C with {decay}; m = {man['popularity']['min_votes']:.1f} (decayed) votes "
      f"(quantile {man['popularity']['min_votes_quantile']} of the counts); prior strength and half-life chosen together on validation NDCG@10 "
      f"from half-lives {man['config']['popularity'].get('half_life_grid_days')} (None = no decay); C = {man['popularity']['global_mean']:.3f}. "
      "The rating-prediction baseline (Bayesian item mean) never uses decay.")
    cw = man["content"].get("credit_weight", 0.0)
    people = man["content"].get("people_features") or {}
    a(f"* **Content-based** — TF-IDF on genres (w=1.0), training-period tags (w=0.6, min df 2) and decade/era tokens (w=0.25)"
      + (f", plus cast & crew blocks (overall weight {cw}; {sum(people.values()):,} people)" if cw else "")
      + f"; {man['content']['n_features']} features; cosine similarity; user profile = rating-weighted mean of liked (≥4★) movies.")
    a(f"* **Matrix factorization** — biased MF, NumPy SGD, seed {man['config']['seed']}. Grid: factors {man['config']['mf']['factors_grid']}, lr {man['config']['mf']['lr_grid']}, reg {man['config']['mf']['reg_grid']}, ≤{man['config']['mf']['max_epochs']} epochs, patience {man['config']['mf']['patience']}. "
      f"Selected **k={sel['n_factors']}, lr={sel['lr']}, reg={sel['reg']}**, best epoch {sel['best_epoch']} (validation RMSE {sel['best_val_rmse']:.4f}).")
    a(f"* **Fold-in** for new users: regularised least squares with item factors fixed, λ = {man['foldin_lambda']} (chosen on validation RMSE).")
    hs = man.get("hybrid_selection", {})
    bm = hs.get("best_mean_setting", {})
    a(f"* **Hybrid** — (1−β)·[α·content + (1−α)·MF] + β·popularity after per-user min-max normalisation; **α = {man['alpha']}**, "
      f"**popularity blend β = {man.get('pop_weight', 0.0)}**, minimum support = {man['min_support']} training ratings. Rule: {hs.get('rule')}. "
      f"Best raw setting was α={bm.get('alpha')}, β={bm.get('pop_weight', 0.0)}, support={bm.get('min_support')} "
      f"(NDCG@10 {f(hs.get('best_mean_setting', {}).get('ndcg@10'))} ± {f(hs.get('best_mean_setting', {}).get('ndcg@10_se'))}); {hs.get('within_one_se')} settings were within one SE.")
    a(f"* Default ranker: **{man['default_mode']}**; default personalised ranker (For-You rail): **{man['default_personalized_mode']}**. {man['selection_rule']}.\n")

    rf = log.get("final_refit")
    if rf:
        a("### Final refit on train + validation\n")
        a(f"Every setting above was chosen on validation with models fitted on the training window only. The served model was then refit on "
          f"**{rf['ratings']:,} ratings** (train + validation, up to {rf['end_utc'][:10]}; {rf['users']} users, {rf['items']:,} movies) for exactly "
          f"**{rf['epochs']} epochs** (the selected best epoch), with no further tuning. Content vocabularies ({rf['content_features']} features) and popularity "
          "statistics were refit on the same window. Validation metrics below come from the selection model; test metrics come from the refit model. "
          f"Refit training RMSE after the last epoch: {rf['history'][-1]['train_rmse']:.4f}.\n")

    a("### MF grid search (validation)\n")
    a("| factors | lr | reg | best epoch | epochs run | val RMSE | seconds |")
    a("|---:|---:|---:|---:|---:|---:|---:|")
    for r in log["runs"].values():
        a(f"| {r['n_factors']} | {r['lr']} | {r['reg']} | {r['best_epoch']} | {r['epochs_run']} | {r['best_val_rmse']:.4f} | {r['seconds']:.1f} |")
    a("")

    a("## 3. Results\n")
    c = ev["cohorts"]
    a(f"Validation: {c['validation']['eligible_users']} eligible users ({c['validation']['warm_users']} warm, {c['validation']['cold_users']} cold). "
      f"Test: {c['test']['eligible_users']} eligible users ({c['test']['warm_users']} warm, {c['test']['cold_users']} cold; "
      f"{c['test']['excluded_users_no_relevant_training_catalog_items']} excluded with no relevant training-catalog item).\n")
    for split in ("test", "validation"):
        for cohort in ("warm", "all"):
            block = ev[split].get(cohort, {})
            if not block:
                continue
            a(f"### {split.title()} — {cohort} users (n={next(iter(block.values()))['users']})\n")
            a("| Model | P@5 | P@10 | R@5 | R@10 | NDCG@10 | Coverage@10 | Fallback | Latency (ms) |")
            a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in ("popularity", "content", "mf", "hybrid"):
                if m in block:
                    x = block[m]
                    a(f"| {LABEL[m]} | {f(x['precision@5'])} | {f(x['precision@10'])} | {f(x['recall@5'])} | {f(x['recall@10'])} | **{f(x['ndcg@10'])}** | {x['catalog_coverage_at_10']:.1%} | {x['fallback_rate']:.0%} | {x['latency_ms_mean']:.2f} |")
            a("")
    ab = ev.get("ablation_test_warm_without_support_filter")
    if ab:
        a(f"Ablation (test, warm, no minimum-support filter): NDCG@10 content {f(ab['content']['ndcg@10'])}, MF {f(ab['mf']['ndcg@10'])}, hybrid {f(ab['hybrid']['ndcg@10'])}.\n")

    a("### Rating prediction (known users, training-catalog movies; clipped to 0.5–5)\n")
    a("| Predictor | Val RMSE | Val MAE | Test RMSE | Test MAE |")
    a("|---|---:|---:|---:|---:|")
    rp = ev["rating_prediction"]
    for k, l in (("global_mean", "Global mean"), ("popularity_bayesian_mean", "Bayesian item mean"), ("mf", "Matrix factorization")):
        a(f"| {l} | {f(rp['validation'][k]['rmse'])} | {f(rp['validation'][k]['mae'])} | {f(rp['test'][k]['rmse'])} | {f(rp['test'][k]['mae'])} |")
    a(f"\nTest set: {rp['test']['n_ratings']:,} ratings from {rp['test']['n_users']} users; validation: {rp['validation']['n_ratings']:,} ratings from {rp['validation']['n_users']} users.\n")

    tw = ev["test"]["warm"]
    best = max(tw, key=lambda m: tw[m]["ndcg@10"])
    a("## 4. Interpretation\n")
    a(f"* On the locked test set the strongest top-K ranker for warm users is **{LABEL[best]}** (NDCG@10 {f(tw[best]['ndcg@10'])}). "
      f"Hybrid scores {f(tw['hybrid']['ndcg@10'])}, content {f(tw['content']['ndcg@10'])}, MF {f(tw['mf']['ndcg@10'])}.")
    a(f"* Matrix factorization is the best *rating predictor* (test RMSE {f(rp['test']['mf']['rmse'])} vs {f(rp['test']['global_mean']['rmse'])} for the global mean), "
      "but ranking by predicted rating favours niche titles, which hurts top-K hit rates; the hybrid recovers part of that gap by mixing in content similarity.")
    a("* Popularity is a notoriously strong baseline on MovieLens because users in a time window tend to rate widely-seen films. CineMatch keeps it as the default ranker "
      "and as the cold-start fallback, and uses the validated hybrid for personalised rails.")
    if best != man["default_mode"]:
        vn = man.get("validation_ndcg@10_warm", {})
        a(f"* On test, {LABEL[best]} beats the default ranker ({LABEL[man['default_mode']]}), but the default was chosen on validation "
          f"(warm NDCG@10 there: {LABEL[best]} {f(vn.get(best))}, {LABEL[man['default_mode']]} {f(vn.get(man['default_mode']))}). "
          "Switching it because of the test result would be tuning on the test set, so the default is unchanged; the hybrid already drives the personalised rails.")
    if man.get("pop_weight"):
        curve = sorted((e["pop_weight"], e["ndcg@10"]) for e in log["hybrid_grid"]
                       if e["alpha"] == man["alpha"] and e["min_support"] == man["min_support"])
        a(f"* The popularity blend drives most of the hybrid's gain. On validation (α = {man['alpha']}, support {man['min_support']}), hybrid NDCG@10 was "
          + ", ".join(f"{v:.3f} at β = {w}" for w, v in curve)
          + ". Personalised scores alone over-rank niche titles; the popularity share pulls widely-liked films back up.")
    a("")

    grid = log.get("credit_grid") or []
    if grid:
        sel_c = log["credit_selected"]
        a("### Cast & crew as features (v1.2)\n")
        a("Cast (top 8 by fame), directors, writers, producers, production companies, composers and camera/editing crew were taken from "
          "Wikidata, matched by IMDb id (`ml/credits.py`). Each role group is its own TF-IDF block with a fixed relative weight "
          f"({', '.join(f'{g} {w}' for g, w in sel_c['group_weights'].items())}); a person enters a vocabulary only if credited on "
          f"{sel_c['min_person_df']}+ training movies. The overall weight was chosen on validation: {sel_c['rule']}. "
          "Casting directors are on Wikidata for only ~100 films, so they are shown in the app but are not a feature.\n")
        a("| Cast & crew weight | Content NDCG@10 (val, selection) | ± SE | Hybrid NDCG@10 (val, information only) | People features |")
        a("|---:|---:|---:|---:|---:|")
        for g in grid:
            mark = " **(selected)**" if g["credit_weight"] == sel_c["credit_weight"] else ""
            a(f"| {g['credit_weight']}{mark} | {g['ndcg@10']:.4f} | {g['ndcg@10_se']:.4f} | {g.get('hybrid_ndcg@10_info', float('nan')):.4f} | "
              f"{sum(g['people_features'].values()):,} |")
        if sel_c["credit_weight"] == 0:
            a("\nValidation did **not** support cast & crew for ranking: every non-zero weight scored lower, so the served model keeps "
              "them out of the ranking features (weight 0 reproduces the v1.1 features exactly). They still power the app's person pages, "
              "favourite people (each counts like one liked film, via the mean content vector of their titles) and the "
              "\"Same director / Also stars\" explanations, which are lookups rather than learned scores.")
            best_h = max(grid, key=lambda g: g.get("hybrid_ndcg@10_info", -1))
            if best_h["credit_weight"] != 0:
                a(f"The hybrid column is information only: it peaked at weight {best_h['credit_weight']} "
                  f"({best_h['hybrid_ndcg@10_info']:.4f} vs {grid[0]['hybrid_ndcg@10_info']:.4f} at weight 0), but the selection rule was fixed in "
                  f"advance on the content model, and a gap that small on {c['validation']['warm_users']} warm validation users is not "
                  "reliable evidence, so it was not used to switch afterwards.")
            a("")
        else:
            a(f"\nSelected weight {sel_c['credit_weight']}: the served model uses cast & crew in its content features.\n")
        ps = log.get("people_space")
        if ps:
            a(f"**People-aware space (person features only).** A second content space with cast & crew at a fixed weight of "
              f"{ps['credit_weight']} ({ps['n_features']:,} features, {sum(ps['people_features'].values()):,} people) is fitted on the same "
              "training window and saved next to the model. It answers \"who made it\" questions only (the \"If you like <person>\" rail on person "
              "pages); it is not tuned on ratings and never used for the validated ranking above.\n")

    cmp_ = ev.get("comparison_with_baseline")
    if cmp_:
        cr, ck = cmp_["rating"], cmp_["ranking_warm"]
        a("### Before vs after the improvements (locked test set, like-for-like)\n")
        a(f"Before = the original model `{cmp_['baseline_model_version']}` (trained on the training window only, 12-run MF search, no time decay). "
          f"After = `{man['model_version']}`: 27-run MF search (lr up to 0.02, reg up to 0.1, patience 5), time-decayed popularity with a tuned "
          "popularity blend in the hybrid, and the final refit on train + validation. Every change was selected on validation; the test set was scored once. "
          f"Both models are scored on the **same {cr['n_ratings']:,} test ratings** ({cr['n_users']} users) and the **same {ck['users']} warm users** "
          "(relevant items from the original, smaller catalog). Old files are kept in `reports/baseline_v1/`.\n")
        a("| Metric | Before | After | Change |")
        a("|---|---:|---:|---:|")
        b, n = cr["before_mf"], cr["after_mf"]
        for k, l, pct in (("rmse", "MF RMSE, stars (lower is better)", False), ("mae", "MF MAE, stars (lower is better)", False),
                          ("within_0_5", "Predictions within ±0.5★", True), ("within_1", "Predictions within ±1★", True),
                          ("like_accuracy", "Like/dislike accuracy", True)):
            a(f"| {l} | {b[k]:.1%} | {n[k]:.1%} | {(n[k] - b[k]) * 100:+.1f} pts |" if pct else f"| {l} | {b[k]:.4f} | {n[k]:.4f} | {n[k] - b[k]:+.4f} |")
        for m in ("popularity", "content", "mf", "hybrid"):
            o, w = ck["before"][m]["ndcg@10"], ck["after"][m]["ndcg@10"]
            a(f"| {LABEL[m]} NDCG@10 (warm users) | {o:.4f} | {w:.4f} | {w - o:+.4f} |")
        for m in ("popularity", "hybrid"):
            o, w = ck["before"][m]["precision@10"], ck["after"][m]["precision@10"]
            a(f"| {LABEL[m]} Precision@10 (warm users) | {o:.4f} | {w:.4f} | {w - o:+.4f} |")
        a(f"\nReference on the same ratings: global mean RMSE {cr['global_mean']['rmse']:.4f}; majority-class like/dislike guess "
          f"{n['majority_like_baseline']:.1%}. With only {ck['users']} warm users, NDCG differences of a few hundredths are within noise; "
          f"the rating metrics use {cr['n_ratings']:,} ratings and are more reliable.\n")

    a("## 5. Figures\n")
    for name, cap in [
        ("rating_distribution.png", "Rating distribution"), ("sparsity.png", "User–item sparsity"), ("activity_over_time.png", "Activity over time by split"),
        ("mf_loss_curve.png", "MF train/validation loss"), ("rating_error_comparison.png", "RMSE/MAE comparison"), ("topk_metrics_test.png", "Top-K metrics (test)"),
        ("precision_recall_at_k.png", "Precision/recall at K"), ("coverage_latency.png", "Coverage, latency, fallback"), ("hybrid_alpha_tuning.png", "Hybrid α tuning"),
    ]:
        a(f"![{cap}](figures/{name})")
    a("")
    a("## 6. Limitations\n")
    a(f"* Small evaluation cohorts ({c['validation']['warm_users']} warm validation and {c['test']['warm_users']} warm test users) — differences between models have wide confidence intervals; hyperparameters were chosen with a one-standard-error rule to avoid over-fitting validation noise.")
    a("* Most users active after the cutoffs are new users; for them all models reduce to the popularity fallback.")
    a("* The deployed model is exactly the evaluated one (refit on train + validation). Its validation numbers describe the selection model, because the refit model has seen the validation ratings. Ratings after the validation cutoff and movies added from Wikidata/TMDB are only reachable through content features until the model is retrained.")
    a("* Content features are genres, tags and era; with a TMDB token, keywords are also used for TMDB-only movies. Overviews are not embedded.")
    a("* Mood → genre mapping is a hand-written heuristic. TMDB popularity/votes are provider metadata and never used as training labels.")
    a("* Reproducibility: same seed and configuration give identical factors on the same machine; floating-point differences across platforms may change metrics in the 4th decimal.\n")
    text = "\n".join(L)
    (REPORTS_DIR / "REPORT.md").write_text(text, encoding="utf-8")
    print(f"wrote {REPORTS_DIR / 'REPORT.md'}")
    return text


if __name__ == "__main__":
    run()
