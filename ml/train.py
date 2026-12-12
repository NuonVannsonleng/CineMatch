"""Step 3 — train every model, tune on VALIDATION only, then refit and save artifacts.

Selection phase (models fitted on the TRAIN window only, scored on VALIDATION):
1. Matrix factorization: grid search factors x lr x reg with early stopping on
   validation RMSE; every epoch's train/validation loss is logged.
2. Popularity: choose the Bayesian prior strength m and the time-decay half-life
   on validation NDCG@10.
3. Content: TF-IDF vocabularies on training-catalog movies (training-period tags only).
4. Fold-in: choose the regularisation used to infer factors for new users.
5. Hybrid: tune alpha, the popularity blend weight and the support filter on
   validation NDCG@10 (one-standard-error rule).
6. Pick the strongest validated ranker as the default mode.
   The selection model is saved to artifacts/selection/ (validation metrics use it).

Final refit (option enabled by default): with every setting frozen, refit content,
popularity and MF on TRAIN + VALIDATION — MF for exactly the selected number of
epochs — and save it to artifacts/ (served by the app, scored on the test set).

The test split is never read here.

Run:  python -m ml.train   [--quick]   (--quick = small grid for smoke tests)
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ml.config import (ARTIFACTS_DIR, MODEL_VERSION, PROCESSED_DIR, RAW_DIR, HybridConfig, MFConfig, PipelineConfig,
                       PopularityConfig, ensure_dirs)
from ml.data import load_dataset
from ml.evaluate import evaluate_ranking, histories, relevant_sets
from ml.models import CREDIT_GROUP_WEIGHTS, ContentModel, MatrixFactorization, PopularityModel
from ml.recommend import PeopleSpace
from ml.recommend import Recommender

SELECTION_DIR = ARTIFACTS_DIR / "selection"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_credits() -> pd.DataFrame | None:
    """Cast & crew from ml/credits.py (static film metadata, so no time leakage). None if not fetched."""
    path = PROCESSED_DIR / "credits.csv"
    return pd.read_csv(path, dtype={"person_id": "string"}) if path.exists() else None


def fit_content(catalog: pd.DataFrame, tags: pd.DataFrame, item_ids: np.ndarray, cfg: PipelineConfig,
                credits: pd.DataFrame | None = None, credit_weight: float = 0.0):
    """Fit TF-IDF vocabularies on the given training catalog, then transform every movie."""
    docs_all = ContentModel.build_docs(catalog, tags, credits if credit_weight > 0 else None)
    in_train = np.isin(catalog["movieId"].to_numpy(), item_ids)
    c = cfg.content
    content = ContentModel.fit([d for d, keep in zip(docs_all, in_train) if keep], c.genre_weight, c.tag_weight,
                               c.year_weight, c.min_tag_df, c.like_threshold, credit_weight, c.min_person_df)
    return content, content.transform(docs_all)


def build_people_space(cfg: PipelineConfig | None = None, out_dir=ARTIFACTS_DIR) -> dict | None:
    """Fit the people-aware content space on the SERVED model's training window (train + validation
    when refit is on) and save it next to the model. Needs data/processed/credits.csv."""
    cfg = cfg or PipelineConfig()
    credits = load_credits()
    if credits is None:
        return None
    data = load_dataset()
    split = json.loads((PROCESSED_DIR / "preprocess_report.json").read_text())["split"]
    catalog = data.movies.sort_values("movieId").reset_index(drop=True)
    if cfg.refit.enabled:
        window = pd.concat([data.train, data.val], ignore_index=True)
        tags = data.tags[(data.tags["timestamp"] < float(split["val_cutoff_ts"]))]
    else:
        window, tags = data.train, data.tags[data.tags["train_eligible"]]
    items = np.sort(window["movieId"].unique())
    tags = tags[tags["movieId"].isin(items)]
    w = cfg.content.people_space_weight
    model, feats = fit_content(catalog, tags, items, cfg, credits, w)
    info = {"purpose": "person-driven features only (If you like <person>); not tuned on ratings",
            "credit_weight": w, "group_weights": CREDIT_GROUP_WEIGHTS, "min_person_df": cfg.content.min_person_df,
            "n_features": int(feats.shape[1]), "people_features": {g: len(v.vocabulary_) for g, v in model.credit_groups.items()}}
    PeopleSpace(model, feats, catalog["movieId"].to_numpy()).save(out_dir, info)
    log(f"people-aware space: {feats.shape[1]} features ({sum(info['people_features'].values()):,} people), saved to {out_dir}")
    return info


def train(cfg: PipelineConfig | None = None, quick: bool = False) -> dict:
    cfg = cfg or PipelineConfig()
    if quick:
        cfg.mf = MFConfig(factors_grid=(16,), lr_grid=(0.01,), reg_grid=(0.05,), max_epochs=5, foldin_lambda_grid=(1.0, 5.0))
        cfg.popularity = PopularityConfig(quantile_grid=(0.9, 0.999), half_life_grid_days=(None, 365.0))
        cfg.hybrid = HybridConfig(alpha_grid=(0.5,), min_support_grid=(1, 10), pop_weight_grid=(0.0, 0.25))
    ensure_dirs()
    t_start = time.perf_counter()
    data = load_dataset()
    train, val = data.train, data.val
    split = json.loads((PROCESSED_DIR / "preprocess_report.json").read_text())["split"]
    train_end, val_end = float(split["train_cutoff_ts"]), float(split["val_cutoff_ts"])
    log(f"train={len(train):,} ratings, users={len(data.user_ids)}, training catalog={len(data.item_ids)} movies")

    # ------------------------------------------------------------ content features (train window)
    catalog = data.movies.sort_values("movieId").reset_index(drop=True)
    catalog_ids = catalog["movieId"].to_numpy()
    train_tags = data.tags[data.tags["train_eligible"] & data.tags["movieId"].isin(data.item_ids)]
    content, features = fit_content(catalog, train_tags, data.item_ids, cfg)
    log(f"content features: {features.shape[0]} movies x {features.shape[1]} TF-IDF features "
        f"(genres={len(content.genre_vec.vocabulary_)}, tags={len(content.tag_vec.vocabulary_)}, years={len(content.year_vec.vocabulary_)})")

    # ------------------------------------------------------------ MF grid search
    u = train["userId"].map(data.user_index).to_numpy()
    i = train["movieId"].map(data.item_index).to_numpy()
    r = train["rating"].to_numpy(dtype=float)
    v = val[val["userId"].isin(data.user_index) & val["movieId"].isin(data.item_index)]
    val_triplet = (v["userId"].map(data.user_index).to_numpy(), v["movieId"].map(data.item_index).to_numpy(), v["rating"].to_numpy(dtype=float))
    log(f"validation ratings usable for RMSE (known user & item): {len(v):,}")

    runs, best = {}, None
    grid = list(itertools.product(cfg.mf.factors_grid, cfg.mf.lr_grid, cfg.mf.reg_grid))
    for n_run, (k, lr, reg) in enumerate(grid, 1):
        run_id = f"k{k}_lr{lr}_reg{reg}"
        mf = MatrixFactorization(k, lr, reg, cfg.mf.max_epochs, cfg.mf.patience, cfg.mf.init_std, cfg.seed)
        t0 = time.perf_counter()
        mf.fit(len(data.user_ids), len(data.item_ids), u, i, r, val=val_triplet)
        best_val = min(h["val_rmse"] for h in mf.history)
        runs[run_id] = {"run_id": run_id, "n_factors": k, "lr": lr, "reg": reg, "best_epoch": mf.best_epoch,
                        "best_val_rmse": best_val, "epochs_run": len(mf.history), "seconds": time.perf_counter() - t0,
                        "history": mf.history}
        log(f"MF {n_run}/{len(grid)} {run_id}: best val RMSE {best_val:.4f} at epoch {mf.best_epoch} ({len(mf.history)} epochs)")
        if best is None or best_val < best[0] - 1e-9:
            best = (best_val, run_id, mf)
    _, best_id, mf = best
    log(f"selected MF {best_id} (val RMSE {best[0]:.4f}, best epoch {mf.best_epoch})")

    # ------------------------------------------------------------ popularity (prior m x half-life)
    def make_rec(pop, alpha=0.5, lam=1.0, default="hybrid", pop_weight=0.0, min_support=1):
        return Recommender(content, features, catalog_ids, mf, pop, alpha, lam, min_support=min_support,
                           pop_weight=pop_weight, default_mode=default)

    probe = make_rec(PopularityModel.fit(train, data.item_ids, 0.5))
    hist_val = histories(probe, train)
    rel_val = relevant_sets(probe, val, hist_val)
    warm_val = {uid: s for uid, s in rel_val.items() if uid in hist_val}
    log(f"validation ranking users: {len(rel_val)} eligible ({len(warm_val)} warm, {len(rel_val) - len(warm_val)} cold)")
    pop_grid, pop_best = [], None
    for hl in cfg.popularity.half_life_grid_days:
        for q in cfg.popularity.quantile_grid:
            pop = PopularityModel.fit(train, data.item_ids, q, half_life_days=hl, ref_ts=train_end)
            res = evaluate_ranking(make_rec(pop), hist_val, rel_val, modes=("popularity",), ks=(10,))
            score = res["summary"]["all"]["popularity"]["ndcg@10"]
            pop_grid.append({"quantile": q, "half_life_days": hl, "min_votes": pop.min_votes, "ndcg@10": score})
            log(f"popularity m=q{q} ({pop.min_votes:.1f}) half-life={hl or 'none'}: val NDCG@10={score:.4f}")
            # ties: prefer no decay, then longer half-life, then the stronger prior
            key = (round(score, 10), hl is None, hl or 0.0, q)
            if pop_best is None or key > pop_best[0]:
                pop_best = (key, q, hl, pop)
    _, best_q, best_hl, pop = pop_best
    log(f"selected popularity: m quantile {best_q}, half-life {best_hl or 'none'} days")

    # ------------------------------------------------------------ cast & crew weight (content model)
    credits = load_credits()
    credit_grid, best_cw = [], 0.0
    if credits is not None:
        log(f"cast & crew: {len(credits):,} credits for {credits['movieId'].nunique():,} movies "
            f"({credits['person_id'].nunique():,} people)")
        best_key = None
        for cw in cfg.content.credit_weight_grid:
            c_cw, f_cw = fit_content(catalog, train_tags, data.item_ids, cfg, credits, cw)
            rec_cw = Recommender(c_cw, f_cw, catalog_ids, mf, pop, 0.5, 1.0, default_mode="content")
            res = evaluate_ranking(rec_cw, hist_val, warm_val, modes=("content",), ks=(10,))
            s = res["summary"]["warm"]["content"]
            per_user = res["per_user"]["ndcg@10"].to_numpy()
            se = float(per_user.std(ddof=1) / np.sqrt(len(per_user))) if len(per_user) > 1 else 0.0
            vocab = {g: len(v.vocabulary_) for g, v in c_cw.credit_groups.items()}
            # for information only (not the selection rule): the hybrid with v1.1's mix and trained factors
            rec_h = Recommender(c_cw, f_cw, catalog_ids, mf, pop, 0.5, 1.0, pop_weight=0.5, default_mode="hybrid")
            uidx_ = data.user_index
            hyb = evaluate_ranking(rec_h, hist_val, warm_val, modes=("hybrid",), ks=(10,),
                                   factor_fn=lambda uid: (float(mf.bu[uidx_[uid]]), mf.P[uidx_[uid]]) if uid in uidx_ else None)
            h = hyb["summary"]["warm"]["hybrid"]["ndcg@10"]
            credit_grid.append({"credit_weight": cw, "ndcg@10": s["ndcg@10"], "ndcg@10_se": se,
                                "precision@10": s["precision@10"], "hybrid_ndcg@10_info": h,
                                "n_features": int(f_cw.shape[1]), "people_features": vocab})
            log(f"content credit_weight={cw}: val NDCG@10={s['ndcg@10']:.4f} (hybrid, info only: {h:.4f}; "
                f"features={f_cw.shape[1]}, people={sum(vocab.values())})")
            key = (round(s["ndcg@10"], 10), -cw)  # ties: prefer the smaller weight (simpler)
            if best_key is None or key > best_key:
                best_key, best_cw = key, cw
        log(f"selected cast & crew weight = {best_cw}")
        if best_cw > 0:
            content, features = fit_content(catalog, train_tags, data.item_ids, cfg, credits, best_cw)
            log(f"content features with cast & crew: {features.shape[1]} "
                f"({', '.join(f'{g}={len(v.vocabulary_)}' for g, v in content.credit_groups.items())})")
    else:
        log("cast & crew: data/processed/credits.csv not found (run python -m ml.credits) — skipped")

    # ------------------------------------------------------------ fold-in lambda
    # Re-infer factors for warm validation users from their TRAIN ratings and check
    # validation RMSE: this measures exactly what fold-in will do for app users.
    uidx = data.user_index
    lam_scores = {}
    for lam in cfg.mf.foldin_lambda_grid:
        rec = make_rec(pop, lam=lam)
        rec.min_cf_ratings = 1
        preds, ys = [], []
        for uid, g in v.groupby("userId"):
            uf = rec.user_factors(*hist_val[int(uid)])
            cols = g["movieId"].map(data.item_index).to_numpy()
            preds.append(np.clip(mf.item_scores(uf[0], uf[1], cols), 0.5, 5))
            ys.append(g["rating"].to_numpy())
        lam_scores[lam] = float(np.sqrt(np.mean((np.concatenate(preds) - np.concatenate(ys)) ** 2)))
        log(f"fold-in lambda={lam}: val RMSE {lam_scores[lam]:.4f}")
    best_lam = min(lam_scores, key=lam_scores.get)

    # ------------------------------------------------------------ hybrid alpha x popularity blend x support filter
    trained_factor = lambda uid: (float(mf.bu[uidx[uid]]), mf.P[uidx[uid]]) if uid in uidx else None
    grid_results = []
    for min_support in cfg.hybrid.min_support_grid:
        for pop_weight in cfg.hybrid.pop_weight_grid:
            for alpha in cfg.hybrid.alpha_grid:
                rec = make_rec(pop, alpha, best_lam, pop_weight=pop_weight, min_support=min_support)
                res = evaluate_ranking(rec, hist_val, warm_val, modes=("hybrid",), ks=(5, 10), factor_fn=trained_factor)
                s = res["summary"]["warm"]["hybrid"]
                per_user = res["per_user"]["ndcg@10"].to_numpy()
                grid_results.append({"alpha": alpha, "pop_weight": pop_weight, "min_support": min_support, "ndcg@10": s["ndcg@10"],
                                     "ndcg@10_se": float(per_user.std(ddof=1) / np.sqrt(len(per_user))) if len(per_user) > 1 else 0.0,
                                     "precision@10": s["precision@10"], "recall@10": s["recall@10"]})
                log(f"hybrid alpha={alpha} pop_weight={pop_weight} min_support={min_support}: val NDCG@10={s['ndcg@10']:.4f}")
    # One-standard-error rule (Hastie et al.): the validation cohort is small, so every setting
    # whose NDCG@10 is within 1 SE of the best counts as statistically tied. Among those, prefer
    # the most balanced alpha (uses both signals), then the weakest support filter, then the
    # smallest popularity blend (the simplest model).
    top = max(grid_results, key=lambda a: a["ndcg@10"])
    threshold = top["ndcg@10"] - top["ndcg@10_se"]
    tied = [e for e in grid_results if e["ndcg@10"] >= threshold]
    best_entry = min(tied, key=lambda a: (abs(a["alpha"] - 0.5), a["min_support"], a["pop_weight"], a["alpha"]))
    best_alpha, best_support, best_pw = best_entry["alpha"], best_entry["min_support"], best_entry["pop_weight"]
    log(f"best mean NDCG@10={top['ndcg@10']:.4f} (alpha={top['alpha']}, pop_weight={top['pop_weight']}, support={top['min_support']}, "
        f"SE={top['ndcg@10_se']:.4f}); {len(tied)} settings within 1 SE")
    alpha_curve = [e for e in grid_results if e["min_support"] == best_support and e["pop_weight"] == best_pw]
    log(f"selected alpha={best_alpha}, pop_weight={best_pw}, min_support={best_support}")

    # ------------------------------------------------------------ select default ranker
    rec = make_rec(pop, best_alpha, best_lam, pop_weight=best_pw, min_support=best_support)
    res = evaluate_ranking(rec, hist_val, warm_val, ks=(10,), factor_fn=trained_factor)
    val_ndcg = {m: s["ndcg@10"] for m, s in res["summary"]["warm"].items()}
    default_mode = max(val_ndcg, key=lambda m: (val_ndcg[m], m == "hybrid"))
    personalised = {m: x for m, x in val_ndcg.items() if m != "popularity"}
    default_personalised = max(personalised, key=lambda m: (personalised[m], m == "hybrid"))
    rec.default_mode = default_mode
    log(f"validation NDCG@10 (warm): {json.dumps({k: round(x, 4) for k, x in val_ndcg.items()})} -> default mode = {default_mode}, "
        f"default personalized mode = {default_personalised}")

    dataset_manifest = json.loads((RAW_DIR / "dataset_manifest.json").read_text())
    sha = dataset_manifest["sha256"]
    common = {
        "model_version": f"{MODEL_VERSION}+{sha[:8]}.s{cfg.seed}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"name": dataset_manifest["dataset"], "sha256": sha, "row_counts": dataset_manifest["row_counts"]},
        "config": cfg.to_dict(),
        "quick_mode": quick,
        "catalog_movies": int(len(catalog_ids)),
        "mf": {k: runs[best_id][k] for k in ("n_factors", "lr", "reg", "best_epoch", "best_val_rmse")},
        "validation_ndcg@10_warm": val_ndcg,
        "default_personalized_mode": default_personalised,
        "hybrid_selection": {"alpha": best_alpha, "pop_weight": best_pw, "min_support": best_support,
                             "rule": "one-standard-error rule on validation NDCG@10 (warm users); prefer alpha nearest 0.5, "
                                     "then smallest min_support, then smallest popularity blend",
                             "best_mean_setting": top, "within_one_se": len(tied)},
        "selection_rule": "default mode = highest validation NDCG@10 on warm users (ties prefer hybrid); "
                          "default personalized mode = best of content/mf/hybrid on the same metric; test set unused",
    }
    selection_manifest = {
        **common, "stage": "selection (fitted on the training window; used for validation metrics)",
        "training_window": {"ratings": int(len(train)), "end_utc": split["train_cutoff_utc"]},
        "training_catalog_movies": int(len(data.item_ids)), "training_users": int(len(data.user_ids)),
        "content": {"n_features": int(features.shape[1]), "credit_weight": best_cw},
        "popularity": {"min_votes_quantile": best_q, "half_life_days": best_hl, "min_votes": pop.min_votes, "global_mean": pop.global_mean},
    }
    rec.save(SELECTION_DIR, selection_manifest)
    log(f"saved selection model to {SELECTION_DIR}")

    # ------------------------------------------------------------ final refit on train + validation
    final_info = None
    if cfg.refit.enabled:
        t_refit = time.perf_counter()
        full = pd.concat([train, val], ignore_index=True)
        f_users, f_items = np.sort(full["userId"].unique()), np.sort(full["movieId"].unique())
        f_uidx = {int(x): j for j, x in enumerate(f_users)}
        f_iidx = {int(x): j for j, x in enumerate(f_items)}
        f_tags = data.tags[(data.tags["timestamp"] < val_end) & data.tags["movieId"].isin(f_items)]
        content_f, features_f = fit_content(catalog, f_tags, f_items, cfg, credits, best_cw)
        epochs = int(runs[best_id]["best_epoch"])
        mf_f = MatrixFactorization(int(runs[best_id]["n_factors"]), float(runs[best_id]["lr"]), float(runs[best_id]["reg"]),
                                   epochs, cfg.mf.patience, cfg.mf.init_std, cfg.seed)
        mf_f.fit(len(f_users), len(f_items), full["userId"].map(f_uidx).to_numpy(), full["movieId"].map(f_iidx).to_numpy(),
                 full["rating"].to_numpy(dtype=float))
        for h in mf_f.history:
            log(f"refit epoch {h['epoch']:2d}/{epochs}: train RMSE {h['train_rmse']:.4f}")
        pop_f = PopularityModel.fit(full, f_items, best_q, half_life_days=best_hl, ref_ts=val_end)
        final = Recommender(content_f, features_f, catalog_ids, mf_f, pop_f, best_alpha, best_lam, min_support=best_support,
                            pop_weight=best_pw, default_mode=default_mode)
        final_info = {"window": "train + validation", "end_utc": split["val_cutoff_utc"], "ratings": int(len(full)),
                      "users": int(len(f_users)), "items": int(len(f_items)), "epochs": epochs,
                      "content_features": int(features_f.shape[1]), "history": mf_f.history,
                      "seconds": time.perf_counter() - t_refit}
        final_manifest = {
            **common, "stage": "final (refit on train + validation with every setting frozen; served and tested)",
            "training_window": {"ratings": int(len(full)), "end_utc": split["val_cutoff_utc"]},
            "training_catalog_movies": int(len(f_items)), "training_users": int(len(f_users)),
            "content": {"n_features": int(features_f.shape[1]), "genre_vocab": sorted(content_f.genre_vec.vocabulary_),
                        "credit_weight": best_cw,
                        "people_features": {g: len(v.vocabulary_) for g, v in content_f.credit_groups.items()}},
            "popularity": {"min_votes_quantile": best_q, "half_life_days": best_hl, "min_votes": pop_f.min_votes, "global_mean": pop_f.global_mean},
            "refit": {k: final_info[k] for k in ("window", "end_utc", "ratings", "users", "items", "epochs")},
            "training_seconds": time.perf_counter() - t_start,
        }
        final.save(ARTIFACTS_DIR, final_manifest)
        final_user_ids = f_users
        manifest = final_manifest
        log(f"refit on {len(full):,} ratings ({len(f_users)} users, {len(f_items)} movies) for {epochs} epochs")
    else:
        manifest = {**selection_manifest, "training_seconds": time.perf_counter() - t_start}
        rec.save(ARTIFACTS_DIR, manifest)
        final_user_ids = data.user_ids

    training_log = {
        "selected": runs[best_id],
        "runs": runs,
        "foldin_lambda_val_rmse": {str(k): x for k, x in lam_scores.items()},
        "popularity_grid": pop_grid,
        "popularity_selected": {"quantile": best_q, "half_life_days": best_hl},
        "credit_grid": credit_grid,
        "credit_selected": {"credit_weight": best_cw, "group_weights": CREDIT_GROUP_WEIGHTS,
                            "min_person_df": cfg.content.min_person_df,
                            "rule": "highest validation NDCG@10 of the content model (warm users); ties prefer the smaller weight"},
        "alpha_curve": alpha_curve,
        "hybrid_grid": grid_results,
        "final_refit": final_info,
        "mf_user_ids": final_user_ids.tolist(),  # users with trained factors in the SERVED model
        "selection_mf_user_ids": data.user_ids.tolist(),  # users with trained factors in the selection model
    }
    training_log["people_space"] = build_people_space(cfg)
    (ARTIFACTS_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2, default=float))
    log(f"saved artifacts to {ARTIFACTS_DIR} — model {manifest['model_version']} in {time.perf_counter() - t_start:.0f}s")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny grid for smoke tests")
    ap.add_argument("--people-space-only", action="store_true", help="only (re)build the people-aware space for the saved model")
    args = ap.parse_args()
    if args.people_space_only:
        info = build_people_space()
        tl_path = ARTIFACTS_DIR / "training_log.json"
        tl = json.loads(tl_path.read_text())
        tl["people_space"] = info
        tl_path.write_text(json.dumps(tl, indent=2, default=float))
    else:
        train(quick=args.quick)
