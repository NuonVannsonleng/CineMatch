"""Step 4 — evaluate all recommenders on the LOCKED test set and export charts/report.

Protocol (identical for every model):
* Candidates: training-catalog movies the user has not rated before evaluation.
* Relevant: held-out ratings >= 4 on training-catalog movies.
* Validation is scored with the SELECTION model (fitted on the train window only)
  and TRAIN history. Test is scored with the SERVED model (refit on train +
  validation with every setting frozen) and TRAIN + VALIDATION history; users the
  served model was trained on use their trained factors, everyone else is folded
  in with locked parameters. Test ratings are never used to fit or to build a profile.
* Metrics are macro-averaged over eligible users, reported per cohort
  (warm = has history, cold = no history).

Run:  python -m ml.evaluate      (after python -m ml.train)
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.config import ARTIFACTS_DIR, FIGURES_DIR, METRICS_DIR, RELEVANT_THRESHOLD, REPORTS_DIR, PipelineConfig, ensure_dirs
from ml.metrics import mae, ndcg_at_k, precision_at_k, recall_at_k, rmse
from ml.recommend import MODES, Recommender

MODEL_LABELS = {"popularity": "Popularity", "content": "Content-based", "mf": "Matrix factorization", "hybrid": "Hybrid"}
COLORS = {"popularity": "#9CA3AF", "content": "#087E83", "mf": "#101827", "hybrid": "#E44756"}


# ---------------------------------------------------------------------- helpers


def histories(rec: Recommender, df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for uid, g in df.groupby("userId"):
        out[int(uid)] = (rec.rows_for(g["movieId"].to_numpy()), g["rating"].to_numpy(dtype=float))
    return out


def relevant_sets(rec: Recommender, heldout: pd.DataFrame, hist: dict) -> dict[int, set]:
    train_set = set(rec.catalog_ids[rec.train_rows].tolist())
    rel = heldout[(heldout["rating"] >= RELEVANT_THRESHOLD) & heldout["movieId"].isin(train_set)]
    out = {}
    for uid, g in rel.groupby("userId"):
        seen = set(rec.catalog_ids[hist[int(uid)][0][hist[int(uid)][0] >= 0]].tolist()) if int(uid) in hist else set()
        items = set(g["movieId"].astype(int)) - seen
        if items:
            out[int(uid)] = items
    return out


def evaluate_ranking(
    rec: Recommender,
    hist: dict,
    relevant: dict,
    modes=MODES,
    ks=(1, 3, 5, 10, 20),
    factor_fn=None,
) -> dict:
    """Return {"per_user": DataFrame, "summary": {cohort: {mode: metrics}}}."""
    kmax = max(ks)
    rows = []
    recommended: dict[str, dict[str, set]] = {m: {"warm": set(), "cold": set(), "all": set()} for m in modes}
    empty = (np.array([], dtype=int), np.array([], dtype=float))
    for uid in sorted(relevant):
        h_rows, h_r = hist.get(uid, empty)
        cohort = "warm" if len(h_rows) > 0 else "cold"
        uf = factor_fn(uid) if factor_fn else None
        for mode in modes:
            res = rec.rank(h_rows, h_r, mode=mode, k=kmax, user_factors=uf if mode in ("mf", "hybrid") else None)
            recs = rec.catalog_ids[res.rows].tolist()
            row = {"userId": uid, "cohort": cohort, "mode": mode, "fallback": res.fallback, "mode_used": res.mode_used,
                   "latency_ms": res.latency_ms, "n_relevant": len(relevant[uid]), "n_history": len(h_rows)}
            for k in ks:
                row[f"precision@{k}"] = precision_at_k(recs, relevant[uid], k)
                row[f"recall@{k}"] = recall_at_k(recs, relevant[uid], k)
                row[f"ndcg@{k}"] = ndcg_at_k(recs, relevant[uid], k)
            rows.append(row)
            top10 = set(recs[:10])
            recommended[mode][cohort] |= top10
            recommended[mode]["all"] |= top10
    per_user = pd.DataFrame(rows)
    n_train = len(rec.train_rows)
    summary: dict = {}
    for cohort in ("warm", "cold", "all"):
        part = per_user if cohort == "all" else per_user[per_user["cohort"] == cohort]
        summary[cohort] = {}
        for mode in modes:
            pm = part[part["mode"] == mode]
            if pm.empty:
                continue
            metrics = {c: float(pm[c].mean()) for c in pm.columns if "@" in c}
            metrics.update(
                users=int(len(pm)),
                catalog_coverage_at_10=len(recommended[mode][cohort]) / n_train,
                fallback_rate=float(pm["fallback"].mean()),
                latency_ms_mean=float(pm["latency_ms"].mean()),
                latency_ms_p95=float(pm["latency_ms"].quantile(0.95)),
            )
            summary[cohort][mode] = metrics
    return {"per_user": per_user, "summary": summary}


def rating_errors(rec: Recommender, hist: dict, heldout: pd.DataFrame, factor_fn=None, return_predictions: bool = False) -> dict:
    """RMSE/MAE on held-out ratings for KNOWN users (have history) and KNOWN items (training catalog).

    Compared: global mean, Bayesian item mean (popularity model), and matrix factorization.
    The content model ranks by similarity, not by rating, so it has no RMSE.
    """
    h = heldout[heldout["userId"].isin(list(hist.keys()))]
    rows = rec.rows_for(h["movieId"].to_numpy())
    known_item = rows >= 0
    known_item[known_item] = rec.mf_col[rows[known_item]] >= 0
    h, rows = h[known_item], rows[known_item]
    preds_mf, keep = [], []
    for (uid, r_row) in zip(h["userId"].to_numpy(), rows):
        uf = factor_fn(int(uid)) if factor_fn else None
        if uf is None:
            uf = rec.user_factors(*hist[int(uid)])
        if uf is None:
            keep.append(False)
            preds_mf.append(np.nan)
            continue
        keep.append(True)
        preds_mf.append(float(np.clip(rec.mf.item_scores(uf[0], uf[1], np.array([rec.mf_col[r_row]]))[0], 0.5, 5.0)))
    keep = np.array(keep, dtype=bool)
    y = h["rating"].to_numpy()[keep]
    rows = rows[keep]
    p_mf = np.array(preds_mf)[keep]
    p_pop = rec.pop_rating[rows]  # undecayed Bayesian item mean
    p_glob = np.full(len(y), rec.pop.global_mean)
    out = {
        "n_ratings": int(len(y)),
        "n_users": int(len(np.unique(h["userId"].to_numpy()[keep]))),
        "global_mean": {"rmse": rmse(p_glob, y), "mae": mae(p_glob, y)},
        "popularity_bayesian_mean": {"rmse": rmse(p_pop, y), "mae": mae(p_pop, y)},
        "mf": {"rmse": rmse(p_mf, y), "mae": mae(p_mf, y)},
    }
    if return_predictions:  # per-rating arrays, e.g. for tolerance-based accuracy in the notebooks
        out["predictions"] = pd.DataFrame({
            "userId": h["userId"].to_numpy()[keep], "movieId": h["movieId"].to_numpy()[keep], "actual": y,
            "global_mean": p_glob, "popularity_bayesian_mean": p_pop, "mf": p_mf,
        })
    return out


def accuracy_metrics(pred: np.ndarray, actual: np.ndarray) -> dict:
    """Plain-language accuracy for star predictions. Thresholds fixed in advance:
    within 0.5 / 1 star, and like/dislike (liked = rating >= 4; predicted liked if the
    prediction rounds to the nearest half star >= 4)."""
    pred, actual = np.asarray(pred, dtype=float), np.asarray(actual, dtype=float)
    err = np.abs(pred - actual)
    liked = actual >= RELEVANT_THRESHOLD
    return {"rmse": rmse(pred, actual), "mae": mae(pred, actual), "within_0_5": float((err <= 0.5).mean()),
            "within_1": float((err <= 1.0).mean()),
            "like_accuracy": float(((np.round(pred * 2) / 2 >= RELEVANT_THRESHOLD) == liked).mean()),
            "majority_like_baseline": float(max(liked.mean(), 1 - liked.mean())), "n": int(len(actual))}


def compare_with_baseline(rec: Recommender, hist_test: dict, data, test_factor, ks, baseline: str = "baseline_v1") -> dict | None:
    """Score an earlier model (reports/<baseline>/artifacts) and the current one on the SAME
    test ratings and the SAME users, so before/after numbers are like-for-like.

    Ratings: only test ratings both models can predict. Ranking: warm test users and relevant
    items from the baseline's (smaller) training catalog; each model ranks its own candidates,
    so a hit on a movie only the new model knows is not counted (conservative for the new model).
    """
    base_dir = REPORTS_DIR / baseline / "artifacts"
    if not (base_dir / "manifest.json").exists():
        return None
    old = Recommender.load(base_dir)
    hist_old = histories(old, pd.concat([data.train, data.val]))
    rel_old = relevant_sets(old, data.test, hist_old)
    warm = {u: s for u, s in rel_old.items() if u in hist_old}
    rank_old = evaluate_ranking(old, hist_old, warm, ks=ks)["summary"]["warm"]
    rank_new = evaluate_ranking(rec, hist_test, warm, ks=ks, factor_fn=test_factor)["summary"]["warm"]
    p_old = rating_errors(old, hist_old, data.test, return_predictions=True)["predictions"]
    p_new = rating_errors(rec, hist_test, data.test, factor_fn=test_factor, return_predictions=True)["predictions"]
    both = p_old.merge(p_new, on=["userId", "movieId", "actual"], suffixes=("_old", "_new"))
    y = both["actual"].to_numpy()
    return {
        "baseline_model_version": old.version,
        "rating": {
            "n_ratings": int(len(both)), "n_users": int(both["userId"].nunique()),
            "global_mean": accuracy_metrics(both["global_mean_new"].to_numpy(), y),
            "before_mf": accuracy_metrics(both["mf_old"].to_numpy(), y),
            "after_mf": accuracy_metrics(both["mf_new"].to_numpy(), y),
            "before_bayesian_item_mean": accuracy_metrics(both["popularity_bayesian_mean_old"].to_numpy(), y),
            "after_bayesian_item_mean": accuracy_metrics(both["popularity_bayesian_mean_new"].to_numpy(), y),
        },
        "ranking_warm": {"users": len(warm), "before": rank_old, "after": rank_new},
    }


# ---------------------------------------------------------------------- charts


def _bar_group(ax, summary: dict, metrics: list[str], title: str):
    modes = [m for m in MODES if m in summary]
    x = np.arange(len(metrics))
    w = 0.8 / max(len(modes), 1)
    for j, mode in enumerate(modes):
        vals = [summary[mode][m] for m in metrics]
        bars = ax.bar(x + (j - (len(modes) - 1) / 2) * w, vals, w, label=MODEL_LABELS[mode], color=COLORS[mode])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, [m.replace("precision", "P").replace("recall", "R").replace("ndcg", "NDCG") for m in metrics])
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.set_ylim(0, max(0.05, ax.get_ylim()[1] * 1.2))


def make_charts(test_summary: dict, val_summary: dict, rating_test: dict, training_log: dict, alpha_curve: list) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E2E8F0"})

    # 1. training / validation loss curve (selected configuration) + all grid runs
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    best = training_log["selected"]
    hist = pd.DataFrame(training_log["runs"][best["run_id"]]["history"])
    axes[0].plot(hist["epoch"], hist["train_rmse"], color="#101827", marker="o", ms=3, label="train RMSE")
    axes[0].plot(hist["epoch"], hist["val_rmse"], color="#E44756", marker="o", ms=3, label="validation RMSE")
    axes[0].axvline(best["best_epoch"], ls="--", color="#087E83", label=f"best epoch = {best['best_epoch']}")
    axes[0].set(title=f"Selected MF: k={best['n_factors']}, lr={best['lr']}, reg={best['reg']}", xlabel="Epoch", ylabel="RMSE")
    axes[0].legend(fontsize=8)
    for run in training_log["runs"].values():
        h = pd.DataFrame(run["history"])
        axes[1].plot(h["epoch"], h["val_rmse"], lw=1, alpha=0.8, label=f"k={run['n_factors']} lr={run['lr']} reg={run['reg']}")
    axes[1].set(title="Validation RMSE for every grid configuration", xlabel="Epoch", ylabel="Validation RMSE")
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mf_loss_curve.png", dpi=140)
    plt.close(fig)

    # 2. RMSE / MAE comparison (test)
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["global_mean", "popularity_bayesian_mean", "mf"]
    labels = ["Global mean", "Bayesian item mean\n(popularity)", "Matrix factorization"]
    x = np.arange(len(names))
    r = [rating_test[n]["rmse"] for n in names]
    a = [rating_test[n]["mae"] for n in names]
    b1 = ax.bar(x - 0.2, r, 0.4, label="RMSE", color="#E44756")
    b2 = ax.bar(x + 0.2, a, 0.4, label="MAE", color="#087E83")
    for b, v in list(zip(b1, r)) + list(zip(b2, a)):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set(title=f"Test rating error (known users/items, n={rating_test['n_ratings']:,} ratings)", ylabel="Error (stars)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rating_error_comparison.png", dpi=140)
    plt.close(fig)

    # 3. grouped top-K metric bars (test, warm users)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    warm = test_summary["warm"]
    n_users = next(iter(warm.values()))["users"]
    _bar_group(ax, warm, ["precision@5", "precision@10", "recall@5", "recall@10", "ndcg@10"], f"Test top-K metrics — warm users (n={n_users})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "topk_metrics_test.png", dpi=140)
    plt.close(fig)

    # 4. precision / recall at different K
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ks = sorted(int(c.split("@")[1]) for c in warm["popularity"] if c.startswith("precision@"))
    for mode in MODES:
        if mode in warm:
            axes[0].plot(ks, [warm[mode][f"precision@{k}"] for k in ks], marker="o", label=MODEL_LABELS[mode], color=COLORS[mode])
            axes[1].plot(ks, [warm[mode][f"recall@{k}"] for k in ks], marker="o", label=MODEL_LABELS[mode], color=COLORS[mode])
    axes[0].set(title="Precision@K (test, warm users)", xlabel="K", ylabel="Precision")
    axes[1].set(title="Recall@K (test, warm users)", xlabel="K", ylabel="Recall")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall_at_k.png", dpi=140)
    plt.close(fig)

    # 5. coverage / latency summary
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    allu = test_summary["all"]
    modes = [m for m in MODES if m in allu]
    for ax, key, title, fmt in (
        (axes[0], "catalog_coverage_at_10", "Catalog coverage of top-10 lists", "{:.1%}"),
        (axes[1], "latency_ms_mean", "Mean latency per user (ms)", "{:.1f}"),
        (axes[2], "fallback_rate", "Fallback frequency (all test users)", "{:.0%}"),
    ):
        vals = [allu[m][key] for m in modes]
        bars = ax.bar([MODEL_LABELS[m] for m in modes], vals, color=[COLORS[m] for m in modes])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "coverage_latency.png", dpi=140)
    plt.close(fig)

    # 6. alpha tuning curve (validation)
    if alpha_curve:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot([a["alpha"] for a in alpha_curve], [a["ndcg@10"] for a in alpha_curve], marker="o", color="#E44756")
        ax.set(title=f"Hybrid α tuning on validation (warm users, min support={alpha_curve[0].get('min_support', 1)}, popularity blend={alpha_curve[0].get('pop_weight', 0)})",
               xlabel="α  (0 = pure MF, 1 = pure content)", ylabel="NDCG@10")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "hybrid_alpha_tuning.png", dpi=140)
        plt.close(fig)

    # 7. validation vs test NDCG@10 comparison
    fig, ax = plt.subplots(figsize=(7, 3.8))
    modes = [m for m in MODES if m in val_summary["warm"]]
    x = np.arange(len(modes))
    v = [val_summary["warm"][m]["ndcg@10"] for m in modes]
    t = [test_summary["warm"][m]["ndcg@10"] for m in modes]
    ax.bar(x - 0.2, v, 0.4, label="validation", color="#087E83")
    ax.bar(x + 0.2, t, 0.4, label="test", color="#E44756")
    ax.set_xticks(x, [MODEL_LABELS[m] for m in modes])
    ax.set(title="NDCG@10 on warm users: validation vs test", ylabel="NDCG@10")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ndcg_val_vs_test.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------- main


def run() -> dict:
    ensure_dirs()
    cfg = PipelineConfig()
    from ml.data import load_dataset  # local import keeps module import light for the API

    rec = Recommender.load(ARTIFACTS_DIR)
    selection_dir = ARTIFACTS_DIR / "selection"
    sel = Recommender.load(selection_dir) if (selection_dir / "manifest.json").exists() else rec
    data = load_dataset()
    training_log = json.loads((ARTIFACTS_DIR / "training_log.json").read_text())
    refit = bool(training_log.get("final_refit"))
    ks = cfg.eval.ks

    def factor_fn_for(model: Recommender, user_ids):
        idx = {int(x): j for j, x in enumerate(user_ids)}
        return lambda uid: (float(model.mf.bu[idx[uid]]), model.mf.P[idx[uid]]) if uid in idx else None

    # validation: selection model (train window), train history, trained factors for warm users
    sel_factor = factor_fn_for(sel, training_log.get("selection_mf_user_ids", training_log["mf_user_ids"]))
    hist_val = histories(sel, data.train)
    rel_val = relevant_sets(sel, data.val, hist_val)
    val_eval = evaluate_ranking(sel, hist_val, rel_val, ks=ks, factor_fn=sel_factor)

    # test: served model, train + validation history
    t0 = time.perf_counter()
    test_factor = factor_fn_for(rec, training_log["mf_user_ids"]) if refit else None
    hist_test = histories(rec, pd.concat([data.train, data.val]))
    rel_test = relevant_sets(rec, data.test, hist_test)
    test_eval = evaluate_ranking(rec, hist_test, rel_test, ks=ks, factor_fn=test_factor)
    # ablation: personalised rankers WITHOUT the min-support hard filter (same alpha)
    tuned_support = rec.min_support
    rec.min_support = 1
    ablation = evaluate_ranking(rec, hist_test, rel_test, modes=("content", "mf", "hybrid"), ks=ks, factor_fn=test_factor)["summary"]["warm"]
    rec.min_support = tuned_support
    rating_test = rating_errors(rec, hist_test, data.test, factor_fn=test_factor)
    rating_val = rating_errors(sel, hist_val, data.val, factor_fn=sel_factor)
    test_pred = rating_errors(rec, hist_test, data.test, factor_fn=test_factor, return_predictions=True)["predictions"]
    rating_test["accuracy"] = {k: accuracy_metrics(test_pred[k].to_numpy(), test_pred["actual"].to_numpy())
                               for k in ("global_mean", "popularity_bayesian_mean", "mf")}
    comparison = compare_with_baseline(rec, hist_test, data, test_factor, ks)  # v1.0 -> now
    comparison_prev = compare_with_baseline(rec, hist_test, data, test_factor, ks, "baseline_v1_1")  # v1.1 -> now (cast & crew)
    elapsed = time.perf_counter() - t0

    cohorts = {
        "validation": {
            "eligible_users": len(rel_val),
            "warm_users": int(sum(1 for u in rel_val if u in hist_val)),
            "cold_users": int(sum(1 for u in rel_val if u not in hist_val)),
            "users_in_split": int(data.val["userId"].nunique()),
            "excluded_users_no_relevant_training_catalog_items": int(data.val["userId"].nunique() - len(rel_val)),
        },
        "test": {
            "eligible_users": len(rel_test),
            "warm_users": int(sum(1 for u in rel_test if u in hist_test)),
            "cold_users": int(sum(1 for u in rel_test if u not in hist_test)),
            "users_in_split": int(data.test["userId"].nunique()),
            "excluded_users_no_relevant_training_catalog_items": int(data.test["userId"].nunique() - len(rel_test)),
        },
    }
    selected = rec.manifest.get("default_mode")
    results = {
        "model_version": rec.version,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "relevant_threshold": RELEVANT_THRESHOLD,
            "candidates": "training-catalog movies not rated in the profile history",
            "validation_model": "selection model fitted on the train window",
            "validation_history": "train",
            "test_model": "served model refit on train + validation" if refit else "selection model (no refit)",
            "test_history": "train + validation (trained factors for users in the served model, otherwise fold-in)" if refit
                            else "train + validation (fold-in, locked parameters)",
            "precision_policy": "hits / K, even if fewer than K items are returned",
            "averaging": "macro over eligible users",
            "ks": list(ks),
        },
        "cohorts": cohorts,
        "validation": val_eval["summary"],
        "test": test_eval["summary"],
        "rating_prediction": {"validation": rating_val, "test": rating_test},
        "ablation_test_warm_without_support_filter": ablation,
        "min_support": tuned_support,
        "alpha": rec.alpha,
        "pop_weight": rec.pop_weight,
        "popularity_half_life_days": rec.pop.half_life_days,
        "default_mode": selected,
        "selection_rule": rec.manifest.get("selection_rule"),
        "comparison_with_baseline": comparison,
        "comparison_with_previous": comparison_prev,
        "test_eval_seconds": elapsed,
    }
    (METRICS_DIR / "evaluation.json").write_text(json.dumps(results, indent=2, default=float))
    flat = []
    for split_name, summ in (("validation", val_eval["summary"]), ("test", test_eval["summary"])):
        for cohort, by_mode in summ.items():
            for mode, m in by_mode.items():
                flat.append({"split": split_name, "cohort": cohort, "model": mode, **m})
    pd.DataFrame(flat).to_csv(METRICS_DIR / "topk_metrics.csv", index=False)
    test_eval["per_user"].to_csv(METRICS_DIR / "test_per_user.csv", index=False)

    make_charts(test_eval["summary"], val_eval["summary"], rating_test, training_log, training_log.get("alpha_curve", []))

    # store measured results next to the model artifacts
    manifest = json.loads((ARTIFACTS_DIR / "manifest.json").read_text())
    manifest["evaluation"] = {
        "test_warm": test_eval["summary"]["warm"],
        "rating_test": rating_test,
        "cohorts": cohorts,
        "evaluated_at_utc": results["evaluated_at_utc"],
    }
    (ARTIFACTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))

    print("\n=== TEST (locked) — warm users ===")
    print(pd.DataFrame(test_eval["summary"]["warm"]).T[["precision@5", "precision@10", "recall@10", "ndcg@10", "catalog_coverage_at_10", "fallback_rate", "users"]].round(4))
    print("\n=== TEST rating prediction ===")
    print(json.dumps(rating_test, indent=2))
    print("\nCohorts:", json.dumps(cohorts, indent=2))
    return results


if __name__ == "__main__":
    run()
