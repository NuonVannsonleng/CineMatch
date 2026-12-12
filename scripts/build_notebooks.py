"""Create (and optionally execute) the analysis notebooks in notebooks/.

    python scripts/build_notebooks.py            # build + execute
    python scripts/build_notebooks.py --no-exec  # build only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
pd.set_option("display.width", 160)"""


def eda_notebook():
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# 01 · Data collection, preprocessing & EDA\n\n"
        "This notebook calls the same reusable modules as the CLI (`ml.download`, `ml.preprocess`, `ml.eda`). "
        "It verifies the dataset checksum, validates the data, performs the global chronological split and draws the EDA charts "
        "(also saved to `reports/figures/`)."))
    c.append(nbf.v4.new_code_cell(SETUP))
    c.append(nbf.v4.new_markdown_cell("## 1. Download (skipped if the checksum already matches)"))
    c.append(nbf.v4.new_code_cell("from ml.download import download\nmanifest = download()\n{k: manifest[k] for k in ('dataset', 'sha256', 'downloaded_at_utc', 'row_counts')}"))
    c.append(nbf.v4.new_markdown_cell("## 2. Validate, clean and split\nDuplicates keep the latest rating; titles are parsed carefully (`Matrix, The (1999)` → `The Matrix`, 1999); joins use IDs only."))
    c.append(nbf.v4.new_code_cell("from ml.preprocess import preprocess\nreport = preprocess()\npd.DataFrame({s: report['split'][s] for s in ('train','val','test')}).T"))
    c.append(nbf.v4.new_code_cell("movies = pd.read_csv(ROOT/'data/processed/movies.csv')\nmovies.sample(8, random_state=1)[['movieId','title','clean_title','alt_title','year','genres','tmdbId']]"))
    c.append(nbf.v4.new_markdown_cell("## 3. Leakage checks"))
    c.append(nbf.v4.new_code_cell(
        "r = pd.read_csv(ROOT/'data/processed/ratings_split.csv')\n"
        "t1, t2 = report['split']['train_cutoff_ts'], report['split']['val_cutoff_ts']\n"
        "assert (r[r.split=='train'].timestamp < t1).all() and (r[r.split=='test'].timestamp >= t2).all()\n"
        "tags = pd.read_csv(ROOT/'data/processed/tags.csv')\n"
        "print('train-eligible tags:', tags.train_eligible.sum(), 'of', len(tags))\n"
        "print('cold-start users in test:', report['split']['test']['cold_start_users'], '| warm:', report['split']['test']['warm_users'])"))
    c.append(nbf.v4.new_markdown_cell("## 4. Exploratory charts"))
    c.append(nbf.v4.new_code_cell("from ml.eda import run as run_eda\nsummary = run_eda()\n{k: summary[k] for k in ('rating_mean','ratings_per_user','ratings_per_movie','matrix')}"))
    c.append(nbf.v4.new_code_cell(
        "from IPython.display import Image, display\n"
        "for f in ['rating_distribution','ratings_per_genre','ratings_per_user_movie','activity_over_time','sparsity','split_counts']:\n"
        "    display(Image(filename=str(ROOT/'reports/figures'/f'{f}.png'), width=760))"))
    c.append(nbf.v4.new_markdown_cell(
        "**Observations.** Ratings skew positive (mode 4★); activity is a long tail — most movies have only a handful of ratings, which is why "
        "the recommenders smooth or filter low-support items. Activity is bursty over time, so the later validation and test windows are dominated "
        "by *new* users: this is the main limitation of a global chronological split on this small dataset."))
    return nb


def model_notebook():
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(
        "# 02 · Model training, tuning & evaluation\n\n"
        "Training and evaluation are reproducible CLI commands (`python -m ml.train`, `python -m ml.evaluate`). Set `RETRAIN = True` "
        "to rerun them here (≈10 minutes); otherwise this notebook inspects the saved artifacts and measured results."))
    c.append(nbf.v4.new_code_cell(SETUP + "\nRETRAIN = False"))
    c.append(nbf.v4.new_code_cell("if RETRAIN:\n    from ml.train import train; from ml.evaluate import run as evaluate\n    train(); evaluate()"))
    c.append(nbf.v4.new_markdown_cell("## 1. Matrix factorization — real training curves"))
    c.append(nbf.v4.new_code_cell(
        "log = json.loads((ROOT/'artifacts/training_log.json').read_text())\n"
        "grid = pd.DataFrame([{k: r[k] for k in ('n_factors','lr','reg','best_epoch','epochs_run','best_val_rmse')} for r in log['runs'].values()])\n"
        "display(grid.sort_values('best_val_rmse'))\n"
        "h = pd.DataFrame(log['selected']['history'])\n"
        "ax = h.plot(x='epoch', y=['train_rmse','val_rmse'], marker='o', figsize=(7,3.5), title=f\"Selected run {log['selected']['run_id']}\")\n"
        "ax.axvline(log['selected']['best_epoch'], ls='--', c='gray'); plt.show()"))
    c.append(nbf.v4.new_markdown_cell("## 2. Tuning on validation (popularity prior × half-life, fold-in λ, hybrid α × popularity blend × support)"))
    c.append(nbf.v4.new_code_cell(
        "pg = pd.DataFrame(log['popularity_grid']); pg['half_life_days'] = pg['half_life_days'].fillna(0)\n"
        "print('popularity val NDCG@10 (rows: half-life in days, 0 = no decay; columns: prior quantile); selected:', log['popularity_selected'])\n"
        "display(pg.pivot(index='half_life_days', columns='quantile', values='ndcg@10').round(4))\n"
        "print('fold-in val RMSE by lambda:', {k: round(v,4) for k,v in log['foldin_lambda_val_rmse'].items()})\n"
        "man = json.loads((ROOT/'artifacts/manifest.json').read_text())\n"
        "hg = pd.DataFrame(log['hybrid_grid'])\n"
        "print(f\"hybrid val NDCG@10 at the selected popularity blend {man['pop_weight']} (rows: min support, columns: alpha); selected alpha={man['alpha']}, support={man['min_support']}\")\n"
        "hg[hg['pop_weight'] == man['pop_weight']].pivot(index='min_support', columns='alpha', values='ndcg@10').round(4)"))
    c.append(nbf.v4.new_markdown_cell("## 3. Locked test results"))
    c.append(nbf.v4.new_code_cell(
        "ev = json.loads((ROOT/'reports/metrics/evaluation.json').read_text())\n"
        "print('cohorts:', ev['cohorts']['test'])\n"
        "cols = ['precision@5','precision@10','recall@10','ndcg@10','catalog_coverage_at_10','fallback_rate','users']\n"
        "pd.DataFrame(ev['test']['warm']).T[cols].round(4)"))
    c.append(nbf.v4.new_code_cell("pd.DataFrame({k: v for k, v in ev['rating_prediction']['test'].items() if isinstance(v, dict) and k != 'accuracy'}).T.round(4)"))
    c.append(nbf.v4.new_code_cell(
        "from IPython.display import Image, display\n"
        "for f in ['mf_loss_curve','rating_error_comparison','topk_metrics_test','precision_recall_at_k','coverage_latency','hybrid_alpha_tuning']:\n"
        "    display(Image(filename=str(ROOT/'reports/figures'/f'{f}.png'), width=760))"))
    c.append(nbf.v4.new_markdown_cell("## 4. Using the trained engine\nA brand-new user (not a MovieLens user) rates five films; factors are folded in with the item parameters fixed."))
    c.append(nbf.v4.new_code_cell(
        "from ml.recommend import Recommender\n"
        "rec = Recommender.load(ROOT/'artifacts')\n"
        "movies = pd.read_csv(ROOT/'data/processed/movies.csv').set_index('movieId')\n"
        "def mid(title): return int(movies.index[movies.clean_title == title][0])\n"
        "liked = {'Interstellar': 5, 'Inception': 5, 'The Matrix': 4.5, 'Spirited Away': 4, 'Titanic': 1.5}\n"
        "rows = rec.rows_for([mid(t) for t in liked]); vals = list(liked.values())\n"
        "for mode in ('hybrid', 'content', 'mf', 'popularity'):\n"
        "    res = rec.rank(rows, vals, mode=mode, k=6)\n"
        "    print(f'{mode:>10} ({res.mode_used}, fallback={res.fallback}):', ', '.join(movies.loc[rec.catalog_ids[res.rows], 'clean_title']))"))
    c.append(nbf.v4.new_code_cell(
        "r, s = rec.similar(rec.row_of[mid('Spirited Away')], k=8)\n"
        "pd.DataFrame({'similar to Spirited Away': movies.loc[rec.catalog_ids[r], 'clean_title'].values, 'cosine': s.round(3)})"))
    return nb


def presentation_notebook():
    nb = nbf.v4.new_notebook()
    c = nb.cells
    md = lambda t: c.append(nbf.v4.new_markdown_cell(t))
    code = lambda t: c.append(nbf.v4.new_code_cell(t))
    md("# 03 · Training results: epochs and accuracy\n\n"
       "A presentation view of the **real** training run. Every number below is read from the files the pipeline saved "
       "(`artifacts/training_log.json`, `reports/metrics/evaluation.json`) or computed live from the trained model on the "
       "**locked test set**. Nothing is typed in by hand.\n\n"
       "Run all cells with **Run All** (VS Code: select the `.venv` Python kernel first).")
    code(SETUP + "\nimport matplotlib.ticker as mt\n"
         "plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .25})\n"
         "log = json.loads((ROOT/'artifacts/training_log.json').read_text())\n"
         "ev = json.loads((ROOT/'reports/metrics/evaluation.json').read_text())\n"
         "prep = json.loads((ROOT/'data/processed/preprocess_report.json').read_text())\n"
         "manifest = json.loads((ROOT/'artifacts/manifest.json').read_text())\n"
         "print('model version:', manifest['model_version'], '| trained at:', manifest.get('trained_at_utc', manifest.get('created_at_utc')))")

    md("## 1. What the model was trained on\nMovieLens latest-small, split by **time**: the model learns from older ratings and is tested on later ones it never saw.")
    code("split = pd.DataFrame({s: {k: prep['split'][s][k] for k in ('ratings', 'users', 'movies', 'first_utc', 'last_utc')} for s in ('train', 'val', 'test')}).T\n"
         "split['first_utc'] = split['first_utc'].str[:10]; split['last_utc'] = split['last_utc'].str[:10]\n"
         "split.index = ['Training (learn)', 'Validation (tune / early stopping)', 'Test (final exam, locked)']\n"
         "split.columns = ['Ratings', 'Users', 'Movies', 'From', 'To']\n"
         "split")

    md("## 2. Training epochs of the selected model\n"
       "Matrix factorization is trained with **stochastic gradient descent (SGD)**. One **epoch** = one pass over all training ratings. "
       "After each epoch we measure the error (RMSE, in stars; lower is better) on the training data and on the separate validation data.\n\n"
       "**Early stopping:** training stops once validation error has not improved for a set number of epochs (the *patience*), "
       "and the weights from the **best epoch** are kept.")
    code("sel = log['selected']\n"
         "h = pd.DataFrame(sel['history'])\n"
         "table = pd.DataFrame({\n"
         "    'Epoch': h['epoch'],\n"
         "    'Train RMSE': h['train_rmse'].round(4),\n"
         "    'Validation RMSE': h['val_rmse'].round(4),\n"
         "    'Validation MAE': h['val_mae'].round(4),\n"
         "    'Seconds': h['seconds'].round(2),\n"
         "    'Note': ['<- best epoch (kept)' if e == sel['best_epoch'] else ('early-stop window' if e > sel['best_epoch'] else '') for e in h['epoch']],\n"
         "})\n"
         "print(f\"Selected settings: {sel['n_factors']} latent factors, learning rate {sel['lr']}, regularisation {sel['reg']}\")\n"
         "print(f\"Epochs run: {sel['epochs_run']}  |  best epoch: {sel['best_epoch']}  |  best validation RMSE: {sel['best_val_rmse']:.4f} stars  |  patience: {manifest['config']['mf']['patience']} epochs\")\n"
         "table.set_index('Epoch')")
    code("fig, ax = plt.subplots(figsize=(8, 4))\n"
         "ax.plot(h['epoch'], h['train_rmse'], 'o-', label='Training RMSE')\n"
         "ax.plot(h['epoch'], h['val_rmse'], 's-', label='Validation RMSE')\n"
         "b = sel['best_epoch']\n"
         "ax.axvline(b, ls='--', c='gray'); ax.annotate(f'best epoch {b}\\nval RMSE {sel[\"best_val_rmse\"]:.4f}', (b, sel['best_val_rmse']),\n"
         "            xytext=(10, 25), textcoords='offset points', arrowprops=dict(arrowstyle='->'))\n"
         "ax.axvspan(b, h['epoch'].max() + .5, color='orange', alpha=.08, label='early-stopping patience')\n"
         "ax.xaxis.set_major_locator(mt.MaxNLocator(integer=True))\n"
         "ax.set(xlabel='Epoch', ylabel='RMSE (stars, lower is better)', title='Matrix factorization: error per training epoch'); ax.legend(); plt.show()")
    md("**How to read it:** training error keeps falling because the model fits the ratings it learns from. Validation error falls, "
       "then flattens and rises. That is where the model starts to **overfit**, so the best-epoch weights are kept.")

    md("### 2b. Final refit on training + validation data\n"
       "Once every setting was chosen on validation, the model was trained one last time on the training **and** validation ratings, "
       "for exactly the best number of epochs found above (there is no validation set left to stop on). This is the model the app uses "
       "and the one scored on the test set. Its training error per epoch:")
    code("rf = log.get('final_refit')\n"
         "if rf:\n"
         "    rh = pd.DataFrame(rf['history'])[['epoch', 'train_rmse', 'seconds']].round(4)\n"
         "    rh.columns = ['Epoch', 'Train RMSE (train + validation data)', 'Seconds']\n"
         "    print(f\"Refit on {rf['ratings']:,} ratings ({rf['users']} users, {rf['items']:,} movies) for {rf['epochs']} epochs, data up to {rf['end_utc'][:10]}\")\n"
         "    display(rh.set_index('Epoch'))\n"
         "else:\n"
         "    print('No refit in this run (the served model is the selection model).')")

    md("## 3. Hyperparameter search (all training runs)\nEach combination of factors / learning rate / regularisation was trained with early stopping; the lowest validation RMSE wins.")
    code("runs = pd.DataFrame([{ 'Run': r['run_id'], 'Factors': r['n_factors'], 'Learning rate': r['lr'], 'Regularisation': r['reg'],\n"
         "    'Epochs run': r['epochs_run'], 'Best epoch': r['best_epoch'], 'Best val RMSE': round(r['best_val_rmse'], 4), 'Seconds': round(r['seconds'], 1)}\n"
         "    for r in log['runs'].values()]).sort_values('Best val RMSE').reset_index(drop=True)\n"
         "runs['Selected'] = np.where(runs['Run'] == sel['run_id'], 'yes', '')\n"
         "runs.index += 1\n"
         "print(f\"{len(runs)} training runs: factors {manifest['config']['mf']['factors_grid']} x learning rate {manifest['config']['mf']['lr_grid']} x regularisation {manifest['config']['mf']['reg_grid']}\")\n"
         "runs")
    code("fig, ax = plt.subplots(figsize=(8, 4))\n"
         "for r in log['runs'].values():\n"
         "    hh = pd.DataFrame(r['history']); best = r['run_id'] == sel['run_id']\n"
         "    ax.plot(hh['epoch'], hh['val_rmse'], lw=3 if best else 1, alpha=1 if best else .3, color='#E44756' if best else 'gray',\n"
         "            label=r['run_id'] + ' (selected)' if best else None, zorder=3 if best else 1)\n"
         "ax.plot([], [], color='gray', alpha=.5, label='other runs')\n"
         "ax.set(xlabel='Epoch', ylabel='Validation RMSE', title=f'Validation error per epoch, all {len(log[\"runs\"])} runs')\n"
         "ax.set_ylim(top=min(ax.get_ylim()[1], 1.2))\n"
         "ax.xaxis.set_major_locator(mt.MaxNLocator(integer=True)); ax.legend(fontsize=8); plt.show()")

    md("### 3b. Popularity: how much should old ratings count?\n"
       "The popularity ranker can give recent ratings more weight: a rating's weight halves every *half-life* days. "
       "Each half-life was tried with each prior strength and scored on validation NDCG@10 (\"none\" = every rating counts equally).")
    code("pg = pd.DataFrame(log.get('popularity_grid', []))\n"
         "if len(pg):\n"
         "    pg['half-life'] = pg['half_life_days'].apply(lambda x: 'none' if pd.isna(x) else f'{x:.0f} days')\n"
         "    order = ['none'] + [f'{x:.0f} days' for x in sorted(pg['half_life_days'].dropna().unique())]\n"
         "    piv = pg.pivot_table(index='half-life', columns='quantile', values='ndcg@10').reindex(order)\n"
         "    piv.columns = [f'm = q{q}' for q in piv.columns]\n"
         "    ps = log['popularity_selected']\n"
         "    print(f\"Selected: half-life {ps['half_life_days'] or 'none'}, prior quantile {ps['quantile']}  (validation NDCG@10 = {pg['ndcg@10'].max():.4f})\")\n"
         "    best = piv.stack().idxmax()\n"
         "    print(f'Best cell: half-life {best[0]}, {best[1]}; no-decay best = {piv.loc[\"none\"].max():.4f}')\n"
         "    display(piv.round(4))")

    md("## 4. Accuracy on the locked test set\n"
       "A recommender predicts **star ratings** (0.5–5), so there is no single \"accuracy\" number like in classification. We report:\n\n"
       "* **RMSE / MAE**: average error in stars (lower is better).\n"
       "* **Within ±0.5★ / ±1★**: share of predictions that land within half a star / one star of the real rating.\n"
       "* **Like/dislike accuracy**: treat a rating ≥ 4★ as *liked*; the prediction counts as *liked* if it rounds (to the nearest half star) to ≥ 4★. "
       "This threshold was fixed in advance, not tuned on the test set.\n\n"
       "Baselines: **global mean** (always predict the average rating) and **Bayesian item mean** (the movie's smoothed average).")
    code("from ml.data import load_dataset\n"
         "from ml.evaluate import histories, rating_errors\n"
         "from ml.recommend import Recommender\n"
         "%matplotlib inline\n"
         "rec = Recommender.load(ROOT/'artifacts'); data = load_dataset()\n"
         "hist_test = histories(rec, pd.concat([data.train, data.val]))   # same history the evaluation used\n"
         "# users the served model was trained on use their learned factors; others are folded in (same as ml/evaluate.py)\n"
         "uidx = {int(u): j for j, u in enumerate(log['mf_user_ids'])} if log.get('final_refit') else {}\n"
         "test_factor = lambda uid: (float(rec.mf.bu[uidx[uid]]), rec.mf.P[uidx[uid]]) if uid in uidx else None\n"
         "res = rating_errors(rec, hist_test, data.test, factor_fn=test_factor, return_predictions=True)\n"
         "pred = res['predictions']\n"
         "saved = ev['rating_prediction']['test']['mf']['rmse']\n"
         "print(f\"{res['n_ratings']} test ratings from {res['n_users']} users  |  MF RMSE recomputed {res['mf']['rmse']:.4f} vs saved {saved:.4f}\")\n"
         "assert abs(res['mf']['rmse'] - saved) < 1e-9, 'recomputed result differs from the saved evaluation'")
    code("y = pred['actual'].to_numpy(); liked = y >= 4\n"
         "def row(name, p):\n"
         "    err = np.abs(p - y); p_liked = np.round(p * 2) / 2 >= 4\n"
         "    return {'Predictor': name, 'RMSE': np.sqrt(np.mean((p - y) ** 2)), 'MAE': err.mean(),\n"
         "            'Within ±0.5★': (err <= .5).mean(), 'Within ±1★': (err <= 1).mean(), 'Like/dislike accuracy': (p_liked == liked).mean()}\n"
         "acc = pd.DataFrame([row('Global mean', pred['global_mean'].to_numpy()), row('Bayesian item mean', pred['popularity_bayesian_mean'].to_numpy()),\n"
         "                    row('Matrix factorization (trained)', pred['mf'].to_numpy())]).set_index('Predictor')\n"
         "majority = max(liked.mean(), 1 - liked.mean())\n"
         "print(f'Reference: always guessing the most common class (like/dislike) scores {majority:.1%}')\n"
         "show = acc.copy()\n"
         "for col in ['Within ±0.5★', 'Within ±1★', 'Like/dislike accuracy']: show[col] = (show[col] * 100).round(1).astype(str) + '%'\n"
         "show[['RMSE', 'MAE']] = show[['RMSE', 'MAE']].round(4); show")
    code("fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))\n"
         "acc[['RMSE', 'MAE']].plot.bar(ax=axes[0], rot=0, title='Error in stars (lower is better)')\n"
         "(acc[['Within ±1★', 'Like/dislike accuracy']] * 100).plot.bar(ax=axes[1], rot=0, title='Accuracy % (higher is better)')\n"
         "axes[1].axhline(majority * 100, ls=':', c='gray', label='majority-class guess')\n"
         "for ax in axes: ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)\n"
         "for ax in axes: ax.set_xticklabels([t.get_text().replace(' (trained)', '').replace(' ', '\\n', 1) for t in ax.get_xticklabels()], fontsize=8)\n"
         "plt.tight_layout(); plt.show()")

    md("## 5. Before vs after the improvements\n"
       "Three changes were made, each chosen on **validation** data only; the test set was then scored once:\n\n"
       "1. **Wider search** for matrix factorization (more learning rates and regularisation values, more patience).\n"
       "2. **Time-decayed popularity** (recent ratings count more), also blended into the hybrid.\n"
       "3. **Final refit** on training + validation data, so the model knows more recent ratings.\n\n"
       "To compare fairly, the old model (kept in `reports/baseline_v1/`) and the new one are scored on **exactly the same test ratings and users**.")
    code("cmp_ = ev.get('comparison_with_baseline')\n"
         "if cmp_ is None:\n"
         "    print('No baseline saved in reports/baseline_v1/artifacts, so there is nothing to compare.')\n"
         "else:\n"
         "    cr, ck = cmp_['rating'], cmp_['ranking_warm']\n"
         "    print(f\"Same {cr['n_ratings']:,} test ratings from {cr['n_users']} users; same {ck['users']} warm users for top-10 lists.\")\n"
         "    lab = {'rmse': 'RMSE (stars) ↓', 'mae': 'MAE (stars) ↓', 'within_0_5': 'Within ±0.5★ ↑', 'within_1': 'Within ±1★ ↑', 'like_accuracy': 'Like/dislike accuracy ↑'}\n"
         "    ba = pd.DataFrame({'Before (v1.0)': cr['before_mf'], 'After': cr['after_mf']}).loc[list(lab)]\n"
         "    for m, name in (('popularity', 'Popularity'), ('hybrid', 'Hybrid'), ('content', 'Content'), ('mf', 'Matrix factorization')):\n"
         "        ba.loc[f'{name} NDCG@10 ↑'] = [ck['before'][m]['ndcg@10'], ck['after'][m]['ndcg@10']]\n"
         "        lab[f'{name} NDCG@10 ↑'] = f'{name} NDCG@10 ↑'\n"
         "    ba['Change'] = ba['After'] - ba['Before (v1.0)']\n"
         "    ba.index = [lab[i] for i in ba.index]\n"
         "    fmt = ba.copy().astype(object)\n"
         "    for i in fmt.index:\n"
         "        pct = i.startswith(('Within', 'Like'))\n"
         "        fmt.loc[i] = [f'{v:.1%}' if pct else f'{v:.4f}' for v in ba.loc[i, ['Before (v1.0)', 'After']]] + [f'{ba.loc[i, \"Change\"] * 100:+.1f} pts' if pct else f'{ba.loc[i, \"Change\"]:+.4f}']\n"
         "    display(fmt)")
    code("if cmp_ is not None:\n"
         "    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))\n"
         "    acc_cols = ['within_0_5', 'within_1', 'like_accuracy']\n"
         "    x = np.arange(len(acc_cols)); w = .38\n"
         "    axes[0].bar(x - w/2, [cr['before_mf'][k] * 100 for k in acc_cols], w, label='Before', color='#9CA3AF')\n"
         "    axes[0].bar(x + w/2, [cr['after_mf'][k] * 100 for k in acc_cols], w, label='After', color='#E44756')\n"
         "    axes[0].set_xticks(x, ['Within ±0.5★', 'Within ±1★', 'Like/dislike'])\n"
         "    axes[0].set(title='Rating accuracy % (higher is better)', ylim=(0, 100))\n"
         "    ms = ['popularity', 'content', 'mf', 'hybrid']; x = np.arange(len(ms))\n"
         "    axes[1].bar(x - w/2, [ck['before'][m]['ndcg@10'] for m in ms], w, label='Before', color='#9CA3AF')\n"
         "    axes[1].bar(x + w/2, [ck['after'][m]['ndcg@10'] for m in ms], w, label='After', color='#E44756')\n"
         "    axes[1].set_xticks(x, ['Popularity', 'Content', 'MF', 'Hybrid'])\n"
         "    axes[1].set(title='Top-10 quality: NDCG@10 (higher is better)')\n"
         "    for ax in axes:\n"
         "        ax.legend(fontsize=8)\n"
         "        for cont in ax.containers: ax.bar_label(cont, fmt='%.1f' if ax is axes[0] else '%.3f', fontsize=7, padding=2)\n"
         "    plt.tight_layout(); plt.show()")

    md("## 5b. Cast & crew as features (v1.2)\n"
       "Each movie's **cast, director, writers, producers, studio, composer and camera/editing crew** were collected from Wikidata "
       "(matched by IMDb id) and added to the content model as extra TF-IDF blocks. How much they count (the *cast & crew weight*) "
       "was tuned on **validation** like every other setting: 0 means \"not used\".")
    code("grid = log.get('credit_grid') or []\n"
         "if not grid:\n"
         "    print('This model was trained without cast & crew data.')\n"
         "else:\n"
         "    cc = json.loads((ROOT/'data/processed/credits_report.json').read_text()) if (ROOT/'data/processed/credits_report.json').exists() else {}\n"
         "    if cc: print(f\"Wikidata credits: {cc.get('credits', 0):,} for {cc.get('movies_with_any_credit', 0):,} movies ({cc.get('unique_people', 0):,} people)\")\n"
         "    cg = pd.DataFrame([{'Cast & crew weight': g['credit_weight'], 'Content NDCG@10 (validation)': round(g['ndcg@10'], 4),\n"
         "                        'Hybrid NDCG@10 (info only)': round(g.get('hybrid_ndcg@10_info', float('nan')), 4),\n"
         "                        'People used as features': sum(g['people_features'].values())} for g in grid]).set_index('Cast & crew weight')\n"
         "    cs = log['credit_selected']\n"
         "    print(f\"Selected weight: {cs['credit_weight']}  (rule: {cs['rule']})\")\n"
         "    display(cg)")
    code("if grid:\n"
         "    fig, ax = plt.subplots(figsize=(8, 3.6))\n"
         "    ax.plot(cg.index.astype(str), cg['Content NDCG@10 (validation)'], 'o-', label='Content model (used to choose)')\n"
         "    ax.plot(cg.index.astype(str), cg['Hybrid NDCG@10 (info only)'], 's--', alpha=.6, label='Hybrid (information only)')\n"
         "    ax.set(xlabel='Cast & crew weight', ylabel='Validation NDCG@10', title='Does adding cast & crew help? (validation)'); ax.legend(); plt.show()")
    md("**How to read it:** on MovieLens, cast & crew did **not** improve the content model's top-10 lists on validation, so the "
       "served ranking keeps weight 0. That is an honest negative result, worth saying out loud. Cast & crew still drive the app's "
       "person pages, *favourite people* and \"also stars / same director\" explanations, which are direct look-ups, not learned scores.")

    md("## 6. Recommendation quality (top-10 lists, test set)\n"
       "For each test user who already had history (*warm* users), each model recommends 10 movies; a hit is a movie the user later rated ≥ 4★.\n\n"
       "* **Precision@10**: share of the 10 recommendations that were hits.\n* **Recall@10**: share of the user's liked movies that appeared in the 10.\n"
       "* **NDCG@10**: like precision, but hits near the top count more (0–1).")
    code("names = {'popularity': 'Popularity (Bayesian)', 'content': 'Content-based (TF-IDF)', 'mf': 'Matrix factorization', 'hybrid': 'Hybrid'}\n"
         "warm = pd.DataFrame(ev['test']['warm']).T\n"
         "rank = warm[['precision@5', 'precision@10', 'recall@10', 'ndcg@10', 'catalog_coverage_at_10', 'users']].rename(index=names)\n"
         "rank.columns = ['Precision@5', 'Precision@10', 'Recall@10', 'NDCG@10', 'Catalog coverage', 'Users']\n"
         "rank.round(4)")
    code("from IPython.display import Image, display\n"
         "display(Image(filename=str(ROOT/'reports/figures/topk_metrics_test.png'), width=760))")

    md("## 7. Summary for the slide")
    code("mf = acc.loc['Matrix factorization (trained)']; gm = acc.loc['Global mean']\n"
         "best_rank = rank['NDCG@10'].idxmax()\n"
         "print(f\"Training: {sel['epochs_run']} epochs of SGD, best at epoch {sel['best_epoch']} (validation RMSE {sel['best_val_rmse']:.3f}); {len(log['runs'])} configurations searched\"\n"
         "      + (f\"; final model refit on train + validation for {log['final_refit']['epochs']} epochs.\" if log.get('final_refit') else '.'))\n"
         "print(f\"Test rating error: RMSE {mf['RMSE']:.3f} stars (global-mean baseline {gm['RMSE']:.3f}, {(1 - mf['RMSE'] / gm['RMSE']):.1%} lower).\")\n"
         "print(f\"Test accuracy: {mf['Within ±1★']:.1%} of predictions within 1 star; like/dislike accuracy {mf['Like/dislike accuracy']:.1%} (majority guess {majority:.1%}).\")\n"
         "print(f\"Top-10 recommendations: best NDCG@10 = {rank.loc[best_rank, 'NDCG@10']:.3f} ({best_rank}); hybrid {rank.loc['Hybrid', 'NDCG@10']:.3f}.\")\n"
         "if grid:\n"
         "    print(f\"Cast & crew (Wikidata): weights {[g['credit_weight'] for g in grid]} tried on validation; selected {log['credit_selected']['credit_weight']}.\")\n"
         "if cmp_ is not None:\n"
         "    b, a_ = cr['before_mf'], cr['after_mf']\n"
         "    print(f\"Improvement (same {cr['n_ratings']:,} test ratings): RMSE {b['rmse']:.3f} -> {a_['rmse']:.3f}; within ±1★ {b['within_1']:.1%} -> {a_['within_1']:.1%}; \"\n"
         "          f\"like/dislike {b['like_accuracy']:.1%} -> {a_['like_accuracy']:.1%}.\")")
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--only", help="build just the notebook whose file name starts with this prefix, e.g. 03")
    args = ap.parse_args()
    NB.mkdir(exist_ok=True)
    books = (("01_data_preprocessing_eda.ipynb", eda_notebook), ("02_model_training_evaluation.ipynb", model_notebook),
             ("03_training_results_presentation.ipynb", presentation_notebook))
    for name, build in books:
        if args.only and not name.startswith(args.only):
            continue
        nb = build()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        if not args.no_exec:
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
        nbf.write(nb, NB / name)
        print("wrote", NB / name)


if __name__ == "__main__":
    main()
