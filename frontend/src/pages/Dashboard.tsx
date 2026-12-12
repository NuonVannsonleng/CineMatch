import { AlertTriangle, Database, FlaskConical, Gauge } from "lucide-react";
import type { ReactNode } from "react";
import { ErrorState } from "../components/States";
import { api, figureUrl } from "../lib/api";
import { MODE_LABELS, num, pct } from "../lib/format";
import { useDocumentTitle, useQuery } from "../lib/hooks";

const MODES = ["popularity", "content", "mf", "hybrid"] as const;
const COLORS: Record<string, string> = { popularity: "#94a3b8", content: "#087e83", mf: "#cbd5e1", hybrid: "#e44756" };

const FIGURES: Record<string, string> = {
  "rating_distribution.png": "Distribution of all 100,836 MovieLens ratings",
  "ratings_per_genre.png": "Number of ratings per genre",
  "ratings_per_user_movie.png": "Long-tail of ratings per user and per movie",
  "activity_over_time.png": "Rating activity per quarter coloured by chronological split",
  "sparsity.png": "User–item matrix sparsity",
  "split_counts.png": "Observed train/validation/test split",
  "mf_loss_curve.png": "Matrix-factorization training and validation RMSE per epoch",
  "rating_error_comparison.png": "Test RMSE and MAE for rating predictors",
  "topk_metrics_test.png": "Test top-K metrics for warm users by model",
  "precision_recall_at_k.png": "Precision and recall at different K",
  "coverage_latency.png": "Catalog coverage, latency and fallback frequency",
  "hybrid_alpha_tuning.png": "Hybrid alpha tuning on validation",
  "ndcg_val_vs_test.png": "NDCG@10 on validation versus test",
};

function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-2xl bg-ink-800/70 p-4 ring-1 ring-white/5">
      <p className="text-xs font-bold uppercase tracking-wider text-fog">{label}</p>
      <p className="mt-1 text-2xl font-black">{value}</p>
      {hint && <p className="mt-0.5 text-xs text-fog">{hint}</p>}
    </div>
  );
}

function Bars({ data, metric, title }: { data: Record<string, any>; metric: string; title: string }) {
  const vals = MODES.filter((m) => data[m]).map((m) => ({ m, v: data[m][metric] as number }));
  const max = Math.max(...vals.map((x) => x.v), 1e-9);
  return (
    <figure className="rounded-2xl bg-ink-800/70 p-4 ring-1 ring-white/5">
      <figcaption className="text-sm font-bold">{title}</figcaption>
      <div className="mt-3 space-y-2">
        {vals.map(({ m, v }) => (
          <div key={m} className="grid grid-cols-[110px_1fr_56px] items-center gap-2 text-xs">
            <span className="text-mist">{MODE_LABELS[m]}</span>
            <div className="h-3 overflow-hidden rounded-full bg-ink-700" aria-hidden>
              <div className="h-full rounded-full" style={{ width: `${(v / max) * 100}%`, background: COLORS[m] }} />
            </div>
            <span className="text-right font-mono">{num(v)}</span>
          </div>
        ))}
      </div>
    </figure>
  );
}

function Section({ title, icon, children, id }: { title: string; icon?: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section aria-labelledby={`${id}-t`} id={id}>
      <h2 id={`${id}-t`} className="mb-4 flex items-center gap-2 text-xl font-extrabold">{icon}{title}</h2>
      {children}
    </section>
  );
}

export default function Dashboard() {
  useDocumentTitle("Model dashboard");
  const q = useQuery((s) => api.metrics(s), []);
  if (q.error) return <div className="py-10"><ErrorState error={q.error} onRetry={q.reload} /></div>;
  if (!q.data) return <div className="space-y-4 pt-4" role="status" aria-label="Loading metrics">{[1, 2, 3].map((i) => <div key={i} className="skeleton h-40 rounded-2xl" />)}</div>;
  const d = q.data;
  if (!d.trained)
    return (
      <div className="py-16">
        <div className="mx-auto max-w-xl rounded-3xl bg-ink-800/70 p-8 text-center ring-1 ring-white/5">
          <AlertTriangle className="mx-auto h-8 w-8 text-amber-300" aria-hidden />
          <h1 className="mt-3 text-2xl font-black">Model not trained</h1>
          <p className="mt-2 text-sm text-mist">{d.message}</p>
        </div>
      </div>
    );

  const man = d.manifest ?? {};
  const ev = d.evaluation ?? {};
  const tr = d.training ?? {};
  const pre = d.preprocess ?? {};
  const split = pre.split ?? {};
  const testWarm = ev.test?.warm ?? {};
  const valWarm = ev.validation?.warm ?? {};
  const rp = ev.rating_prediction ?? {};
  const cohorts = ev.cohorts ?? {};
  const best = (obj: Record<string, any>, k: string) => MODES.reduce((b, m) => (obj[m] && (!b || obj[m][k] > obj[b][k]) ? m : b), "" as string);
  const bestTest = best(testWarm, "ndcg@10");

  return (
    <div className="space-y-12 pb-6 pt-4">
      <header>
        <p className="text-xs font-extrabold uppercase tracking-[0.2em] text-accent">Model evaluation dashboard</p>
        <h1 className="mt-1 text-3xl font-black sm:text-4xl">How well does CineMatch actually work?</h1>
        <p className="mt-2 max-w-3xl text-sm text-mist">
          Every number below is read from files produced by <code className="rounded bg-ink-800 px-1">python -m ml.train</code> and <code className="rounded bg-ink-800 px-1">python -m ml.evaluate</code>.
          Hyperparameters were chosen on the validation split only; the test split was used once, for the final report.
        </p>
        <div className="mt-4 flex flex-wrap gap-2 text-xs">
          <span className="rounded-lg bg-ink-800 px-2.5 py-1.5 ring-1 ring-white/10">Model <b>{d.model_version}</b></span>
          <span className="rounded-lg bg-ink-800 px-2.5 py-1.5 ring-1 ring-white/10">Trained {man.created_at_utc ? new Date(man.created_at_utc).toLocaleString() : "—"}</span>
          <span className="rounded-lg bg-ink-800 px-2.5 py-1.5 ring-1 ring-white/10" title={man.dataset?.sha256}>Dataset SHA-256 {String(man.dataset?.sha256 ?? "").slice(0, 12)}…</span>
          <span className="rounded-lg bg-ink-800 px-2.5 py-1.5 ring-1 ring-white/10">Default ranker: <b>{MODE_LABELS[man.default_mode] ?? man.default_mode}</b> · personalised default: <b>{MODE_LABELS[man.default_personalized_mode] ?? "—"}</b></span>
        </div>
      </header>

      <Section title="Dataset" icon={<Database className="h-5 w-5 text-teal-300" aria-hidden />} id="dataset">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat label="Ratings" value={(man.dataset?.row_counts?.ratings ?? 0).toLocaleString()} hint="MovieLens latest-small" />
          <Stat label="Users" value={man.dataset?.row_counts?.unique_users ?? "—"} />
          <Stat label="Movies" value={(man.catalog_movies ?? 0).toLocaleString()} hint={`${(man.training_catalog_movies ?? 0).toLocaleString()} in training catalog`} />
          <Stat label="Matrix density" value={pct(pre.sparsity?.density, 2)} hint={`${pct(1 - (pre.sparsity?.density ?? 0), 2)} of user–movie pairs are unknown`} />
        </div>
        <div className="mt-3 overflow-x-auto rounded-2xl ring-1 ring-white/5">
          <table className="w-full min-w-[560px] text-left text-sm">
            <caption className="sr-only">Chronological split</caption>
            <thead className="bg-ink-800 text-xs uppercase tracking-wider text-fog"><tr><th className="p-3">Split</th><th className="p-3">Ratings</th><th className="p-3">Share</th><th className="p-3">Users</th><th className="p-3">Period (UTC)</th><th className="p-3">Cold-start users</th></tr></thead>
            <tbody className="divide-y divide-white/5 bg-ink-900/40">
              {(["train", "val", "test"] as const).map((s) => split[s] && (
                <tr key={s}>
                  <td className="p-3 font-bold capitalize">{s === "val" ? "validation" : s}</td>
                  <td className="p-3">{split[s].ratings.toLocaleString()}</td>
                  <td className="p-3">{pct(split[s].fraction)}</td>
                  <td className="p-3">{split[s].users}</td>
                  <td className="p-3 text-xs text-mist">{split[s].first_utc.slice(0, 10)} → {split[s].last_utc.slice(0, 10)}</td>
                  <td className="p-3">{split[s].cold_start_users ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="Top-K ranking (locked test set)" icon={<FlaskConical className="h-5 w-5 text-accent" aria-hidden />} id="ranking">
        <p className="mb-3 text-sm text-mist">
          Warm users (have history before the test period): <b>{cohorts.test?.warm_users}</b> · cold-start users: <b>{cohorts.test?.cold_users}</b> (all models fall back to popularity for them).
          Relevant = held-out rating ≥ 4. Candidates = training-catalog movies the user had not rated.
        </p>
        <div className="overflow-x-auto rounded-2xl ring-1 ring-white/5">
          <table className="w-full min-w-[760px] text-left text-sm">
            <caption className="sr-only">Test metrics for warm users</caption>
            <thead className="bg-ink-800 text-xs uppercase tracking-wider text-fog">
              <tr><th className="p-3">Model</th><th className="p-3">P@5</th><th className="p-3">P@10</th><th className="p-3">R@5</th><th className="p-3">R@10</th><th className="p-3">NDCG@10</th><th className="p-3">Coverage@10</th><th className="p-3">Latency</th><th className="p-3">Val NDCG@10</th></tr>
            </thead>
            <tbody className="divide-y divide-white/5 bg-ink-900/40">
              {MODES.map((m) => testWarm[m] && (
                <tr key={m} className={m === bestTest ? "bg-accent/5" : ""}>
                  <td className="p-3 font-bold"><span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: COLORS[m] }} aria-hidden />{MODE_LABELS[m]}{m === bestTest && <span className="ml-2 text-[10px] uppercase text-accent-300">best</span>}</td>
                  <td className="p-3 font-mono">{num(testWarm[m]["precision@5"])}</td>
                  <td className="p-3 font-mono">{num(testWarm[m]["precision@10"])}</td>
                  <td className="p-3 font-mono">{num(testWarm[m]["recall@5"])}</td>
                  <td className="p-3 font-mono">{num(testWarm[m]["recall@10"])}</td>
                  <td className="p-3 font-mono font-bold">{num(testWarm[m]["ndcg@10"])}</td>
                  <td className="p-3 font-mono">{pct(testWarm[m].catalog_coverage_at_10)}</td>
                  <td className="p-3 font-mono">{num(testWarm[m].latency_ms_mean, 1)} ms</td>
                  <td className="p-3 font-mono text-mist">{num(valWarm[m]?.["ndcg@10"])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 grid gap-3 md:grid-cols-2">
          <Bars data={testWarm} metric="ndcg@10" title="NDCG@10 — test, warm users" />
          <Bars data={testWarm} metric="precision@10" title="Precision@10 — test, warm users" />
        </div>
        {ev.ablation_test_warm_without_support_filter && (
          <p className="mt-3 text-xs text-fog">
            Ablation without the minimum-support filter (min {ev.min_support} training ratings): NDCG@10 content {num(ev.ablation_test_warm_without_support_filter.content?.["ndcg@10"])},
            MF {num(ev.ablation_test_warm_without_support_filter.mf?.["ndcg@10"])}, hybrid {num(ev.ablation_test_warm_without_support_filter.hybrid?.["ndcg@10"])}.
          </p>
        )}
      </Section>

      <Section title="Rating prediction" icon={<Gauge className="h-5 w-5 text-teal-300" aria-hidden />} id="rating">
        <div className="grid gap-3 md:grid-cols-3">
          {[["global_mean", "Global mean"], ["popularity_bayesian_mean", "Bayesian item mean"], ["mf", "Matrix factorization"]].map(([k, l]) => (
            <Stat key={k} label={l} value={<>RMSE {num(rp.test?.[k]?.rmse)}</>} hint={`MAE ${num(rp.test?.[k]?.mae)} · validation RMSE ${num(rp.validation?.[k]?.rmse)}`} />
          ))}
        </div>
        <p className="mt-2 text-xs text-fog">Test: {rp.test?.n_ratings?.toLocaleString()} ratings from {rp.test?.n_users} known users on training-catalog movies. Predictions clipped to 0.5–5. Content-based ranking does not predict ratings, so it has no RMSE.</p>
      </Section>

      {ev.comparison_with_baseline && (() => {
        const cmp = ev.comparison_with_baseline;
        const before = cmp.rating.before_mf, after = cmp.rating.after_mf;
        const rows: [string, number, number, "pct" | "num", boolean][] = [
          ["MF RMSE (stars)", before.rmse, after.rmse, "num", false],
          ["MF MAE (stars)", before.mae, after.mae, "num", false],
          ["Within ±0.5★", before.within_0_5, after.within_0_5, "pct", true],
          ["Within ±1★", before.within_1, after.within_1, "pct", true],
          ["Like/dislike accuracy", before.like_accuracy, after.like_accuracy, "pct", true],
          ...(["popularity", "content", "mf", "hybrid"] as const).map((m) => [
            `${MODE_LABELS[m] ?? m} NDCG@10`, cmp.ranking_warm.before[m]?.["ndcg@10"], cmp.ranking_warm.after[m]?.["ndcg@10"], "num", true,
          ] as [string, number, number, "num", boolean]),
        ];
        return (
          <Section title="Before vs after the improvements" id="before-after">
            <p className="mb-3 max-w-3xl text-sm text-mist">
              Original model <span className="font-mono">{cmp.baseline_model_version}</span> against the current one, scored on the <b>same</b>{" "}
              {cmp.rating.n_ratings.toLocaleString()} test ratings ({cmp.rating.n_users} users) and the same {cmp.ranking_warm.users} warm users.
              Changes: wider MF search, time-decayed popularity blended into the hybrid, and a final refit on train + validation, all chosen on validation.
            </p>
            <div className="overflow-x-auto rounded-2xl ring-1 ring-white/5">
              <table className="w-full text-left text-sm">
                <thead className="bg-ink-800 text-xs uppercase tracking-wider text-fog">
                  <tr><th className="p-3">Metric</th><th className="p-3">Before</th><th className="p-3">After</th><th className="p-3">Change</th></tr>
                </thead>
                <tbody className="divide-y divide-white/5 bg-ink-900/40">
                  {rows.map(([label, b, a, kind, higherBetter]) => {
                    const diff = a - b;
                    const good = higherBetter ? diff > 0 : diff < 0;
                    return (
                      <tr key={label}>
                        <td className="p-3">{label}</td>
                        <td className="p-3 font-mono text-mist">{kind === "pct" ? pct(b) : num(b, 4)}</td>
                        <td className="p-3 font-mono font-bold">{kind === "pct" ? pct(a) : num(a, 4)}</td>
                        <td className={`p-3 font-mono ${Math.abs(diff) < 1e-9 ? "text-fog" : good ? "text-teal-300" : "text-accent"}`}>
                          {kind === "pct" ? `${diff >= 0 ? "+" : ""}${(diff * 100).toFixed(1)} pts` : `${diff >= 0 ? "+" : ""}${diff.toFixed(4)}`}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-xs text-fog">
              Majority-class like/dislike guess on these ratings: {pct(after.majority_like_baseline)}. With {cmp.ranking_warm.users} warm users, NDCG differences of a few hundredths are within noise.
            </p>
          </Section>
        );
      })()}

      {tr.credit_grid?.length > 0 && (
        <Section title="Cast & crew as features (v1.2)" id="cast-crew">
          <p className="mb-3 max-w-3xl text-sm text-mist">
            Each movie's cast, director, writers, producers, studio, composer and camera/editing crew (from Wikidata, matched by IMDb id) were added to the
            content model as extra TF-IDF blocks, then the overall weight was tuned on validation like every other setting. Selected weight:{" "}
            <b>{tr.credit_selected?.credit_weight}</b>{tr.credit_selected?.credit_weight === 0 && " — validation did not support using cast & crew for ranking, so the served model keeps them out"}.
          </p>
          <div className="overflow-x-auto rounded-2xl ring-1 ring-white/5">
            <table className="w-full text-left text-sm">
              <caption className="sr-only">Validation results for each cast and crew weight</caption>
              <thead className="bg-ink-800 text-xs uppercase tracking-wider text-fog">
                <tr><th className="p-3">Weight</th><th className="p-3">Content NDCG@10 (selection)</th><th className="p-3">Hybrid NDCG@10 (info)</th><th className="p-3">People features</th></tr>
              </thead>
              <tbody className="divide-y divide-white/5 bg-ink-900/40">
                {tr.credit_grid.map((g: any) => (
                  <tr key={g.credit_weight} className={g.credit_weight === tr.credit_selected?.credit_weight ? "bg-accent/10 font-bold" : ""}>
                    <td className="p-3 font-mono">{g.credit_weight}</td>
                    <td className="p-3 font-mono">{num(g["ndcg@10"], 4)}</td>
                    <td className="p-3 font-mono text-mist">{num(g["hybrid_ndcg@10_info"], 4)}</td>
                    <td className="p-3 font-mono text-mist">{Object.values(g.people_features ?? {}).reduce((a: number, b: any) => a + Number(b), 0).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-fog">
            Validation: {cohorts.validation?.warm_users} warm users. A person becomes a feature only if they appear on {tr.credit_selected?.min_person_df ?? 2}+ training movies.
            Whatever the weight, cast &amp; crew still power person pages, favourite people and the "Same director / Also stars" explanations.
          </p>
        </Section>
      )}

      <Section title="Training & tuning" id="training">
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="rounded-2xl bg-ink-800/70 p-4 ring-1 ring-white/5 text-sm">
            <p className="font-bold">Selected configuration</p>
            <ul className="mt-2 space-y-1 text-mist">
              <li>Matrix factorization: {tr.selected?.n_factors} factors, lr {tr.selected?.lr}, reg {tr.selected?.reg}, best epoch {tr.selected?.best_epoch} of {tr.selected?.epochs_run} (val RMSE {num(tr.selected?.best_val_rmse, 4)})</li>
              <li>Fold-in λ for new users: {man.foldin_lambda}</li>
              <li>Hybrid α = {man.alpha} (0 = pure MF, 1 = pure content), popularity blend β = {man.pop_weight ?? 0}, minimum support = {man.min_support} ratings</li>
              <li>Popularity prior m = {num(man.popularity?.min_votes, 0)} votes (quantile {man.popularity?.min_votes_quantile}),{" "}
                {man.popularity?.half_life_days ? <>recent ratings weighted more (half-life {num(man.popularity.half_life_days, 0)} days)</> : <>no time decay</>}</li>
              {tr.final_refit && (
                <li>Served model refit on train + validation: {tr.final_refit.ratings?.toLocaleString()} ratings, {tr.final_refit.epochs} epochs (all settings chosen on validation first)</li>
              )}
              <li>Content features: {man.content?.n_features} TF-IDF dimensions</li>
              <li className="text-xs">{man.hybrid_selection?.rule}</li>
            </ul>
          </div>
          <div className="overflow-x-auto rounded-2xl ring-1 ring-white/5">
            <table className="w-full text-left text-xs">
              <caption className="p-3 text-left text-sm font-bold">MF grid search (validation RMSE, early stopping)</caption>
              <thead className="bg-ink-800 uppercase tracking-wider text-fog"><tr><th className="p-2">k</th><th className="p-2">lr</th><th className="p-2">reg</th><th className="p-2">Best epoch</th><th className="p-2">Val RMSE</th></tr></thead>
              <tbody className="divide-y divide-white/5 bg-ink-900/40">
                {(tr.grid ?? []).map((g: any) => (
                  <tr key={g.run_id} className={g.run_id === tr.selected?.run_id ? "bg-accent/10 font-bold" : ""}>
                    <td className="p-2">{g.n_factors}</td><td className="p-2">{g.lr}</td><td className="p-2">{g.reg}</td><td className="p-2">{g.best_epoch}</td><td className="p-2 font-mono">{num(g.best_val_rmse, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </Section>

      <Section title="Charts" id="charts">
        <div className="grid gap-4 md:grid-cols-2">
          {d.figures.filter((f) => FIGURES[f]).map((f) => (
            <figure key={f} className="overflow-hidden rounded-2xl bg-white ring-1 ring-white/5">
              <a href={figureUrl(f)} target="_blank" rel="noreferrer"><img src={figureUrl(f)} alt={FIGURES[f]} loading="lazy" className="w-full" /></a>
              <figcaption className="bg-ink-800 px-3 py-2 text-xs text-mist">{FIGURES[f]}</figcaption>
            </figure>
          ))}
        </div>
      </Section>

      <Section title="Limitations" icon={<AlertTriangle className="h-5 w-5 text-amber-300" aria-hidden />} id="limitations">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-mist">
          <li>The global chronological split leaves small evaluation cohorts ({cohorts.validation?.warm_users} warm validation users, {cohorts.test?.warm_users} warm test users), so differences between models carry wide uncertainty.</li>
          <li>Most users active in the validation/test periods are new users; for them every model falls back to popularity.</li>
          <li>Popularity remains a strong baseline on MovieLens top-K metrics — the hybrid is offered for personalisation, not because it wins every metric.</li>
          <li>The deployed model is the evaluated one (trained on ratings before {split.train_cutoff_utc?.slice(0, 10)}); later ratings and movies are scored by content only until retraining.</li>
          <li>Moods are a hand-written genre heuristic, not emotion recognition. Ratings from app users are never mixed with MovieLens users.</li>
          <li>Without a TMDB token the catalog has no posters, plots or runtimes; illustrated placeholders are shown instead.</li>
        </ul>
      </Section>
    </div>
  );
}
