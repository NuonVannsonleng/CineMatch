import { ArrowLeft, Clapperboard, ExternalLink, Info, PlayCircle, Star } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { Link, useNavigate, useParams } from "react-router";
import FallbackArt from "../components/FallbackArt";
import Poster from "../components/Poster";
import { RecRail } from "../components/RecViews";
import StarRating from "../components/StarRating";
import { ErrorState } from "../components/States";
import { useToast } from "../components/Toast";
import WatchlistButton from "../components/WatchlistButton";
import { api } from "../lib/api";
import { countryName, kindLabel, releaseLabel, runtimeLabel } from "../lib/format";
import { useDocumentTitle, useQuery } from "../lib/hooks";
import { useSession } from "../lib/session";
import type { RecResponse } from "../lib/types";

function initials(name: string): string {
  const parts = name.split(/\s+/).filter(Boolean);
  return ((parts[0]?.[0] ?? "") + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}

export default function MovieDetail() {
  const id = Number(useParams().id);
  const reduce = useReducedMotion();
  const nav = useNavigate();
  const toast = useToast();
  const { user, ratings, rate, unrate, profileVersion } = useSession();
  const movie = useQuery((s) => api.movie(id, s), [id, user?.id]);
  const similar = useQuery((s) => api.similar(id, 16, s), [id]);
  // for a drama, a second rail limited to other series
  const isSeries = movie.data?.kind === "series";
  const similarSeries = useQuery((s) => (isSeries ? api.similar(id, 16, s, "series") : Promise.resolve(null)), [id, isSeries]);
  const m = movie.data;
  useDocumentTitle(m?.title ?? "Movie");

  if (movie.error) return <div className="py-10"><ErrorState error={movie.error} onRetry={movie.reload} /></div>;
  if (!m)
    return (
      <div className="pt-4" role="status" aria-label="Loading movie">
        <div className="skeleton aspect-[16/7] rounded-3xl" />
        <div className="skeleton mt-6 h-10 w-1/2 rounded" />
      </div>
    );

  const myRating = ratings.get(m.id) ?? m.user_rating ?? null;
  const slide = (i: number) => ({
    initial: reduce ? { opacity: 0 } : { opacity: 0, x: -16 },
    animate: { opacity: 1, x: 0 },
    transition: { duration: reduce ? 0.15 : 0.45, delay: reduce ? 0 : 0.15 + i * 0.06, ease: [0.22, 1, 0.36, 1] as const },
  });
  const asRec = (d: { model_version: string; items: RecResponse["items"] } | null | undefined): RecResponse | undefined => d ? {
    model_version: d.model_version, mode_requested: "content", mode_used: "content", fallback: false, fallback_reason: null,
    alpha: null, items: d.items, notes: [], latency_ms: 0,
  } : undefined;
  const similarData = asRec(similar.data);
  const kl = kindLabel(m);
  const castGroup = m.credits.find((g) => g.group === "cast");
  const crewGroups = m.credits.filter((g) => g.group !== "cast");

  return (
    <article className="pb-6 pt-2">
      {/* backdrop crossfades in; poster scales up into place (crossfade transition from the card) */}
      <div className="relative -mx-4 overflow-hidden sm:mx-0 sm:rounded-3xl">
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: reduce ? 0.15 : 0.6 }} className="absolute inset-0">
          {m.backdrop_url ? (
            <img src={m.backdrop_url} alt="" className="h-full w-full object-cover opacity-60" />
          ) : m.poster_url ? (
            <img src={m.poster_url} alt="" aria-hidden className="h-full w-full scale-125 object-cover opacity-40 blur-2xl" />
          ) : (
            <div className="h-full w-full opacity-50"><FallbackArt title={m.title} year={m.year} variant="backdrop" /></div>
          )}
        </motion.div>
        <div className="absolute inset-0 bg-gradient-to-t from-ink via-ink/80 to-ink/30" />
        <div className="relative flex flex-col gap-6 px-4 pb-8 pt-6 sm:flex-row sm:items-end sm:gap-10 sm:px-10 sm:pb-10 sm:pt-24">
          <button onClick={() => (window.history.length > 1 ? nav(-1) : nav("/"))} className="absolute left-4 top-4 inline-flex items-center gap-1 rounded-lg bg-ink/70 px-2.5 py-1.5 text-xs font-semibold ring-1 ring-white/10 backdrop-blur hover:bg-ink-700 sm:left-6 sm:top-6">
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden /> Back
          </button>
          <motion.div initial={{ opacity: 0, scale: reduce ? 1 : 0.94 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: reduce ? 0.15 : 0.5, ease: [0.22, 1, 0.36, 1] }}
            className="mt-8 w-40 shrink-0 overflow-hidden rounded-2xl shadow-2xl shadow-black/50 ring-1 ring-white/10 sm:mt-0 sm:w-56">
            <Poster url={m.poster_url} title={m.title} year={m.year} eager sizes="224px" />
          </motion.div>
          <div className="min-w-0 flex-1">
            <motion.p {...slide(0)} className="text-xs font-extrabold uppercase tracking-[0.2em] text-accent">{m.genres.join(" · ") || "Uncategorised"}</motion.p>
            <motion.h1 {...slide(1)} className="mt-2 text-3xl font-black leading-tight tracking-tight sm:text-5xl">{m.title}</motion.h1>
            {m.alt_title && <motion.p {...slide(1)} className="mt-1 text-sm italic text-fog">{m.alt_title}</motion.p>}
            <motion.div {...slide(2)} className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm text-mist">
              {kl && <span className="rounded-md bg-teal-400/15 px-2 py-0.5 text-xs font-bold uppercase tracking-wide text-teal-200 ring-1 ring-teal-300/30">{kl}</span>}
              {m.upcoming && <span className="rounded-md bg-accent/20 px-2 py-0.5 text-xs font-bold uppercase tracking-wide text-accent-300 ring-1 ring-accent/40">Not released yet</span>}
              {(m.release_date || m.year) && <span>{releaseLabel(m.release_date) ?? m.year}</span>}
              {!isSeries && m.country && <span>{countryName(m.country)}</span>}
              {m.episodes && <span>{m.episodes} episodes</span>}
              {m.runtime && <span>{runtimeLabel(m.runtime)}</span>}
              {m.original_language && <span className="uppercase">{m.original_language}</span>}
              {m.community_rating != null && (
                <span className="inline-flex items-center gap-1 rounded-md bg-ink-700/80 px-2 py-1 ring-1 ring-white/10" title="Bayesian-smoothed average of MovieLens training ratings">
                  <Star className="h-3.5 w-3.5 fill-amber-300 text-amber-300" aria-hidden />
                  <b>{m.community_rating.toFixed(2)}</b>/5 MovieLens · {m.community_rating_count} ratings
                </span>
              )}
              {m.tmdb_vote_average != null && m.tmdb_vote_count ? (
                <span className="inline-flex items-center gap-1 rounded-md bg-ink-700/80 px-2 py-1 ring-1 ring-white/10" title="TMDB user score on a 0–10 scale">
                  <b>{m.tmdb_vote_average.toFixed(1)}</b>/10 TMDB · {m.tmdb_vote_count.toLocaleString()} votes
                </span>
              ) : null}
            </motion.div>
            {m.tagline && <motion.p {...slide(3)} className="mt-3 text-lg italic text-mist">“{m.tagline}”</motion.p>}
            <motion.div {...slide(4)} className="mt-5 flex flex-wrap items-center gap-3">
              <a href="#similar" className="inline-flex items-center gap-2 rounded-xl bg-accent px-5 py-2.5 text-sm font-bold hover:bg-accent-600">
                <Clapperboard className="h-4 w-4" aria-hidden /> {isSeries ? "Similar titles" : "Similar movies"}
              </a>
              <WatchlistButton movieId={m.id} title={m.title} variant="full" />
              {m.trailer_url && (
                <a href={m.trailer_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-2 rounded-xl bg-ink-700/90 px-4 py-2.5 text-sm font-bold ring-1 ring-white/10 hover:bg-ink-600">
                  <PlayCircle className="h-4 w-4" aria-hidden /> Official trailer
                </a>
              )}
            </motion.div>
          </div>
        </div>
      </div>

      <div className="mt-8 grid gap-8 lg:grid-cols-[1fr_340px]">
        <div className="space-y-6">
          <section>
            <h2 className="text-lg font-extrabold">Overview</h2>
            <p className="mt-2 max-w-3xl leading-relaxed text-mist">
              {m.overview ?? "No plot summary is available for this title yet."}
            </p>
            {m.overview && m.overview_source === "wikipedia" && m.wikipedia_url && (
              <p className="mt-2 text-xs text-fog">
                Summary from <a href={m.wikipedia_url} target="_blank" rel="noreferrer" className="font-semibold text-teal-300 hover:underline">Wikipedia</a>, licensed CC BY-SA 4.0.
              </p>
            )}
          </section>
          {m.credits.length > 0 ? (
            <section aria-labelledby="credits-heading">
              <h2 id="credits-heading" className="text-lg font-extrabold">Cast &amp; crew</h2>
              {castGroup && (
                <ul className="mt-3 flex flex-wrap gap-2" aria-label="Cast">
                  {castGroup.people.map((p) => (
                    <li key={p.id}>
                      <Link to={`/person/${p.id}`} className="inline-flex items-center gap-2 rounded-full bg-ink-800 py-1 pl-1 pr-3 text-sm font-semibold ring-1 ring-white/10 transition-colors hover:bg-ink-700 hover:ring-white/20">
                        <span aria-hidden className="grid h-7 w-7 place-items-center rounded-full bg-accent/20 text-[11px] font-black text-accent-300">{initials(p.name)}</span>
                        {p.name}
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
              <dl className="mt-4 grid gap-x-6 gap-y-3 sm:grid-cols-2">
                {crewGroups.map((g) => (
                  <div key={g.group}>
                    <dt className="text-xs font-bold uppercase tracking-wider text-fog">{g.label}</dt>
                    <dd className="mt-0.5 text-sm">
                      {g.people.map((p, i) => (
                        <span key={p.id}>
                          {i > 0 && ", "}
                          <Link to={`/person/${p.id}`} className="font-semibold text-mist hover:text-white hover:underline" title={p.role ?? undefined}>{p.name}</Link>
                        </span>
                      ))}
                    </dd>
                  </div>
                ))}
                {m.box_office_usd != null && <div><dt className="text-xs font-bold uppercase tracking-wider text-fog">Worldwide box office</dt><dd className="mt-0.5 text-sm">${(m.box_office_usd / 1e6).toLocaleString(undefined, { maximumFractionDigits: 0 })} million <span className="text-xs text-fog">(Wikidata)</span></dd></div>}
              </dl>
              <p className="mt-3 text-xs text-fog">Cast &amp; crew from <a href="https://www.wikidata.org/" target="_blank" rel="noreferrer" className="font-semibold text-teal-300 hover:underline">Wikidata</a> (CC0), matched by ID. Select a name to see their other titles.</p>
            </section>
          ) : (m.director || m.cast.length > 0 || m.box_office_usd != null) && (
            <section className="grid gap-4 sm:grid-cols-2">
              {m.director && <div><h3 className="text-xs font-bold uppercase tracking-wider text-fog">Director</h3><p className="mt-1">{m.director}</p></div>}
              {m.box_office_usd != null && <div><h3 className="text-xs font-bold uppercase tracking-wider text-fog">Worldwide box office</h3><p className="mt-1">${(m.box_office_usd / 1e6).toLocaleString(undefined, { maximumFractionDigits: 0 })} million <span className="text-xs text-fog">(Wikidata)</span></p></div>}
              {m.cast.length > 0 && <div><h3 className="text-xs font-bold uppercase tracking-wider text-fog">Cast</h3><p className="mt-1">{m.cast.join(", ")}</p></div>}
            </section>
          )}
          {m.keywords.length > 0 && (
            <ul className="flex flex-wrap gap-2" aria-label="Keywords">
              {m.keywords.slice(0, 12).map((k) => <li key={k} className="rounded-full bg-ink-800 px-2.5 py-1 text-xs text-mist ring-1 ring-white/5">{k}</li>)}
            </ul>
          )}
        </div>
        <aside className="h-fit space-y-4 rounded-2xl bg-ink-800/70 p-5 ring-1 ring-white/5">
          <h2 className="text-lg font-extrabold">Your rating</h2>
          {user ? (
            <>
              <StarRating
                label={`Your rating for ${m.title}`}
                value={myRating}
                onCommit={async (v) => {
                  const r = await rate(m.id, v);
                  if (!r.collaborative_ready) toast(`Saved. Rate ${r.min_ratings_for_collaborative - Math.min(r.total_ratings, r.min_ratings_for_collaborative)} more to unlock collaborative picks.`, "success");
                }}
                onClear={() => unrate(m.id)}
              />
              <p className="text-xs text-fog">Your scale: 0.5–5 stars (same as MovieLens). Saving refreshes your recommendations.</p>
            </>
          ) : (
            <p className="text-sm text-mist"><Link to={`/login?next=/movie/${m.id}`} className="font-bold text-accent-300 hover:underline">Sign in</Link> to rate this movie and personalise your picks.</p>
          )}
          <div className="border-t border-white/5 pt-4 text-xs text-fog">
            <p className="flex gap-1.5"><Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
              {m.in_model ? "This movie has trained collaborative-filtering factors."
                : isSeries ? "A TV drama outside the MovieLens rating data: CineMatch ranks it by content similarity only."
                : "Not in the training data: CineMatch can only rank it by content similarity."}
            </p>
            <div className="mt-3 flex flex-wrap gap-3">
              {m.tmdb_url && <a href={m.tmdb_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-semibold text-teal-300 hover:underline">TMDB <ExternalLink className="h-3 w-3" aria-hidden /></a>}
              {m.wikipedia_url && <a href={m.wikipedia_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-semibold text-teal-300 hover:underline">Wikipedia <ExternalLink className="h-3 w-3" aria-hidden /></a>}
              {m.imdb_url && <a href={m.imdb_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-semibold text-teal-300 hover:underline">IMDb <ExternalLink className="h-3 w-3" aria-hidden /></a>}
            </div>
          </div>
        </aside>
      </div>

      <div className="mt-12 scroll-mt-20 space-y-10" id="similar" key={profileVersion}>
        {isSeries && (
          <RecRail title={`More dramas like ${m.title}`} subtitle="Content-based similarity, limited to TV series"
            data={asRec(similarSeries.data)} error={similarSeries.error} loading={similarSeries.loading} onRetry={similarSeries.reload} showMeta={false} />
        )}
        <RecRail title={`Because you're looking at ${m.title}`} subtitle="Content-based: TF-IDF of genres, training-period tags and era, ranked by cosine similarity"
          data={similarData} error={similar.error} loading={similar.loading} onRetry={similar.reload} showMeta={false} />
      </div>
    </article>
  );
}
