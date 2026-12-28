import { ChevronLeft, ChevronRight, Search, SlidersHorizontal, X } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router";
import PosterCard from "../components/PosterCard";
import { EmptyState, ErrorState, GridSkeleton } from "../components/States";
import { api, type MovieQuery } from "../lib/api";
import { countryName, DRAMA_LABELS } from "../lib/format";
import { useDebounced, useDocumentTitle, useQuery } from "../lib/hooks";

const SORTS = [
  { v: "popularity", l: "Most rated" },
  { v: "rating", l: "Highest rated" },
  { v: "year", l: "Newest" },
  { v: "soonest", l: "Release date (soonest)" },
  { v: "title", l: "Title A–Z" },
  { v: "trending", l: "TMDB popularity" },
  { v: "box_office", l: "Box office" },
  { v: "coverage", l: "Most covered on Wikipedia" },
] as const;

/** The view switch sets the URL filters below it. */
const VIEWS = [
  { v: "all", l: "Everything", kind: "", release: "", sort: "" },
  { v: "movie", l: "Movies", kind: "movie", release: "", sort: "" },
  { v: "latest", l: "Latest releases", kind: "", release: "latest", sort: "coverage" },
  { v: "upcoming", l: "Coming soon", kind: "", release: "upcoming", sort: "soonest" },
  { v: "series", l: "Asian TV dramas", kind: "series", release: "", sort: "coverage" },
] as const;

export default function Explore() {
  useDocumentTitle("Explore");
  const reduce = useReducedMotion();
  const [params, setParams] = useSearchParams();
  const [text, setText] = useState(params.get("q") ?? "");
  const debounced = useDebounced(text, 300);
  const genres = params.getAll("genre");
  const sort = (params.get("sort") ?? "popularity") as MovieQuery["sort"];
  const page = Number(params.get("page") ?? 1);
  const yearMin = params.get("year_min");
  const yearMax = params.get("year_max");
  const runtimeMax = params.get("runtime_max");
  const international = params.get("international") === "true";
  const kind = (params.get("kind") ?? "") as "" | "movie" | "series";
  const release = (params.get("release") ?? "") as "" | "latest" | "upcoming";
  const view = release || kind || "all";
  const country = params.get("country") ?? "";
  // titles without a poster are hidden while browsing, but a search always covers everything
  const posterless = params.get("posterless") === "true" || !!params.get("q");
  const [showFilters, setShowFilters] = useState(genres.length > 0 || !!yearMin || !!yearMax || international || !!country);

  const setParam = (k: string, v: string | null) => {
    const p = new URLSearchParams(params);
    if (v === null || v === "") p.delete(k);
    else p.set(k, v);
    if (k !== "page") p.delete("page");
    setParams(p, { replace: true });
  };

  useEffect(() => {
    if ((params.get("q") ?? "") !== debounced) setParam("q", debounced || null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [debounced]);

  // keep the box in sync when the navbar search changes the URL
  useEffect(() => {
    const q = params.get("q") ?? "";
    if (q !== debounced) setText(q);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params.get("q")]);

  const genreList = useQuery((s) => api.genres(s), []);
  const query: MovieQuery = {
    q: params.get("q") ?? undefined, genre: genres, sort, page, page_size: 24,
    year_min: yearMin ? Number(yearMin) : null, year_max: yearMax ? Number(yearMax) : null,
    runtime_max: runtimeMax ? Number(runtimeMax) : null,
    international: international || undefined,
    collection: params.get("collection") ?? undefined,
    kind: kind || undefined,
    country: country || undefined,
    release: release || undefined,
    has_poster: posterless ? undefined : true,
  };
  const countries = useQuery((s) => api.countries(s), []);
  const res = useQuery((s) => api.movies(query, s), [params.toString()]);

  const toggleGenre = (g: string) => {
    const p = new URLSearchParams(params);
    const cur = p.getAll("genre");
    p.delete("genre");
    (cur.includes(g) ? cur.filter((x) => x !== g) : [...cur, g]).forEach((x) => p.append("genre", x));
    p.delete("page");
    setParams(p, { replace: true });
  };

  return (
    <div className="pb-6 pt-4">
      <h1 className="text-3xl font-black tracking-tight sm:text-4xl">Explore the catalog</h1>
      <p className="mt-1 text-sm text-fog">Films from around the world and Asian TV dramas, from MovieLens, Wikidata and Wikipedia{res.data?.source === "local+tmdb" ? ", plus live TMDB results" : ""}. Search by title, or by an actor or director's name.</p>

      <div role="radiogroup" aria-label="What to show" className="no-scrollbar mt-4 flex w-fit max-w-full overflow-x-auto rounded-xl bg-ink-800 p-1 ring-1 ring-white/10">
        {VIEWS.map((k) => (
          <button key={k.v} role="radio" aria-checked={view === k.v}
            onClick={() => {
              const p = new URLSearchParams(params);
              for (const key of ["kind", "release", "sort"] as const) {
                if (k[key]) p.set(key, k[key]); else p.delete(key);
              }
              for (const key of ["country", "collection", "page"]) p.delete(key);
              setParams(p, { replace: true });
            }}
            className={`shrink-0 rounded-lg px-3.5 py-2 text-sm font-bold transition-colors duration-150 ${view === k.v ? "bg-accent text-white" : "text-mist hover:text-white"}`}>
            {k.l}
          </button>
        ))}
      </div>

      <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <label htmlFor="explore-search" className="sr-only">Search by title</label>
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-fog" aria-hidden />
          <input id="explore-search" value={text} onChange={(e) => setText(e.target.value)} placeholder="Title or person, e.g. Interstellar, Crash Landing on You, Tom Hanks"
            className="h-12 w-full rounded-xl bg-ink-800 pl-10 pr-10 text-sm ring-1 ring-white/10 placeholder:text-fog focus:outline-none focus:ring-2 focus:ring-accent/70" />
          {text && (
            <button onClick={() => setText("")} aria-label="Clear search" className="absolute right-2 top-1/2 grid h-8 w-8 -translate-y-1/2 place-items-center text-fog hover:text-white">
              <X className="h-4 w-4" aria-hidden />
            </button>
          )}
        </div>
        <div className="flex gap-2">
          <label className="sr-only" htmlFor="sort">Sort by</label>
          <select id="sort" value={sort} onChange={(e) => setParam("sort", e.target.value)}
            className="h-12 rounded-xl bg-ink-800 px-3 text-sm font-semibold ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-accent/70">
            {SORTS.map((s) => <option key={s.v} value={s.v}>{s.l}</option>)}
          </select>
          <button onClick={() => setShowFilters((s) => !s)} aria-expanded={showFilters} aria-controls="filters"
            className={`inline-flex h-12 items-center gap-2 rounded-xl px-4 text-sm font-bold ring-1 ring-white/10 ${showFilters ? "bg-ink-600" : "bg-ink-800 hover:bg-ink-700"}`}>
            <SlidersHorizontal className="h-4 w-4" aria-hidden /> Filters{genres.length ? ` (${genres.length})` : ""}
          </button>
        </div>
      </div>

      <AnimatePresence initial={false}>
        {showFilters && (
          <motion.div id="filters" initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }}
            transition={{ duration: reduce ? 0 : 0.25 }} className="overflow-hidden">
            <div className="mt-3 space-y-4 rounded-2xl bg-ink-800/60 p-4 ring-1 ring-white/5">
              <fieldset>
                <legend className="mb-2 text-xs font-bold uppercase tracking-wider text-fog">Genres (all must match)</legend>
                <div className="flex flex-wrap gap-2">
                  {(genreList.data ?? []).map((g) => {
                    const on = genres.includes(g);
                    return (
                      <button key={g} onClick={() => toggleGenre(g)} aria-pressed={on}
                        className={`rounded-full px-3 py-1.5 text-xs font-bold ring-1 transition-colors duration-150 ${on ? "bg-accent ring-accent" : "bg-ink-700 ring-white/10 hover:bg-ink-600"}`}>
                        {g}
                      </button>
                    );
                  })}
                </div>
              </fieldset>
              <div className="flex flex-wrap gap-4">
                <label className="text-xs font-bold uppercase tracking-wider text-fog">From year
                  <input type="number" min={1890} max={2100} value={yearMin ?? ""} onChange={(e) => setParam("year_min", e.target.value)}
                    className="mt-1 block h-10 w-28 rounded-lg bg-ink-700 px-3 text-sm font-normal text-white ring-1 ring-white/10" />
                </label>
                <label className="text-xs font-bold uppercase tracking-wider text-fog">To year
                  <input type="number" min={1890} max={2100} value={yearMax ?? ""} onChange={(e) => setParam("year_max", e.target.value)}
                    className="mt-1 block h-10 w-28 rounded-lg bg-ink-700 px-3 text-sm font-normal text-white ring-1 ring-white/10" />
                </label>
                <label className="text-xs font-bold uppercase tracking-wider text-fog">Max runtime (min)
                  <input type="number" min={30} max={400} step={10} value={runtimeMax ?? ""} onChange={(e) => setParam("runtime_max", e.target.value)}
                    className="mt-1 block h-10 w-32 rounded-lg bg-ink-700 px-3 text-sm font-normal text-white ring-1 ring-white/10" />
                </label>
                <label className="text-xs font-bold uppercase tracking-wider text-fog">Country
                  <select value={country} onChange={(e) => setParam("country", e.target.value)}
                    className="mt-1 block h-10 w-48 rounded-lg bg-ink-700 px-3 text-sm font-normal normal-case text-white ring-1 ring-white/10">
                    <option value="">{kind === "series" ? "All (no Thai dramas)" : "All countries"}</option>
                    {kind === "series"
                      ? Object.entries(DRAMA_LABELS).map(([code, label]) => <option key={code} value={code}>{label}</option>)
                      : (countries.data ?? []).map((c) => <option key={c.code} value={c.code}>{countryName(c.code)} ({c.count.toLocaleString()})</option>)}
                  </select>
                </label>
                <label className="flex items-center gap-2 self-end pb-2.5 text-sm font-semibold text-mist">
                  <input type="checkbox" checked={international} onChange={(e) => setParam("international", e.target.checked ? "true" : null)}
                    className="h-4 w-4 accent-[var(--color-accent)]" />
                  International only
                </label>
                <label className="flex items-center gap-2 self-end pb-2.5 text-sm font-semibold text-mist">
                  <input type="checkbox" checked={posterless} disabled={!!params.get("q")} onChange={(e) => setParam("posterless", e.target.checked ? "true" : null)}
                    className="h-4 w-4 accent-[var(--color-accent)]" />
                  Include titles without a poster
                </label>
                {(genres.length > 0 || yearMin || yearMax || runtimeMax || international || country) && (
                  <button onClick={() => setParams(new URLSearchParams(params.get("q") ? { q: params.get("q")! } : {}), { replace: true })}
                    className="self-end text-sm font-semibold text-accent-300 hover:underline">Clear filters</button>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="mt-6 min-h-[60vh]" aria-live="polite" aria-busy={res.loading}>
        {res.data && (
          <p className="mb-4 text-sm text-fog">
            {res.data.total.toLocaleString()} {kind === "series" ? "drama" : kind === "movie" ? "movie" : "title"}{res.data.total === 1 ? "" : "s"}
            {res.data.notes.map((n) => <span key={n} className="ml-2 text-amber-200">· {n}</span>)}
          </p>
        )}
        {res.error ? (
          <ErrorState error={res.error} onRetry={res.reload} />
        ) : !res.data ? (
          <GridSkeleton count={18} />
        ) : res.data.items.length === 0 ? (
          <EmptyState title="Nothing found">
            Nothing matches “{params.get("q")}” with these filters. Check the spelling, remove a filter, or try the original title.
          </EmptyState>
        ) : (
          <motion.ul key={params.toString()} initial={{ opacity: 0 }} animate={{ opacity: res.loading ? 0.6 : 1 }} transition={{ duration: 0.2 }}
            className="grid grid-cols-2 gap-x-4 gap-y-7 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
            {res.data.items.map((m, i) => (
              <li key={m.id}><PosterCard movie={m} index={i} /></li>
            ))}
          </motion.ul>
        )}
        {res.data && res.data.pages > 1 && (
          <nav aria-label="Pagination" className="mt-10 flex items-center justify-center gap-3">
            <button disabled={page <= 1} onClick={() => setParam("page", String(page - 1))} aria-label="Previous page"
              className="grid h-10 w-10 place-items-center rounded-xl bg-ink-800 ring-1 ring-white/10 disabled:opacity-30"><ChevronLeft className="h-4 w-4" aria-hidden /></button>
            <span className="text-sm text-mist">Page <b>{page}</b> of {res.data.pages}</span>
            <button disabled={page >= res.data.pages} onClick={() => setParam("page", String(page + 1))} aria-label="Next page"
              className="grid h-10 w-10 place-items-center rounded-xl bg-ink-800 ring-1 ring-white/10 disabled:opacity-30"><ChevronRight className="h-4 w-4" aria-hidden /></button>
          </nav>
        )}
      </div>
    </div>
  );
}
