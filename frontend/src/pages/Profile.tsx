import { Check, Heart, LogOut, Search } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router";
import PeoplePicker from "../components/PeoplePicker";
import Poster from "../components/Poster";
import PosterCard from "../components/PosterCard";
import { ModeSwitch, RecGrid } from "../components/RecViews";
import StarRating from "../components/StarRating";
import { EmptyState, ErrorState, GridSkeleton } from "../components/States";
import { useToast } from "../components/Toast";
import { api } from "../lib/api";
import { useDebounced, useDocumentTitle, useQuery } from "../lib/hooks";
import { useSession } from "../lib/session";
import type { MovieCard, Mode, PersonRef } from "../lib/types";

const MIN_RATINGS = 5;

function GenrePicker({ value, onChange, options }: { value: string[]; onChange: (v: string[]) => void; options: string[] }) {
  return (
    <div className="flex flex-wrap gap-2">
      {options.map((g) => {
        const on = value.includes(g);
        return (
          <button key={g} type="button" aria-pressed={on} onClick={() => onChange(on ? value.filter((x) => x !== g) : [...value, g])}
            className={`inline-flex items-center gap-1 rounded-full px-3 py-1.5 text-xs font-bold ring-1 transition-colors duration-150 ${on ? "bg-accent ring-accent" : "bg-ink-700 ring-white/10 hover:bg-ink-600"}`}>
            {on && <Check className="h-3 w-3" aria-hidden />}{g}
          </button>
        );
      })}
    </div>
  );
}

function RateTile({ movie }: { movie: MovieCard }) {
  const { ratings, rate } = useSession();
  return (
    <div className="flex gap-3 rounded-2xl bg-ink-800/70 p-3 ring-1 ring-white/5">
      <Link to={`/movie/${movie.id}`} className="w-16 shrink-0 overflow-hidden rounded-lg"><Poster url={movie.poster_url} title={movie.title} year={movie.year} sizes="64px" /></Link>
      <div className="min-w-0">
        <p className="line-clamp-1 font-bold">{movie.title}</p>
        <p className="text-xs text-fog">{movie.year} · {movie.genres.slice(0, 2).join(", ")}</p>
        <div className="mt-1"><StarRating size="sm" label={`Rate ${movie.title}`} value={ratings.get(movie.id) ?? null} onCommit={(v) => rate(movie.id, v)} /></div>
      </div>
    </div>
  );
}

function Onboarding({ initialGenres, initialPeople, onDone }: { initialGenres: string[]; initialPeople: PersonRef[]; onDone: () => void }) {
  const reduce = useReducedMotion();
  const toast = useToast();
  const { ratings, bumpProfile } = useSession();
  const genres = useQuery((s) => api.genres(s), []);
  const [step, setStep] = useState(initialGenres.length ? 2 : 1);
  const [fav, setFav] = useState<string[]>(initialGenres);
  const [people, setPeople] = useState<PersonRef[]>(initialPeople);
  const [q, setQ] = useState("");
  const dq = useDebounced(q, 300);
  const pick = useQuery((s) => (dq ? api.movies({ q: dq, page_size: 12 }, s).then((p) => p.items) : api.popular(24, fav[0], s).then((r) => r.items.map((i) => i.movie))), [dq, fav.join("|")]);
  const pool2 = useQuery((s) => (fav[1] && !dq ? api.popular(12, fav[1], s).then((r) => r.items.map((i) => i.movie)) : Promise.resolve([] as MovieCard[])), [dq, fav.join("|")]);
  const pool = [...(pick.data ?? []), ...(pool2.data ?? [])].filter((m, i, a) => a.findIndex((x) => x.id === m.id) === i);

  async function saveGenres() {
    try {
      await api.savePreferences({ favorite_genres: fav, favorite_people: people });
      bumpProfile();
      setStep(2);
    } catch (e) {
      toast((e as Error).message, "error");
    }
  }
  async function finish() {
    await api.savePreferences({ favorite_genres: fav, onboarding_completed: true });
    bumpProfile();
    onDone();
  }
  const n = ratings.size;
  return (
    <section className="rounded-3xl bg-gradient-to-br from-ink-800 to-ink-900 p-5 ring-1 ring-white/5 sm:p-8" aria-labelledby="onb-title">
      <p className="text-xs font-extrabold uppercase tracking-[0.2em] text-accent">Step {step} of 2</p>
      <h2 id="onb-title" className="mt-1 text-2xl font-black">{step === 1 ? "Which genres do you love?" : `Rate at least ${MIN_RATINGS} movies you've seen`}</h2>
      <AnimatePresence mode="wait">
        {step === 1 ? (
          <motion.div key="s1" initial={{ opacity: 0, x: reduce ? 0 : 20 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: reduce ? 0 : -20 }} transition={{ duration: 0.25 }}>
            <p className="mb-4 mt-1 text-sm text-fog">These build your content profile immediately — before you've rated anything.</p>
            <GenrePicker value={fav} onChange={setFav} options={genres.data ?? []} />
            <h3 className="mb-2 mt-6 text-sm font-extrabold">Optional: favourite actors, directors or other cast &amp; crew</h3>
            <PeoplePicker value={people} onChange={setPeople} />
            <button disabled={!fav.length && !people.length} onClick={saveGenres} className="mt-6 rounded-xl bg-accent px-5 py-2.5 text-sm font-bold hover:bg-accent-600 disabled:opacity-40">Continue</button>
          </motion.div>
        ) : (
          <motion.div key="s2" initial={{ opacity: 0, x: reduce ? 0 : 20 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
            <div className="mt-2 flex flex-wrap items-center gap-3">
              <div className="h-2 w-48 overflow-hidden rounded-full bg-ink-700" role="progressbar" aria-valuemin={0} aria-valuemax={MIN_RATINGS} aria-valuenow={Math.min(n, MIN_RATINGS)} aria-label="Ratings progress">
                <motion.div className="h-full bg-teal" animate={{ width: `${Math.min(100, (n / MIN_RATINGS) * 100)}%` }} />
              </div>
              <span className="text-sm text-mist">{n} / {MIN_RATINGS} rated</span>
              <button onClick={() => setStep(1)} className="text-xs text-fog underline">Change genres</button>
            </div>
            <div className="relative mt-4 max-w-md">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-fog" aria-hidden />
              <label htmlFor="onb-search" className="sr-only">Search for a movie to rate</label>
              <input id="onb-search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search for a favourite…"
                className="h-11 w-full rounded-xl bg-ink-700 pl-10 pr-3 text-sm ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-accent/70" />
            </div>
            {pick.error ? <div className="mt-4"><ErrorState error={pick.error} onRetry={pick.reload} compact /></div> : (
              <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {pick.loading && !pool.length ? Array.from({ length: 6 }, (_, i) => <div key={i} className="skeleton h-28 rounded-2xl" />) : pool.map((m) => <RateTile key={m.id} movie={m} />)}
              </div>
            )}
            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button onClick={finish} disabled={n < MIN_RATINGS} className="rounded-xl bg-accent px-5 py-2.5 text-sm font-bold hover:bg-accent-600 disabled:opacity-40">
                See my recommendations
              </button>
              {n < MIN_RATINGS && (
                <button onClick={finish} className="text-sm text-fog underline">Skip for now (you'll get genre-based picks)</button>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}

function MyRecommendations({ defaultMode }: { defaultMode?: string }) {
  const { profileVersion } = useSession();
  const [mode, setMode] = useState<Mode | null>(null);
  const q = useQuery((s) => api.myRecommendations({ mode, k: 18 }, s), [mode, profileVersion]);
  return (
    <section aria-labelledby="recs-title" className="scroll-mt-20" id="recommendations">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="recs-title" className="text-2xl font-black">Your recommendations</h2>
          <p className="text-sm text-fog">Switch models to compare how each one ranks the catalog for you.</p>
        </div>
        <ModeSwitch value={mode ?? (q.data?.mode_requested as Mode) ?? null} onChange={setMode} recommended={defaultMode} />
      </div>
      <div className="mt-4"><RecGrid data={q.data} loading={q.loading} error={q.error} onRetry={q.reload} /></div>
    </section>
  );
}

export default function Profile() {
  useDocumentTitle("My profile");
  const { user, logout, ratings, rate, unrate, profileVersion, bumpProfile } = useSession();
  const nav = useNavigate();
  const toast = useToast();
  const prefs = useQuery((s) => api.preferences(s), [user?.id]);
  const genres = useQuery((s) => api.genres(s), []);
  const history = useQuery((s) => api.ratings(s), [profileVersion]);
  const watch = useQuery((s) => api.watchlist(s), [user?.id, profileVersion]);
  const metrics = useQuery((s) => api.metrics(s), []);
  const [editing, setEditing] = useState<string[] | null>(null);
  const [editingPeople, setEditingPeople] = useState<PersonRef[] | null>(null);
  const [onboarding, setOnboarding] = useState(false);
  const { watchlist } = useSession();
  useEffect(() => watch.reload(), [watchlist.size]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (prefs.data && !prefs.data.onboarding_completed) setOnboarding(true);
  }, [prefs.data]);

  if (!user) return null;
  const defaultMode = metrics.data?.manifest?.default_personalized_mode as string | undefined;

  return (
    <div className="space-y-12 pb-6 pt-4">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-xs font-extrabold uppercase tracking-[0.2em] text-accent">My profile</p>
          <h1 className="text-3xl font-black">{user.display_name || user.email.split("@")[0]}</h1>
          <p className="text-sm text-fog">{user.email} · {ratings.size} ratings · {watchlist.size} in My List</p>
        </div>
        <div className="flex gap-2">
          {!onboarding && <button onClick={() => setOnboarding(true)} className="rounded-xl bg-ink-800 px-4 py-2.5 text-sm font-bold ring-1 ring-white/10 hover:bg-ink-700">Rate more movies</button>}
          <button onClick={() => { logout(); nav("/"); }} className="inline-flex items-center gap-2 rounded-xl bg-ink-800 px-4 py-2.5 text-sm font-bold ring-1 ring-white/10 hover:bg-ink-700">
            <LogOut className="h-4 w-4" aria-hidden /> Log out
          </button>
        </div>
      </header>

      {prefs.error && <ErrorState error={prefs.error} onRetry={prefs.reload} />}
      {onboarding && prefs.data && (
        <Onboarding initialGenres={prefs.data.favorite_genres} initialPeople={prefs.data.favorite_people ?? []} onDone={() => { setOnboarding(false); prefs.reload(); toast("Profile ready — here are your picks", "success"); }} />
      )}

      <MyRecommendations defaultMode={defaultMode} />

      <section aria-labelledby="genres-title">
        <h2 id="genres-title" className="text-xl font-extrabold">Favourite genres</h2>
        {prefs.data && (editing ? (
          <div className="mt-3 space-y-3">
            <GenrePicker value={editing} onChange={setEditing} options={genres.data ?? []} />
            <div className="flex gap-2">
              <button className="rounded-lg bg-accent px-4 py-2 text-sm font-bold" onClick={async () => {
                try {
                  await api.savePreferences({ favorite_genres: editing });
                  setEditing(null);
                  prefs.reload();
                  bumpProfile();
                } catch (e) { toast((e as Error).message, "error"); }
              }}>Save</button>
              <button className="rounded-lg bg-ink-700 px-4 py-2 text-sm font-bold" onClick={() => setEditing(null)}>Cancel</button>
            </div>
          </div>
        ) : (
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {prefs.data.favorite_genres.length ? prefs.data.favorite_genres.map((g) => <span key={g} className="rounded-full bg-ink-700 px-3 py-1.5 text-xs font-bold ring-1 ring-white/10">{g}</span>) : <span className="text-sm text-fog">None yet</span>}
            <button onClick={() => setEditing(prefs.data!.favorite_genres)} className="text-sm font-semibold text-accent-300 hover:underline">Edit</button>
          </div>
        ))}
      </section>

      <section aria-labelledby="people-title">
        <h2 id="people-title" className="text-xl font-extrabold">Favourite people</h2>
        <p className="mt-1 text-sm text-fog">Actors, directors, writers, producers… Each one counts like a film you liked: CineMatch adds the average content profile of their titles to yours.</p>
        {prefs.data && (editingPeople ? (
          <div className="mt-3 space-y-3">
            <PeoplePicker value={editingPeople} onChange={setEditingPeople} />
            <div className="flex gap-2">
              <button className="rounded-lg bg-accent px-4 py-2 text-sm font-bold" onClick={async () => {
                try {
                  await api.savePreferences({ favorite_genres: prefs.data!.favorite_genres, favorite_people: editingPeople });
                  setEditingPeople(null);
                  prefs.reload();
                  bumpProfile();
                } catch (e) { toast((e as Error).message, "error"); }
              }}>Save</button>
              <button className="rounded-lg bg-ink-700 px-4 py-2 text-sm font-bold" onClick={() => setEditingPeople(null)}>Cancel</button>
            </div>
          </div>
        ) : (
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {(prefs.data.favorite_people ?? []).length ? prefs.data.favorite_people.map((p) => (
              <Link key={p.id} to={`/person/${p.id}`} className="rounded-full bg-ink-700 px-3 py-1.5 text-xs font-bold ring-1 ring-white/10 hover:bg-ink-600">{p.name}</Link>
            )) : <span className="text-sm text-fog">None yet</span>}
            <button onClick={() => setEditingPeople(prefs.data!.favorite_people ?? [])} className="text-sm font-semibold text-accent-300 hover:underline">Edit</button>
          </div>
        ))}
      </section>

      <section id="watchlist" aria-labelledby="wl-title" className="scroll-mt-20">
        <h2 id="wl-title" className="text-xl font-extrabold">My List</h2>
        <div className="mt-4">
          {watch.error ? <ErrorState error={watch.error} onRetry={watch.reload} /> : !watch.data ? <GridSkeleton count={6} /> : watch.data.length === 0 ? (
            <EmptyState title="Your list is empty" icon={<Heart className="h-6 w-6" aria-hidden />}>Tap the heart on any movie to save it here.</EmptyState>
          ) : (
            <ul className="grid grid-cols-2 gap-x-4 gap-y-7 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
              {watch.data.map((w, i) => <li key={w.movie.id}><PosterCard movie={w.movie} index={i} /></li>)}
            </ul>
          )}
        </div>
      </section>

      <section aria-labelledby="hist-title">
        <h2 id="hist-title" className="text-xl font-extrabold">Rating history</h2>
        <div className="mt-4">
          {history.error ? <ErrorState error={history.error} onRetry={history.reload} /> : !history.data ? <div className="skeleton h-40 rounded-2xl" /> : history.data.length === 0 ? (
            <EmptyState title="No ratings yet">Rate movies to personalise CineMatch.</EmptyState>
          ) : (
            <ul className="divide-y divide-white/5 overflow-hidden rounded-2xl bg-ink-800/60 ring-1 ring-white/5">
              {history.data.map((r) => (
                <li key={r.movie.id} className="flex flex-wrap items-center gap-4 p-3">
                  <Link to={`/movie/${r.movie.id}`} className="w-12 shrink-0 overflow-hidden rounded-md"><Poster url={r.movie.poster_url} title={r.movie.title} year={r.movie.year} sizes="48px" /></Link>
                  <div className="min-w-0 flex-1">
                    <Link to={`/movie/${r.movie.id}`} className="font-bold hover:underline">{r.movie.title}</Link>
                    <p className="text-xs text-fog">{r.movie.year} · rated {new Date(r.updated_at).toLocaleDateString()}</p>
                  </div>
                  <StarRating size="sm" label={`Your rating for ${r.movie.title}`} value={r.rating} onCommit={(v) => rate(r.movie.id, v)} onClear={() => unrate(r.movie.id)} />
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>
    </div>
  );

}
