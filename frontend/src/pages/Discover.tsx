import { Info, Sparkles, Wand2 } from "lucide-react";
import { useState, type FormEvent } from "react";
import { ModeSwitch, RecGrid } from "../components/RecViews";
import { api } from "../lib/api";
import { useDocumentTitle, useQuery } from "../lib/hooks";
import { useSession } from "../lib/session";
import type { DiscoverBody, Mode, RecResponse } from "../lib/types";

const RUNTIMES = [
  { id: "any", label: "Any length", min: null, max: null },
  { id: "short", label: "Under 100 min", min: null, max: 100 },
  { id: "standard", label: "100–140 min", min: 100, max: 140 },
  { id: "long", label: "Epic (140+ min)", min: 140, max: null },
] as const;

export default function Discover() {
  useDocumentTitle("Find My Next Movie");
  const { user } = useSession();
  const genres = useQuery((s) => api.genres(s), []);
  const moods = useQuery((s) => api.moods(s), []);
  const [selGenres, setSelGenres] = useState<string[]>([]);
  const [mood, setMood] = useState<string | null>(null);
  const [runtime, setRuntime] = useState<(typeof RUNTIMES)[number]["id"]>("any");
  const [minRating, setMinRating] = useState<number>(0);
  const [yearMin, setYearMin] = useState<string>("");
  const [mode, setMode] = useState<Mode | null>(null);
  const [result, setResult] = useState<RecResponse | undefined>();
  const [error, setError] = useState<Error | null>(null);
  const [loading, setLoading] = useState(false);
  const [lastBody, setLastBody] = useState<DiscoverBody | null>(null);

  async function run(body: DiscoverBody) {
    setLoading(true);
    setError(null);
    setLastBody(body);
    try {
      setResult(await api.discover(body));
    } catch (e) {
      setError(e as Error);
    } finally {
      setLoading(false);
    }
  }

  function submit(e?: FormEvent) {
    e?.preventDefault();
    const rt = RUNTIMES.find((r) => r.id === runtime)!;
    run({
      genres: selGenres, mood, runtime_min: rt.min, runtime_max: rt.max, include_unknown_runtime: true,
      min_rating: minRating > 0 ? minRating : null, year_min: yearMin ? Number(yearMin) : null, mode: user ? mode : null, k: 18,
    });
  }

  const chip = (on: boolean) =>
    `rounded-full px-3 py-1.5 text-xs font-bold ring-1 transition-colors duration-150 ${on ? "bg-accent ring-accent" : "bg-ink-700 ring-white/10 hover:bg-ink-600"}`;

  return (
    <div className="pb-6 pt-4">
      <p className="text-xs font-extrabold uppercase tracking-[0.2em] text-accent">Find my next movie</p>
      <h1 className="mt-1 text-3xl font-black tracking-tight sm:text-4xl">Tell us the vibe. We'll rank the catalog.</h1>
      <p className="mt-2 max-w-2xl text-sm text-fog">
        Filters are applied first, then the remaining movies are ranked by {user ? "your personal model" : "popularity — or by genre similarity when you pick genres or a mood"}.
        Every result comes from the CineMatch API with the reason it was picked.
      </p>

      <form onSubmit={submit} className="mt-6 space-y-6 rounded-3xl bg-ink-800/60 p-5 ring-1 ring-white/5 sm:p-7">
        <fieldset>
          <legend className="mb-2 text-sm font-extrabold">Mood</legend>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
            {(moods.data?.moods ?? []).map((m) => (
              <button type="button" key={m.id} aria-pressed={mood === m.id} onClick={() => setMood(mood === m.id ? null : m.id)}
                className={`rounded-2xl p-3 text-left ring-1 transition-colors duration-150 ${mood === m.id ? "bg-accent/15 ring-accent" : "bg-ink-700/70 ring-white/5 hover:bg-ink-700"}`}>
                <span className="block text-sm font-bold">{m.label}</span>
                <span className="mt-0.5 block text-[11px] text-fog">{m.genres.join(", ")}</span>
              </button>
            ))}
          </div>
          {moods.data && <p className="mt-2 flex items-center gap-1 text-[11px] text-fog"><Info className="h-3 w-3" aria-hidden />{moods.data.disclaimer} Picking genres below overrides the mood's genre filter.</p>}
        </fieldset>

        <fieldset>
          <legend className="mb-2 text-sm font-extrabold">Genres <span className="font-normal text-fog">(any of)</span></legend>
          <div className="flex flex-wrap gap-2">
            {(genres.data ?? []).map((g) => (
              <button type="button" key={g} aria-pressed={selGenres.includes(g)} className={chip(selGenres.includes(g))}
                onClick={() => setSelGenres((s) => (s.includes(g) ? s.filter((x) => x !== g) : [...s, g]))}>{g}</button>
            ))}
          </div>
        </fieldset>

        <div className="grid gap-6 md:grid-cols-3">
          <fieldset>
            <legend className="mb-2 text-sm font-extrabold">Runtime</legend>
            <div className="flex flex-wrap gap-2">
              {RUNTIMES.map((r) => (
                <button type="button" key={r.id} aria-pressed={runtime === r.id} className={chip(runtime === r.id)} onClick={() => setRuntime(r.id)}>{r.label}</button>
              ))}
            </div>
          </fieldset>
          <div>
            <label htmlFor="minrating" className="mb-2 block text-sm font-extrabold">
              Minimum MovieLens rating: <span className="text-accent-300">{minRating > 0 ? `${minRating.toFixed(1)}★` : "any"}</span>
            </label>
            <input id="minrating" type="range" min={0} max={4.5} step={0.25} value={minRating} onChange={(e) => setMinRating(Number(e.target.value))}
              className="w-full accent-[#e44756]" aria-valuetext={minRating > 0 ? `${minRating} stars` : "any rating"} />
          </div>
          <div>
            <label htmlFor="yearmin" className="mb-2 block text-sm font-extrabold">Released after</label>
            <input id="yearmin" type="number" min={1900} max={2100} placeholder="e.g. 2000" value={yearMin} onChange={(e) => setYearMin(e.target.value)}
              className="h-10 w-full rounded-lg bg-ink-700 px-3 text-sm ring-1 ring-white/10" />
          </div>
        </div>

        {user && (
          <div>
            <p className="mb-2 text-sm font-extrabold">Ranking model <span className="font-normal text-fog">(optional)</span></p>
            <ModeSwitch value={mode} onChange={(m) => setMode(mode === m ? null : m)} />
          </div>
        )}

        <button type="submit" disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl bg-accent px-6 py-3 text-sm font-bold shadow-lg shadow-accent/20 hover:bg-accent-600 disabled:opacity-70">
          <Wand2 className="h-4 w-4" aria-hidden /> {loading ? "Ranking…" : "Find my next movie"}
        </button>
      </form>

      <section className="mt-10" aria-live="polite">
        {!result && !loading && !error ? (
          <div className="flex items-center gap-3 text-sm text-fog"><Sparkles className="h-4 w-4 text-accent" aria-hidden /> Choose a mood or a few genres, then press “Find my next movie”.</div>
        ) : (
          <>
            <h2 className="text-xl font-extrabold">Your matches</h2>
            <RecGrid data={result} loading={loading} error={error} onRetry={() => lastBody && run(lastBody)} />
          </>
        )}
      </section>
    </div>
  );
}
