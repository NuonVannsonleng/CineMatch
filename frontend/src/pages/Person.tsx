import { ArrowLeft, ExternalLink, Heart, Info } from "lucide-react";
import { useState } from "react";
import { useNavigate, useParams } from "react-router";
import PosterCard from "../components/PosterCard";
import { RecRail } from "../components/RecViews";
import { EmptyState, ErrorState, GridSkeleton } from "../components/States";
import { useToast } from "../components/Toast";
import { api } from "../lib/api";
import { useDocumentTitle, useQuery } from "../lib/hooks";
import { useSession } from "../lib/session";
import type { RecResponse } from "../lib/types";

type Filter = "all" | "movie" | "series";

/** One person (actor, director, writer, producer, composer, casting director…): every title
 *  they are credited on in the catalog, and content-based picks similar to their work. */
export default function Person() {
  const id = useParams().id ?? "";
  const nav = useNavigate();
  const toast = useToast();
  const { user, profileVersion, bumpProfile } = useSession();
  const person = useQuery((s) => api.person(id, s), [id]);
  const recs = useQuery((s) => api.personRecommendations(id, 16, s), [id, profileVersion]);
  const prefs = useQuery((s) => api.preferences(s), [user?.id, profileVersion], !!user);
  const [filter, setFilter] = useState<Filter>("all");
  const p = person.data;
  useDocumentTitle(p?.name ?? "Person");

  if (person.error) return <div className="py-10"><ErrorState error={person.error} onRetry={person.reload} /></div>;
  if (!p)
    return (
      <div className="pt-6" role="status" aria-label="Loading person">
        <div className="skeleton h-10 w-1/3 rounded" />
        <div className="mt-8"><GridSkeleton count={12} /></div>
      </div>
    );

  const favs = prefs.data?.favorite_people ?? [];
  const isFav = favs.some((x) => x.id === p.id);
  const toggleFav = async () => {
    if (!user) return nav(`/login?next=/person/${p.id}`);
    try {
      const next = isFav ? favs.filter((x) => x.id !== p.id) : [...favs, { id: p.id, name: p.name }];
      await api.savePreferences({ favorite_genres: prefs.data?.favorite_genres ?? [], favorite_people: next });
      bumpProfile();
      toast(isFav ? `Removed ${p.name} from favourites` : `${p.name} added — your recommendations now lean towards their work`, "success");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };
  const hasSeries = p.titles.some((t) => t.movie.kind === "series");
  const shown = p.titles.filter((t) => filter === "all" || t.movie.kind === filter);
  const recData: RecResponse | undefined = recs.data && {
    model_version: recs.data.model_version, mode_requested: "content", mode_used: "content", fallback: false, fallback_reason: null,
    alpha: null, items: recs.data.items, notes: [], latency_ms: 0,
  };

  return (
    <div className="space-y-10 pb-6 pt-2">
      <header className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-ink-800 to-ink-900 p-6 ring-1 ring-white/5 sm:p-10">
        <button onClick={() => (window.history.length > 1 ? nav(-1) : nav("/"))}
          className="inline-flex items-center gap-1 rounded-lg bg-ink/70 px-2.5 py-1.5 text-xs font-semibold ring-1 ring-white/10 hover:bg-ink-700">
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden /> Back
        </button>
        <p className="mt-6 text-xs font-extrabold uppercase tracking-[0.2em] text-accent">{Object.keys(p.roles).join(" · ")}</p>
        <h1 className="mt-2 text-3xl font-black tracking-tight sm:text-5xl">{p.name}</h1>
        <p className="mt-2 text-sm text-mist">
          {p.titles.length} title{p.titles.length === 1 ? "" : "s"} in CineMatch
          {Object.entries(p.roles).map(([r, n]) => <span key={r}> · {r} on {n}</span>)}
        </p>
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button onClick={toggleFav} aria-pressed={isFav}
            className={`inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-bold ${isFav ? "bg-ink-700 ring-1 ring-white/15 hover:bg-ink-600" : "bg-accent hover:bg-accent-600"}`}>
            <Heart className={`h-4 w-4 ${isFav ? "fill-current text-accent-300" : ""}`} aria-hidden />
            {isFav ? "In your favourite people" : "Add to favourite people"}
          </button>
          <a href={p.wikidata_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-sm font-semibold text-teal-300 hover:underline">
            Wikidata <ExternalLink className="h-3.5 w-3.5" aria-hidden />
          </a>
        </div>
        <p className="mt-5 flex max-w-2xl gap-1.5 text-xs text-fog">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
          {p.known_by_model
            ? "This person is a feature of the trained content model (they appear on 2 or more training movies)."
            : "Recommendations use the content profile of this person's titles (genres, themes, era)."}
        </p>
      </header>

      <RecRail title={`If you like ${p.name}`} subtitle="Similar titles they are not credited on · content-based, from the trained model"
        data={recData} error={recs.error} loading={recs.loading} onRetry={recs.reload} showMeta={false} />

      <section aria-labelledby="filmography">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h2 id="filmography" className="text-xl font-extrabold">Titles with {p.name}</h2>
          {hasSeries && (
            <div role="radiogroup" aria-label="Filter titles" className="inline-flex rounded-xl bg-ink-800 p-1 ring-1 ring-white/10">
              {(["all", "movie", "series"] as Filter[]).map((f) => (
                <button key={f} role="radio" aria-checked={filter === f} onClick={() => setFilter(f)}
                  className={`rounded-lg px-3 py-1.5 text-xs font-bold ${filter === f ? "bg-accent" : "text-mist hover:text-white"}`}>
                  {f === "all" ? "All" : f === "movie" ? "Movies" : "Dramas"}
                </button>
              ))}
            </div>
          )}
        </div>
        {shown.length === 0 ? (
          <div className="mt-4"><EmptyState title="Nothing here">No titles of this type.</EmptyState></div>
        ) : (
          <ul className="mt-4 grid grid-cols-2 gap-x-4 gap-y-7 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
            {shown.map((t, i) => (
              <li key={t.movie.id}>
                <PosterCard movie={t.movie} index={i} explanation={t.roles.join(" / ")} />
              </li>
            ))}
          </ul>
        )}
        <p className="mt-6 text-xs text-fog">Credits from <a href="https://www.wikidata.org/" target="_blank" rel="noreferrer" className="font-semibold text-teal-300 hover:underline">Wikidata</a> (CC0). Up to 8 cast members per title, best known first.</p>
      </section>
    </div>
  );
}
