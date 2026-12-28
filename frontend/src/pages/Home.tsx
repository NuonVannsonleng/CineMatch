import { Globe2, Sparkles } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import Hero from "../components/Hero";
import PosterCard from "../components/PosterCard";
import Rail, { RailItem } from "../components/Rail";
import { RecRail } from "../components/RecViews";
import { ErrorState, RailSkeleton } from "../components/States";
import { api, type MovieQuery } from "../lib/api";
import type { HomeData } from "../lib/types";
import { useDocumentTitle, useQuery } from "../lib/hooks";
import { useSession } from "../lib/session";

const GENRE_RAILS = ["Sci-Fi", "Animation", "Thriller", "Comedy", "Drama", "Romance"];
const COLLECTION_TITLES: Record<string, string> = {
  trending: "Trending this week",
  now_playing: "Now in cinemas",
  upcoming: "Coming soon",
  popular: "Popular on TMDB",
  top_rated: "Top rated on TMDB",
  box_office: "Box-office hits since 2018",
};

function CollectionRail({ name, c }: { name: string; c: HomeData["collections"][string] }) {
  if (!c.items.length) return null;
  const subtitle = c.source === "wikidata"
    ? "Highest worldwide grosses released after the MovieLens data ends (Wikidata) · not CineMatch ratings"
    : `From TMDB${c.region ? ` · region ${c.region}` : ""} · synced ${new Date(c.synced_at).toLocaleDateString()} · provider popularity, not CineMatch ratings`;
  return (
    <Rail title={COLLECTION_TITLES[name] ?? name} subtitle={subtitle}
      seeAll={c.source === "wikidata" ? `/explore?collection=${name}&sort=box_office` : undefined}>
      {c.items.map((m, i) => (
        <RailItem key={m.id}><PosterCard movie={m} index={i} minimal /></RailItem>
      ))}
    </Rail>
  );
}

/** Poster-only showcase rail fed by a catalog query (no hand-picked titles). */
function ShowcaseRail({ title, subtitle, query, seeAll, emptyNote }: {
  title: string; subtitle: string; query: MovieQuery; seeAll: string; emptyNote?: React.ReactNode;
}) {
  const key = JSON.stringify(query);
  const q = useQuery((s) => api.movies(query, s), [key]);
  if (q.loading && !q.data)
    return (
      <section aria-busy="true">
        <h2 className="mb-3 text-lg font-extrabold sm:text-xl">{title}</h2>
        <RailSkeleton />
      </section>
    );
  if (q.error)
    return (
      <section>
        <h2 className="mb-3 text-lg font-extrabold sm:text-xl">{title}</h2>
        <ErrorState error={q.error} onRetry={q.reload} compact />
      </section>
    );
  if (!q.data?.items.length) return emptyNote ? <>{emptyNote}</> : null;
  return (
    <Rail title={title} subtitle={subtitle} seeAll={seeAll}>
      {q.data.items.map((m, i) => (
        <RailItem key={m.id}>
          <PosterCard movie={m} index={i} minimal />
        </RailItem>
      ))}
    </Rail>
  );
}

/** Asian TV dramas (K-drama, C-drama, J-drama, ...; Thailand is not included). "All" shows the
 *  mixed, country-balanced sync order; a country chip shows that country, most covered first. */
function DramaRail({ home }: { home: HomeData }) {
  const [country, setCountry] = useState<string>("");
  const all = home.collections.asian_drama;
  const byCountry = useQuery((s) => (country ? api.movies({ kind: "series", country, sort: "coverage", page_size: 20 }, s) : Promise.resolve(null)), [country]);
  const countries = home.drama_countries ?? [];
  if (!all?.items.length) return null;
  const items = country ? byCountry.data?.items : all.items;
  return (
    <div>
      <Rail title="Asian dramas" id="asian-dramas"
        subtitle="Live-action TV series from South Korea, China, Japan, Taiwan, Hong Kong and more · from Wikipedia & Wikidata"
        seeAll={`/explore?kind=series&sort=coverage${country ? `&country=${country}` : ""}`}>
        {items ? items.map((m, i) => (
          <RailItem key={m.id}><PosterCard movie={m} index={i} minimal /></RailItem>
        )) : Array.from({ length: 6 }, (_, i) => <RailItem key={i}><div className="skeleton aspect-[2/3] rounded-2xl" /></RailItem>)}
      </Rail>
      <div role="radiogroup" aria-label="Drama country" className="no-scrollbar -mt-1 flex gap-2 overflow-x-auto pb-1">
        {[{ code: "", label: "All", count: countries.reduce((a, c) => a + c.count, 0) }, ...countries].map((c) => (
          <button key={c.code || "all"} role="radio" aria-checked={country === c.code} onClick={() => setCountry(c.code)}
            className={`shrink-0 rounded-full px-3 py-1.5 text-xs font-bold ring-1 transition-colors duration-150 ${country === c.code ? "bg-accent ring-accent" : "bg-ink-800 ring-white/10 hover:bg-ink-700"}`}>
            {c.label} <span className="font-semibold opacity-70">{c.count}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function GenreRail({ genre }: { genre: string }) {
  const { profileVersion } = useSession();
  const q = useQuery((s) => api.popular(16, genre, s), [genre, profileVersion]);
  return (
    <RecRail title={`Best of ${genre}`} subtitle="Popularity baseline within this genre" seeAll={`/explore?genre=${encodeURIComponent(genre)}&sort=rating`}
      data={q.data} error={q.error} loading={q.loading} onRetry={q.reload} showMeta={false} />
  );
}

function ForYou() {
  const { user, ratings, profileVersion } = useSession();
  const q = useQuery((s) => api.myRecommendations({ k: 16 }, s), [profileVersion], !!user);
  if (!user)
    return (
      <section className="relative overflow-hidden rounded-2xl bg-ink-800 p-6 ring-1 ring-white/5 sm:p-8">
        <h2 className="text-lg font-extrabold sm:text-xl">Recommended for you</h2>
        <p className="mt-1 max-w-xl text-sm text-mist">
          Create a free account and rate five movies you love. CineMatch folds your ratings into its trained model and builds a personal ranking.
          Until then you're seeing the popularity baseline.
        </p>
        <Link to="/register" className="mt-4 inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-bold hover:bg-accent-600">
          <Sparkles className="h-4 w-4" aria-hidden /> Get personal picks
        </Link>
      </section>
    );
  return (
    <RecRail
      id="for-you"
      title="Recommended for you"
      subtitle={ratings.size < 5 ? `Based on ${ratings.size} rating${ratings.size === 1 ? "" : "s"}. Rate at least 5 for sharper picks.` : `Based on your ${ratings.size} ratings and favorite genres`}
      data={q.data}
      error={q.error}
      loading={q.loading}
      onRetry={q.reload}
      seeAll="/profile"
    />
  );
}

function RecentRatings() {
  const { user, profileVersion } = useSession();
  const q = useQuery((s) => api.ratings(s), [profileVersion], !!user);
  if (!user || !q.data?.length) return null;
  return (
    <Rail title="Your recent ratings" subtitle="Change a rating any time and recommendations refresh immediately">
      {q.data.slice(0, 16).map((r, i) => (
        <RailItem key={r.movie.id}>
          <PosterCard movie={r.movie} index={i} />
        </RailItem>
      ))}
    </Rail>
  );
}

export default function Home() {
  useDocumentTitle("");
  const { profileVersion } = useSession();
  const home = useQuery((s) => api.home(s), []);
  const popular = useQuery((s) => api.popular(20, undefined, s), [profileVersion]);
  const noLanguageData = home.data ? !home.data.tmdb_configured && !home.data.wiki_synced : false;

  return (
    <div className="space-y-10 pb-6 pt-2">
      {home.error ? (
        <ErrorState error={home.error} onRetry={home.reload} />
      ) : home.data ? (
        <Hero items={home.data.featured} />
      ) : (
        <div className="overflow-hidden rounded-2xl bg-ink-800" aria-label="Loading featured movies" role="status">
          <div className="skeleton aspect-[16/9] sm:aspect-[2/1] lg:aspect-[12/5]" />
          <div className="h-44" />
        </div>
      )}

      <ShowcaseRail
        title="Iconic blockbusters"
        subtitle="Most-watched by MovieLens users · released 2000 or later"
        query={{ year_min: 2000, sort: "popularity", page_size: 20 }}
        seeAll="/explore?year_min=2000&sort=popularity"
      />

      <ShowcaseRail
        title="Latest releases"
        subtitle="Films released in the last 12 months, most covered on Wikipedia first · no MovieLens ratings yet"
        query={{ release: "latest", kind: "movie", sort: "coverage", has_poster: true, page_size: 20 }}
        seeAll="/explore?release=latest&sort=coverage"
      />

      <ShowcaseRail
        title="Coming soon"
        subtitle="Announced films that are not out yet · from Wikipedia & Wikidata"
        query={{ release: "upcoming", kind: "movie", sort: "coverage", has_poster: true, page_size: 20 }}
        seeAll="/explore?release=upcoming&sort=soonest"
      />

      <ShowcaseRail
        title="Discover international cinema"
        subtitle="Non-English originals, most-watched by MovieLens users first"
        query={{ international: true, sort: "popularity", page_size: 20 }}
        seeAll="/explore?international=true"
        emptyNote={
          noLanguageData ? (
            <section aria-labelledby="intl-heading" className="rounded-2xl bg-ink-800 p-5 ring-1 ring-white/5">
              <h2 id="intl-heading" className="flex items-center gap-2 text-lg font-extrabold sm:text-xl">
                <Globe2 className="h-5 w-5 text-teal-300" aria-hidden /> Discover international cinema
              </h2>
              <p className="mt-1 max-w-2xl text-sm text-mist">
                Original-language data isn't in the catalog yet. Run the Wikipedia/Wikidata sync (python -m app.manage sync-wiki) or connect TMDB,
                and this rail fills with non-English films automatically.
              </p>
            </section>
          ) : undefined
        }
      />

      {home.data?.collections.box_office && <CollectionRail name="box_office" c={home.data.collections.box_office} />}

      {home.data && <DramaRail home={home.data} />}

      <ForYou />

      <RecRail title="Top rated by the community" subtitle="CineMatch popularity model: Bayesian-smoothed MovieLens ratings, training data only"
        seeAll="/explore?sort=rating" data={popular.data} error={popular.error} loading={popular.loading} onRetry={popular.reload} />

      {home.data &&
        Object.entries(home.data.collections)
          .filter(([name]) => !["box_office", "asian_drama", "upcoming"].includes(name))
          .map(([name, c]) => <CollectionRail key={name} name={name} c={c} />)}

      <RecentRatings />

      {GENRE_RAILS.map((g) => (
        <GenreRail key={g} genre={g} />
      ))}
    </div>
  );
}
