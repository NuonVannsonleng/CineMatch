import { Info } from "lucide-react";
import type { ReactNode } from "react";
import { MODE_HELP, MODE_LABELS } from "../lib/format";
import type { Mode, RecResponse } from "../lib/types";
import PosterCard from "./PosterCard";
import Rail, { RailItem } from "./Rail";
import { EmptyState, ErrorState, GridSkeleton, RailSkeleton } from "./States";

export function ModeSwitch({ value, onChange, recommended }: { value: Mode | null; onChange: (m: Mode) => void; recommended?: string }) {
  const modes: Mode[] = ["hybrid", "content", "mf", "popularity"];
  return (
    <div role="radiogroup" aria-label="Recommendation model" className="inline-flex flex-wrap gap-1 rounded-xl bg-ink-800 p-1 ring-1 ring-white/10">
      {modes.map((m) => {
        const active = value === m;
        return (
          <button key={m} role="radio" aria-checked={active} onClick={() => onChange(m)} title={MODE_HELP[m]}
            className={`rounded-lg px-3 py-1.5 text-xs font-bold transition-colors duration-150 ${active ? "bg-accent text-white" : "text-mist hover:bg-ink-700"}`}>
            {MODE_LABELS[m]}
            {recommended === m && <span className="ml-1 text-[10px] font-semibold opacity-80">(default)</span>}
          </button>
        );
      })}
    </div>
  );
}

export function RecMeta({ data }: { data: RecResponse }) {
  return (
    <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-fog">
      <span>
        Model <b className="text-mist">{MODE_LABELS[data.mode_used] ?? data.mode_used}</b>
        {data.alpha != null && <> · α = {data.alpha}</>} · v{data.model_version} · {data.latency_ms.toFixed(1)} ms
      </span>
      {data.fallback && (
        <span className="inline-flex items-center gap-1 rounded-md bg-amber-400/10 px-1.5 py-0.5 font-semibold text-amber-200">
          <Info className="h-3 w-3" aria-hidden /> Fallback: {data.fallback_reason}
        </span>
      )}
    </div>
  );
}

export function RecRail({
  title, data, error, loading, onRetry, subtitle, empty, id, seeAll, showMeta = true,
}: {
  title: string; data?: RecResponse; error: Error | null; loading: boolean; onRetry: () => void;
  subtitle?: ReactNode; empty?: ReactNode; id?: string; seeAll?: string; showMeta?: boolean;
}) {
  if (loading && !data)
    return (
      <section aria-busy="true">
        <h2 className="mb-3 text-lg font-extrabold sm:text-xl">{title}</h2>
        <RailSkeleton />
      </section>
    );
  if (error)
    return (
      <section>
        <h2 className="mb-3 text-lg font-extrabold sm:text-xl">{title}</h2>
        <ErrorState error={error} onRetry={onRetry} compact />
      </section>
    );
  if (!data || data.items.length === 0)
    return (
      <section>
        <h2 className="mb-3 text-lg font-extrabold sm:text-xl">{title}</h2>
        {empty ?? <EmptyState title="Nothing to show yet" />}
      </section>
    );
  return (
    <Rail id={id} title={title} seeAll={seeAll} subtitle={<>{subtitle}{showMeta && <RecMeta data={data} />}</>}>
      {data.items.map((it, i) => (
        <RailItem key={it.movie.id}>
          <PosterCard movie={it.movie} explanation={it.explanation} index={i} badge={it.fallback && data.mode_requested !== "popularity" ? "fallback" : undefined} />
        </RailItem>
      ))}
    </Rail>
  );
}

export function RecGrid({ data, loading, error, onRetry }: { data?: RecResponse; loading: boolean; error: Error | null; onRetry: () => void }) {
  if (loading && !data) return <GridSkeleton count={12} />;
  if (error) return <ErrorState error={error} onRetry={onRetry} />;
  if (!data) return null;
  return (
    <div aria-busy={loading} className={`transition-opacity duration-200 ${loading ? "opacity-60" : ""}`}>
      <RecMeta data={data} />
      {data.notes.length > 0 && (
        <ul className="mt-3 space-y-1 text-xs text-fog">
          {data.notes.map((n) => (
            <li key={n} className="flex gap-1.5"><Info className="mt-0.5 h-3 w-3 shrink-0" aria-hidden />{n}</li>
          ))}
        </ul>
      )}
      {data.items.length === 0 ? (
        <div className="mt-6"><EmptyState title="No matches">Try widening the filters — fewer genres, a broader year range or a lower minimum rating.</EmptyState></div>
      ) : (
        <ol className="mt-5 grid grid-cols-2 gap-x-4 gap-y-7 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
          {data.items.map((it, i) => (
            <li key={it.movie.id} className="relative">
              <span className="absolute -left-1 -top-2 z-10 grid h-7 w-7 place-items-center rounded-full bg-ink text-xs font-black text-accent ring-1 ring-white/10" aria-label={`Rank ${it.rank}`}>{it.rank}</span>
              <PosterCard movie={it.movie} explanation={it.explanation} index={i} badge={it.fallback && !data.fallback ? "content only" : undefined} />
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
