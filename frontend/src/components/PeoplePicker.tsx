import { Check, Search, X } from "lucide-react";
import { useState } from "react";
import { api } from "../lib/api";
import { useDebounced, useQuery } from "../lib/hooks";
import type { PersonRef } from "../lib/types";

const MAX_PEOPLE = 30;

/** Pick favourite actors, directors, writers, producers… (people come from the catalog's
 *  Wikidata credits; ids are Wikidata ids). Without a search it suggests well-known people. */
export default function PeoplePicker({ value, onChange }: { value: PersonRef[]; onChange: (v: PersonRef[]) => void }) {
  const [q, setQ] = useState("");
  const dq = useDebounced(q.trim(), 250);
  const results = useQuery((s) => api.people(dq.length >= 2 ? { q: dq, limit: 12 } : { limit: 12 }, s), [dq]);
  const chosen = new Set(value.map((p) => p.id));
  const toggle = (p: PersonRef) =>
    onChange(chosen.has(p.id) ? value.filter((x) => x.id !== p.id) : value.length >= MAX_PEOPLE ? value : [...value, { id: p.id, name: p.name }]);

  return (
    <div className="space-y-3">
      {value.length > 0 && (
        <ul className="flex flex-wrap gap-2" aria-label="Chosen people">
          {value.map((p) => (
            <li key={p.id}>
              <button type="button" onClick={() => toggle(p)} aria-label={`Remove ${p.name}`}
                className="inline-flex items-center gap-1 rounded-full bg-accent px-3 py-1.5 text-xs font-bold ring-1 ring-accent hover:bg-accent-600">
                {p.name} <X className="h-3 w-3" aria-hidden />
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="relative max-w-md">
        <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-fog" aria-hidden />
        <label htmlFor="people-search" className="sr-only">Search actors, directors and other cast or crew</label>
        <input id="people-search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search a name, e.g. Song Kang-ho, Hayao Miyazaki, Tom Hanks"
          className="h-11 w-full rounded-xl bg-ink-700 pl-10 pr-3 text-sm ring-1 ring-white/10 placeholder:text-fog focus:outline-none focus:ring-2 focus:ring-accent/70" />
      </div>
      <p className="text-xs text-fog">{dq.length >= 2 ? `Results for “${dq}”` : "Well-known people in the catalog"}</p>
      {results.error ? (
        <p className="text-sm text-amber-200">{results.error.message}</p>
      ) : (
        <ul className="flex flex-wrap gap-2" aria-busy={results.loading}>
          {(results.data ?? []).map((p) => {
            const on = chosen.has(p.id);
            return (
              <li key={p.id}>
                <button type="button" aria-pressed={on} onClick={() => toggle(p)}
                  className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-bold ring-1 transition-colors duration-150 ${on ? "bg-accent ring-accent" : "bg-ink-700 ring-white/10 hover:bg-ink-600"}`}>
                  {on && <Check className="h-3 w-3" aria-hidden />}
                  {p.name}
                  <span className="font-semibold opacity-70">{p.roles.slice(0, 2).join(", ")} · {p.titles}</span>
                </button>
              </li>
            );
          })}
          {results.data?.length === 0 && <li className="text-sm text-fog">Nobody by that name in the catalog's cast &amp; crew.</li>}
        </ul>
      )}
    </div>
  );
}
