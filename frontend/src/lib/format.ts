export const MODE_LABELS: Record<string, string> = {
  hybrid: "Hybrid",
  content: "Content-based",
  mf: "Collaborative (MF)",
  popularity: "Popularity",
};

export const MODE_HELP: Record<string, string> = {
  hybrid: "Blends content similarity with matrix-factorization predictions",
  content: "Movies whose genres, tags and era match what you liked",
  mf: "Predicted ratings from patterns learned on 80k MovieLens ratings",
  popularity: "Well-rated movies with many MovieLens ratings (baseline)",
};

export function runtimeLabel(min: number | null | undefined): string | null {
  if (!min) return null;
  const h = Math.floor(min / 60);
  const m = min % 60;
  return h ? `${h}h ${m.toString().padStart(2, "0")}m` : `${m}m`;
}

export function stars(n: number | null | undefined): string {
  return n == null ? "—" : `${n.toFixed(1)}★`;
}

export function pct(n: number | null | undefined, digits = 1): string {
  return n == null || Number.isNaN(n) ? "—" : `${(n * 100).toFixed(digits)}%`;
}

export function num(n: number | null | undefined, digits = 3): string {
  return n == null || Number.isNaN(n) ? "—" : n.toFixed(digits);
}

/** Labels for Asian TV dramas by country of origin (matches backend/app/dramas.py; Thailand is not included). */
export const DRAMA_LABELS: Record<string, string> = {
  KR: "K-drama",
  CN: "C-drama",
  JP: "J-drama",
  TW: "Taiwanese drama",
  HK: "Hong Kong drama",
  PH: "Filipino drama",
  ID: "Indonesian drama",
  SG: "Singaporean drama",
  MY: "Malaysian drama",
  VN: "Vietnamese drama",
};

/** "K-drama", "TV series" or null for films. */
export function kindLabel(m: { kind?: string; country?: string | null }): string | null {
  if (m.kind !== "series") return null;
  return (m.country && DRAMA_LABELS[m.country]) || "TV series";
}

/** "5 Mar 2027", "Mar 2027" or "2027", as exact as the date is known. */
export function releaseLabel(d: string | null | undefined): string | null {
  if (!d) return null;
  const [y, m, day] = d.split("-").map(Number);
  if (!m) return String(y);
  return new Date(Date.UTC(y, m - 1, day || 1)).toLocaleDateString("en-GB", {
    year: "numeric", month: "short", ...(day ? { day: "numeric" as const } : {}), timeZone: "UTC",
  });
}

// ISO codes of countries that no longer exist; browsers map some of them to a successor state
const FORMER_COUNTRIES: Record<string, string> = { SU: "Soviet Union", YU: "Yugoslavia", CS: "Czechoslovakia", DD: "East Germany" };
const regionNames = new Intl.DisplayNames(["en"], { type: "region" });
/** Country name for an ISO 3166-1 code; unknown codes are returned as they are. */
export function countryName(code: string): string {
  if (FORMER_COUNTRIES[code]) return FORMER_COUNTRIES[code];
  try {
    return regionNames.of(code) ?? code;
  } catch {
    return code;
  }
}
