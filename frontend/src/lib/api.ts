// Typed API client. Every recommendation shown in the UI comes from these backend calls.
import type {
  DiscoverBody,
  Health,
  HomeData,
  Metrics,
  Mode,
  Mood,
  MovieDetail,
  Page,
  PersonDetail,
  PersonRef,
  PersonSummary,
  Preferences,
  RatingOut,
  RatingSaved,
  RecResponse,
  SimilarResponse,
  TokenOut,
  User,
  WatchlistOut,
} from "./types";

export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000/api/v1";
const TOKEN_KEY = "cinematch.token";

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

export const tokenStore = {
  get: (): string | null => {
    try {
      return localStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },
  set: (t: string | null) => {
    try {
      if (t) localStorage.setItem(TOKEN_KEY, t);
      else localStorage.removeItem(TOKEN_KEY);
    } catch {
      /* storage unavailable */
    }
  },
};

type Query = Record<string, string | number | boolean | null | undefined | (string | number)[]>;

export function buildQuery(q?: Query): string {
  if (!q) return "";
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(q)) {
    if (v === undefined || v === null || v === "") continue;
    if (Array.isArray(v)) v.forEach((x) => p.append(k, String(x)));
    else p.append(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

function messageFrom(detail: unknown, status: number): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length && typeof detail[0] === "object") {
    return detail.map((d: any) => `${(d.loc ?? []).slice(1).join(".") || "input"}: ${d.msg}`).join("; ");
  }
  if (status === 0) return "Cannot reach the CineMatch API. Is the backend running?";
  return `Request failed (${status})`;
}

export async function request<T>(
  path: string,
  opts: { method?: string; body?: unknown; query?: Query; signal?: AbortSignal; auth?: boolean } = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const token = tokenStore.get();
  if (token && opts.auth !== false) headers.Authorization = `Bearer ${token}`;
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}${buildQuery(opts.query)}`, {
      method: opts.method ?? "GET",
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: opts.signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, messageFrom(null, 0));
  }
  if (res.status === 204) return undefined as T;
  let data: any = null;
  try {
    data = await res.json();
  } catch {
    /* empty body */
  }
  if (!res.ok) throw new ApiError(res.status, messageFrom(data?.detail, res.status), data?.detail);
  return data as T;
}

export const figureUrl = (name: string) => `${API_URL}/figures/${name}`;

export interface MovieQuery {
  q?: string;
  genre?: string[];
  year_min?: number | null;
  year_max?: number | null;
  runtime_min?: number | null;
  runtime_max?: number | null;
  min_rating?: number | null;
  sort?: "popularity" | "rating" | "title" | "year" | "soonest" | "trending" | "box_office" | "coverage";
  page?: number;
  page_size?: number;
  collection?: string;
  international?: boolean;
  kind?: "movie" | "series";
  country?: string;
  release?: "latest" | "upcoming";
  has_poster?: boolean;
  /** Wikidata id of a cast/crew member */
  person?: string;
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal }),
  metrics: (signal?: AbortSignal) => request<Metrics>("/metrics", { signal }),
  home: (signal?: AbortSignal) => request<HomeData>("/catalog/home", { signal }),
  genres: (signal?: AbortSignal) => request<string[]>("/movies/genres", { signal }),
  moods: (signal?: AbortSignal) => request<{ disclaimer: string; moods: Mood[] }>("/recommendations/moods", { signal }),
  movies: (q: MovieQuery, signal?: AbortSignal) => request<Page>("/movies", { query: q as Query, signal }),
  countries: (signal?: AbortSignal) => request<{ code: string; count: number }[]>("/movies/countries", { signal }),
  movie: (id: number, signal?: AbortSignal) => request<MovieDetail>(`/movies/${id}`, { signal }),
  similar: (id: number, k = 12, signal?: AbortSignal, kind?: "movie" | "series") =>
    request<SimilarResponse>(`/movies/${id}/similar`, { query: { k, kind }, signal }),
  people: (q: { q?: string; role?: string; limit?: number }, signal?: AbortSignal) =>
    request<PersonSummary[]>("/people", { query: q as Query, signal }),
  person: (id: string, signal?: AbortSignal) => request<PersonDetail>(`/people/${encodeURIComponent(id)}`, { signal }),
  personRecommendations: (id: string, k = 12, signal?: AbortSignal) =>
    request<SimilarResponse>(`/people/${encodeURIComponent(id)}/recommendations`, { query: { k }, signal }),
  popular: (k = 20, genre?: string, signal?: AbortSignal) => request<RecResponse>("/recommendations/popular", { query: { k, genre }, signal }),
  myRecommendations: (q: { mode?: Mode | null; k?: number; genre?: string[] }, signal?: AbortSignal) =>
    request<RecResponse>("/recommendations/me", { query: q as Query, signal }),
  discover: (body: DiscoverBody, signal?: AbortSignal) => request<RecResponse>("/recommendations/discover", { method: "POST", body, signal }),
  register: (email: string, password: string, display_name?: string) =>
    request<TokenOut>("/auth/register", { method: "POST", body: { email, password, display_name: display_name || null }, auth: false }),
  login: (email: string, password: string) => request<TokenOut>("/auth/login", { method: "POST", body: { email, password }, auth: false }),
  me: (signal?: AbortSignal) => request<User>("/auth/me", { signal }),
  ratings: (signal?: AbortSignal) => request<RatingOut[]>("/ratings", { signal }),
  rate: (movieId: number, rating: number) => request<RatingSaved>(`/ratings/${movieId}`, { method: "PUT", body: { rating } }),
  unrate: (movieId: number) => request<void>(`/ratings/${movieId}`, { method: "DELETE" }),
  watchlist: (signal?: AbortSignal) => request<WatchlistOut[]>("/watchlist", { signal }),
  addToWatchlist: (movieId: number) => request<WatchlistOut>(`/watchlist/${movieId}`, { method: "PUT" }),
  removeFromWatchlist: (movieId: number) => request<void>(`/watchlist/${movieId}`, { method: "DELETE" }),
  preferences: (signal?: AbortSignal) => request<Preferences>("/preferences", { signal }),
  savePreferences: (p: { favorite_genres: string[]; favorite_people?: PersonRef[]; onboarding_completed?: boolean }) =>
    request<Preferences>("/preferences", { method: "PUT", body: p }),
};
