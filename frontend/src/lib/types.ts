// Types mirroring the FastAPI /api/v1 contract (backend/app/schemas.py).

export type Mode = "popularity" | "content" | "mf" | "hybrid";

export interface MovieCard {
  id: number;
  title: string;
  year: number | null;
  genres: string[];
  poster_url: string | null;
  backdrop_url: string | null;
  poster_source: "tmdb" | "wikipedia" | "tvmaze" | null;
  movielens_id: number | null;
  tmdb_id: number | null;
  /** Smoothed MovieLens training rating, 0.5–5 stars */
  community_rating: number | null;
  community_rating_count: number;
  /** TMDB vote average, 0–10 */
  tmdb_vote_average: number | null;
  runtime: number | null;
  in_model: boolean;
  kind: "movie" | "series";
  /** ISO country of origin */
  country: string | null;
  episodes: number | null;
  /** YYYY-MM-DD, or YYYY-MM / YYYY when the exact day is unknown */
  release_date: string | null;
  upcoming: boolean;
}

/** A cast or crew member, identified by Wikidata id. */
export interface PersonRef {
  id: string;
  name: string;
  role?: string | null;
}

export interface CreditGroup {
  group: string;
  label: string;
  people: PersonRef[];
}

export interface PersonSummary {
  id: string;
  name: string;
  roles: string[];
  titles: number;
  known_by_model: boolean;
}

export interface PersonDetail {
  id: string;
  name: string;
  roles: Record<string, number>;
  wikidata_url: string;
  known_by_model: boolean;
  titles: { movie: MovieCard; roles: string[] }[];
}

export interface FeaturedMovie extends MovieCard {
  overview: string | null;
  tagline: string | null;
}

export interface MovieDetail extends MovieCard {
  alt_title: string | null;
  overview: string | null;
  tagline: string | null;
  original_language: string | null;
  director: string | null;
  cast: string[];
  keywords: string[];
  trailer_url: string | null;
  tmdb_vote_count: number | null;
  imdb_url: string | null;
  tmdb_url: string | null;
  wikipedia_url: string | null;
  overview_source: "tmdb" | "wikipedia" | null;
  box_office_usd: number | null;
  collections: string[];
  details_synced_at: string | null;
  user_rating: number | null;
  in_watchlist: boolean;
  credits: CreditGroup[];
}

export interface Page {
  items: MovieCard[];
  page: number;
  page_size: number;
  total: number;
  pages: number;
  source: string;
  notes: string[];
}

export interface RecItem {
  rank: number;
  movie: MovieCard;
  score: number;
  predicted_rating: number | null;
  components: { content: number | null; collaborative: number | null; popularity: number | null };
  explanation: string;
  fallback: boolean;
  fallback_reason: string | null;
}

export interface RecResponse {
  model_version: string;
  mode_requested: string;
  mode_used: string;
  fallback: boolean;
  fallback_reason: string | null;
  alpha: number | null;
  items: RecItem[];
  notes: string[];
  latency_ms: number;
}

export interface SimilarResponse {
  model_version: string;
  source_movie_id: number | null;
  method: string;
  items: RecItem[];
}

export interface User {
  id: number;
  email: string;
  display_name: string | null;
  created_at: string;
}

export interface TokenOut {
  access_token: string;
  token_type: string;
  user: User;
}

export interface RatingOut {
  movie: MovieCard;
  rating: number;
  updated_at: string;
}

export interface RatingSaved {
  movie_id: number;
  rating: number;
  updated_at: string;
  total_ratings: number;
  recommendations_refreshed: boolean;
  collaborative_ready: boolean;
  min_ratings_for_collaborative: number;
}

export interface WatchlistOut {
  movie: MovieCard;
  created_at: string;
}

export interface Preferences {
  favorite_genres: string[];
  favorite_people: PersonRef[];
  onboarding_completed: boolean;
  updated_at: string | null;
}

export interface Mood {
  id: string;
  label: string;
  genres: string[];
}

export interface DiscoverBody {
  genres: string[];
  mood?: string | null;
  runtime_min?: number | null;
  runtime_max?: number | null;
  include_unknown_runtime?: boolean;
  min_rating?: number | null;
  year_min?: number | null;
  year_max?: number | null;
  mode?: Mode | null;
  k?: number;
}

export interface HomeData {
  featured: FeaturedMovie[];
  collections: Record<string, { synced_at: string; region: string | null; source: "tmdb" | "wikidata"; items: MovieCard[] }>;
  tmdb_configured: boolean;
  wiki_synced: boolean;
  attribution: string;
  drama_countries?: { code: string; label: string; count: number }[];
}

export interface Health {
  status: string;
  database: boolean;
  catalog_movies: number;
  movies_with_posters: number;
  model_loaded: boolean;
  model_version: string;
  model_error: string | null;
  tmdb_configured: boolean;
}

// The metrics payload is large and nested; typed loosely where it mirrors JSON reports.
export type ModeMetrics = Record<string, number>;
export interface Metrics {
  trained: boolean;
  evaluated?: boolean;
  message?: string;
  model_version?: string;
  manifest?: Record<string, any>;
  evaluation?: Record<string, any> | null;
  training?: Record<string, any> | null;
  eda?: Record<string, any> | null;
  preprocess?: Record<string, any> | null;
  figures: string[];
}
