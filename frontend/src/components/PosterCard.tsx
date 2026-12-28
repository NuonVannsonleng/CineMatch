import { Sparkles, Star } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { Link } from "react-router";
import { kindLabel, releaseLabel } from "../lib/format";
import type { MovieCard } from "../lib/types";
import { useSession } from "../lib/session";
import Poster from "./Poster";
import WatchlistButton from "./WatchlistButton";

interface Props {
  movie: MovieCard;
  explanation?: string;
  badge?: string;
  index?: number;
  sizes?: string;
  /** Title only under the poster (home showcase rails). */
  minimal?: boolean;
}

/** 2:3 poster card. Hover OR keyboard focus lifts the card and reveals quick actions;
 *  on touch devices (no hover) the actions are always visible. */
export default function PosterCard({ movie, explanation, badge, index = 0, sizes, minimal = false }: Props) {
  const reduce = useReducedMotion();
  const { ratings } = useSession();
  const mine = ratings.get(movie.id);
  const tag = badge ?? (movie.upcoming ? (releaseLabel(movie.release_date) ?? "Coming soon") : kindLabel(movie)) ?? undefined;
  return (
    <motion.article
      initial={reduce ? false : { opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -40px 0px" }}
      transition={{ duration: 0.35, delay: Math.min(index, 8) * 0.04, ease: [0.22, 1, 0.36, 1] }}
      className="group relative"
    >
      <div className="relative transition-transform duration-200 ease-[var(--ease-cinema)] group-hover:-translate-y-1.5 group-focus-within:-translate-y-1.5 motion-reduce:transform-none">
        <Link to={`/movie/${movie.id}`} className="block overflow-hidden rounded-2xl shadow-lg shadow-black/30 ring-1 ring-white/5" aria-label={`${movie.title}${movie.year ? `, ${movie.year}` : ""}`}>
          <Poster url={movie.poster_url} title={movie.title} year={movie.year} sizes={sizes} />
          <div className="pointer-events-none absolute inset-0 rounded-2xl bg-gradient-to-t from-black/60 via-transparent to-transparent opacity-0 transition-opacity duration-200 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100" />
        </Link>
        {tag && (
          <span className="absolute left-2 top-2 rounded-md bg-ink/85 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wide text-teal-300 ring-1 ring-white/10">
            {tag}
          </span>
        )}
        <div className="absolute inset-x-2 bottom-2 flex items-center justify-between gap-2 opacity-0 transition-opacity duration-200 group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100">
          <Link
            to={`/movie/${movie.id}#similar`}
            className="inline-flex items-center gap-1 rounded-full bg-accent px-2.5 py-1.5 text-[11px] font-bold shadow-md transition-colors duration-150 hover:bg-accent-600"
            aria-label={`Find movies similar to ${movie.title}`}
          >
            <Sparkles className="h-3 w-3" aria-hidden /> Similar
          </Link>
          <WatchlistButton movieId={movie.id} title={movie.title} />
        </div>
      </div>
      <div className="mt-2 px-0.5">
        <h3 className={`line-clamp-1 font-bold text-white ${minimal ? "text-xs sm:text-sm" : "text-sm"}`}>{movie.title}</h3>
        <p className={`items-center gap-2 text-xs text-fog ${minimal ? "hidden" : "flex"}`}>
          <span>{movie.year ?? "—"}</span>
          {movie.community_rating != null && (
            <span className="inline-flex items-center gap-0.5" title="MovieLens community rating (0.5–5, smoothed)">
              <Star className="h-3 w-3 fill-current text-amber-300" aria-hidden />
              <span className="sr-only">MovieLens community rating</span>
              {movie.community_rating.toFixed(1)}
            </span>
          )}
          {mine != null && <span className="font-semibold text-teal-300">You: {mine}★</span>}
        </p>
        {explanation && <p className="mt-1 line-clamp-2 text-[11px] leading-snug text-mist/80">{explanation}</p>}
      </div>
    </motion.article>
  );
}
