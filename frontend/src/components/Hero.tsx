import { ChevronLeft, ChevronRight, Pause, Play, Sparkles } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState } from "react";
import { Link } from "react-router";
import { usePrefersReducedMotion } from "../lib/hooks";
import type { FeaturedMovie } from "../lib/types";
import FallbackArt from "./FallbackArt";
import WatchlistButton from "./WatchlistButton";

const ROTATE_MS = 10_000; // within the 8–12 s guideline

/** Featured-movie card: full-bleed backdrop on top, details panel underneath. */
export default function Hero({ items }: { items: FeaturedMovie[] }) {
  const reduce = usePrefersReducedMotion();
  const [index, setIndex] = useState(0);
  const [autoplay, setAutoplay] = useState(!reduce); // disabled when reduced motion is requested
  const [interacting, setInteracting] = useState(false);
  const movie = items[index];

  useEffect(() => {
    if (reduce) setAutoplay(false);
  }, [reduce]);

  useEffect(() => {
    if (!autoplay || interacting || items.length < 2) return;
    const t = setTimeout(() => setIndex((i) => (i + 1) % items.length), ROTATE_MS);
    return () => clearTimeout(t);
  }, [autoplay, interacting, index, items.length]);

  if (!movie) return null;
  const go = (d: number) => setIndex((i) => (i + d + items.length) % items.length);
  const genres = movie.genres.slice(0, 2);
  const stagger = (i: number) => ({
    initial: reduce ? { opacity: 0 } : { opacity: 0, y: 12 },
    animate: { opacity: 1, y: 0 },
    transition: { duration: reduce ? 0.2 : 0.45, delay: reduce ? 0 : 0.08 + i * 0.07, ease: [0.22, 1, 0.36, 1] as const },
  });
  const blurb =
    movie.tagline ||
    movie.overview ||
    (movie.community_rating_count
      ? `Rated by ${movie.community_rating_count} MovieLens users · ${movie.community_rating?.toFixed(1)}★ smoothed average.`
      : "Discover your next favorite movie.");

  return (
    <section
      aria-roledescription="carousel"
      aria-label="Featured movies"
      onMouseEnter={() => setInteracting(true)}
      onMouseLeave={() => setInteracting(false)}
      onFocusCapture={() => setInteracting(true)}
      onBlurCapture={() => setInteracting(false)}
      className="overflow-hidden rounded-2xl bg-ink-800 shadow-xl shadow-black/30 ring-1 ring-white/5"
    >
      <div className="relative aspect-[16/9] w-full overflow-hidden bg-ink-900 sm:aspect-[2/1] lg:aspect-[12/5]">
        <AnimatePresence initial={false}>
          <motion.div
            key={movie.id}
            className="absolute inset-0"
            initial={{ opacity: 0, scale: reduce ? 1 : 1.04 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: reduce ? 0.2 : 0.7, ease: [0.22, 1, 0.36, 1] }}
          >
            {movie.backdrop_url ? (
              <img src={movie.backdrop_url} alt="" className="h-full w-full object-cover" fetchPriority="high" />
            ) : movie.poster_url ? (
              <div className="relative h-full w-full">
                <img src={movie.poster_url} alt="" aria-hidden className="absolute inset-0 h-full w-full scale-125 object-cover opacity-70 blur-2xl" />
                <div className="absolute inset-0 bg-gradient-to-r from-ink-900/70 via-ink-900/20 to-ink-900/70" />
                <img src={movie.poster_url} alt={`Poster for ${movie.title}`} fetchPriority="high"
                  className="absolute left-1/2 top-1/2 h-[86%] -translate-x-1/2 -translate-y-1/2 rounded-xl object-cover shadow-2xl shadow-black/60 ring-1 ring-white/10" />
              </div>
            ) : (
              <FallbackArt title={movie.title} year={movie.year} variant="backdrop" />
            )}
          </motion.div>
        </AnimatePresence>
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-1/4 bg-gradient-to-t from-ink-800/70 to-transparent" />
        {(movie.backdrop_url || movie.poster_url) && (
          <span className="absolute bottom-3 left-3 rounded-full bg-white/75 px-2.5 py-0.5 text-[11px] font-semibold text-ink backdrop-blur">
            {movie.backdrop_url || movie.poster_source === "tmdb" ? "Image: TMDB" : movie.poster_source === "tvmaze" ? "Poster: TVmaze" : "Poster: Wikipedia"}
          </span>
        )}
      </div>

      <div className="flex flex-col gap-5 p-5 sm:p-7 lg:flex-row lg:items-end lg:justify-between">
        <div key={movie.id} aria-live="polite" className="min-w-0">
          <motion.p {...stagger(0)} className="text-xs font-extrabold uppercase tracking-wide text-accent">
            Featured movie
          </motion.p>
          <motion.h1 {...stagger(1)} className="mt-1.5 text-3xl font-black uppercase leading-none tracking-tight sm:text-4xl lg:text-5xl">
            {movie.title}
          </motion.h1>
          <motion.p {...stagger(2)} className="mt-2 text-sm text-mist">
            {[movie.year, ...genres].filter(Boolean).join(" · ")}
          </motion.p>
          <motion.p {...stagger(3)} className="mt-3 line-clamp-2 max-w-2xl text-sm font-semibold text-white/90 sm:text-base">
            {blurb}
          </motion.p>
          <motion.div {...stagger(4)} className="mt-4 flex flex-wrap gap-2.5">
            <Link
              to={`/movie/${movie.id}#similar`}
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-bold shadow-lg shadow-accent/20 transition-colors duration-200 hover:bg-accent-600"
            >
              <Sparkles className="h-4 w-4" aria-hidden /> Find similar movies
            </Link>
            <WatchlistButton movieId={movie.id} title={movie.title} variant="full" />
          </motion.div>
        </div>

        {items.length > 1 && (
          <div className="flex shrink-0 items-center gap-2">
            <div className="mr-1 flex items-center gap-1.5" role="tablist" aria-label="Choose featured movie">
              {items.map((m, i) => (
                <button key={m.id} role="tab" aria-selected={i === index} aria-label={`Show ${m.title}`} onClick={() => setIndex(i)}
                  className={`h-1.5 rounded-full transition-all duration-300 ${i === index ? "w-6 bg-accent" : "w-2.5 bg-white/30 hover:bg-white/60"}`} />
              ))}
            </div>
            <button onClick={() => go(-1)} aria-label="Previous featured movie" className="grid h-9 w-9 place-items-center rounded-full bg-ink-700 ring-1 ring-white/10 hover:bg-ink-600">
              <ChevronLeft className="h-4 w-4" aria-hidden />
            </button>
            <button onClick={() => setAutoplay((a) => !a)} aria-label={autoplay ? "Pause rotation" : "Start rotation"} aria-pressed={!autoplay}
              className="grid h-9 w-9 place-items-center rounded-full bg-ink-700 ring-1 ring-white/10 hover:bg-ink-600">
              {autoplay ? <Pause className="h-4 w-4" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}
            </button>
            <button onClick={() => go(1)} aria-label="Next featured movie" className="grid h-9 w-9 place-items-center rounded-full bg-ink-700 ring-1 ring-white/10 hover:bg-ink-600">
              <ChevronRight className="h-4 w-4" aria-hidden />
            </button>
          </div>
        )}
      </div>
    </section>
  );
}
