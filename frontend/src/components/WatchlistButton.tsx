import { Check, Heart, Loader2, Plus } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { useState } from "react";
import { useLocation, useNavigate } from "react-router";
import { useSession } from "../lib/session";
import { useToast } from "./Toast";

export default function WatchlistButton({ movieId, title, variant = "icon" }: { movieId: number; title: string; variant?: "icon" | "full" }) {
  const { user, watchlist, toggleWatchlist } = useSession();
  const toast = useToast();
  const nav = useNavigate();
  const loc = useLocation();
  const reduce = useReducedMotion();
  const [pending, setPending] = useState(false);
  const saved = watchlist.has(movieId);

  async function onClick(e: React.MouseEvent) {
    e.preventDefault();
    e.stopPropagation();
    if (!user) {
      nav(`/login?next=${encodeURIComponent(loc.pathname + loc.search)}`);
      return;
    }
    setPending(true);
    try {
      const now = await toggleWatchlist(movieId);
      toast(now ? `Added “${title}” to My List` : `Removed “${title}” from My List`, "success");
    } catch (err) {
      toast(`Couldn't update My List: ${(err as Error).message}`, "error");
    } finally {
      setPending(false);
    }
  }

  const label = saved ? `Remove ${title} from My List` : `Add ${title} to My List`;
  const icon = pending ? (
    <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
  ) : (
    <motion.span key={String(saved)} initial={reduce ? false : { scale: 0.6 }} animate={{ scale: 1 }} transition={{ type: "spring", stiffness: 500, damping: 18 }} className="inline-flex">
      <Heart className={`h-4 w-4 ${saved ? "fill-accent text-accent" : ""}`} aria-hidden />
    </motion.span>
  );

  if (variant === "full") {
    const FullIcon = saved ? Check : Plus;
    return (
      <button type="button" onClick={onClick} disabled={pending} aria-pressed={saved} aria-label={label}
        className="inline-flex items-center gap-1.5 rounded-lg bg-ink-600 px-4 py-2.5 text-sm font-bold ring-1 ring-white/10 transition-colors duration-200 hover:bg-ink-700 disabled:opacity-70">
        {pending ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <FullIcon className={`h-4 w-4 ${saved ? "text-teal-300" : ""}`} aria-hidden />}
        {saved ? "In My List" : "My List"}
      </button>
    );
  }
  return (
    <button type="button" onClick={onClick} disabled={pending} aria-pressed={saved} aria-label={label} title={label}
      className="grid h-9 w-9 place-items-center rounded-full bg-ink/85 ring-1 ring-white/15 backdrop-blur transition-colors duration-200 hover:bg-ink-700 disabled:opacity-70">
      {icon}
    </button>
  );
}
