import { BarChart3, Compass, Heart, Home, Search, Sparkles, UserRound, X } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, Navigate, NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { useSession } from "../lib/session";

const LINKS = [
  { to: "/", label: "Home", icon: Home, end: true },
  { to: "/explore", label: "Explore", icon: Compass },
  { to: "/discover", label: "Find My Next Movie", short: "Discover", icon: Sparkles },
  { to: "/profile#watchlist", label: "My List", icon: Heart },
  { to: "/dashboard", label: "Model", icon: BarChart3 },
];

export function Logo() {
  return (
    <Link to="/" className="shrink-0 text-xl font-black tracking-tight sm:text-2xl" aria-label="CineMatch home">
      <span className="text-accent">CINE</span>
      <span>MATCH</span>
    </Link>
  );
}

function NavSearch() {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const nav = useNavigate();
  const input = useRef<HTMLInputElement>(null);
  const reduce = useReducedMotion();
  useEffect(() => {
    if (open) input.current?.focus();
  }, [open]);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    nav(`/explore?q=${encodeURIComponent(q.trim())}`);
    setOpen(false);
  };
  return (
    <form role="search" onSubmit={submit} className="flex items-center">
      <motion.div
        initial={false}
        animate={{ width: open ? 220 : 36 }}
        transition={{ duration: reduce ? 0 : 0.22, ease: [0.22, 1, 0.36, 1] }}
        className={`flex h-9 items-center overflow-hidden rounded-full transition-colors focus-within:ring-accent/60 ${open ? "bg-ink-800/90 ring-1 ring-white/10" : ""}`}
      >
        <button type={open ? "submit" : "button"} onClick={() => !open && setOpen(true)} aria-label={open ? "Search" : "Open search"} className="grid h-9 w-9 shrink-0 place-items-center">
          <Search className="h-4 w-4" aria-hidden />
        </button>
        {open && (
          <>
            <label htmlFor="nav-search" className="sr-only">Search movies</label>
            <input id="nav-search" ref={input} value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search movies"
              onKeyDown={(e) => e.key === "Escape" && setOpen(false)}
              className="min-w-0 flex-1 bg-transparent pr-2 text-sm placeholder:text-fog focus:outline-none" />
            <button type="button" onClick={() => setOpen(false)} aria-label="Close search" className="grid h-9 w-8 shrink-0 place-items-center text-fog">
              <X className="h-4 w-4" aria-hidden />
            </button>
          </>
        )}
      </motion.div>
    </form>
  );
}

function Navbar() {
  const { user } = useSession();
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const on = () => setScrolled(window.scrollY > 8);
    on();
    window.addEventListener("scroll", on, { passive: true });
    return () => window.removeEventListener("scroll", on);
  }, []);
  return (
    <header className={`sticky top-0 z-50 transition-colors duration-300 ${scrolled ? "bg-ink/90 shadow-lg shadow-black/20 backdrop-blur-md" : "bg-gradient-to-b from-ink to-ink/0"}`}>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:rounded-lg focus:bg-accent focus:px-3 focus:py-2">Skip to content</a>
      <nav aria-label="Main" className="mx-auto flex h-14 max-w-[1500px] items-center gap-4 px-4 sm:h-16 sm:px-6 lg:px-10">
        <Logo />
        <div className="ml-auto flex items-center gap-1 sm:gap-2">
          <ul className="flex items-center">
            {LINKS.map((l, i) => (
              <li key={l.to} className={i < 2 ? "" : "hidden lg:block"}>
                <NavLink to={l.to} end={l.end}
                  className={({ isActive }) => `rounded-lg px-2 py-2 text-sm font-semibold transition-colors duration-150 sm:px-3 ${isActive && !l.to.includes("#") ? "text-white" : "text-mist/75 hover:text-white"}`}>
                  {l.label}
                </NavLink>
              </li>
            ))}
          </ul>
          <NavSearch />
          <Link to={user ? "/profile" : "/login"} aria-label={user ? `My profile (${user.display_name || user.email})` : "Sign in"}
            title={user ? user.display_name || user.email : "Sign in"}
            className="grid h-9 w-9 place-items-center rounded-full ring-1 ring-white/25 transition-colors duration-150 hover:bg-ink-700 hover:ring-white/50">
            <UserRound className="h-4 w-4" aria-hidden />
          </Link>
        </div>
      </nav>
    </header>
  );
}

function MobileNav() {
  const { user } = useSession();
  const items = [
    { to: "/", label: "Home", icon: Home, end: true },
    { to: "/explore", label: "Explore", icon: Compass },
    { to: "/discover", label: "Discover", icon: Sparkles },
    { to: "/dashboard", label: "Model", icon: BarChart3 },
    { to: user ? "/profile" : "/login", label: user ? "Profile" : "Sign in", icon: UserRound },
  ];
  return (
    <nav aria-label="Mobile" className="fixed inset-x-0 bottom-0 z-50 border-t border-white/10 bg-ink/95 pb-[env(safe-area-inset-bottom)] backdrop-blur md:hidden">
      <ul className="grid grid-cols-5">
        {items.map((l) => (
          <li key={l.label}>
            <NavLink to={l.to} end={l.end}
              className={({ isActive }) => `flex min-h-14 flex-col items-center justify-center gap-0.5 text-[11px] font-semibold ${isActive ? "text-accent" : "text-mist/80"}`}>
              <l.icon className="h-5 w-5" aria-hidden />
              {l.label}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}

function Footer() {
  return (
    <footer className="mx-auto mt-16 max-w-[1500px] border-t border-white/5 px-4 pb-24 pt-8 text-xs text-fog sm:px-6 md:pb-10 lg:px-10">
      <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
        <div className="max-w-2xl space-y-1.5">
          <Logo />
          <p>Recommendations are produced by CineMatch's own models trained on the MovieLens latest-small dataset (GroupLens Research, University of Minnesota). CineMatch is a discovery tool — it does not stream movies.</p>
          <p>Posters and summaries come from Wikipedia (text CC BY-SA 4.0; poster images belong to their studios and are shown for identification). Film facts and box office come from Wikidata (CC0).</p>
          <p>Where shown, TMDB metadata and images are provided by TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
        </div>
        <a href="https://www.themoviedb.org/" target="_blank" rel="noreferrer" className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-ink-800 px-3 py-2 font-bold text-teal-300 ring-1 ring-white/10">
          Data: MovieLens · Metadata: TMDB
        </a>
      </div>
    </footer>
  );
}

export default function Layout() {
  const loc = useLocation();
  const reduce = useReducedMotion();
  useEffect(() => {
    if (loc.hash) {
      const t = setTimeout(() => document.getElementById(loc.hash.slice(1))?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" }), 450);
      return () => clearTimeout(t);
    }
    window.scrollTo({ top: 0 });
  }, [loc.pathname, loc.hash, reduce]);
  return (
    <div className="film-grain min-h-dvh">
      <Navbar />
      <AnimatePresence mode="wait">
        <motion.main
          id="main"
          key={loc.pathname}
          initial={{ opacity: 0, y: reduce ? 0 : 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: reduce ? 0.15 : 0.4, ease: [0.22, 1, 0.36, 1] }}
          className="mx-auto max-w-[1500px] px-4 sm:px-6 lg:px-10"
        >
          <Outlet />
        </motion.main>
      </AnimatePresence>
      <Footer />
      <MobileNav />
    </div>
  );
}

export function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, ready } = useSession();
  const loc = useLocation();
  if (!ready) return <div className="py-24 text-center text-fog" role="status">Loading your profile…</div>;
  if (!user) return <Navigate to={`/login?next=${encodeURIComponent(loc.pathname + loc.hash)}`} replace />;
  return <>{children}</>;
}
