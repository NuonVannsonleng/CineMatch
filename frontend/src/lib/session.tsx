// Auth + per-user state (ratings and watchlist) shared across the app.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, tokenStore } from "./api";
import type { MovieCard, RatingSaved, User } from "./types";

interface SessionValue {
  user: User | null;
  ready: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, name?: string) => Promise<void>;
  logout: () => void;
  ratings: Map<number, number>;
  watchlist: Set<number>;
  /** increments whenever ratings/preferences change on the server, so recommendation views refetch */
  profileVersion: number;
  bumpProfile: () => void;
  rate: (movie: MovieCard | number, value: number) => Promise<RatingSaved>;
  unrate: (movieId: number) => Promise<void>;
  toggleWatchlist: (movieId: number) => Promise<boolean>;
}

const SessionContext = createContext<SessionValue | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);
  const [ratings, setRatings] = useState<Map<number, number>>(new Map());
  const [watchlist, setWatchlist] = useState<Set<number>>(new Set());
  const [profileVersion, setProfileVersion] = useState(0);

  const loadUserData = useCallback(async () => {
    const [r, w] = await Promise.all([api.ratings(), api.watchlist()]);
    setRatings(new Map(r.map((x) => [x.movie.id, x.rating])));
    setWatchlist(new Set(w.map((x) => x.movie.id)));
  }, []);

  useEffect(() => {
    if (!tokenStore.get()) {
      setReady(true);
      return;
    }
    api
      .me()
      .then(async (u) => {
        setUser(u);
        await loadUserData();
      })
      .catch(() => tokenStore.set(null))
      .finally(() => setReady(true));
  }, [loadUserData]);

  const login = useCallback(
    async (email: string, password: string) => {
      const t = await api.login(email, password);
      tokenStore.set(t.access_token);
      setUser(t.user);
      await loadUserData();
      setProfileVersion((v) => v + 1);
    },
    [loadUserData],
  );

  const register = useCallback(async (email: string, password: string, name?: string) => {
    const t = await api.register(email, password, name);
    tokenStore.set(t.access_token);
    setUser(t.user);
    setRatings(new Map());
    setWatchlist(new Set());
    setProfileVersion((v) => v + 1);
  }, []);

  const logout = useCallback(() => {
    tokenStore.set(null);
    setUser(null);
    setRatings(new Map());
    setWatchlist(new Set());
    setProfileVersion((v) => v + 1);
  }, []);

  const rate = useCallback(async (movie: MovieCard | number, value: number) => {
    const id = typeof movie === "number" ? movie : movie.id;
    const saved = await api.rate(id, value); // update only after server success
    setRatings((m) => new Map(m).set(id, saved.rating));
    setProfileVersion((v) => v + 1);
    return saved;
  }, []);

  const unrate = useCallback(async (movieId: number) => {
    await api.unrate(movieId);
    setRatings((m) => {
      const n = new Map(m);
      n.delete(movieId);
      return n;
    });
    setProfileVersion((v) => v + 1);
  }, []);

  const toggleWatchlist = useCallback(
    async (movieId: number) => {
      const has = watchlist.has(movieId);
      if (has) await api.removeFromWatchlist(movieId);
      else await api.addToWatchlist(movieId);
      setWatchlist((s) => {
        const n = new Set(s);
        if (has) n.delete(movieId);
        else n.add(movieId);
        return n;
      });
      return !has;
    },
    [watchlist],
  );

  const value = useMemo(
    () => ({
      user, ready, login, register, logout, ratings, watchlist, profileVersion,
      bumpProfile: () => setProfileVersion((v) => v + 1),
      rate, unrate, toggleWatchlist,
    }),
    [user, ready, login, register, logout, ratings, watchlist, profileVersion, rate, unrate, toggleWatchlist],
  );
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession(): SessionValue {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used inside <SessionProvider>");
  return ctx;
}
