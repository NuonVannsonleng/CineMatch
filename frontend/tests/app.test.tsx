import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MotionGlobalConfig } from "motion/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import Hero from "../src/components/Hero";
import PosterCard from "../src/components/PosterCard";
import StarRating from "../src/components/StarRating";
import { ToastProvider } from "../src/components/Toast";
import { ApiError, api, buildQuery, tokenStore } from "../src/lib/api";
import { SessionProvider } from "../src/lib/session";
import type { FeaturedMovie, MovieCard } from "../src/lib/types";
import { countryName, releaseLabel } from "../src/lib/format";
import Discover from "../src/pages/Discover";
import Explore from "../src/pages/Explore";

// jsdom lacks these browser APIs used by Motion and the rails
beforeAll(() => {
  MotionGlobalConfig.skipAnimations = true;
  class IO { observe() {} unobserve() {} disconnect() {} takeRecords() { return []; } }
  (globalThis as any).IntersectionObserver = IO;
  (globalThis as any).ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
});

let reducedMotion = false;
beforeEach(() => {
  reducedMotion = false;
  window.matchMedia = vi.fn().mockImplementation((q: string) => ({
    matches: q.includes("prefers-reduced-motion") ? reducedMotion : false,
    media: q, addEventListener: vi.fn(), removeEventListener: vi.fn(), addListener: vi.fn(), removeListener: vi.fn(),
    onchange: null, dispatchEvent: vi.fn(),
  }));
  localStorage.clear();
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

const movie = (id: number, title: string, extra: Partial<MovieCard> = {}): MovieCard => ({
  id, title, year: 2014, genres: ["Sci-Fi"], poster_url: null, backdrop_url: null, poster_source: null, movielens_id: id, tmdb_id: null,
  community_rating: 4.1, community_rating_count: 120, tmdb_vote_average: null, runtime: null, in_model: true,
  kind: "movie", country: null, episodes: null, release_date: null, upcoming: false, ...extra,
});

function jsonResponse(body: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
}

function wrap(ui: React.ReactNode) {
  return render(
    <MemoryRouter>
      <SessionProvider>
        <ToastProvider>{ui}</ToastProvider>
      </SessionProvider>
    </MemoryRouter>,
  );
}

describe("API client", () => {
  it("builds repeated query params and skips empty values", () => {
    expect(buildQuery({ genre: ["Drama", "War"], q: "", k: 5, x: null })).toBe("?genre=Drama&genre=War&k=5");
  });

  it("sends the bearer token and surfaces API error details", async () => {
    tokenStore.set("abc123");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(() => jsonResponse({ detail: "Movie not found" }, 404));
    await expect(api.movie(999)).rejects.toMatchObject({ status: 404, message: "Movie not found" });
    const [, init] = fetchMock.mock.calls[0];
    expect((init!.headers as Record<string, string>).Authorization).toBe("Bearer abc123");
  });

  it("reports an unreachable backend clearly", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    const err = await api.health().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.message).toMatch(/Cannot reach the CineMatch API/);
  });
});

describe("StarRating", () => {
  it("is a keyboard-operable slider that saves on Enter", async () => {
    const onCommit = vi.fn().mockResolvedValue(undefined);
    render(<StarRating label="Rate Dune" value={null} onCommit={onCommit} />);
    const slider = screen.getByRole("slider", { name: "Rate Dune" });
    slider.focus();
    fireEvent.keyDown(slider, { key: "End" });
    fireEvent.keyDown(slider, { key: "ArrowLeft" });
    expect(slider).toHaveAttribute("aria-valuenow", "4.5");
    expect(onCommit).not.toHaveBeenCalled();
    fireEvent.keyDown(slider, { key: "Enter" });
    await waitFor(() => expect(onCommit).toHaveBeenCalledWith(4.5));
    expect(await screen.findByText(/Saved/)).toBeInTheDocument();
  });

  it("shows an honest error and restores the previous value when saving fails", async () => {
    const onCommit = vi.fn().mockRejectedValue(new Error("Network down"));
    render(<StarRating label="Rate Up" value={3} onCommit={onCommit} />);
    const slider = screen.getByRole("slider");
    fireEvent.keyDown(slider, { key: "End" });
    fireEvent.keyDown(slider, { key: "Enter" });
    expect(await screen.findByText(/Not saved: Network down/)).toBeInTheDocument();
    expect(slider).toHaveAttribute("aria-valuenow", "3");
  });
});

describe("PosterCard", () => {
  it("renders accessible fallback artwork and keyboard-reachable quick actions", async () => {
    wrap(<PosterCard movie={movie(7, "Spirited Away", { year: 2001 })} explanation="Similar genres to Your Name" />);
    expect(screen.getByRole("img", { name: /Poster for Spirited Away \(2001\).*placeholder/ })).toBeInTheDocument();
    expect(screen.getByText("Similar genres to Your Name")).toBeInTheDocument();
    // quick actions are real focusable controls, not hover-only
    const user = userEvent.setup();
    await user.tab();
    await user.tab();
    expect(screen.getByRole("link", { name: "Find movies similar to Spirited Away" })).toHaveFocus();
    expect(screen.getByRole("button", { name: "Add Spirited Away to My List" })).toBeInTheDocument();
  });

  it("uses the TMDB poster with responsive sizes when available", () => {
    wrap(<PosterCard movie={movie(8, "Dune", { poster_url: "https://image.tmdb.org/t/p/w342/abc.jpg" })} />);
    const img = screen.getByRole("img", { name: /Poster for Dune/ });
    expect(img).toHaveAttribute("loading", "lazy");
    expect(img.getAttribute("srcset")).toContain("/w500/abc.jpg 500w");
  });

  it("frames wide landscape posters with object-contain instead of cropping titles", () => {
    wrap(<PosterCard movie={movie(11, "GoldenEye", { poster_url: "https://upload.wikimedia.org/wikipedia/en/2/24/GoldenEye_-_UK_cinema_poster.jpg" })} />);
    const img = screen.getByRole("img", { name: /Poster for GoldenEye/ });
    Object.defineProperty(img, "naturalWidth", { value: 369, configurable: true });
    Object.defineProperty(img, "naturalHeight", { value: 270, configurable: true });
    fireEvent.load(img);
    expect(img.className).toContain("object-contain");
  });

  it("labels Asian dramas by country and leaves films unlabelled", () => {
    const { unmount } = wrap(<PosterCard movie={movie(9, "Crash Landing on You", { kind: "series", country: "KR", episodes: 16 })} />);
    expect(screen.getByText("K-drama")).toBeInTheDocument();
    unmount();
    wrap(<PosterCard movie={movie(10, "Interstellar")} />);
    expect(screen.queryByText(/drama/i)).not.toBeInTheDocument();
  });

  it("shows the release date on films that are not out yet, as exact as it is known", () => {
    const { unmount } = wrap(<PosterCard movie={movie(12, "Future Film", { upcoming: true, release_date: "2027-03-05" })} />);
    expect(screen.getByText("5 Mar 2027")).toBeInTheDocument();
    unmount();
    wrap(<PosterCard movie={movie(13, "Undated Film", { upcoming: true })} />);
    expect(screen.getByText("Coming soon")).toBeInTheDocument();
    expect(releaseLabel("2027-03")).toBe("Mar 2027");
    expect(releaseLabel("2027")).toBe("2027");
  });
});

describe("Explore", () => {
  function renderAt(url: string) {
    const calls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const u = String(input);
      calls.push(u);
      if (u.includes("/movies/genres")) return jsonResponse(["Drama"]);
      if (u.includes("/movies/countries")) return jsonResponse([{ code: "FR", count: 1200 }]);
      return jsonResponse({ items: [], page: 1, page_size: 24, total: 0, pages: 1, source: "local", notes: [] });
    });
    render(
      <MemoryRouter initialEntries={[url]}>
        <SessionProvider><ToastProvider><Explore /></ToastProvider></SessionProvider>
      </MemoryRouter>,
    );
    return () => calls.filter((u) => /\/movies\?/.test(u)).at(-1) ?? "";
  }

  it("hides posterless titles while browsing but searches everything", async () => {
    const last = renderAt("/explore");
    await waitFor(() => expect(last()).toContain("has_poster=true"));
    fireEvent.change(screen.getByLabelText("Search by title"), { target: { value: "rare film" } });
    await waitFor(() => expect(last()).toContain("q=rare+film"));
    expect(last()).not.toContain("has_poster");
  });

  it("switches to upcoming films sorted by release date, and lists countries by name", async () => {
    const last = renderAt("/explore?kind=series&country=KR");
    await userEvent.setup().click(screen.getByRole("radio", { name: "Coming soon" }));
    await waitFor(() => expect(last()).toContain("release=upcoming"));
    expect(last()).toContain("sort=soonest");
    expect(last()).not.toMatch(/country=|kind=/);
    expect(await screen.findByRole("option", { name: "France (1,200)" })).toBeInTheDocument();
    expect(countryName("not a code")).toBe("not a code");
  });
});

describe("Hero", () => {
  const items: FeaturedMovie[] = [
    { ...movie(1, "Interstellar"), overview: "Space.", tagline: null },
    { ...movie(2, "Inception"), overview: "Dreams.", tagline: null },
  ];

  it("auto-rotates and offers pause / next / previous", async () => {
    vi.useFakeTimers();
    wrap(<Hero items={items} />);
    expect(screen.getByRole("heading", { name: "Interstellar" })).toBeInTheDocument();
    await act(async () => { vi.advanceTimersByTime(10_500); });
    expect(screen.getByRole("heading", { name: "Inception" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Pause rotation" }));
    await act(async () => { vi.advanceTimersByTime(30_000); });
    expect(screen.getByRole("heading", { name: "Inception" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Next featured movie" }));
    expect(screen.getByRole("heading", { name: "Interstellar" })).toBeInTheDocument();
  });

  it("does not autoplay when the user prefers reduced motion", async () => {
    reducedMotion = true;
    vi.useFakeTimers();
    wrap(<Hero items={items} />);
    expect(screen.getByRole("button", { name: "Start rotation" })).toBeInTheDocument();
    await act(async () => { vi.advanceTimersByTime(30_000); });
    expect(screen.getByRole("heading", { name: "Interstellar" })).toBeInTheDocument();
  });

  it("shows a Wikipedia poster with credit when there is no wide backdrop", () => {
    const poster = "https://upload.wikimedia.org/wikipedia/en/b/bc/Interstellar_film_poster.jpg";
    wrap(<Hero items={[{ ...movie(1, "Interstellar", { poster_url: poster, poster_source: "wikipedia" }), overview: "Space.", tagline: null }]} />);
    expect(screen.getByRole("img", { name: "Poster for Interstellar" })).toHaveAttribute("src", poster);
    expect(screen.getByText("Poster: Wikipedia")).toBeInTheDocument();
  });
});

describe("Find My Next Movie", () => {
  it("sends the chosen filters to the backend and renders its ranked results with explanations", async () => {
    const calls: { url: string; body: any }[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : null });
      if (url.endsWith("/movies/genres")) return jsonResponse(["Drama", "Sci-Fi", "Horror"]);
      if (url.endsWith("/recommendations/moods"))
        return jsonResponse({ disclaimer: "Moods are a documented genre heuristic, not emotion recognition.", moods: [{ id: "mind-bending", label: "Mind-bending", genres: ["Sci-Fi", "Mystery"] }] });
      if (url.endsWith("/recommendations/discover"))
        return jsonResponse({
          model_version: "test", mode_requested: "content", mode_used: "content", fallback: false, fallback_reason: null, alpha: null, latency_ms: 1.2,
          notes: ["Mood 'Mind-bending' is a heuristic mapped to genres: Sci-Fi, Mystery."],
          items: [{ rank: 1, movie: movie(42, "Primer"), score: 0.9, predicted_rating: null, components: { content: 1, collaborative: null, popularity: null },
            explanation: "Matches genres you chose: Sci-Fi", fallback: false, fallback_reason: null }],
        });
      return jsonResponse({ detail: "unexpected" }, 500);
    });
    wrap(
      <Routes>
        <Route path="*" element={<Discover />} />
      </Routes>,
    );
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: /Mind-bending/ }));
    await user.click(await screen.findByRole("button", { name: "Horror" }));
    await user.click(screen.getByRole("button", { name: /Find my next movie/ }));
    expect(await screen.findByRole("heading", { name: "Primer" })).toBeInTheDocument();
    expect(screen.getByText("Matches genres you chose: Sci-Fi")).toBeInTheDocument();
    expect(screen.getByText(/heuristic mapped to genres/)).toBeInTheDocument();
    const post = calls.find((c) => c.url.endsWith("/recommendations/discover"))!;
    expect(post.body).toMatchObject({ mood: "mind-bending", genres: ["Horror"], include_unknown_runtime: true });
  });
});
