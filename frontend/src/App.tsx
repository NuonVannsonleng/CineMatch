import { MotionConfig } from "motion/react";
import { lazy, Suspense } from "react";
import { BrowserRouter, Link, Route, Routes } from "react-router";
import Layout, { RequireAuth } from "./components/Layout";
import { ToastProvider } from "./components/Toast";
import { SessionProvider } from "./lib/session";
import Home from "./pages/Home";

const Explore = lazy(() => import("./pages/Explore"));
const MovieDetail = lazy(() => import("./pages/MovieDetail"));
const Discover = lazy(() => import("./pages/Discover"));
const Profile = lazy(() => import("./pages/Profile"));
const Person = lazy(() => import("./pages/Person"));
const Dashboard = lazy(() => import("./pages/Dashboard"));
const Auth = lazy(() => import("./pages/Auth"));

function NotFound() {
  return (
    <div className="py-24 text-center">
      <h1 className="text-4xl font-black">Scene not found</h1>
      <p className="mt-2 text-fog">That page doesn't exist.</p>
      <Link to="/" className="mt-6 inline-block rounded-xl bg-accent px-5 py-2.5 text-sm font-bold">Back home</Link>
    </div>
  );
}

const Loading = () => <div className="py-24 text-center text-fog" role="status">Loading…</div>;

export default function App() {
  return (
    // reducedMotion="user": Motion honours prefers-reduced-motion for every animation
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <SessionProvider>
          <ToastProvider>
            <Suspense fallback={<Loading />}>
              <Routes>
                <Route element={<Layout />}>
                  <Route index element={<Home />} />
                  <Route path="explore" element={<Explore />} />
                  <Route path="movie/:id" element={<MovieDetail />} />
                  <Route path="person/:id" element={<Person />} />
                  <Route path="discover" element={<Discover />} />
                  <Route path="dashboard" element={<Dashboard />} />
                  <Route path="profile" element={<RequireAuth><Profile /></RequireAuth>} />
                  <Route path="login" element={<Auth mode="login" />} />
                  <Route path="register" element={<Auth mode="register" />} />
                  <Route path="*" element={<NotFound />} />
                </Route>
              </Routes>
            </Suspense>
          </ToastProvider>
        </SessionProvider>
      </BrowserRouter>
    </MotionConfig>
  );
}
