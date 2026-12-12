import { Loader2 } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { Logo } from "../components/Layout";
import { useDocumentTitle } from "../lib/hooks";
import { useSession } from "../lib/session";

export default function Auth({ mode }: { mode: "login" | "register" }) {
  useDocumentTitle(mode === "login" ? "Sign in" : "Create account");
  const { login, register } = useSession();
  const nav = useNavigate();
  const [params] = useSearchParams();
  const next = params.get("next");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (mode === "register" && password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    setBusy(true);
    try {
      if (mode === "login") {
        await login(email, password);
        nav(next && next.startsWith("/") ? next : "/");
      } else {
        await register(email, password, name);
        nav("/profile"); // onboarding: favourite genres + first ratings
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const input = "mt-1 h-11 w-full rounded-xl bg-ink-700 px-3 text-sm ring-1 ring-white/10 focus:outline-none focus:ring-2 focus:ring-accent/70";
  return (
    <div className="grid min-h-[70vh] place-items-center py-10">
      <form onSubmit={submit} noValidate className="w-full max-w-sm space-y-4 rounded-3xl bg-ink-800/80 p-7 ring-1 ring-white/5" aria-labelledby="auth-title">
        <Logo />
        <h1 id="auth-title" className="text-2xl font-black">{mode === "login" ? "Welcome back" : "Create your account"}</h1>
        {mode === "register" && (
          <label className="block text-sm font-semibold">Display name <span className="font-normal text-fog">(optional)</span>
            <input className={input} value={name} onChange={(e) => setName(e.target.value)} autoComplete="nickname" maxLength={80} />
          </label>
        )}
        <label className="block text-sm font-semibold">Email
          <input className={input} type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" aria-invalid={!!error} />
        </label>
        <label className="block text-sm font-semibold">Password
          <input className={input} type="password" required minLength={mode === "register" ? 8 : 1} value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete={mode === "login" ? "current-password" : "new-password"} aria-describedby={mode === "register" ? "pw-help" : undefined} aria-invalid={!!error} />
          {mode === "register" && <span id="pw-help" className="mt-1 block text-xs font-normal text-fog">At least 8 characters.</span>}
        </label>
        {error && <p role="alert" className="rounded-lg bg-accent/15 px-3 py-2 text-sm text-accent-300">{error}</p>}
        <button disabled={busy || !email || !password} className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-xl bg-accent text-sm font-bold hover:bg-accent-600 disabled:opacity-50">
          {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
          {mode === "login" ? "Sign in" : "Create account"}
        </button>
        <p className="text-center text-sm text-fog">
          {mode === "login" ? <>New here? <Link to={`/register${next ? `?next=${encodeURIComponent(next)}` : ""}`} className="font-bold text-white hover:underline">Create an account</Link></>
            : <>Already have an account? <Link to="/login" className="font-bold text-white hover:underline">Sign in</Link></>}
        </p>
      </form>
    </div>
  );
}
