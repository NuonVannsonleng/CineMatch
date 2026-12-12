import { Check, Loader2, Star, X } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";

interface Props {
  value: number | null;
  onCommit: (v: number) => Promise<unknown>;
  onClear?: () => Promise<unknown>;
  label: string;
  size?: "sm" | "md";
}

type Status = "idle" | "saving" | "saved" | "error";

/** Half-star rating (0.5–5) on the MovieLens scale.
 *  Keyboard: ←/→ (or ↑/↓) adjust by half a star, Home/End jump, Enter saves. Click a star half to save. */
export default function StarRating({ value, onCommit, onClear, label, size = "md" }: Props) {
  const [pending, setPending] = useState<number | null>(value);
  const [hover, setHover] = useState<number | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [err, setErr] = useState<string | null>(null);
  const reduce = useReducedMotion();
  useEffect(() => setPending(value), [value]);

  const shown = hover ?? pending ?? 0;
  const px = size === "sm" ? "h-5 w-5" : "h-7 w-7";

  async function commit(v: number) {
    setPending(v);
    setStatus("saving");
    setErr(null);
    try {
      await onCommit(v);
      setStatus("saved");
      setTimeout(() => setStatus((s) => (s === "saved" ? "idle" : s)), 1800);
    } catch (e) {
      setStatus("error");
      setErr((e as Error).message);
      setPending(value);
    }
  }

  function onKeyDown(e: React.KeyboardEvent) {
    const cur = pending ?? 0;
    let next: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") next = Math.min(5, (cur || 0) + 0.5);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = Math.max(0.5, (cur || 1) - 0.5);
    else if (e.key === "Home") next = 0.5;
    else if (e.key === "End") next = 5;
    else if ((e.key === "Enter" || e.key === " ") && pending != null) {
      e.preventDefault();
      if (pending !== value) commit(pending);
      return;
    }
    if (next != null) {
      e.preventDefault();
      setPending(next);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-3">
      <div
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={0.5}
        aria-valuemax={5}
        aria-valuenow={pending ?? undefined}
        aria-valuetext={pending ? `${pending} out of 5 stars${pending !== value ? " — press Enter to save" : ""}` : "Not rated"}
        onKeyDown={onKeyDown}
        onMouseLeave={() => setHover(null)}
        className="inline-flex items-center gap-0.5 rounded-lg p-1"
      >
        {[1, 2, 3, 4, 5].map((i) => {
          const fill = shown >= i ? 1 : shown >= i - 0.5 ? 0.5 : 0;
          return (
            <span key={i} className={`relative ${px}`}>
              <Star className={`absolute inset-0 ${px} text-ink-600`} aria-hidden strokeWidth={1.5} />
              <motion.span
                className="absolute inset-0 overflow-hidden"
                initial={false}
                animate={{ width: `${fill * 100}%` }}
                transition={{ duration: reduce ? 0 : 0.15 }}
              >
                <Star className={`${px} fill-amber-300 text-amber-300`} aria-hidden strokeWidth={1.5} />
              </motion.span>
              {/* two click targets per star: left half = x.5, right half = x.0 */}
              <button type="button" tabIndex={-1} aria-hidden="true" className="absolute inset-y-0 left-0 w-1/2 cursor-pointer"
                onMouseEnter={() => setHover(i - 0.5)} onClick={() => commit(i - 0.5)} />
              <button type="button" tabIndex={-1} aria-hidden="true" className="absolute inset-y-0 right-0 w-1/2 cursor-pointer"
                onMouseEnter={() => setHover(i)} onClick={() => commit(i)} />
            </span>
          );
        })}
      </div>
      <span className="min-w-[4.5rem] text-sm text-mist" aria-live="polite">
        {status === "saving" && (
          <span className="inline-flex items-center gap-1"><Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> Saving…</span>
        )}
        {status === "saved" && (
          <motion.span initial={reduce ? false : { opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} className="inline-flex items-center gap-1 text-teal-300">
            <Check className="h-3.5 w-3.5" aria-hidden /> Saved
          </motion.span>
        )}
        {status === "error" && <span className="text-accent-300">Not saved: {err}</span>}
        {status === "idle" && (pending != null ? `${pending} / 5` : "Not rated")}
      </span>
      {onClear && value != null && status !== "saving" && (
        <button type="button" onClick={() => onClear().then(() => setPending(null))}
          className="inline-flex items-center gap-1 text-xs text-fog underline-offset-2 hover:text-white hover:underline">
          <X className="h-3 w-3" aria-hidden /> Clear
        </button>
      )}
    </div>
  );
}
