import { AlertTriangle, Film, RotateCw } from "lucide-react";
import type { ReactNode } from "react";

export function CardSkeleton() {
  return (
    <div aria-hidden="true">
      <div className="skeleton aspect-[2/3] rounded-2xl" />
      <div className="skeleton mt-2 h-3.5 w-3/4 rounded" />
      <div className="skeleton mt-1.5 h-3 w-1/3 rounded" />
    </div>
  );
}

export function RailSkeleton({ count = 7 }: { count?: number }) {
  return (
    <div className="flex gap-3 overflow-hidden" role="status" aria-label="Loading movies">
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="w-[30vw] max-w-44 shrink-0 sm:w-40 lg:w-48 lg:max-w-none">
          <CardSkeleton />
        </div>
      ))}
    </div>
  );
}

export function GridSkeleton({ count = 12 }: { count?: number }) {
  return (
    <div className="grid grid-cols-2 gap-x-4 gap-y-6 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6" role="status" aria-label="Loading movies">
      {Array.from({ length: count }, (_, i) => (
        <CardSkeleton key={i} />
      ))}
    </div>
  );
}

export function ErrorState({ error, onRetry, compact = false }: { error: Error; onRetry?: () => void; compact?: boolean }) {
  return (
    <div role="alert" className={`flex flex-col items-start gap-3 rounded-2xl bg-ink-800/70 ring-1 ring-accent/30 ${compact ? "p-4" : "p-6"}`}>
      <div className="flex items-center gap-2 font-bold text-accent-300">
        <AlertTriangle className="h-5 w-5" aria-hidden /> Something went wrong
      </div>
      <p className="text-sm text-mist">{error.message}</p>
      {onRetry && (
        <button onClick={onRetry} className="inline-flex items-center gap-2 rounded-lg bg-ink-700 px-3 py-2 text-sm font-semibold ring-1 ring-white/10 hover:bg-ink-600">
          <RotateCw className="h-4 w-4" aria-hidden /> Try again
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-3 rounded-2xl border border-dashed border-white/10 px-6 py-12 text-center">
      <div className="grid h-12 w-12 place-items-center rounded-full bg-ink-800 text-fog">{icon ?? <Film className="h-6 w-6" aria-hidden />}</div>
      <h3 className="text-lg font-bold">{title}</h3>
      {children && <div className="max-w-md text-sm text-fog">{children}</div>}
    </div>
  );
}
