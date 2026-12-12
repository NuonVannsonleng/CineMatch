import { ChevronLeft, ChevronRight } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router";

interface RailProps {
  title: string;
  subtitle?: ReactNode;
  seeAll?: string;
  children: ReactNode;
  id?: string;
}

/** Horizontal rail: scroll-snap, mouse drag, touch swipe (native), arrow keys and buttons.
 *  No scroll hijacking — vertical page scrolling is never intercepted. */
export default function Rail({ title, subtitle, seeAll, children, id }: RailProps) {
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef({ active: false, startX: 0, startScroll: 0, moved: false });
  const [edges, setEdges] = useState({ start: true, end: false });

  const update = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    setEdges({ start: el.scrollLeft <= 4, end: el.scrollLeft + el.clientWidth >= el.scrollWidth - 4 });
  }, []);

  useEffect(() => {
    update();
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [update, children]);

  const scrollByPage = (dir: 1 | -1) => {
    const el = ref.current;
    if (!el) return;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    el.scrollBy({ left: dir * el.clientWidth * 0.85, behavior: reduce ? "auto" : "smooth" });
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      scrollByPage(1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      scrollByPage(-1);
    }
  };

  // mouse drag (touch uses native momentum scrolling)
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.pointerType !== "mouse" || e.button !== 0 || !ref.current) return;
    drag.current = { active: true, startX: e.clientX, startScroll: ref.current.scrollLeft, moved: false };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d.active || !ref.current) return;
    const dx = e.clientX - d.startX;
    if (Math.abs(dx) > 5) {
      d.moved = true;
      ref.current.style.scrollSnapType = "none";
      ref.current.scrollLeft = d.startScroll - dx;
    }
  };
  const endDrag = () => {
    if (ref.current) ref.current.style.scrollSnapType = "";
    setTimeout(() => (drag.current.moved = false), 0);
    drag.current.active = false;
  };
  const onClickCapture = (e: React.MouseEvent) => {
    if (drag.current.moved) {
      e.preventDefault();
      e.stopPropagation();
    }
  };

  const headingId = `${id ?? title.replace(/\W+/g, "-").toLowerCase()}-heading`;
  return (
    <section aria-labelledby={headingId} className="relative" id={id}>
      <div className="mb-3 flex items-end justify-between gap-4">
        <div>
          <h2 id={headingId} className="text-lg font-extrabold tracking-tight sm:text-xl">
            {title}
          </h2>
          {subtitle && <div className="mt-0.5 text-sm text-fog">{subtitle}</div>}
        </div>
        <div className="flex items-center gap-2">
          {seeAll && (
            <Link to={seeAll} className="text-sm font-semibold text-mist hover:text-white">
              Explore all <span aria-hidden>›</span>
            </Link>
          )}
          <div className="hidden gap-1 md:flex">
            <button type="button" onClick={() => scrollByPage(-1)} disabled={edges.start} aria-label={`Scroll ${title} left`}
              className="grid h-8 w-8 place-items-center rounded-full bg-ink-800 ring-1 ring-white/10 transition-opacity hover:bg-ink-700 disabled:opacity-30">
              <ChevronLeft className="h-4 w-4" aria-hidden />
            </button>
            <button type="button" onClick={() => scrollByPage(1)} disabled={edges.end} aria-label={`Scroll ${title} right`}
              className="grid h-8 w-8 place-items-center rounded-full bg-ink-800 ring-1 ring-white/10 transition-opacity hover:bg-ink-700 disabled:opacity-30">
              <ChevronRight className="h-4 w-4" aria-hidden />
            </button>
          </div>
        </div>
      </div>
      <div
        ref={ref}
        role="region"
        aria-label={`${title} — use left and right arrow keys to scroll`}
        tabIndex={0}
        onKeyDown={onKeyDown}
        onScroll={update}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerLeave={endDrag}
        onClickCapture={onClickCapture}
        className="no-scrollbar -mx-4 flex snap-x snap-mandatory gap-3 overflow-x-auto scroll-px-4 px-4 pb-2 pt-2 sm:-mx-6 sm:scroll-px-6 sm:px-6 lg:-mx-10 lg:scroll-px-10 lg:px-10"
      >
        {children}
      </div>
    </section>
  );
}

export function RailItem({ children }: { children: ReactNode }) {
  return <div className="w-[30vw] max-w-44 shrink-0 snap-start sm:w-40 lg:w-48 lg:max-w-none">{children}</div>;
}
