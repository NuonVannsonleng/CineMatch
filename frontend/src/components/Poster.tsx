import { useEffect, useState } from "react";
import FallbackArt from "./FallbackArt";

/** TMDB poster with responsive sizes; falls back to original artwork when missing or broken. */
export function srcSetFor(url: string | null): string | undefined {
  if (!url) return undefined;
  const m = url.match(/^(.*\/t\/p\/)w\d+(\/.*)$/);
  if (!m) return undefined;
  return ["w185 185w", "w342 342w", "w500 500w"].map((s) => `${m[1]}${s.split(" ")[0]}${m[2]} ${s.split(" ")[1]}`).join(", ");
}

export default function Poster({
  url, title, year, className = "", sizes = "(max-width: 640px) 45vw, 200px", eager = false,
}: { url: string | null; title: string; year?: number | null; className?: string; sizes?: string; eager?: boolean }) {
  const [broken, setBroken] = useState(false);
  const [isWide, setIsWide] = useState(false);
  useEffect(() => {
    setBroken(false);
    setIsWide(false);
  }, [url]);
  const alt = `Poster for ${title}${year ? ` (${year})` : ""}`;
  return (
    <div className={`relative aspect-[2/3] overflow-hidden bg-ink-800 ${className}`}>
      {url && !broken ? (
        <>
          {isWide && (
            <img
              src={url}
              alt=""
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 h-full w-full scale-110 object-cover opacity-45 blur-md"
            />
          )}
          <img
            src={url}
            srcSet={srcSetFor(url)}
            sizes={sizes}
            alt={alt}
            loading={eager ? "eager" : "lazy"}
            decoding="async"
            onLoad={(e) => {
              const { naturalWidth, naturalHeight } = e.currentTarget;
              if (naturalWidth > 0 && naturalHeight > 0 && naturalWidth > naturalHeight * 1.15) {
                setIsWide(true);
              }
            }}
            onError={() => setBroken(true)}
            className={`relative h-full w-full ${isWide ? "object-contain p-1.5" : "object-cover"} transition-transform duration-300 ease-[var(--ease-cinema)] group-hover:scale-[1.04] group-focus-within:scale-[1.04] motion-reduce:transition-none motion-reduce:group-hover:scale-100`}
          />
        </>
      ) : (
        <div role="img" aria-label={`${alt} — illustrated placeholder, no official poster available`} className="h-full w-full transition-transform duration-300 group-hover:scale-[1.04] group-focus-within:scale-[1.04] motion-reduce:transition-none">
          <FallbackArt title={title} year={year} />
        </div>
      )}
    </div>
  );
}
