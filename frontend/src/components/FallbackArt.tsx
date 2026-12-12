// Original, deterministic illustrated artwork used when no authorized TMDB poster exists.
// Same title -> same artwork. Purely decorative: the card itself carries the accessible text.

const PALETTES = [
  { bg: "#24405a", sun: "#cfc6a6", fg: "#0f1728" },
  { bg: "#2b3245", sun: "#f09a62", fg: "#0f1728" },
  { bg: "#1f4a3f", sun: "#cfe0bd", fg: "#0f1728" },
  { bg: "#5e4560", sun: "#e8c2a0", fg: "#0f1728" },
  { bg: "#9a5a3c", sun: "#fbd3a1", fg: "#0f1728" },
  { bg: "#2f5876", sun: "#d6e4ea", fg: "#0f1728" },
  { bg: "#3b2f4f", sun: "#e44756", fg: "#0f1728" },
  { bg: "#1d3b4a", sun: "#5cc3c7", fg: "#0f1728" },
];

export function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function Motif({ kind, fg, sun, w, h }: { kind: number; fg: string; sun: string; w: number; h: number }) {
  const base = h * 0.68;
  switch (kind) {
    case 0: // forest
      return (
        <g fill={fg}>
          {Array.from({ length: 6 }, (_, i) => {
            const x = (w / 6) * i + w / 12;
            const th = h * (0.32 + ((i * 37) % 5) * 0.04);
            return <polygon key={i} points={`${x - w * 0.07},${base} ${x},${base - th} ${x + w * 0.07},${base}`} />;
          })}
          <rect x="0" y={base} width={w} height={h - base} />
        </g>
      );
    case 1: // mountain + light beam
      return (
        <g>
          <polygon points={`0,${base} ${w * 0.5},${h * 0.3} ${w},${base}`} fill={fg} />
          <line x1={w * 0.18} y1={h * 0.6} x2={w * 0.82} y2={h * 0.42} stroke={sun} strokeWidth={w * 0.012} />
          <rect x="0" y={base} width={w} height={h - base} fill={fg} />
        </g>
      );
    case 2: // rings
      return (
        <g fill="none" stroke={sun} strokeOpacity="0.7">
          {[0.36, 0.42, 0.48].map((r, i) => (
            <path key={i} d={`M ${w / 2 - w * r} ${h * 0.42} A ${w * r} ${w * r} 0 0 1 ${w / 2 + w * r} ${h * 0.42}`} strokeWidth={w * 0.02} />
          ))}
          <rect x="0" y={base} width={w} height={h - base} fill={fg} stroke="none" />
        </g>
      );
    default: // dunes
      return (
        <g fill={fg}>
          <path d={`M0 ${base - h * 0.06} Q ${w * 0.3} ${base - h * 0.2} ${w * 0.6} ${base - h * 0.05} T ${w} ${base - h * 0.1} V ${h} H 0 Z`} />
        </g>
      );
  }
}

export default function FallbackArt({ title, year, variant = "poster", showTitle = true }: { title: string; year?: number | null; variant?: "poster" | "backdrop"; showTitle?: boolean }) {
  const h = hashString(`${title}|${year ?? ""}`);
  const p = PALETTES[h % PALETTES.length];
  const kind = (h >> 4) % 4;
  const w = variant === "poster" ? 200 : 640;
  const ht = variant === "poster" ? 300 : 360;
  const cx = variant === "poster" ? w / 2 : w * (0.62 + ((h >> 8) % 20) / 100);
  const r = variant === "poster" ? w * 0.3 : ht * 0.3;
  const stars = Array.from({ length: variant === "poster" ? 10 : 40 }, (_, i) => {
    const s = hashString(`${h}-${i}`);
    return { x: s % w, y: (s >> 10) % (ht * 0.55), o: 0.3 + ((s >> 20) % 60) / 100 };
  });
  return (
    <svg viewBox={`0 0 ${w} ${ht}`} preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true" focusable="false">
      <rect width={w} height={ht} fill={p.bg} />
      {stars.map((s, i) => (
        <circle key={i} cx={s.x} cy={s.y} r={1} fill="white" opacity={s.o * 0.6} />
      ))}
      <circle cx={cx} cy={ht * 0.4} r={r} fill={p.sun} />
      <Motif kind={kind} fg={p.fg} sun={p.sun} w={w} h={ht} />
      {showTitle && variant === "poster" && (
        <foreignObject x="10" y={ht * 0.74} width={w - 20} height={ht * 0.24}>
          <div
            style={{
              color: "white", font: "800 15px/1.15 Lato, system-ui, sans-serif", textTransform: "uppercase",
              letterSpacing: "0.04em", textAlign: "center", display: "-webkit-box", WebkitLineClamp: 3,
              WebkitBoxOrient: "vertical", overflow: "hidden",
            }}
          >
            {title}
          </div>
        </foreignObject>
      )}
    </svg>
  );
}
