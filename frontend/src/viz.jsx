// Shared clinical risk primitives (ported from the Recase design's shared.jsx).
import { useId } from "react";

export const BAND = {
  high:   { label: "HIGH", color: "#ff5d6c", soft: "rgba(255,93,108,0.14)", ring: "rgba(255,93,108,0.4)" },
  medium: { label: "MED",  color: "#f5a524", soft: "rgba(245,165,36,0.14)", ring: "rgba(245,165,36,0.4)" },
  low:    { label: "LOW",  color: "#3ddc97", soft: "rgba(61,220,151,0.14)", ring: "rgba(61,220,151,0.4)" },
};

// Matches the backend banding in src/agent/graph.py (_band).
export function bandOf(p) {
  if (p >= 0.5) return "high";
  if (p >= 0.2) return "medium";
  return "low";
}

// Radial gauge: a 270° arc, fill proportional to risk. Theme-aware text fills.
export function RiskDial({ value, band, size = 124, stroke = 11, showLabel = true }) {
  const b = BAND[band] || BAND.low;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const sweep = 0.75;            // 270° arc
  const start = 135;            // bottom-left origin
  const track = c * sweep;
  const filled = track * Math.min(Math.max(value, 0), 1);
  const uid = useId().replace(/:/g, "");
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ display: "block" }}>
      <defs>
        <linearGradient id={`g${uid}`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor={b.color} stopOpacity="0.65" />
          <stop offset="100%" stopColor={b.color} />
        </linearGradient>
      </defs>
      <g transform={`rotate(${start} ${size / 2} ${size / 2})`}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
          stroke="var(--track)" strokeWidth={stroke}
          strokeDasharray={`${track} ${c}`} strokeLinecap="round" />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none"
          stroke={`url(#g${uid})`} strokeWidth={stroke}
          strokeDasharray={`${filled} ${c}`} strokeLinecap="round"
          style={{ transition: "stroke-dasharray .6s cubic-bezier(.4,0,.2,1)" }} />
      </g>
      <text x="50%" y="47%" textAnchor="middle" dominantBaseline="middle"
        fill="var(--txt)" style={{ fontSize: size * 0.26, fontWeight: 700, letterSpacing: "-0.02em" }}>
        {(value * 100).toFixed(0)}
        <tspan style={{ fontSize: size * 0.12, fill: "var(--txt3)" }}>%</tspan>
      </text>
      {showLabel && (
        <text x="50%" y="64%" textAnchor="middle" fill={b.color}
          style={{ fontSize: size * 0.078, fontWeight: 700, letterSpacing: "0.14em" }}>
          {b.label} · 30-DAY
        </text>
      )}
    </svg>
  );
}
