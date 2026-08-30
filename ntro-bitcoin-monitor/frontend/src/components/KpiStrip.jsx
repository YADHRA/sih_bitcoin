import { useEffect, useRef, useState } from 'react';
import { COLORS } from '../theme';

// Count each KPI up from 0 to its target with an ease-out curve (~900ms),
// re-running whenever the targets change (e.g. data lands after mount) and
// always finishing exactly on the target. Falls back to the final value if
// rAF never advances (headless capture, backgrounded tab).
function useCountUp(targets, duration = 900) {
  const [vals, setVals] = useState(targets);
  const raf = useRef(0);
  const key = targets.join('|');

  useEffect(() => {
    const start = performance.now();
    const from = targets.map(() => 0);
    const tick = (now) => {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      setVals(targets.map((t, i) => Math.round(from[i] + (t - from[i]) * eased)));
      if (p < 1) raf.current = requestAnimationFrame(tick);
      else setVals(targets);
    };
    raf.current = requestAnimationFrame(tick);
    const safety = setTimeout(() => setVals(targets), duration + 400);
    return () => {
      cancelAnimationFrame(raf.current);
      clearTimeout(safety);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, duration]);

  return vals;
}

// items: [{ label, value:number, suffix, color }]
export default function KpiStrip({ items }) {
  const shown = useCountUp(items.map((k) => k.value || 0));
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12, marginBottom: 18 }}>
      {items.map((k, i) => (
        <div
          key={k.label}
          style={{
            background: COLORS.panel2,
            border: `1px solid ${COLORS.border}`,
            borderRadius: 11,
            padding: '15px 17px',
            animation: 'fadeup .4s ease both',
            animationDelay: `${i * 40}ms`,
          }}
        >
          <div
            style={{
              fontSize: 11.5,
              letterSpacing: '0.06em',
              textTransform: 'uppercase',
              color: COLORS.dim,
              fontWeight: 600,
            }}
          >
            {k.label}
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 8, marginTop: 7 }}>
            <span
              style={{
                fontFamily: COLORS.mono,
                fontSize: 27,
                fontWeight: 600,
                color: k.color || COLORS.text,
                letterSpacing: '-0.02em',
              }}
            >
              {shown[i] ?? k.value ?? 0}
            </span>
            <span style={{ fontSize: 12, color: COLORS.dim }}>{k.suffix}</span>
          </div>
        </div>
      ))}
    </div>
  );
}
