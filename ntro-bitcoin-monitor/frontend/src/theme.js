// Colour tokens + risk-band logic, ported from the design canvas. This is the
// ONE place bands are defined - pages/components import band() / BANDS.

export const COLORS = {
  bg: '#0b0e12',
  headerBg: '#0e1217',
  panel: '#0f1318',
  panel2: '#12171d',
  border: '#1c222b',
  border2: '#232a33',
  rowBorder: '#161b22',
  hairline: '#2b333e',
  text: '#e6eaef',
  textStrong: '#eef2f7',
  text2: '#dfe5ec',
  text3: '#c3ccd7',
  muted: '#8b95a3',
  muted2: '#97a1af',
  dim: '#6c7787',
  dim2: '#7d8795',
  faint: '#5d6875',
  mono: "'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace",
  sans: "'IBM Plex Sans', system-ui, -apple-system, sans-serif",
  accentGradient: 'linear-gradient(150deg, #f04438, #f5b544)',
  online: '#4a9d7f',
};

// min is an inclusive lower bound on a 0-100 score.
export const BANDS = [
  { key: 'Critical', min: 80, color: '#f04438', bg: 'rgba(240,68,56,0.10)', border: 'rgba(240,68,56,0.32)' },
  { key: 'High', min: 60, color: '#f97316', bg: 'rgba(249,115,22,0.10)', border: 'rgba(249,115,22,0.30)' },
  { key: 'Medium', min: 35, color: '#f5b544', bg: 'rgba(245,181,68,0.09)', border: 'rgba(245,181,68,0.28)' },
  { key: 'Low', min: 0, color: '#4a9d7f', bg: 'rgba(74,157,127,0.09)', border: 'rgba(74,157,127,0.26)' },
];

// score: 0-100. Always returns a band (Low is the min:0 catch-all).
export function band(score) {
  const s = Number.isFinite(score) ? score : 0;
  return BANDS.find((b) => s >= b.min) || BANDS[BANDS.length - 1];
}

// Contract D risk_score is 0..1; the UI works in 0..100 everywhere.
export const toScore100 = (risk01) => Math.round((Number(risk01) || 0) * 1000) / 10;

export function shortId(id, head = 12, tail = 4) {
  if (!id) return '';
  if (id.length <= head + tail + 1) return id;
  return `${id.slice(0, head)}…${id.slice(-tail)}`;
}
