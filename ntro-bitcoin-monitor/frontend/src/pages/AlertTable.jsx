import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { COLORS, BANDS, band, toScore100 } from '../theme';
import KpiStrip from '../components/KpiStrip.jsx';
import ScoreBar from '../components/ScoreBar.jsx';
import RiskBadge from '../components/RiskBadge.jsx';

const GRID = '68px 1fr 300px 116px';

function SkeletonRows() {
  return (
    <div>
      {Array.from({ length: 8 }).map((_, i) => (
        <div
          key={i}
          style={{
            display: 'grid',
            gridTemplateColumns: GRID,
            gap: 16,
            padding: '15px 18px',
            borderBottom: `1px solid ${COLORS.rowBorder}`,
            alignItems: 'center',
          }}
        >
          {[100, 62, 100, 70].map((w, j) => (
            <div
              key={j}
              style={{
                height: 10,
                width: `${w}%`,
                borderRadius: 4,
                background: 'linear-gradient(90deg,#181e26 25%,#232b35 50%,#181e26 75%)',
                backgroundSize: '600px 100%',
                animation: 'shimmer 1.4s linear infinite',
              }}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

export default function AlertTable({ alerts, error }) {
  const navigate = useNavigate();
  const [query, setQuery] = useState('');
  const [bandFilter, setBandFilter] = useState('All');
  const [sortDesc, setSortDesc] = useState(true);
  const [copiedId, setCopiedId] = useState(null);

  const loading = alerts == null && !error;

  const enriched = useMemo(
    () => (alerts || []).map((a) => ({ ...a, score: toScore100(a.risk_score), bandKey: band(toScore100(a.risk_score)).key })),
    [alerts],
  );

  const median = (xs) => {
    if (!xs.length) return 0;
    const s = [...xs].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };

  const kpis = useMemo(
    () => [
      { label: 'Total alerts', value: enriched.length, suffix: 'entities scored', color: COLORS.text },
      { label: 'Critical band', value: enriched.filter((a) => a.score >= 80).length, suffix: 'score ≥ 80', color: '#f04438' },
      { label: 'Median risk', value: Math.round(median(enriched.map((a) => a.score))), suffix: '/ 100', color: '#f5b544' },
    ],
    [enriched],
  );

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    let r = enriched.filter(
      (a) =>
        (!q || a.entity_id.toLowerCase().includes(q) || (a.top_reason || '').toLowerCase().includes(q)) &&
        (bandFilter === 'All' || a.bandKey === bandFilter),
    );
    r.sort((a, b) => (sortDesc ? b.score - a.score : a.score - b.score));
    return r;
  }, [enriched, query, bandFilter, sortDesc]);

  const copy = (id, ev) => {
    ev.stopPropagation();
    try {
      if (navigator.clipboard) navigator.clipboard.writeText(id).catch(() => {});
    } catch {
      /* clipboard blocked (insecure context) - the flash still fires */
    }
    setCopiedId(id);
    setTimeout(() => setCopiedId((c) => (c === id ? null : c)), 1200);
  };

  return (
    <main
      style={{
        padding: '26px 28px 40px',
        maxWidth: 1320,
        width: '100%',
        margin: '0 auto',
        animation: 'fadeup .35s ease both',
      }}
    >
      <div style={{ marginBottom: 20 }}>
        <h1 style={{ margin: '0 0 6px', fontSize: 22, fontWeight: 600, letterSpacing: '-0.02em' }}>Alerts</h1>
        <p style={{ margin: 0, fontSize: 13.5, color: COLORS.muted }}>
          Entities ranked by fused risk score. Open a row to see why it was flagged.
        </p>
      </div>

      {error ? (
        <div
          style={{
            background: 'rgba(240,68,56,0.08)',
            border: '1px solid rgba(240,68,56,0.3)',
            borderRadius: 12,
            padding: '18px 20px',
            color: '#f7b1a9',
            fontSize: 13.5,
          }}
        >
          Failed to load alerts — {error.message}
        </div>
      ) : (
        <>
          <KpiStrip items={kpis} />

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                background: COLORS.panel2,
                border: `1px solid ${COLORS.border2}`,
                borderRadius: 9,
                padding: '0 12px',
                height: 36,
                minWidth: 300,
              }}
            >
              <span style={{ color: COLORS.faint, fontSize: 13 }}>⌕</span>
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search wallet id"
                style={{
                  border: 'none',
                  background: 'transparent',
                  color: COLORS.text,
                  fontFamily: COLORS.mono,
                  fontSize: 12.5,
                  width: '100%',
                  height: '100%',
                }}
              />
            </div>

            <div style={{ display: 'flex', gap: 4, background: COLORS.panel2, border: `1px solid ${COLORS.border2}`, borderRadius: 9, padding: 3 }}>
              {['All', ...BANDS.map((b) => b.key)].map((k) => {
                const on = bandFilter === k;
                const bb = BANDS.find((b) => b.key === k);
                return (
                  <button
                    key={k}
                    onClick={() => setBandFilter(k)}
                    style={{
                      border: 'none',
                      cursor: 'pointer',
                      background: on ? '#1a212a' : 'transparent',
                      color: on ? COLORS.textStrong : COLORS.muted,
                      fontSize: 12.5,
                      fontWeight: 500,
                      padding: '5px 11px',
                      borderRadius: 6,
                      display: 'flex',
                      alignItems: 'center',
                      gap: 7,
                    }}
                  >
                    <span style={{ width: 7, height: 7, borderRadius: 2, background: bb ? bb.color : COLORS.faint }} />
                    {k}
                  </button>
                );
              })}
            </div>

            <button
              onClick={() => setSortDesc((s) => !s)}
              style={{
                border: `1px solid ${COLORS.border2}`,
                background: COLORS.panel2,
                color: COLORS.text3,
                fontSize: 12.5,
                padding: '0 13px',
                height: 36,
                borderRadius: 9,
                cursor: 'pointer',
                whiteSpace: 'nowrap',
                display: 'flex',
                alignItems: 'center',
                gap: 8,
              }}
            >
              <span>Score {sortDesc ? 'high → low' : 'low → high'}</span>
              <span style={{ color: COLORS.dim }}>{sortDesc ? '↓' : '↑'}</span>
            </button>

            <div style={{ flex: 1 }} />
            <span style={{ fontFamily: COLORS.mono, fontSize: 12, color: COLORS.dim }}>
              {loading ? '···' : `${rows.length} of ${enriched.length} entities`}
            </span>
          </div>

          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 12, overflow: 'hidden' }}>
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: GRID,
                gap: 16,
                padding: '11px 18px',
                borderBottom: `1px solid ${COLORS.border}`,
                background: COLORS.panel2,
                fontSize: 11,
                letterSpacing: '0.07em',
                textTransform: 'uppercase',
                color: COLORS.dim,
                fontWeight: 600,
              }}
            >
              <div>Rank</div>
              <div>Entity</div>
              <div>Risk score</div>
              <div>Band</div>
            </div>

            {loading && <SkeletonRows />}

            {!loading && rows.length === 0 && (
              <div style={{ padding: '66px 20px', textAlign: 'center' }}>
                <div style={{ width: 40, height: 40, borderRadius: 11, border: `1px dashed ${COLORS.hairline}`, margin: '0 auto 14px' }} />
                <div style={{ fontSize: 14.5, fontWeight: 500, marginBottom: 5 }}>No wallets match this view</div>
                <div style={{ fontSize: 13, color: COLORS.dim2 }}>Clear the search or widen the risk-band filter.</div>
              </div>
            )}

            {!loading && rows.length > 0 && (
              <div style={{ maxHeight: 520, overflowY: 'auto' }}>
                {rows.map((r, i) => (
                  <div
                    key={r.entity_id}
                    onClick={() => navigate(`/entity/${r.entity_id}`)}
                    style={{
                      display: 'grid',
                      gridTemplateColumns: GRID,
                      gap: 16,
                      padding: '0 18px',
                      height: 54,
                      alignItems: 'center',
                      borderBottom: `1px solid ${COLORS.rowBorder}`,
                      cursor: 'pointer',
                      animation: 'fadeup .3s ease both',
                      animationDelay: `${Math.min(400, i * 22)}ms`,
                    }}
                    onMouseEnter={(e) => (e.currentTarget.style.background = '#151b22')}
                    onMouseLeave={(e) => (e.currentTarget.style.background = 'transparent')}
                  >
                    <div style={{ fontFamily: COLORS.mono, fontSize: 13, color: COLORS.dim }}>
                      {String(i + 1).padStart(2, '0')}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 9, minWidth: 0 }}>
                      <span style={{ fontFamily: COLORS.mono, fontSize: 13, color: COLORS.text2 }}>{r.entity_id}</span>
                      <button
                        onClick={(e) => copy(r.entity_id, e)}
                        title="Copy entity id"
                        style={{
                          border: `1px solid ${COLORS.border2}`,
                          background: 'transparent',
                          color: COLORS.faint,
                          width: 22,
                          height: 22,
                          borderRadius: 6,
                          cursor: 'pointer',
                          fontSize: 10.5,
                        }}
                      >
                        ⧉
                      </button>
                      <span style={{ fontSize: 11, color: COLORS.online, opacity: copiedId === r.entity_id ? 1 : 0, transition: 'opacity .2s' }}>
                        copied
                      </span>
                      <span style={{ fontSize: 11.5, color: COLORS.faint, whiteSpace: 'nowrap' }}>
                        · {r.wallet_count} {r.wallet_count === 1 ? 'wallet' : 'wallets'}
                      </span>
                    </div>
                    <ScoreBar score={r.score} delay={`${Math.min(400, i * 22)}ms`} />
                    <div>
                      <RiskBadge score={r.score} />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <p style={{ margin: '12px 2px 0', fontSize: 11.5, color: COLORS.faint, fontFamily: COLORS.mono }}>
            AlertTable.jsx · getAlerts() → final_ranked_scores.csv
          </p>
        </>
      )}
    </main>
  );
}
