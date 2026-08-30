import { useEffect, useMemo, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { COLORS, band, toScore100 } from '../theme';
import { getEntity, getGraph } from '../api/client';
import RiskBadge from '../components/RiskBadge.jsx';
import SubgraphView from '../components/SubgraphView.jsx';
import SidePanel from '../components/SidePanel.jsx';

export default function EntityDetail() {
  const { entityId } = useParams();
  const navigate = useNavigate();
  const [detail, setDetail] = useState(null);
  const [graph, setGraph] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    let live = true;
    setDetail(null);
    setGraph(null);
    setError(null);
    setSelected(null);
    Promise.all([getEntity(entityId), getGraph(entityId)])
      .then(([d, g]) => {
        if (!live) return;
        setDetail(d);
        setGraph(g);
      })
      .catch((e) => live && setError(e));
    return () => {
      live = false;
    };
  }, [entityId]);

  const score = detail ? toScore100(detail.risk_score) : 0;
  const b = band(score);

  const shap = useMemo(() => {
    if (!detail) return [];
    // Every model feature, value shown against the population median (matches
    // the design). Binary features render true/false.
    const feats = detail.feature_contributions || detail.shap_top_features || [];
    const maxAbs = Math.max(1e-9, ...feats.map((f) => Math.abs(f.impact)));
    const fmt = (name, v) => {
      if (v == null) return '';
      if (name.startsWith('is_')) return v >= 0.5 ? 'true' : 'false';
      return Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : v.toFixed(2);
    };
    return feats.map((f, i) => {
      const mag = Math.min(46, (Math.abs(f.impact) / maxAbs) * 46);
      const pos = f.impact >= 0;
      return {
        name: f.feature,
        valueLabel: f.value != null ? `${fmt(f.feature, f.value)} vs ${fmt(f.feature, f.median)}` : `${pos ? '+' : ''}${f.impact.toFixed(3)}`,
        left: pos ? '50%' : `${50 - mag}%`,
        width: `${mag.toFixed(1)}%`,
        origin: pos ? 'left' : 'right',
        color: pos ? b.color : '#4a9d7f',
        delay: `${100 + i * 35}ms`,
      };
    });
  }, [detail, b.color]);

  return (
    <main
      style={{
        padding: '22px 28px 40px',
        maxWidth: 1420,
        width: '100%',
        margin: '0 auto',
        animation: 'fadeup .35s ease both',
      }}
    >
      <button
        onClick={() => navigate(-1)}
        style={{
          border: 'none',
          background: 'transparent',
          color: COLORS.muted,
          fontSize: 13,
          cursor: 'pointer',
          padding: '0 0 14px',
          display: 'flex',
          alignItems: 'center',
          gap: 7,
        }}
      >
        ← Back to Alerts
      </button>

      {error && (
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
          {error.status === 404 ? `No entity "${entityId}".` : `Failed to load ${entityId} — ${error.message}`}
        </div>
      )}

      {!error && !detail && (
        <div style={{ color: COLORS.dim, fontFamily: COLORS.mono, fontSize: 12.5, padding: '40px 2px' }}>loading {entityId}…</div>
      )}

      {detail && (
        <>
          <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap', marginBottom: 16 }}>
            <h1 style={{ margin: 0, fontFamily: COLORS.mono, fontSize: 19, fontWeight: 500, letterSpacing: '-0.01em', wordBreak: 'break-all' }}>
              {detail.representative_wallet || detail.entity_id}
            </h1>
            <RiskBadge score={score} withScore size="md" />
            <span style={{ fontSize: 12.5, color: COLORS.dim, fontFamily: COLORS.mono }}>
              entity {detail.entity_id} · {detail.wallets.length} {detail.wallets.length === 1 ? 'wallet' : 'wallets'}
            </span>
          </div>

          <div
            style={{
              border: `1px solid ${b.border}`,
              background: `linear-gradient(180deg, ${b.bg}, ${COLORS.panel} 70%)`,
              borderRadius: 13,
              padding: '22px 24px',
              marginBottom: 16,
            }}
          >
            <div style={{ fontSize: 11, letterSpacing: '0.08em', textTransform: 'uppercase', color: b.color, fontWeight: 700, marginBottom: 10 }}>
              Why this wallet was flagged
            </div>
            <p style={{ margin: 0, fontSize: 20, lineHeight: 1.45, color: COLORS.textStrong, letterSpacing: '-0.01em', maxWidth: '92ch' }}>
              {detail.explanation}
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '400px 1fr', gap: 16, alignItems: 'start' }}>
            <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 18 }}>
              <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginBottom: 4 }}>
                <h2 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>Feature contributions</h2>
                <span style={{ fontSize: 11, color: COLORS.dim, fontFamily: COLORS.mono }}>SHAP</span>
              </div>
              <p style={{ margin: '0 0 16px', fontSize: 12, color: COLORS.dim2 }}>
                Push toward risk in red, away in green. Value shown against population median.
              </p>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {shap.map((f) => (
                  <div key={f.name}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, marginBottom: 5 }}>
                      <span style={{ fontFamily: COLORS.mono, color: COLORS.text3 }}>{f.name}</span>
                      <span style={{ fontFamily: COLORS.mono, color: COLORS.dim, paddingLeft: 10 }}>{f.valueLabel}</span>
                    </div>
                    <div style={{ position: 'relative', height: 9, background: '#151b22', borderRadius: 3 }}>
                      <div style={{ position: 'absolute', left: '50%', top: -2, bottom: -2, width: 1, background: COLORS.hairline }} />
                      <div
                        style={{
                          position: 'absolute',
                          left: f.left,
                          width: f.width,
                          top: 0,
                          bottom: 0,
                          background: f.color,
                          borderRadius: 2,
                          transformOrigin: f.origin,
                          animation: 'growx .55s cubic-bezier(.22,1,.36,1) both',
                          animationDelay: f.delay,
                        }}
                      />
                    </div>
                  </div>
                ))}
                {!shap.length && <div style={{ fontSize: 12, color: COLORS.dim2 }}>No SHAP features returned.</div>}
              </div>
            </div>

            <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 12, overflow: 'hidden', position: 'relative' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '14px 18px', borderBottom: `1px solid ${COLORS.border}` }}>
                <h2 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>2-hop subgraph</h2>
                <div style={{ display: 'flex', gap: 16, fontSize: 11.5, color: COLORS.muted2 }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span style={{ width: 9, height: 9, borderRadius: '50%', background: '#f04438' }} />
                    High
                  </span>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span style={{ width: 9, height: 9, borderRadius: '50%', background: '#6c7787' }} />
                    Normal
                  </span>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span style={{ width: 10, height: 10, borderRadius: '50%', border: '2px solid #eef2f7' }} />
                    Entity wallet
                  </span>
                </div>
              </div>
              <div style={{ position: 'relative', height: 500, background: 'radial-gradient(circle at 50% 50%, #111721, #0d1116 72%)' }}>
                {graph ? (
                  <SubgraphView
                    nodes={graph.nodes}
                    edges={graph.edges}
                    seeds={detail.wallets}
                    selectedId={selected?.id}
                    onSelect={setSelected}
                  />
                ) : (
                  <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', color: COLORS.dim, fontFamily: COLORS.mono, fontSize: 12 }}>
                    loading subgraph…
                  </div>
                )}
                <SidePanel node={selected} onClose={() => setSelected(null)} onRecenter={(id) => setSelected((s) => ({ ...s, id }))} />
              </div>
            </div>
          </div>

          <p style={{ margin: '12px 2px 0', fontSize: 11.5, color: COLORS.faint, fontFamily: COLORS.mono }}>
            EntityDetail.jsx + SubgraphView.jsx + SidePanel.jsx · getEntity(id), getGraph(id)
          </p>
        </>
      )}
    </main>
  );
}
