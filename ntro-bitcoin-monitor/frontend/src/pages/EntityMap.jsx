import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { COLORS, BANDS, band, toScore100 } from '../theme';
import { getMap } from '../api/client';

const NODE_BUDGET = 250; // how many entity nodes to lay out at once
const nodeSize = (walletCount) => 9 + Math.min(4.4, Math.sqrt(walletCount || 1)) * 4.4; // capped so the 499-wallet mega-cluster can't swallow the canvas

// Deterministic force layout, ported from the design canvas build() loop
// (phyllotaxis seed + repulse/attract/centre iterations). Returns { px, py } in
// the 0..1 unit square, aligned to `entities` order. Callers place each
// component's unit-square result into its own region of the canvas.
function layout(entities, edges, { W = 1000, H = 640, iterations = 220 } = {}) {
  const n = entities.length;
  if (!n) return [];
  const idx = new Map(entities.map((e, i) => [e.entity_id, i]));
  const pos = entities.map((_, i) => {
    const a = i * 2.399963;
    const rad = 40 + 260 * Math.sqrt(i / n);
    return { x: W / 2 + Math.cos(a) * rad * 1.5, y: H / 2 + Math.sin(a) * rad };
  });
  const E = edges
    .map((e) => ({ s: idx.get(e.source), t: idx.get(e.target) }))
    .filter((e) => e.s != null && e.t != null && e.s !== e.t);

  for (let it = 0; it < iterations; it++) {
    const k = 1 - it / iterations;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let dx = pos[i].x - pos[j].x;
        let dy = pos[i].y - pos[j].y;
        const d2 = dx * dx + dy * dy || 0.01;
        const d = Math.sqrt(d2);
        const f = (5200 / d2) * k;
        dx /= d;
        dy /= d;
        pos[i].x += dx * f;
        pos[i].y += dy * f;
        pos[j].x -= dx * f;
        pos[j].y -= dy * f;
      }
    }
    for (const e of E) {
      const a = pos[e.s];
      const b = pos[e.t];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      const d = Math.hypot(dx, dy) || 0.01;
      const f = (d - 90) * 0.035 * k;
      dx /= d;
      dy /= d;
      a.x += dx * f;
      a.y += dy * f;
      b.x -= dx * f;
      b.y -= dy * f;
    }
    for (let i = 0; i < n; i++) {
      pos[i].x += (W / 2 - pos[i].x) * 0.012;
      pos[i].y += (H / 2 - pos[i].y) * 0.016;
    }
  }
  const xs = pos.map((p) => p.x);
  const ys = pos.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  return pos.map((p) => ({
    px: n === 1 ? 0.5 : (p.x - x0) / (x1 - x0 || 1),
    py: n === 1 ? 0.5 : (p.y - y0) / (y1 - y0 || 1),
  }));
}

export default function EntityMap() {
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [hoverId, setHoverId] = useState(null);
  const [showUnconnected, setShowUnconnected] = useState(false);

  useEffect(() => {
    let live = true;
    getMap()
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e));
    return () => {
      live = false;
    };
  }, []);

  const view = useMemo(() => {
    if (!data) return null;
    const all = data.entities.map((e) => ({ ...e, score: toScore100(e.risk_score) })); // risk-sorted desc
    const byId = new Map(all.map((e) => [e.entity_id, e]));
    const allEdges = data.edges || [];

    // Adjacency over the whole population, then grow the visible set by BFS from
    // the highest-risk connected entities. That keeps the shown nodes actually
    // linked to each other (a real network) instead of 170 top-risk nodes whose
    // partners mostly fall outside the cap and leave the map looking severed.
    const adj = new Map();
    const connectedIds = new Set();
    const link = (a, b) => {
      if (!adj.has(a)) adj.set(a, []);
      adj.get(a).push(b);
    };
    for (const e of allEdges) {
      if (!byId.has(e.source) || !byId.has(e.target)) continue;
      connectedIds.add(e.source);
      connectedIds.add(e.target);
      link(e.source, e.target);
      link(e.target, e.source);
    }
    const rank = new Map(all.map((e, i) => [e.entity_id, i])); // 0 = highest risk

    // The entity graph is genuinely fragmented: on the current data it splits
    // into ~79 connected components - one large web that is almost all Low-risk
    // ("normal" background traffic) plus dozens of small high-risk motifs
    // (mixer hops, peel chains, fan-in/out) that share NO edges with the web or
    // each other. Picking a node subset and keeping only in-subset edges is what
    // made Low nodes float. Instead: pick whole components and lay each one out
    // in its own region, so every shown node keeps all its real edges and
    // genuinely-separate clusters read as separate.
    const compOf = new Map();
    const comps = [];
    for (const id of connectedIds) {
      if (compOf.has(id)) continue;
      const stack = [id];
      const ids = [];
      while (stack.length) {
        const x = stack.pop();
        if (compOf.has(x)) continue;
        compOf.set(x, comps.length);
        ids.push(x);
        for (const nb of adj.get(x) || []) if (!compOf.has(nb)) stack.push(nb);
      }
      comps.push(ids);
    }
    const meta = comps.map((ids, i) => ({
      i,
      ids,
      size: ids.length,
      maxScore: Math.max(...ids.map((id) => byId.get(id).score)),
      minRank: Math.min(...ids.map((id) => rank.get(id))),
    }));

    // Always include the largest component (the web); fill the rest by highest
    // member risk until the node budget is spent.
    const bySize = [...meta].sort((a, b) => b.size - a.size);
    const picked = new Set([bySize[0].i]);
    let budget = bySize[0].size;
    for (const cm of [...meta].sort((a, b) => b.maxScore - a.maxScore || a.minRank - b.minRank)) {
      if (picked.has(cm.i)) continue;
      if (budget + cm.size > NODE_BUDGET) continue;
      picked.add(cm.i);
      budget += cm.size;
    }
    const shown = meta.filter((cm) => picked.has(cm.i)).sort((a, b) => b.size - a.size);
    const giant = shown[0];
    const smalls = shown.slice(1);

    // place a component's unit-square layout into a rect (percent coords)
    const place = (cm, rect, out, padFrac = 0.12) => {
      const cnodes = cm.ids.map((id) => byId.get(id));
      const cedges = allEdges.filter((e) => compOf.get(e.source) === cm.i && compOf.get(e.target) === cm.i);
      const p = layout(cnodes, cedges, { iterations: cm.size > 6 ? 200 : 60 });
      const padX = rect.w * padFrac;
      const padY = rect.h * padFrac;
      cnodes.forEach((n, k) => {
        out.push({
          ...n,
          px: rect.x + padX + p[k].px * (rect.w - 2 * padX),
          py: rect.y + padY + p[k].py * (rect.h - 2 * padY),
        });
      });
    };

    const placed = [];
    place(giant, { x: 1.5, y: 3, w: 49, h: 94 }, placed, 0.1);

    // right half: grid of the small high-risk components, each in its own cell
    const cols = Math.max(1, Math.ceil(Math.sqrt(smalls.length)));
    const rowsN = Math.max(1, Math.ceil(smalls.length / cols));
    const gx = 53, gw = 45.5, gy = 3, gh = 94;
    smalls.forEach((cm, k) => {
      const c = k % cols;
      const r = Math.floor(k / cols);
      place(
        cm,
        { x: gx + (c * gw) / cols, y: gy + (r * gh) / rowsN, w: gw / cols, h: gh / rowsN },
        placed,
        0.18,
      );
    });

    let nodes = placed;
    const isolatedSet = new Set();
    if (showUnconnected) {
      const isolated = all.filter((e) => !connectedIds.has(e.entity_id));
      isolated.forEach((e, k) => {
        isolatedSet.add(e.entity_id);
        nodes.push({ ...e, px: 3 + (k % 12) * 2.2, py: 92 + Math.floor(k / 12) * 4 });
      });
    }

    const visible = new Set(nodes.map((n) => n.entity_id));
    const edges = allEdges.filter((e) => visible.has(e.source) && visible.has(e.target));
    const posById = Object.fromEntries(nodes.map((n) => [n.entity_id, { px: n.px, py: n.py }]));

    return {
      nodes,
      edges,
      maxAmt: Math.max(1, ...edges.map((e) => e.amount || 0)),
      posById,
      totalEntities: all.length,
      totalEdges: allEdges.length,
      connectedTotal: connectedIds.size,
      componentsTotal: comps.length,
      componentsShown: shown.length,
      componentsHidden: comps.length - shown.length,
      isolatedCount: all.length - connectedIds.size,
      legend: BANDS.map((b) => ({ ...b, count: all.filter((e) => band(e.score).key === b.key).length })),
    };
  }, [data, showUnconnected]);

  const hover = view?.nodes.find((n) => n.entity_id === hoverId);

  return (
    <main
      style={{
        padding: '26px 28px 34px',
        maxWidth: 1560,
        width: '100%',
        margin: '0 auto',
        animation: 'fadeup .35s ease both',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between', gap: 24, marginBottom: 18, flexWrap: 'wrap' }}>
        <div>
          <h1 style={{ margin: '0 0 6px', fontSize: 22, fontWeight: 600, letterSpacing: '-0.02em' }}>Entity Map</h1>
          <p style={{ margin: 0, fontSize: 13.5, color: COLORS.muted, maxWidth: '80ch' }}>
            Every resolved wallet cluster, sized by member count and colored by its highest-risk
            member. The transaction graph is disconnected — the large low-risk web sits left, the
            separate high-risk motifs right. Click an entity to open its subgraph.
          </p>
        </div>
        {view && (
          <div style={{ display: 'flex', gap: 18, alignItems: 'center', flexWrap: 'wrap' }}>
            {view.legend.map((b) => (
              <div key={b.key} style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12, color: COLORS.muted2 }}>
                <span style={{ width: 9, height: 9, borderRadius: '50%', background: b.color }} />
                {b.key}
                <span style={{ fontFamily: COLORS.mono, color: COLORS.faint }}>{b.count}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div
        style={{
          position: 'relative',
          height: 640,
          background: 'radial-gradient(circle at 50% 45%, #101620 0%, #0d1116 70%)',
          border: `1px solid ${COLORS.border}`,
          borderRadius: 13,
          overflow: 'hidden',
        }}
      >
        {error && (
          <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', color: '#f7b1a9', fontSize: 13.5, padding: 24, textAlign: 'center' }}>
            Failed to load the entity map — {error.message}
          </div>
        )}
        {!error && !view && (
          <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', color: COLORS.dim, fontFamily: COLORS.mono, fontSize: 12 }}>
            laying out entities…
          </div>
        )}

        {view && (
          <>
            <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
              <defs>
                <marker id="flowArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
                  <path d="M 0 0.5 L 9 5 L 0 9.5 z" fill="#6b7c90" />
                </marker>
              </defs>
              {view.edges.map((e, i) => {
                const a = view.posById[e.source];
                const b = view.posById[e.target];
                if (!a || !b) return null;
                const src = view.nodes.find((n) => n.entity_id === e.target);
                const tgtR = src ? nodeSize(src.wallet_count) / 2 / 6 : 1.5; // node radius ≈ % of box
                const dx = b.px - a.px, dy = b.py - a.py;
                const len = Math.hypot(dx, dy) || 0.01;
                const trim = Math.min(len * 0.45, tgtR + 1.2);
                return (
                  <line
                    key={i}
                    x1={`${a.px}%`}
                    y1={`${a.py}%`}
                    x2={`${b.px - (dx / len) * trim}%`}
                    y2={`${b.py - (dy / len) * trim}%`}
                    stroke="#3b4756"
                    strokeWidth={Math.min(3, 0.7 + (e.amount || 0) / (view.maxAmt / 7 || 1))}
                    markerEnd="url(#flowArrow)"
                  />
                );
              })}
            </svg>

            {view.nodes.map((n, i) => {
              const b = band(n.score);
              const sz = nodeSize(n.wallet_count);
              const crit = b.key === 'Critical';
              return (
                <div
                  key={n.entity_id}
                  onClick={() => navigate(`/entity/${n.entity_id}`)}
                  onMouseEnter={(ev) => {
                    setHoverId(n.entity_id);
                    ev.currentTarget.style.transform = 'scale(1.35)';
                    ev.currentTarget.style.zIndex = 30;
                  }}
                  onMouseLeave={(ev) => {
                    setHoverId(null);
                    ev.currentTarget.style.transform = 'none';
                    ev.currentTarget.style.zIndex = crit ? 20 : 10;
                  }}
                  title={`${n.entity_id} · ${n.wallet_count} wallets`}
                  style={{
                    position: 'absolute',
                    left: `${n.px}%`,
                    top: `${n.py}%`,
                    width: sz,
                    height: sz,
                    marginLeft: -sz / 2,
                    marginTop: -sz / 2,
                    borderRadius: '50%',
                    background: crit
                      ? 'radial-gradient(circle at 34% 28%, #ff7063 0%, #e0232f 55%, #a8121d 100%)'
                      : b.key === 'Low'
                        ? 'rgba(74,157,127,0.5)'
                        : b.color,
                    border: `1px solid ${crit ? 'rgba(255,164,152,0.85)' : 'rgba(255,255,255,0.10)'}`,
                    boxShadow: crit
                      ? '0 0 0 3px rgba(224,35,47,0.16), 0 0 18px 2px rgba(224,35,47,0.5), inset 0 1px 1px rgba(255,255,255,0.35)'
                      : 'none',
                    cursor: 'pointer',
                    animation: 'pop .5s cubic-bezier(.22,1,.36,1) both',
                    animationDelay: `${i * 4}ms`,
                    transition: 'transform .15s',
                    zIndex: crit ? 20 : 10,
                  }}
                />
              );
            })}

            {hover && (
              <div
                style={{
                  position: 'absolute',
                  left: `${hover.px}%`,
                  top: `${hover.py}%`,
                  transform: 'translate(14px, -50%)',
                  background: '#161c24',
                  border: `1px solid ${COLORS.hairline}`,
                  borderRadius: 9,
                  padding: '9px 12px',
                  pointerEvents: 'none',
                  zIndex: 40,
                  boxShadow: '0 12px 30px rgba(0,0,0,.5)',
                }}
              >
                <div style={{ fontFamily: COLORS.mono, fontSize: 12, color: COLORS.text, marginBottom: 5 }}>{hover.entity_id}</div>
                <div style={{ display: 'flex', gap: 14, fontSize: 11.5, color: COLORS.muted }}>
                  <span>{hover.wallet_count} wallets</span>
                  <span style={{ color: band(hover.score).color, fontWeight: 600 }}>
                    {band(hover.score).key} · {Math.round(hover.score)}
                  </span>
                </div>
              </div>
            )}

            <div style={{ position: 'absolute', left: 16, bottom: 14, fontFamily: COLORS.mono, fontSize: 11.5, color: '#4f5a68' }}>
              {view.totalEntities} entities · {view.totalEdges} entity-to-entity flows
              {view.componentsHidden > 0
                ? ` · showing ${view.nodes.length} in ${view.componentsShown}/${view.componentsTotal} components`
                : ''}
            </div>

            {view.isolatedCount > 0 && (
              <button
                onClick={() => setShowUnconnected((s) => !s)}
                style={{
                  position: 'absolute',
                  right: 14,
                  bottom: 12,
                  border: `1px solid ${COLORS.border2}`,
                  background: 'rgba(18,23,29,0.9)',
                  color: showUnconnected ? COLORS.textStrong : COLORS.muted,
                  fontSize: 11.5,
                  fontFamily: COLORS.mono,
                  padding: '5px 10px',
                  borderRadius: 7,
                  cursor: 'pointer',
                }}
              >
                {showUnconnected ? '● no-flow clusters shown' : `○ show ${view.isolatedCount} no-flow`}
              </button>
            )}
          </>
        )}
      </div>

      <p style={{ margin: '12px 2px 0', fontSize: 11.5, color: COLORS.faint, fontFamily: COLORS.mono }}>
        EntityMap.jsx · getMap() → GET /map
      </p>
    </main>
  );
}
