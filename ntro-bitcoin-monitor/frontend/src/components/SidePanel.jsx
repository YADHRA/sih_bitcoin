import { COLORS } from '../theme';

// Right-hand drawer showing one selected subgraph node. The subgraph payload
// only carries id / risk / label per node, so we show that plus the in/out
// degree Cytoscape computed for us.
export default function SidePanel({ node, onClose, onRecenter }) {
  if (!node) return null;
  const isHigh = node.risk === 'high';
  const fields = [
    { k: 'wallet_id', v: node.id, color: COLORS.text2 },
    { k: 'risk', v: isHigh ? 'high' : 'normal', color: isHigh ? '#f04438' : COLORS.dim2 },
    { k: 'in_degree', v: String(node.inDegree ?? '–'), color: COLORS.text2 },
    { k: 'out_degree', v: String(node.outDegree ?? '–'), color: COLORS.text2 },
  ];

  return (
    <div
      style={{
        position: 'absolute',
        right: 0,
        top: 0,
        bottom: 0,
        width: 288,
        background: COLORS.panel2,
        borderLeft: `1px solid ${COLORS.border2}`,
        padding: 18,
        zIndex: 25,
        animation: 'drawer .28s cubic-bezier(.22,1,.36,1) both',
        boxShadow: '-20px 0 40px rgba(0,0,0,.35)',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10, marginBottom: 14 }}>
        <div>
          <div
            style={{
              fontSize: 11,
              letterSpacing: '0.07em',
              textTransform: 'uppercase',
              color: COLORS.dim,
              fontWeight: 600,
            }}
          >
            Wallet
          </div>
          <div style={{ fontFamily: COLORS.mono, fontSize: 13, marginTop: 5, color: COLORS.text, wordBreak: 'break-all' }}>
            {node.label || node.id}
          </div>
        </div>
        <button
          onClick={onClose}
          style={{
            border: `1px solid ${COLORS.border2}`,
            background: 'transparent',
            color: COLORS.dim2,
            width: 24,
            height: 24,
            borderRadius: 6,
            cursor: 'pointer',
            fontSize: 12,
            flexShrink: 0,
          }}
        >
          ✕
        </button>
      </div>

      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: 1,
          background: COLORS.border,
          border: `1px solid ${COLORS.border}`,
          borderRadius: 9,
          overflow: 'hidden',
        }}
      >
        {fields.map((f) => (
          <div
            key={f.k}
            style={{ display: 'flex', justifyContent: 'space-between', gap: 12, padding: '9px 12px', background: COLORS.panel, fontSize: 12 }}
          >
            <span style={{ color: COLORS.dim2 }}>{f.k}</span>
            <span style={{ fontFamily: COLORS.mono, color: f.color, wordBreak: 'break-all', textAlign: 'right' }}>{f.v}</span>
          </div>
        ))}
      </div>

      {onRecenter && (
        <button
          onClick={() => onRecenter(node.id)}
          style={{
            marginTop: 14,
            width: '100%',
            border: `1px solid ${COLORS.hairline}`,
            background: '#161c24',
            color: COLORS.text2,
            fontSize: 12.5,
            padding: 9,
            borderRadius: 8,
            cursor: 'pointer',
          }}
        >
          Recenter graph here
        </button>
      )}
    </div>
  );
}
