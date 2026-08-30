import { band } from '../theme';

// Small pill: coloured dot + band name, optionally "· NN/100".
// score is 0-100. Critical bands pulse.
export default function RiskBadge({ score, withScore = false, size = 'sm' }) {
  const b = band(score);
  const pad = size === 'md' ? '4px 11px 4px 8px' : '3px 9px 3px 7px';
  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 7,
        fontSize: 11.5,
        fontWeight: 600,
        padding: pad,
        borderRadius: 20,
        color: b.color,
        background: b.bg,
        border: `1px solid ${b.border}`,
        whiteSpace: 'nowrap',
      }}
    >
      <span
        style={{
          width: 6,
          height: 6,
          borderRadius: '50%',
          background: b.color,
          animation: b.key === 'Critical' ? 'critpulse 2.4s ease-in-out infinite' : 'none',
        }}
      />
      {b.key}
      {withScore ? ` · ${Math.round(score)}/100` : ''}
    </span>
  );
}
