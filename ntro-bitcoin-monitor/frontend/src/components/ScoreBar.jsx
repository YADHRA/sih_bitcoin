import { band, COLORS } from '../theme';

// Horizontal risk meter used in the alert table. score is 0-100.
export default function ScoreBar({ score, delay = '0ms' }) {
  const b = band(score);
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 11 }}>
      <div style={{ flex: 1, height: 6, borderRadius: 4, background: '#1b222b', overflow: 'hidden' }}>
        <div
          style={{
            height: '100%',
            width: `${Math.max(0, Math.min(100, score))}%`,
            background: b.color,
            borderRadius: 4,
            transformOrigin: 'left',
            animation: 'growx .5s cubic-bezier(.22,1,.36,1) both',
            animationDelay: delay,
          }}
        />
      </div>
      <span
        style={{
          fontFamily: COLORS.mono,
          fontSize: 13,
          fontWeight: 500,
          color: b.color,
          width: 26,
          textAlign: 'right',
        }}
      >
        {Math.round(score)}
      </span>
    </div>
  );
}
