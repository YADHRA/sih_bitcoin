import { useEffect, useMemo, useState } from 'react';
import { COLORS } from '../theme';
import { getEvaluation } from '../api/client';

const pct = (v) => `${(v * 100).toFixed(1)}%`;

function MetricCards({ sets }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, marginBottom: 14 }}>
      {sets.map((s) => (
        <div key={s.title} style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 20 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 9, marginBottom: 16 }}>
            <span style={{ width: 8, height: 8, borderRadius: 2, background: s.accent }} />
            <h2 style={{ margin: 0, fontSize: 14.5, fontWeight: 600 }}>{s.title}</h2>
            <span style={{ fontFamily: COLORS.mono, fontSize: 11.5, color: COLORS.dim }}>
              n={s.n} · {s.support_pos} criminal
            </span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
            {s.metrics.map((m, i) => (
              <div key={m.k}>
                <div style={{ fontSize: 11, letterSpacing: '0.06em', textTransform: 'uppercase', color: COLORS.dim, fontWeight: 600 }}>{m.k}</div>
                <div style={{ fontFamily: COLORS.mono, fontSize: 25, fontWeight: 600, color: COLORS.text, margin: '5px 0 7px', letterSpacing: '-0.02em' }}>
                  {m.v.toFixed(2)}
                </div>
                <div style={{ height: 5, background: '#171d25', borderRadius: 3, overflow: 'hidden' }}>
                  <div
                    style={{
                      height: '100%',
                      width: pct(m.v),
                      background: s.accent,
                      transformOrigin: 'left',
                      animation: 'growx .6s cubic-bezier(.22,1,.36,1) both',
                      animationDelay: `${100 + i * 90}ms`,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

export default function Evaluation() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let live = true;
    getEvaluation()
      .then((d) => live && setReport(d))
      .catch((e) => live && setError(e));
    return () => {
      live = false;
    };
  }, []);

  const view = useMemo(() => {
    if (!report) return null;
    const pick = (block) => block.final_score || block.xgb_score;
    const mk = (o) => [
      { k: 'precision', v: o.precision },
      { k: 'recall', v: o.recall },
      { k: 'f1', v: o.f1 },
    ];
    const reg = pick(report.regular_test);
    const adv = pick(report.adversarial_test);
    const typo = pick(report.adversarial_recall_by_pattern_type);
    const pats = Object.entries(typo)
      .filter(([name]) => name !== 'overall')
      .sort((a, b) => b[1].recall - a[1].recall)
      .concat(typo.overall ? [['overall', typo.overall]] : []);
    return {
      threshold: report.decision_threshold,
      sets: [
        { title: 'Regular test set', accent: '#4a9d7f', n: reg.n, support_pos: reg.support_pos, metrics: mk(reg) },
        { title: 'Adversarial test set', accent: '#f97316', n: adv.n, support_pos: adv.support_pos, metrics: mk(adv) },
      ],
      typologies: pats.map(([name, o], i) => ({
        name,
        v: o.recall,
        support: o.support,
        color: o.recall >= 0.85 ? '#4a9d7f' : o.recall >= 0.75 ? '#f5b544' : '#f97316',
        delay: `${140 + i * 55}ms`,
      })),
    };
  }, [report]);

  return (
    <main style={{ padding: '26px 28px 44px', maxWidth: 1180, width: '100%', margin: '0 auto', animation: 'fadeup .35s ease both' }}>
      <h1 style={{ margin: '0 0 6px', fontSize: 22, fontWeight: 600, letterSpacing: '-0.02em' }}>Model evaluation</h1>
      <p style={{ margin: '0 0 22px', fontSize: 13.5, color: COLORS.muted }}>
        Held-out test performance, including the adversarial set. Numbers render straight from eval_report.json.
      </p>

      {error && (
        <div style={{ background: 'rgba(240,68,56,0.08)', border: '1px solid rgba(240,68,56,0.3)', borderRadius: 12, padding: '18px 20px', color: '#f7b1a9', fontSize: 13.5 }}>
          Failed to load evaluation — {error.message}
        </div>
      )}

      {!error && !view && (
        <div style={{ color: COLORS.dim, fontFamily: COLORS.mono, fontSize: 12.5, padding: '20px 2px' }}>loading eval_report.json…</div>
      )}

      {view && (
        <>
          <MetricCards sets={view.sets} />

          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 12, padding: 20 }}>
            <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginBottom: 18 }}>
              <h2 style={{ margin: 0, fontSize: 14.5, fontWeight: 600 }}>Adversarial recall by pattern type</h2>
              <span style={{ fontFamily: COLORS.mono, fontSize: 11.5, color: COLORS.dim }}>decision_threshold {view.threshold}</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 11 }}>
              {view.typologies.map((t) => (
                <div key={t.name} style={{ display: 'grid', gridTemplateColumns: '190px 1fr 52px', gap: 14, alignItems: 'center' }}>
                  <span style={{ fontFamily: COLORS.mono, fontSize: 12, color: t.name === 'overall' ? COLORS.text : COLORS.text3 }}>
                    {t.name}
                    <span style={{ color: COLORS.faint }}> · {t.support}</span>
                  </span>
                  <div style={{ height: 10, background: '#151b22', borderRadius: 3, overflow: 'hidden' }}>
                    <div
                      style={{
                        height: '100%',
                        width: pct(t.v),
                        background: t.color,
                        borderRadius: 3,
                        transformOrigin: 'left',
                        animation: 'growx .6s cubic-bezier(.22,1,.36,1) both',
                        animationDelay: t.delay,
                      }}
                    />
                  </div>
                  <span style={{ fontFamily: COLORS.mono, fontSize: 12.5, color: COLORS.text2, textAlign: 'right' }}>{t.v.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </div>

          <p style={{ margin: '16px 2px 0', fontSize: 11.5, color: COLORS.faint, fontFamily: COLORS.mono }}>
            Evaluation.jsx · getEvaluation() → eval_report.json
          </p>
        </>
      )}
    </main>
  );
}
