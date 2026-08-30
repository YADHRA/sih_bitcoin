import { useEffect, useState } from 'react';
import { Routes, Route, Navigate, NavLink, useLocation } from 'react-router-dom';
import { COLORS } from './theme';
import { getAlerts } from './api/client';
import AlertTable from './pages/AlertTable.jsx';
import EntityMap from './pages/EntityMap.jsx';
import EntityDetail from './pages/EntityDetail.jsx';
import Evaluation from './pages/Evaluation.jsx';

const NAV = [
  { to: '/', label: 'Alerts' },
  { to: '/map', label: 'Entity Map' },
  { to: '/evaluation', label: 'Evaluation' },
];

function Header({ walletCount }) {
  const { pathname } = useLocation();
  const activeFor = (to) =>
    to === '/' ? pathname === '/' || pathname.startsWith('/entity') : pathname.startsWith(to);

  return (
    <header
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 28,
        padding: '0 28px',
        height: 60,
        borderBottom: `1px solid ${COLORS.border}`,
        background: COLORS.headerBg,
        position: 'sticky',
        top: 0,
        zIndex: 40,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexShrink: 0, whiteSpace: 'nowrap' }}>
        <div
          style={{
            width: 22,
            height: 22,
            borderRadius: 6,
            background: COLORS.accentGradient,
            opacity: 0.9,
          }}
        />
        <span style={{ fontSize: 15, fontWeight: 600, letterSpacing: '-0.01em' }}>
          Transaction Risk Monitor
        </span>
      </div>
      <nav style={{ display: 'flex', gap: 4, marginLeft: 8, flexShrink: 0 }}>
        {NAV.map((n) => {
          const on = activeFor(n.to);
          return (
            <NavLink
              key={n.to}
              to={n.to}
              style={{
                border: 'none',
                background: on ? '#1a212a' : 'transparent',
                color: on ? COLORS.textStrong : COLORS.muted,
                fontSize: 13.5,
                fontWeight: 500,
                padding: '7px 13px',
                borderRadius: 7,
                whiteSpace: 'nowrap',
                transition: 'color .15s, background .15s',
              }}
            >
              {n.label}
            </NavLink>
          );
        })}
      </nav>
      <div style={{ flex: 1 }} />
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          flexShrink: 0,
          whiteSpace: 'nowrap',
          fontFamily: COLORS.mono,
          fontSize: 11.5,
          color: COLORS.dim,
        }}
      >
        <span style={{ width: 6, height: 6, borderRadius: '50%', background: COLORS.online }} />
        <span>{walletCount == null ? '···' : walletCount.toLocaleString()} wallets scored</span>
      </div>
    </header>
  );
}

export default function App() {
  const [alerts, setAlerts] = useState(null);
  const [alertsError, setAlertsError] = useState(null);

  useEffect(() => {
    let live = true;
    getAlerts()
      .then((d) => live && setAlerts(d))
      .catch((e) => live && setAlertsError(e));
    return () => {
      live = false;
    };
  }, []);

  const walletCount = alerts ? alerts.reduce((s, a) => s + (a.wallet_count || 0), 0) : null;

  return (
    <div style={{ minHeight: '100vh', background: COLORS.bg, display: 'flex', flexDirection: 'column' }}>
      <Header walletCount={walletCount} />
      <Routes>
        <Route path="/" element={<AlertTable alerts={alerts} error={alertsError} />} />
        <Route path="/map" element={<EntityMap />} />
        <Route path="/evaluation" element={<Evaluation />} />
        <Route path="/entity/:entityId" element={<EntityDetail />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}
