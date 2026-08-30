# Transaction Risk Monitor — frontend

React + Vite analyst UI for the NTRO Bitcoin Monitor. Follows the
`Transaction Risk Monitor.dc.html` design canvas against the FastAPI backend
(Contract D + `GET /map` + `GET /evaluation`).

## Screens

| Route | File | Data |
|---|---|---|
| `/` | `src/pages/AlertTable.jsx` | `GET /alerts` — entities ranked by fused risk; Total alerts / Critical band / Median risk KPIs; search / band filter / sort |
| `/map` | `src/pages/EntityMap.jsx` | `GET /map` — force-directed cluster map, sized by member count, coloured by top-risk member, aggregated flow edges |
| `/evaluation` | `src/pages/Evaluation.jsx` | `GET /evaluation` — held-out precision/recall/f1 for the regular + adversarial sets, adversarial recall by pattern type |
| `/entity/:entityId` | `src/pages/EntityDetail.jsx` | `GET /entity/{id}` + `GET /graph/{id}` — representative wallet, plain-English reason, per-feature SHAP contributions (value vs population median), Cytoscape 2-hop subgraph + side panel |

## Run

1. **Backend** (from `ntro-bitcoin-monitor/`): set `API_KEY` in `.env`, then
   `python -m uvicorn backend.app.main:app --port 8000`.
2. **Frontend**:
   ```
   cp .env.example .env          # set VITE_API_KEY to the backend's API_KEY
   pnpm install                  # or npm install
   pnpm dev                      # http://localhost:5173
   ```
   `pnpm build` / `pnpm preview` for a production bundle.

The dev server proxies `/api/*` → `http://localhost:8000` (see `vite.config.js`);
override with `VITE_PROXY_TARGET`. The axios client (`src/api/client.js`) attaches
`Authorization: Bearer <VITE_API_KEY>` to every request.

## Notes

- Colour tokens and the single risk-band definition live in `src/theme.js`.
- The transaction graph is disconnected (~79 components). The Entity Map picks
  whole connected components — the large low-risk web left, high-risk motifs
  gridded right — so every shown node keeps all its real edges.
