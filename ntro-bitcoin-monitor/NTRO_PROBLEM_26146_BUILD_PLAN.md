# NTRO Problem Statement 26146 — 12-Hour Hackathon Build Plan (Master Recap v2)
### AI-Powered Monitoring & Analysis of Bitcoin Transaction Traffic — SIH 2026

---

## 1. The Problem
Bitcoin transactions are public but pseudonymous. Criminals exploit this with
fan-in/fan-out chains, peeling chains, and mixer services to fragment and hide
the trail. Goal: an offline, sovereign system that ingests network +
blockchain metadata, correlates them, applies AI to detect anomalies and
cluster entities, and outputs ranked, explainable investigative leads via a
dashboard.

## 2. Finalized Architecture
1. **Synthetic data generation** — Python + Faker. Normal + criminal wallets
   (fast pass-through, fan-in/fan-out, peeling chains, mixer-like behavior).
   Hidden ground-truth label file. Separate adversarial test set.
2. **Ingestion & normalization** — pandas + lxml → clean Parquet.
3. **GeoIP/ASN enrichment** — MaxMind GeoLite2 (offline `.mmdb`) + `geoip2`.
   Flag Tor exit nodes/VPN/hosting ranges.
4. **Graph construction** — NetworkX `DiGraph` (not Neo4j). Wallet/
   transaction/IP nodes, weighted edges.
5. **Entity resolution** — common-input-ownership heuristic via
   `networkx.connected_components`.
6. **Node feature preparation** — amount stats, timing/velocity, GeoIP/Tor
   flags, graph-derived features (degree, cluster size, distance-to-flagged).
   Written to `data/processed/features.parquet`.
7. **Detection** — XGBoost (supervised) + IsolationForest (unsupervised),
   fused into one weighted risk score. No GNN.
8. **Explainability** — SHAP `TreeExplainer` → plain-English evidence
   sentences from real SHAP values + graph path data.
9. **Ranking & deduplication** — rank entities, alerts per resolved entity.
10. **Dashboard** — ranked alert table → click row → local subgraph
    (~2 hops, `/graph/{entity_id}`) rendered with Cytoscape.js → click node →
    side panel (wallet id, risk, in/out wallets, SHAP sentence, GeoIP/Tor flag).

## 3. Tech Stack
Python, FastAPI, pandas, Faker, lxml, MaxMind GeoLite2 + geoip2, NetworkX,
XGBoost, scikit-learn (IsolationForest), SHAP, React, Cytoscape.js.
Fully offline after initial GeoLite2 download.

**Dropped:** Neo4j, PyTorch Geometric, GraphSAGE, D3.js.

## 4. Unique Selling Points
1. Network + blockchain layer fusion (IP/ASN/Tor signals as ML features
   alongside graph structure) — commercial platforms don't do this natively.
2. Fully offline, air-gapped deployable.
3. Explainability as evidence — SHAP + graph-path-grounded sentences.
4. Adversarial-evasion validation — proves generalization, not memorization.
5. Zero licensing cost, fully open-source and auditable.
6. Honest scope — entities not legal identities; investigator-workflow UI.

## 5. Judge Q&A
See `docs/pitch/judge_qna.md` for the finalized answers (IP data source,
NetworkX vs Neo4j, no GNN, accuracy numbers, entities vs identities, Tor
fairness).

## 6. Timeline (reference — adjust to actual remaining hours)
| Stage | Do |
|---|---|
| Data | Faker synthetic data generator + ground truth + adversarial test set — **done** |
| Ingestion | pandas/lxml → clean Parquet — **done** |
| Enrichment | GeoIP/Tor/VPN flagging |
| Graph | NetworkX DiGraph, entity resolution, graph features -> features.parquet |
| ML | Train XGBoost + IsolationForest, fuse scores, evaluate (precision/recall/F1 regular + adversarial) -> ml/artifacts/ |
| Explainability | SHAP + plain-English sentence templates |
| Backend | FastAPI (`/alerts`, `/entity/{id}`, `/graph/{entity_id}`) reading ml/artifacts/ |
| Frontend | React/Cytoscape.js: alert table + subgraph drill-down + node side panel |
| Pitch | Deck + rehearse, state NetworkX/no-GNN decisions proactively |

## 7. Team Handoff Data Flow
```
Person 1 -> data/processed/unified_dataset.parquet, ground_truth_DO_NOT_USE_AS_FEATURE.parquet
Person 2/3 -> enrichment/, graph/build_graph.py, entity_resolution.py
Person 4 -> graph/graph_features.py -> data/processed/features.parquet
Person 5 -> ml/ -> ml/artifacts/{xgb_model.json, isolation_scores.csv,
             xgb_predictions.csv, final_ranked_scores.csv, eval_report.json}
Person 6 -> backend/app/services/data_loader.py reads ml/artifacts/ + data/processed/
Frontend -> consumes /alerts, /entity/{id}, /graph/{id}
```
`data/processed/` and `ml/artifacts/` are tracked in git — they are the
checkpoint deliverables between teammates, not build byproducts. Only
`venv/`, `node_modules/`, `__pycache__/`, and downloaded GeoLite2 `.mmdb`
files are gitignored.

## 8. Environment (Windows, WSL2)
WSL2 + Ubuntu, Python3 + pip + venv, Node.js + npm, Git.
```bash
source venv/bin/activate
pip install -r requirements.txt
```
