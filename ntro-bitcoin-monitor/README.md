# NTRO Bitcoin Transaction Monitor — SIH 2026 (Problem Statement 26146)

AI-powered monitoring & analysis of Bitcoin transaction traffic: an offline,
sovereign system that ingests network + blockchain metadata, correlates them,
applies ML to detect anomalies and cluster entities, and outputs ranked,
explainable investigative leads via a dashboard.

## Status
- [x] Synthetic data generation (Faker) + ground truth + adversarial test set
- [x] Ingestion & normalization (pandas/lxml -> Parquet)
- [ ] GeoIP/ASN + Tor/VPN enrichment
- [ ] Graph construction (NetworkX DiGraph) + entity resolution
- [ ] Graph feature extraction -> data/processed/features.parquet
- [ ] XGBoost + IsolationForest training & evaluation
- [ ] SHAP explainability + sentence generation
- [ ] FastAPI backend (/alerts, /entity/{id}, /graph/{id})
- [ ] React + Cytoscape.js frontend
- [ ] Pitch deck

## Tech stack
Python, FastAPI, pandas, Faker, lxml, MaxMind GeoLite2 + geoip2, NetworkX,
XGBoost, scikit-learn (IsolationForest), SHAP, React, Cytoscape.js.
Fully offline after the initial GeoLite2 download.

Dropped for this scoped build: Neo4j, PyTorch Geometric, GraphSAGE, D3.js.

## Team handoff data flow
```
Person 1 (data/generate_dataset.py, preprocess.py)
    -> data/processed/unified_dataset.parquet, ground_truth_DO_NOT_USE_AS_FEATURE.parquet
Person 2/3 (enrichment/, graph/build_graph.py, entity_resolution.py)
    -> enriched + entity-resolved graph
Person 4 (graph/graph_features.py)
    -> data/processed/features.parquet
Person 5 (ml/)
    -> ml/artifacts/xgb_model.json, isolation_scores.csv,
       xgb_predictions.csv, final_ranked_scores.csv, eval_report.json
Person 6 (backend/app/services/data_loader.py)
    -> reads ml/artifacts/ + data/processed/, serves FastAPI endpoints
Frontend
    -> consumes /alerts, /entity/{id}, /graph/{id}
```
All of `data/processed/` and `ml/artifacts/` are tracked in git (not
gitignored) — these ARE the checkpoint deliverables between teammates.
Only `venv/`, `node_modules/`, `__pycache__/`, and the downloaded GeoLite2
`.mmdb` files are gitignored.

## Repo layout
```
ntro-bitcoin-monitor/
├── data/            # synthetic data generator, preprocessing, raw + processed data
├── enrichment/       # GeoIP/ASN + Tor/VPN flagging
├── graph/            # NetworkX graph build, entity resolution, graph features
├── ml/               # feature table, XGBoost, IsolationForest, score fusion, eval
├── explainability/    # SHAP + plain-English sentence generation
├── backend/           # FastAPI app (alerts / entity / graph endpoints)
├── frontend/          # React + Cytoscape.js dashboard
├── docs/pitch/         # pitch script, judge Q&A, slides
└── NTRO_PROBLEM_26146_BUILD_PLAN.md   # full architecture doc
```

## Setup (WSL2 / Ubuntu)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cd frontend
npm install
```

## Run
```bash
# backend
uvicorn backend.app.main:app --reload

# frontend
cd frontend && npm run dev
```

## Data
`data/raw/` and `data/processed/` already contain a generated synthetic
dataset (blockchain, network, mapping, and an adversarial variant of each),
produced by `data/generate_dataset.py` and `data/preprocess.py`.
`ground_truth*.csv` / `.parquet` files are labels only — never fed to the
model as a feature.

## Next
Build order: `enrichment/` → `graph/` → `ml/` → `explainability/` →
`backend/` → `frontend/`.
