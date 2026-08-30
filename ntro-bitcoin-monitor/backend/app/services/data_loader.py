"""
Loads trained model artifacts (ml/artifacts/), processed data
(data/processed/), and the in-memory NetworkX graph once at startup
(singleton, held on app.state), so routers query in-memory structures
instead of hitting disk per request.

Also computes SHA-256 file-integrity hashes of the model artifacts and
features.parquet at startup (forensic-tool requirement: detect tampering
with the underlying data/model between builds) - logged here, exposed via
GET /internal/integrity in main.py.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
from pathlib import Path

import networkx as nx
from fastapi import Request

from backend.app.services.scoring import ScoringService
from graph.build_features import ingest_transactions
from graph.build_graph import build_tx_graph

logger = logging.getLogger("ntro.data_loader")

REPO_ROOT = Path(__file__).resolve().parents[3]
ML_ARTIFACTS = REPO_ROOT / "ml" / "artifacts"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"

XGB_MODEL_PATH = ML_ARTIFACTS / "xgb_model.json"
IF_ARTIFACT_PATH = ML_ARTIFACTS / "isolation_forest.joblib"
FEATURES_PATH = DATA_PROCESSED / "features.parquet"


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclasses.dataclass
class AppData:
    scoring: ScoringService
    graph: nx.MultiDiGraph
    integrity_hashes: dict[str, str]


def load_app_data() -> AppData:
    for label, path in (
        ("xgb_model", XGB_MODEL_PATH),
        ("isolation_forest_artifact", IF_ARTIFACT_PATH),
        ("features_parquet", FEATURES_PATH),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"{label} not found at {path} - run the ml/ pipeline first "
                "(python -m ml.xgboost_model && python -m ml.isolation_forest "
                "&& python -m ml.fuse_scores)"
            )

    integrity_hashes = {
        "xgb_model": _sha256_of_file(XGB_MODEL_PATH),
        "isolation_forest_artifact": _sha256_of_file(IF_ARTIFACT_PATH),
        "features_parquet": _sha256_of_file(FEATURES_PATH),
    }
    for label, digest in integrity_hashes.items():
        logger.info("integrity sha256 %s=%s", label, digest)

    logger.info("loading scoring service (XGBoost + IsolationForest + SHAP)")
    scoring = ScoringService(
        xgb_model_path=str(XGB_MODEL_PATH),
        if_artifact_path=str(IF_ARTIFACT_PATH),
        features_path=str(FEATURES_PATH),
    )

    logger.info("building in-memory transaction graph")
    tx_df = ingest_transactions(REPO_ROOT, DATA_PROCESSED)
    graph = build_tx_graph(tx_df)
    logger.info(
        "graph ready: nodes=%d edges=%d", graph.number_of_nodes(), graph.number_of_edges()
    )

    return AppData(scoring=scoring, graph=graph, integrity_hashes=integrity_hashes)


def get_app_data(request: Request) -> AppData:
    """FastAPI dependency: fetch the singleton built at startup (see
    backend/app/main.py's startup handler) off app.state."""
    return request.app.state.app_data
