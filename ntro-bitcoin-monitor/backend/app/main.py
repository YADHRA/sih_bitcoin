"""
FastAPI entrypoint.
Mounts routers:
  /alerts               -> ranked, deduplicated entity alert list
  /entity/{entity_id}    -> single entity detail
  /graph/{entity_id}     -> local subgraph (~2 hops) for Cytoscape.js

All model artifacts, processed data, and the in-memory NetworkX graph are
loaded ONCE at startup (see backend/app/services/data_loader.py) and held on
app.state - routers never touch disk or rebuild the graph per request.

Run (from the repo root): uvicorn backend.app.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from backend.app.routers import alerts, entity, entity_map, evaluation, graph
from backend.app.schemas.models import IntegrityOut
from backend.app.security import AuditLogMiddleware, verify_api_key
from backend.app.services.data_loader import load_app_data

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.app_data = load_app_data()
    yield


app = FastAPI(
    title="NTRO Bitcoin Monitor",
    description="Offline AI-powered Bitcoin transaction monitoring (SIH PS 26146)",
    lifespan=lifespan,
)

app.add_middleware(AuditLogMiddleware)

app.include_router(alerts.router)
app.include_router(entity.router)
app.include_router(entity_map.router)
app.include_router(evaluation.router)
app.include_router(graph.router)


@app.get("/internal/integrity", response_model=IntegrityOut)
def get_integrity(_caller: str = Depends(verify_api_key)) -> IntegrityOut:
    """SHA-256 of the loaded model artifacts + features.parquet, computed
    once at startup - lets an analyst confirm the running process is
    scoring against the exact files it was built/tested against."""
    return IntegrityOut(hashes=app.state.app_data.integrity_hashes)
