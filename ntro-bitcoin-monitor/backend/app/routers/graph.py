"""
GET /graph/{entity_id}
Returns local subgraph only (~2 hops from the entity's wallets) as
Cytoscape.js-compatible {nodes: [...], edges: [...]} JSON, read directly
from the in-memory NetworkX MultiDiGraph built once at startup - never
pickled/reloaded, never the full dataset.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.schemas.models import EntityIdPath, SubgraphOut
from backend.app.security import verify_api_key
from backend.app.services import graph_service
from backend.app.services.data_loader import AppData, get_app_data

router = APIRouter()


@router.get("/graph/{entity_id}", response_model=SubgraphOut)
def get_graph(
    entity_id: EntityIdPath,
    app_data: AppData = Depends(get_app_data),
    _caller: str = Depends(verify_api_key),
) -> SubgraphOut:
    wallets = app_data.scoring.entity_to_wallets(entity_id)
    if wallets is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown entity_id: {entity_id}",
        )

    payload = graph_service.build_subgraph_payload(app_data.graph, app_data.scoring, wallets)
    return SubgraphOut(**payload)
