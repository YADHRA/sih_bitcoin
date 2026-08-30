"""
GET /map
Whole-population entity map for the frontend Entity Map screen: every
resolved entity (cluster) with its fused risk score + wallet count, plus
entity-to-entity flow edges.

Nodes come straight from the startup-cached ScoringService (same source as
/alerts). Edges are aggregated per request from the in-memory NetworkX
transaction graph on app.state - each wallet->wallet edge is rolled up to
its (cluster_id, cluster_id) endpoints, summing amount and counting txs.
One pass over the edge list, no graph rebuild, no disk.
"""

from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter, Depends

from backend.app.schemas.models import MapEdgeOut, MapEntityOut, MapOut
from backend.app.security import verify_api_key
from backend.app.services.data_loader import AppData, get_app_data

router = APIRouter()


@router.get("/map", response_model=MapOut)
def get_map(
    app_data: AppData = Depends(get_app_data),
    _caller: str = Depends(verify_api_key),
) -> MapOut:
    scoring = app_data.scoring

    entities = [
        MapEntityOut(
            entity_id=s.entity_id,
            risk_score=round(s.risk_score, 4),
            wallet_count=len(s.wallets),
            top_reason=s.top_reason,
        )
        for s in sorted(
            scoring.all_entity_scores(), key=lambda s: s.risk_score, reverse=True
        )
    ]

    wallet_to_entity: dict[str, str] = {}
    for eid in scoring.known_entity_ids():
        for wid in scoring.entity_to_wallets(eid) or ():
            wallet_to_entity[wid] = eid

    agg: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0])
    for u, v, data in app_data.graph.edges(data=True):
        src, tgt = wallet_to_entity.get(u), wallet_to_entity.get(v)
        if src is None or tgt is None or src == tgt:
            continue
        bucket = agg[(src, tgt)]
        bucket[0] += float(data.get("amount", 0.0) or 0.0)
        bucket[1] += 1

    edges = [
        MapEdgeOut(source=src, target=tgt, amount=round(amount, 4), tx_count=int(count))
        for (src, tgt), (amount, count) in agg.items()
    ]

    return MapOut(entities=entities, edges=edges)
