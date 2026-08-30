"""
GET /alerts
Returns ranked list of flagged entities sorted by fused risk score.
Backed by backend/app/services/scoring.ScoringService, which scores the
full live wallet universe (data/processed/features.parquet) at startup
with the persisted XGBoost + IsolationForest artifacts - not just the
held-out test split ml/artifacts/final_ranked_scores.csv covers.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.schemas.models import AlertOut
from backend.app.security import verify_api_key
from backend.app.services.data_loader import AppData, get_app_data

router = APIRouter()


@router.get("/alerts", response_model=list[AlertOut])
def get_alerts(
    app_data: AppData = Depends(get_app_data),
    _caller: str = Depends(verify_api_key),
) -> list[AlertOut]:
    scores = app_data.scoring.all_entity_scores()
    scores.sort(key=lambda s: s.risk_score, reverse=True)

    return [
        AlertOut(
            entity_id=s.entity_id,
            risk_score=round(s.risk_score, 4),
            wallet_count=len(s.wallets),
            top_reason=s.top_reason,
        )
        for s in scores
    ]
