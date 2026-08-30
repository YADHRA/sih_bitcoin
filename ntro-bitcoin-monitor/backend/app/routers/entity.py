"""
GET /entity/{entity_id}
Returns: wallet id(s), fused risk score, real SHAP-derived explanation +
shap_top_features. entity_id is validated to ^E\\d+$ before it ever reaches
the score-index lookup (malformed -> 422, handled entirely by FastAPI/
Pydantic path validation); unknown but well-formed ids -> 404.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.schemas.models import (
    EntityDetailOut,
    EntityIdPath,
    FeatureContributionOut,
    ShapFeatureOut,
)
from backend.app.security import verify_api_key
from backend.app.services.data_loader import AppData, get_app_data

router = APIRouter()


@router.get("/entity/{entity_id}", response_model=EntityDetailOut)
def get_entity(
    entity_id: EntityIdPath,
    app_data: AppData = Depends(get_app_data),
    _caller: str = Depends(verify_api_key),
) -> EntityDetailOut:
    score = app_data.scoring.score_entity(entity_id)
    if score is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown entity_id: {entity_id}",
        )

    return EntityDetailOut(
        entity_id=score.entity_id,
        risk_score=round(score.risk_score, 4),
        representative_wallet=score.representative_wallet,
        wallets=score.wallets,
        explanation=score.explanation,
        shap_top_features=[ShapFeatureOut(**f) for f in score.shap_top_features],
        feature_contributions=[FeatureContributionOut(**f) for f in score.feature_contributions],
    )
