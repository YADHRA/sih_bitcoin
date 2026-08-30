"""
Pydantic response models matching Contract D exactly (field names/types are
locked - the frontend is coded against this shape) plus the entity_id path
validator shared by all three routers.

entity_id format: graph/entity_resolution.py mints cluster ids as
f"E{i:03d}" (e.g. "E001"). The pattern below is intentionally \\d+ (not a
fixed 3 digits) so it doesn't break if the cluster count ever crosses 999.
A request whose entity_id doesn't match this pattern never reaches a
handler - FastAPI/Pydantic reject it with 422 before any lookup into the
in-memory graph/score index happens.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Path
from pydantic import BaseModel, Field

EntityIdPath = Annotated[
    str,
    Path(pattern=r"^E\d+$", description="Entity id, e.g. E001", examples=["E001"]),
]


class ShapFeatureOut(BaseModel):
    feature: str
    impact: float


class FeatureContributionOut(BaseModel):
    feature: str
    impact: float  # signed SHAP value (+ pushes toward risk)
    value: float  # this entity's representative wallet's feature value
    median: float  # population median for that feature


class AlertOut(BaseModel):
    entity_id: str
    risk_score: float
    wallet_count: int
    top_reason: str


class EntityDetailOut(BaseModel):
    entity_id: str
    risk_score: float
    representative_wallet: str
    wallets: list[str]
    explanation: str
    shap_top_features: list[ShapFeatureOut]
    feature_contributions: list[FeatureContributionOut]


class GraphNodeOut(BaseModel):
    id: str
    risk: str = Field(pattern=r"^(high|normal)$")
    label: str


class GraphEdgeOut(BaseModel):
    source: str
    target: str
    amount: float
    timestamp: str


class SubgraphOut(BaseModel):
    nodes: list[GraphNodeOut]
    edges: list[GraphEdgeOut]


class MapEntityOut(BaseModel):
    entity_id: str
    risk_score: float
    wallet_count: int
    top_reason: str


class MapEdgeOut(BaseModel):
    source: str
    target: str
    amount: float
    tx_count: int


class MapOut(BaseModel):
    entities: list[MapEntityOut]
    edges: list[MapEdgeOut]


class IntegrityOut(BaseModel):
    hashes: dict[str, str]
