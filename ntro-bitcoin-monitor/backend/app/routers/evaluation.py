"""
GET /evaluation
Held-out test performance for the frontend Evaluation screen. Reads
ml/artifacts/eval_report.json (written by `python -m ml.evaluate`) straight
through - precision / recall / f1 / confusion / roc_auc for the regular and
adversarial test sets, plus adversarial recall broken down by laundering
pattern type. Read once at startup, cached on app.state.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.security import verify_api_key
from backend.app.services.data_loader import ML_ARTIFACTS

router = APIRouter()

_EVAL_PATH = ML_ARTIFACTS / "eval_report.json"
_cache: dict[str, Any] | None = None


@router.get("/evaluation")
def get_evaluation(_caller: str = Depends(verify_api_key)) -> dict[str, Any]:
    global _cache
    if _cache is None:
        if not _EVAL_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"{_EVAL_PATH.name} not found - run `python -m ml.evaluate` first",
            )
        _cache = json.loads(_EVAL_PATH.read_text())
    return _cache
