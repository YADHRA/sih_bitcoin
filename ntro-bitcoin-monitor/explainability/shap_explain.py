"""
Runs SHAP TreeExplainer on the trained XGBoost model ONLY (IsolationForest is
never explained via SHAP - locked architecture decision) to get per-entity,
per-feature contribution values.

The explainer is expensive to build (walks the tree ensemble); build it once
at startup via build_explainer() and reuse it for every request instead of
constructing a new TreeExplainer per call.
"""

from __future__ import annotations

import shap
import pandas as pd
from xgboost import XGBClassifier


def build_explainer(xgb_model: XGBClassifier) -> shap.TreeExplainer:
    return shap.TreeExplainer(xgb_model)


def top_shap_features(
    explainer: shap.TreeExplainer,
    feature_row: pd.DataFrame,
    top_n: int = 3,
) -> list[dict]:
    """feature_row: a single-row DataFrame with columns in the model's
    feature order (ml.features.FEATURE_COLS). Returns
    [{"feature": str, "impact": float}, ...] sorted by |impact| descending,
    matching Contract D's shap_top_features shape exactly.

    impact is the signed SHAP value: positive pushes the prediction toward
    "criminal", negative toward "normal". Contract D shows unsigned-looking
    example values, but the sign is real information (an analyst benefits
    from knowing a feature *lowered* risk too), so it is kept.
    """
    if len(feature_row) != 1:
        raise ValueError(f"expected a single-row DataFrame, got {len(feature_row)} rows")

    shap_values = explainer.shap_values(feature_row)
    # shap_values: (1, n_features) for a binary XGBClassifier TreeExplainer.
    values = shap_values[0]

    contributions = list(zip(feature_row.columns, values))
    contributions.sort(key=lambda pair: abs(pair[1]), reverse=True)

    return [
        {"feature": feat, "impact": float(val)}
        for feat, val in contributions[:top_n]
    ]
