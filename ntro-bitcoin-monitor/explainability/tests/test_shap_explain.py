"""SHAP explanation shape/ordering tests against a real (tiny) trained
XGBoost model - a mocked shap_values would just test our own mock."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from explainability import shap_explain
from ml.features import FEATURE_COLS


def _tiny_trained_model():
    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame({c: rng.normal(size=n) for c in FEATURE_COLS})
    # velocity_score and is_tor drive the label so SHAP has a clear signal.
    y = ((X["velocity_score"] > 0) & (X["is_tor"] > 0)).astype(int)
    clf = XGBClassifier(n_estimators=20, max_depth=3, random_state=0, eval_metric="logloss")
    clf.fit(X, y)
    return clf, X


def test_top_shap_features_shape_matches_contract_d():
    clf, X = _tiny_trained_model()
    explainer = shap_explain.build_explainer(clf)
    row = X.iloc[[0]]

    result = shap_explain.top_shap_features(explainer, row, top_n=3)

    assert len(result) == 3
    for entry in result:
        assert set(entry.keys()) == {"feature", "impact"}
        assert entry["feature"] in FEATURE_COLS
        assert isinstance(entry["impact"], float)


def test_top_shap_features_sorted_by_abs_impact_desc():
    clf, X = _tiny_trained_model()
    explainer = shap_explain.build_explainer(clf)
    row = X.iloc[[0]]

    result = shap_explain.top_shap_features(explainer, row, top_n=len(FEATURE_COLS))
    impacts = [abs(e["impact"]) for e in result]
    assert impacts == sorted(impacts, reverse=True)


def test_top_shap_features_rejects_multi_row_input():
    clf, X = _tiny_trained_model()
    explainer = shap_explain.build_explainer(clf)
    try:
        shap_explain.top_shap_features(explainer, X.iloc[:2], top_n=3)
        assert False, "expected ValueError for multi-row input"
    except ValueError:
        pass
