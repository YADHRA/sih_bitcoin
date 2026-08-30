"""
Unsupervised anomaly detector (IsolationForest) - Person C.

Trains sklearn IsolationForest on the SAME train split XGBoost uses (features
only, labels dropped), so the held-out regular_test / adversarial_test sets
stay genuinely unseen for both models and evaluate.py's side-by-side numbers
are comparable.

Feature set: ml.features.FEATURE_COLS as-is. dist_to_flagged_node is already
excluded there (not just for this module) - see the comment in
ml/features.py: it's computed upstream from a fixed seed sample of
known-criminal wallet_ids drawn directly from ground_truth, which leaked
label information into both models (it was most of why XGBoost's
regular_test precision/recall sat at ~99.5-100%). Kept as its own constant
here (rather than importing FEATURE_COLS directly at every call site) so
this module keeps an explicit, self-contained record of exactly what
IsolationForest trains on.

country/asn are excluded here too, matching ml/features.py's current
FEATURE_COLS (they're categorical and not yet encoded for XGBoost either -
see the TODO there). Once that lands, add them to both models' feature sets
from the same encoding so the two models keep seeing a consistent
representation.

Sign convention: sklearn's IsolationForest.score_samples() is HIGHER = MORE
NORMAL. We negate it so higher = more anomalous, matching xgb_score's
convention, then min-max normalize using a FIXED reference range (the
5th/95th percentile of the negated training-set scores, clipped to [0,1]
outside that range) rather than re-normalizing per batch. This is required
because the live API scores one entity at a time (no batch to normalize
against); using percentiles instead of raw min/max keeps a handful of
extreme training outliers from compressing the normal range down to nothing.
The same (model, imputer, lo, hi) tuple is persisted and reused for both
offline evaluation and single-entity inference, so the two are guaranteed
consistent.

Missing/inf handling: SimpleImputer(strategy="median") fit on the training
split, applied at both fit- and inference-time - never let NaN/inf reach
IsolationForest silently.

Persist: joblib (IsolationForest has no native save format the way XGBoost's
save_model does) -> ml/artifacts/isolation_forest.joblib, holding
{model, imputer, feature_cols, score_lo, score_hi}.

Inputs : ml/features.py (train/test/adversarial splits, features only)
Outputs: ml/artifacts/isolation_forest.joblib
         ml/artifacts/isolation_scores.csv (wallet_id, isolation_score_norm, dataset)
Run    : python -m ml.isolation_forest   (from the repo root)
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from ml import features

BASE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(BASE, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS, "isolation_forest.joblib")
SCORES_PATH = os.path.join(ARTIFACTS, "isolation_scores.csv")

IF_FEATURE_COLS = [c for c in features.FEATURE_COLS if c != "dist_to_flagged_node"]

IF_PARAMS = dict(
    n_estimators=200,
    contamination="auto",
    random_state=42,
)

# Reference range for the fixed-range min-max normalization (percentile of
# the training population's negated scores, not raw min/max - see docstring).
LO_PERCENTILE = 5
HI_PERCENTILE = 95


def _clean(X: pd.DataFrame, imputer: SimpleImputer, fit: bool) -> np.ndarray:
    """Replace inf with NaN, then median-impute. fit=True fits the imputer."""
    X = X.replace([np.inf, -np.inf], np.nan)
    if fit:
        return imputer.fit_transform(X)
    return imputer.transform(X)


def _raw_anomaly_scores(model: IsolationForest, X_clean: np.ndarray) -> np.ndarray:
    """Higher = more anomalous (sklearn's score_samples is the opposite)."""
    return -model.score_samples(X_clean)


def _normalize(raw_scores: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi - lo == 0:
        return np.full_like(raw_scores, 0.5, dtype=float)
    return np.clip((raw_scores - lo) / (hi - lo), 0.0, 1.0)


def score_dataframe(feature_df: pd.DataFrame, artifact: dict) -> np.ndarray:
    """Score an arbitrary feature DataFrame (indexed however the caller
    likes) with an already-loaded artifact dict. Used by both evaluate-time
    scoring here and by the live API's single/batch inference path, so the
    two are guaranteed to use the identical model/imputer/reference range.
    """
    X = feature_df[artifact["feature_cols"]]
    X_clean = _clean(X, artifact["imputer"], fit=False)
    raw = _raw_anomaly_scores(artifact["model"], X_clean)
    return _normalize(raw, artifact["score_lo"], artifact["score_hi"])


def load_artifact(path=MODEL_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found - run `python -m ml.isolation_forest` first"
        )
    return joblib.load(path)


def main():
    print("--- loading features (same split as XGBoost) ---")
    train, test = features.load_regular()
    adv = features.load_adversarial()

    print(f"  IsolationForest feature set ({len(IF_FEATURE_COLS)} cols, "
          f"dist_to_flagged_node excluded): {IF_FEATURE_COLS}")

    imputer = SimpleImputer(strategy="median")

    print("--- fitting IsolationForest on the training split (unsupervised: "
          "labels dropped, never joined in) ---")
    print(f"  params: {IF_PARAMS}")
    X_train_clean = _clean(train.X[IF_FEATURE_COLS], imputer, fit=True)
    model = IsolationForest(**IF_PARAMS)
    model.fit(X_train_clean)

    train_raw = _raw_anomaly_scores(model, X_train_clean)
    lo, hi = np.percentile(train_raw, [LO_PERCENTILE, HI_PERCENTILE])
    print(f"  reference range from training scores: "
          f"p{LO_PERCENTILE}={lo:.4f} p{HI_PERCENTILE}={hi:.4f}")

    artifact = {
        "model": model,
        "imputer": imputer,
        "feature_cols": IF_FEATURE_COLS,
        "score_lo": float(lo),
        "score_hi": float(hi),
    }

    os.makedirs(ARTIFACTS, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"  saved artifact -> {os.path.relpath(MODEL_PATH, features.REPO)}")

    print("--- scoring regular_test + adversarial_test ---")
    rows = []
    for tag, ds in (("regular_test", test), ("adversarial_test", adv)):
        norm = score_dataframe(ds.X, artifact)
        rows.append(pd.DataFrame({
            "wallet_id": ds.wallet_ids.to_numpy(),
            "isolation_score_norm": norm,
            "dataset": tag,
        }))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(SCORES_PATH, index=False)
    print(f"  saved scores -> {os.path.relpath(SCORES_PATH, features.REPO)}")
    for tag, grp in out.groupby("dataset"):
        print(f"  {tag:16s}: {len(grp):5d} rows, "
              f"mean isolation_score_norm={grp['isolation_score_norm'].mean():.4f}")

    print("\nDONE. next: python -m ml.fuse_scores")


if __name__ == "__main__":
    main()
