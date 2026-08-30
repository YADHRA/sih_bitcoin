"""
Person B - supervised detector.

Trains XGBoost on the labeled non-adversarial training split, then scores the
held-out regular test split AND the fully separate adversarial set. Produces
predictions only - no evaluation math, no fusion (that is Person C, in
evaluate.py / fuse_scores.py).

Inputs : ml/features.py (X_train / y_train from the non-adversarial split)
Outputs: ml/artifacts/xgb_model.json
         ml/artifacts/xgb_predictions.csv  (wallet_id, xgb_score, dataset)
                                           dataset in {regular_test, adversarial_test}
Run    : python -m ml.xgboost_model   (from the repo root)
"""

import os

import pandas as pd
from xgboost import XGBClassifier

from ml import features

BASE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(BASE, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS, "xgb_model.json")
PRED_PATH = os.path.join(ARTIFACTS, "xgb_predictions.csv")

XGB_PARAMS = dict(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
)


def _sanity_checks(train, test, adv):
    """Loud warnings for the one bottleneck-risk step - never silently guess."""
    if len(train.X) < 50:
        print(f"  WARNING: training split is tiny ({len(train.X)} rows) - "
              "model quality will be unreliable")

    classes = sorted(set(train.y.dropna().unique()))
    if len(classes) < 2:
        raise SystemExit(
            f"  ERROR: training target has a single class {classes} - "
            "check the ground-truth join in features.py"
        )

    train_ids = set(train.wallet_ids)
    test_leak = train_ids & set(test.wallet_ids)
    if test_leak:
        print(f"  WARNING: {len(test_leak)} wallet_ids appear in BOTH train and "
              "regular-test - split leakage")

    adv_leak = train_ids & set(adv.wallet_ids)
    if adv_leak:
        print(f"  WARNING: {len(adv_leak)} adversarial wallet_ids also appear in "
              "training - the adversarial set must be 100% held out (expected 0)")

    for name, ds in (("train", train), ("regular_test", test), ("adversarial", adv)):
        n = len(ds.y)
        pos = int(ds.y.sum())
        print(f"  {name:12s}: {n:5d} rows, {pos:5d} criminal ({pos / n:.1%})")

    if train.X.isna().any().any():
        print("  WARNING: NaN in training features - XGBoost will treat them as "
              "missing; confirm this is intended once real features land")


def _predict(clf, ds, tag):
    scores = clf.predict_proba(ds.X)[:, 1]
    return pd.DataFrame(
        {
            "wallet_id": ds.wallet_ids.to_numpy(),
            "xgb_score": scores,
            "dataset": tag,
        }
    )


def main():
    print("--- loading features ---")
    train, test = features.load_regular()
    adv = features.load_adversarial()

    print("--- sanity checks ---")
    _sanity_checks(train, test, adv)

    print("--- training XGBoost ---")
    print(f"  params: {XGB_PARAMS}")
    clf = XGBClassifier(**XGB_PARAMS)
    clf.fit(train.X, train.y)

    os.makedirs(ARTIFACTS, exist_ok=True)
    clf.save_model(MODEL_PATH)
    print(f"  saved model -> {os.path.relpath(MODEL_PATH, features.REPO)}")

    print("--- scoring ---")
    preds = pd.concat(
        [
            _predict(clf, test, "regular_test"),
            _predict(clf, adv, "adversarial_test"),
        ],
        ignore_index=True,
    )
    preds.to_csv(PRED_PATH, index=False)
    print(f"  saved predictions -> {os.path.relpath(PRED_PATH, features.REPO)}")
    for tag, grp in preds.groupby("dataset"):
        print(f"  {tag:16s}: {len(grp):5d} rows, mean xgb_score={grp['xgb_score'].mean():.4f}")

    print("\nDONE. next: python -m ml.fuse_scores")


if __name__ == "__main__":
    main()
