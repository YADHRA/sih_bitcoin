"""
Person C - score fusion.

Merges Person B's XGBoost predictions with the IsolationForest anomaly
scores (already normalized to [0,1] by ml/isolation_forest.py's fixed
reference-range convention - see that module's docstring for why we do NOT
re-min-max here) into the fused risk score that feeds the /alerts endpoint
and the pitch deck.

    final_score = 0.6 * xgb_score + 0.4 * isolation_score_norm   (0..1)

Inputs : ml/artifacts/xgb_predictions.csv
         ml/artifacts/isolation_scores.csv   (from ml/isolation_forest.py -
         run that first; there is no mock fallback any more, the real
         module has landed)
Output : ml/artifacts/final_ranked_scores.csv
         (wallet_id, dataset, final_score, xgb_score, isolation_score_norm,
          final_score_0_100)  sorted by final_score desc
Run    : python -m ml.fuse_scores   (from the repo root)
"""

import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
ARTIFACTS = os.path.join(BASE, "artifacts")
PRED_PATH = os.path.join(ARTIFACTS, "xgb_predictions.csv")
ISO_PATH = os.path.join(ARTIFACTS, "isolation_scores.csv")
OUT_PATH = os.path.join(ARTIFACTS, "final_ranked_scores.csv")

XGB_WEIGHT = 0.6
ISO_WEIGHT = 0.4


def fuse(xgb_score: pd.Series, isolation_score_norm: pd.Series) -> pd.Series:
    """The one place the fusion arithmetic lives - covered directly by
    ml/tests/test_fuse_scores.py so the formula can't silently drift."""
    return XGB_WEIGHT * xgb_score + ISO_WEIGHT * isolation_score_norm


def _load_isolation_scores():
    if not os.path.exists(ISO_PATH):
        raise SystemExit(
            f"  ERROR: {ISO_PATH} not found - run `python -m ml.isolation_forest` first"
        )
    iso = pd.read_csv(ISO_PATH)
    required = {"wallet_id", "isolation_score_norm"}
    if not required.issubset(iso.columns):
        raise ValueError(
            f"{ISO_PATH} must have columns {required}; got {list(iso.columns)}"
        )
    return iso[["wallet_id", "isolation_score_norm"]]


def main():
    if not os.path.exists(PRED_PATH):
        raise SystemExit(
            f"  ERROR: {PRED_PATH} not found - run `python -m ml.xgboost_model` first"
        )

    print("--- loading inputs ---")
    xgb = pd.read_csv(PRED_PATH)
    iso = _load_isolation_scores()
    print(f"  xgb_predictions: {len(xgb)} rows  |  isolation_scores: {len(iso)} rows")

    merged = xgb.merge(iso, on="wallet_id", how="left")
    missing = int(merged["isolation_score_norm"].isna().sum())
    if missing:
        med = merged["isolation_score_norm"].median()
        print(f"  WARNING: {missing} wallet(s) have no isolation_score_norm - "
              f"filling with median ({med:.4f})")
        merged["isolation_score_norm"] = merged["isolation_score_norm"].fillna(med)

    print(f"--- fusing (xgb_weight={XGB_WEIGHT}, iso_weight={ISO_WEIGHT}) ---")
    merged["final_score"] = fuse(merged["xgb_score"], merged["isolation_score_norm"])
    merged["final_score_0_100"] = (merged["final_score"] * 100).round(1)

    out = merged[
        [
            "wallet_id",
            "dataset",
            "final_score",
            "xgb_score",
            "isolation_score_norm",
            "final_score_0_100",
        ]
    ].sort_values("final_score", ascending=False, ignore_index=True)

    os.makedirs(ARTIFACTS, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"  saved -> {os.path.relpath(OUT_PATH, REPO)}")
    for tag, grp in out.groupby("dataset"):
        print(f"  {tag:16s}: {len(grp):5d} rows, mean final_score={grp['final_score'].mean():.4f}")

    print("\n  top 10 by final_score:")
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(out.head(10).to_string(index=False))

    print("\nDONE. next: python -m ml.evaluate")


if __name__ == "__main__":
    main()
