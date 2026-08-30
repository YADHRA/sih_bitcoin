"""
Person C - score fusion.

Merges Person B's XGBoost predictions with the IsolationForest anomaly scores,
min-max normalizes the anomaly score, and computes the fused risk score that
feeds the /alerts endpoint and the pitch deck.

    final_score = 0.7 * xgb_score + 0.3 * isolation_score_norm   (0..1)

Inputs : ml/artifacts/xgb_predictions.csv
         ml/artifacts/isolation_scores.csv  (if absent, a seeded MOCK is
         generated via ml/_mock_isolation_scores.py so the chain runs today;
         the real file from ml/isolation_forest.py is used as-is once it exists)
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

XGB_WEIGHT = 0.7
ISO_WEIGHT = 0.3


def _load_isolation_scores():
    if not os.path.exists(ISO_PATH):
        print("  WARNING: ml/artifacts/isolation_scores.csv not found - "
              "generating a seeded MOCK; replace with real ml/isolation_forest.py "
              "output before quoting final numbers")
        from ml import _mock_isolation_scores

        _mock_isolation_scores.generate(PRED_PATH, ISO_PATH)
    iso = pd.read_csv(ISO_PATH)
    if not {"wallet_id", "isolation_score"}.issubset(iso.columns):
        raise ValueError(
            f"{ISO_PATH} must have columns wallet_id, isolation_score; "
            f"got {list(iso.columns)}"
        )
    return iso[["wallet_id", "isolation_score"]]


def _minmax(series):
    lo, hi = series.min(), series.max()
    if hi - lo == 0:
        print("  WARNING: isolation_score is constant - isolation_score_norm "
              "set to 0.5 for every row")
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


def main():
    if not os.path.exists(PRED_PATH):
        raise SystemExit(
            f"  ERROR: {PRED_PATH} not found - run `python ml/xgboost_model.py` first"
        )

    print("--- loading inputs ---")
    xgb = pd.read_csv(PRED_PATH)
    iso = _load_isolation_scores()
    print(f"  xgb_predictions: {len(xgb)} rows  |  isolation_scores: {len(iso)} rows")

    merged = xgb.merge(iso, on="wallet_id", how="left")
    missing = int(merged["isolation_score"].isna().sum())
    if missing:
        med = merged["isolation_score"].median()
        print(f"  WARNING: {missing} wallet(s) have no isolation_score - "
              f"filling with median ({med:.4f})")
        merged["isolation_score"] = merged["isolation_score"].fillna(med)

    print("--- fusing ---")
    merged["isolation_score_norm"] = _minmax(merged["isolation_score"])
    merged["final_score"] = (
        XGB_WEIGHT * merged["xgb_score"]
        + ISO_WEIGHT * merged["isolation_score_norm"]
    )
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
