"""
TEMPORARY scaffold (Person C).

Emits a seeded random ml/artifacts/isolation_scores.csv covering the same
wallet_ids as xgb_predictions.csv, so fuse_scores.py and evaluate.py can run
end-to-end before the teammate's ml/isolation_forest.py is delivered.

DELETE this file (and stop generating its output) once the real
ml/isolation_forest.py lands - fuse_scores.py will pick up the real
isolation_scores.csv with no code change.

Outputs: ml/artifacts/isolation_scores.csv  (wallet_id, isolation_score in 0..1)
Run    : python ml/_mock_isolation_scores.py
"""

import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(BASE, "artifacts")
PRED_PATH = os.path.join(ARTIFACTS, "xgb_predictions.csv")
ISO_PATH = os.path.join(ARTIFACTS, "isolation_scores.csv")


def generate(xgb_pred_path=PRED_PATH, out_path=ISO_PATH, seed=42):
    if not os.path.exists(xgb_pred_path):
        raise FileNotFoundError(
            f"{xgb_pred_path} not found - run `python ml/xgboost_model.py` first"
        )
    wallet_ids = pd.read_csv(xgb_pred_path)["wallet_id"].drop_duplicates()
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(
        {
            "wallet_id": wallet_ids.to_numpy(),
            "isolation_score": rng.random(len(wallet_ids)),
        }
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"  wrote MOCK isolation scores ({len(out)} rows) -> "
          f"{os.path.relpath(out_path, os.path.dirname(BASE))}")
    return out


if __name__ == "__main__":
    generate()
