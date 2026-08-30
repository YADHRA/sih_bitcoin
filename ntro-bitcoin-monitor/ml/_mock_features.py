"""
TEMPORARY scaffold (Person B/C) - stand-in for Person 4's graph feature table.

Synthesizes data/processed/features.parquet and
data/processed/adversarial/features.parquet from the REAL wallet_ids and REAL
labels already in the ground-truth parquets, so the ml/ pipeline runs
end-to-end before graph/graph_features.py is delivered.

Values are drawn from label-conditioned distributions (criminal shifted vs
normal) over the agreed FEATURE_COLS. The adversarial set gets a deliberately
compressed criminal/normal gap plus extra noise, mirroring the evasion design
in docs/DATASET_DESIGN_SPEC.md 5.5 - so the pipeline shows the expected story
(strong on the regular test split, a real but not catastrophic drop on the
adversarial set) even before real features land.

DELETE this file and regenerate the parquets from graph/graph_features.py once
Person 4 delivers - nothing downstream changes if the column names stay the
same.

Outputs: data/processed/features.parquet              (1542 rows)
         data/processed/adversarial/features.parquet   (311 rows)
Run    : python ml/_mock_features.py
"""

import os

import numpy as np
import pandas as pd

from features import (
    ADV_FEATURES_PATH,
    ADV_GROUND_TRUTH_PATH,
    FEATURES_PATH,
    FEATURE_COLS,
    GROUND_TRUTH_PATH,
    REPO,
)

SEED = 42

# Per feature: (normal_mean, criminal_mean, noise_sd). Gaps are moderate
# (d-prime ~ 1) so the regular test split is strong but NOT a perfect 1.0 -
# there is genuine class overlap.
SPEC = {
    "avg_amount":           (0.50, 0.78, 0.30),
    "amount_variance":      (0.04, 0.13, 0.08),
    "avg_time_delta":       (20.0, 9.0, 12.0),   # criminals forward faster
    "velocity_score":       (0.35, 0.62, 0.22),
    "in_degree":            (4.0, 9.0, 5.0),
    "out_degree":           (4.0, 11.0, 6.0),
    "cluster_size":         (3.0, 13.0, 9.0),
    "dist_to_flagged_node": (5.0, 2.3, 2.8),     # criminals sit near flagged nodes
}
INT_FEATURES = {"in_degree", "out_degree", "cluster_size"}

# Adversarial evasion: criminal means keep only ADV_KEEP of their separation
# from normal, and every feature is noisier.
ADV_KEEP = 0.5
ADV_NOISE = 1.35


def _build(gt_path, adversarial, rng):
    gt = pd.read_parquet(gt_path)[["wallet_id", "label"]]
    is_crim = (gt["label"] == "criminal").to_numpy()
    cols = {"wallet_id": gt["wallet_id"].to_numpy()}

    for feat, (mu_n, mu_c, sd) in SPEC.items():
        if adversarial:
            mu_c = mu_n + ADV_KEEP * (mu_c - mu_n)
            sd = sd * ADV_NOISE
        mean = np.where(is_crim, mu_c, mu_n)
        vals = rng.normal(mean, sd)
        if feat in INT_FEATURES:
            vals = np.clip(np.round(vals), 0, None)
        else:
            vals = np.clip(vals, 0.0, None)
        cols[feat] = vals

    df = pd.DataFrame(cols)[["wallet_id"] + FEATURE_COLS]
    return df


def main():
    rng = np.random.default_rng(SEED)

    for gt_path, out_path, adversarial in (
        (GROUND_TRUTH_PATH, FEATURES_PATH, False),
        (ADV_GROUND_TRUTH_PATH, ADV_FEATURES_PATH, True),
    ):
        df = _build(gt_path, adversarial, rng)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_parquet(out_path, index=False)
        tag = "adversarial" if adversarial else "main      "
        print(f"  {tag}: wrote {df.shape} -> {os.path.relpath(out_path, REPO)}")

    print("\nDONE. next: python ml/xgboost_model.py")


if __name__ == "__main__":
    main()
