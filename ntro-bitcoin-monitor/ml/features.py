"""
Shared feature-matrix assembly for the ML stage (Person B + C).

Single place that loads Person 4's graph feature table
(data/processed/features.parquet) plus the hidden ground-truth labels, merges
them on wallet_id, and hands (X, y, wallet_ids, pattern_type) to
xgboost_model.py and evaluate.py so the merge/split logic lives in ONE module.

The non-adversarial set is stratified-split into train / regular-test. The
adversarial set lives in its own folder (data/processed/adversarial/), shares
zero wallet_ids with the main set, is never split and never used for training
- it is only ever scored and evaluated.

This module also hosts compute_tx_stats() (per-wallet transaction statistics),
which graph/build_features.py imports while assembling features.parquet.

Inputs : data/processed/features.parquet
         data/processed/ground_truth_DO_NOT_USE_AS_FEATURE.parquet
         data/processed/adversarial/features.parquet
         data/processed/adversarial/ground_truth_DO_NOT_USE_AS_FEATURE.parquet
Run    : imported as a module. `python ml/features.py` runs a standalone
         self-check of compute_tx_stats against the real transactions.
"""

import collections
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)

# Person 4 -> Person 5 handoff, produced by graph/build_features.py. Swap in a
# refreshed table any time - nothing here changes if the column names below
# stay the same.
FEATURES_PATH = os.path.join(REPO, "data", "processed", "features.parquet")
GROUND_TRUTH_PATH = os.path.join(
    REPO, "data", "processed", "ground_truth_DO_NOT_USE_AS_FEATURE.parquet"
)
ADV_FEATURES_PATH = os.path.join(
    REPO, "data", "processed", "adversarial", "features.parquet"
)
ADV_GROUND_TRUTH_PATH = os.path.join(
    REPO, "data", "processed", "adversarial", "ground_truth_DO_NOT_USE_AS_FEATURE.parquet"
)

# The agreed feature contract. Update here (one line) when the feature set
# changes - do NOT hardcode this list anywhere else.
FEATURE_COLS = [
    "avg_amount",
    "amount_variance",
    "avg_time_delta",
    "velocity_score",
    "in_degree",
    "out_degree",
    "cluster_size",
    "is_tor",
    "is_vpn_hosting",
]
# dist_to_flagged_node is deliberately EXCLUDED from both models, not just
# IsolationForest: graph/graph_features.py computes it from a fixed seed
# sample of wallet_ids drawn directly from ground_truth's criminal label
# column, then graph-distance to those seeds. Training XGBoost on it let a
# label-derived feature leak into a supervised feature set, which is most of
# why regular_test precision/recall were sitting at ~99.5-100% - a number
# that doesn't survive judge scrutiny even though it isn't circular in the
# stricter "depends on the model's own output" sense. Excluded here so both
# models see the same, genuinely label-free feature set; it stays in
# features.parquet/Contract C for now in case a future presentation wants to
# reintroduce it explicitly as a "known-bad-wallet proximity" signal with
# that caveat stated up front.
#
# TODO: features.parquet also carries cluster_id and country / asn. cluster_id
# is an entity identifier, not a feature. country / asn are categorical and not
# encoded yet - add them to FEATURE_COLS once one-hot / target encoding is in
# place.

# Never use label / pattern_type / cluster_id / reason / confidence as features.
# label is the training target; pattern_type is for reporting breakdowns only.
LABEL_MAP = {"normal": 0, "criminal": 1}

RANDOM_STATE = 42
TEST_SIZE = 0.25

# X: feature matrix (FEATURE_COLS only), y: 0/1 target, wallet_ids: Series,
# pattern_type: Series (laundering typology, "none" for normal wallets).
Dataset = collections.namedtuple("Dataset", "X y wallet_ids pattern_type")


def compute_tx_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per-wallet transaction-stat features: avg_amount, amount_variance,
    avg_time_delta, velocity_score. Aggregated across ALL of a wallet's
    appearances (sender + receiver, explicitly both).

    velocity_score -- pinned definition (this was left open in the spec, so
    this exact definition was flagged back and confirmed): for each of a
    wallet's receive events at time t, sum its outgoing amounts within 1 hour
    after t, divide by the amount received in that event, average across all
    receive events, cap at 1.0 (a wallet forwarding more than it received in
    the window is capped rather than left unbounded -- it's still "fully
    passed through", not "extra suspicious" by this metric). Wallets that
    never receive get 0.
    """
    out_df = df[["from_wallet", "amount", "timestamp"]].rename(
        columns={"from_wallet": "wallet_id"}
    )
    in_df = df[["to_wallet", "amount", "timestamp"]].rename(
        columns={"to_wallet": "wallet_id"}
    )
    combined = pd.concat([out_df, in_df], ignore_index=True)

    universe = pd.Index(sorted(set(df["from_wallet"]) | set(df["to_wallet"])), name="wallet_id")

    avg_amount = combined.groupby("wallet_id")["amount"].mean().reindex(universe)
    amount_variance = combined.groupby("wallet_id")["amount"].var().reindex(universe).fillna(0)

    def _mean_consecutive_gap_seconds(ts):
        ts_sorted = np.sort(ts.values)
        if len(ts_sorted) < 2:
            return 0.0
        diffs = np.diff(ts_sorted) / np.timedelta64(1, "s")
        return float(diffs.mean())

    avg_time_delta = (
        combined.groupby("wallet_id")["timestamp"]
        .apply(_mean_consecutive_gap_seconds)
        .reindex(universe)
        .fillna(0.0)
    )

    out_groups = {}
    for wid, g in out_df.groupby("wallet_id"):
        ts = g["timestamp"].values
        amt = g["amount"].values
        order = np.argsort(ts)
        out_groups[wid] = (ts[order], amt[order])

    velocity = {}
    for wid, g in in_df.groupby("wallet_id"):
        ts_out, amt_out = out_groups.get(
            wid, (np.array([], dtype="datetime64[ns]"), np.array([]))
        )
        ratios = []
        for t, r_amt in zip(g["timestamp"].values, g["amount"].values):
            window_end = t + np.timedelta64(1, "h")
            mask = (ts_out > t) & (ts_out <= window_end)
            outgoing_sum = amt_out[mask].sum()
            ratio = outgoing_sum / r_amt if r_amt != 0 else 0.0
            ratios.append(min(ratio, 1.0))
        velocity[wid] = float(np.mean(ratios)) if ratios else 0.0

    velocity_score = pd.Series(velocity, name="velocity_score").reindex(universe).fillna(0.0)

    return pd.DataFrame(
        {
            "avg_amount": avg_amount,
            "amount_variance": amount_variance,
            "avg_time_delta": avg_time_delta,
            "velocity_score": velocity_score,
        }
    )


def _load_merged(features_path, gt_path):
    """Load + inner-merge one (features, ground_truth) pair on wallet_id.

    Returns the merged DataFrame with an added integer `y` column. Prints loud
    warnings (does not silently guess) if the schema or join looks off.
    """
    for path, kind in ((features_path, "features"), (gt_path, "ground truth")):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{kind} parquet not found: {path}\n"
                "  build it with graph/build_features.py (pass the matching data "
                "root for the adversarial set) before running the ML stage."
            )

    feats = pd.read_parquet(features_path)
    gt = pd.read_parquet(gt_path)

    if "wallet_id" not in feats.columns:
        raise ValueError(f"{features_path} has no 'wallet_id' column")
    if "wallet_id" not in gt.columns:
        raise ValueError(f"{gt_path} has no 'wallet_id' column")

    missing = [c for c in FEATURE_COLS if c not in feats.columns]
    if missing:
        print(
            "  WARNING: features.parquet is missing FEATURE_COLS columns: "
            f"{missing}"
        )
        print(f"  WARNING: got columns {list(feats.columns)}")
        raise ValueError(
            f"{features_path} does not satisfy the feature contract "
            f"(missing {missing})"
        )
    extra = [c for c in feats.columns if c not in FEATURE_COLS + ["wallet_id"]]
    if extra:
        print(
            "  WARNING: features.parquet has columns beyond the contract, "
            f"ignoring: {extra}"
        )

    if "label" not in gt.columns:
        raise ValueError(f"{gt_path} has no 'label' column")
    bad_labels = sorted(set(gt["label"]) - set(LABEL_MAP))
    if bad_labels:
        print(
            f"  WARNING: ground truth has unexpected label values {bad_labels} "
            f"(known: {list(LABEL_MAP)}) - those rows will get y=NaN"
        )

    keep_gt = ["wallet_id", "label"]
    if "pattern_type" in gt.columns:
        keep_gt.append("pattern_type")
    else:
        print("  WARNING: ground truth has no 'pattern_type' column - "
              "per-typology reporting will be unavailable")

    merged = feats[["wallet_id"] + FEATURE_COLS].merge(
        gt[keep_gt], on="wallet_id", how="inner"
    )

    dropped = len(gt) - len(merged)
    if dropped > 0:
        print(
            f"  WARNING: {dropped} of {len(gt)} ground-truth wallets have no "
            "features row (dropped by inner join)"
        )
    if len(merged) == 0:
        raise ValueError(
            f"no wallet_id overlap between {features_path} and {gt_path}"
        )

    nan_feat = merged[FEATURE_COLS].isna().sum()
    if nan_feat.any():
        print("  WARNING: NaN values present in feature columns:")
        for col, n in nan_feat[nan_feat > 0].items():
            print(f"    {col}: {int(n)}")

    if "pattern_type" not in merged.columns:
        merged["pattern_type"] = "unknown"
    merged["pattern_type"] = merged["pattern_type"].fillna("none")
    merged["y"] = merged["label"].map(LABEL_MAP)

    return merged


def prepare_X(df: pd.DataFrame) -> pd.DataFrame:
    """FEATURE_COLS-only frame with bool cast to int8 (XGBoost / correlation
    math want numeric, not bool). Shared by the train/test split builder
    below AND the live API's full-universe inference path
    (backend/app/services/scoring.py), so both feed the model identically
    -shaped input."""
    X = df[FEATURE_COLS].reset_index(drop=True).copy()
    for col in X.select_dtypes(include="bool").columns:
        X[col] = X[col].astype("int8")
    return X


def _to_dataset(df):
    X = prepare_X(df)
    return Dataset(
        X=X,
        y=df["y"].reset_index(drop=True),
        wallet_ids=df["wallet_id"].reset_index(drop=True),
        pattern_type=df["pattern_type"].reset_index(drop=True),
    )


def load_regular():
    """Non-adversarial data, stratified 75/25 split on label.

    Returns (train: Dataset, test: Dataset).
    """
    df = _load_merged(FEATURES_PATH, GROUND_TRUTH_PATH)
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["y"],
    )
    print(
        f"  regular split: {len(train_df)} train / {len(test_df)} test "
        f"(criminal frac train={train_df['y'].mean():.3f} "
        f"test={test_df['y'].mean():.3f})"
    )
    return _to_dataset(train_df), _to_dataset(test_df)


def load_adversarial():
    """Adversarial set - loaded and merged the same way, never split.

    Returns a single Dataset covering every adversarial wallet.
    """
    df = _load_merged(ADV_FEATURES_PATH, ADV_GROUND_TRUTH_PATH)
    print(
        f"  adversarial set: {len(df)} wallets "
        f"(criminal frac={df['y'].mean():.3f})"
    )
    return _to_dataset(df)


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graph.build_features import ingest_transactions

    repo_root = Path(__file__).resolve().parent.parent
    df = ingest_transactions(repo_root)
    feat = compute_tx_stats(df)
    print(feat.describe())
    print(feat.isna().sum())

    gt = pd.read_parquet(repo_root / "data" / "processed" / "ground_truth_DO_NOT_USE_AS_FEATURE.parquet")
    passthrough = gt[gt["pattern_type"] == "rapid_passthrough"]["wallet_id"].head(5)
    for w in passthrough:
        if w in feat.index:
            print(f"rapid_passthrough wallet {w}: velocity_score={feat.loc[w, 'velocity_score']:.3f}")
