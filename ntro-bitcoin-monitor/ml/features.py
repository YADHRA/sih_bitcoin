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

Inputs : data/processed/features.parquet
         data/processed/ground_truth_DO_NOT_USE_AS_FEATURE.parquet
         data/processed/adversarial/features.parquet
         data/processed/adversarial/ground_truth_DO_NOT_USE_AS_FEATURE.parquet
Run    : imported as a module (no __main__ entrypoint).
"""

import collections
import os

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)

# Person 4 -> Person 5 handoff. Swap in the real graph feature table the moment
# graph/graph_features.py delivers - nothing here changes if the column names
# below stay the same.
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

# The agreed feature contract. One-line change here when Person 4 adds real
# GeoIP/Tor-derived columns - do NOT hardcode this list anywhere else.
FEATURE_COLS = [
    "avg_amount",
    "amount_variance",
    "avg_time_delta",
    "velocity_score",
    "in_degree",
    "out_degree",
    "cluster_size",
    "dist_to_flagged_node",
]

# Never use label / pattern_type / cluster_id / reason / confidence as features.
# label is the training target; pattern_type is for reporting breakdowns only.
LABEL_MAP = {"normal": 0, "criminal": 1}

RANDOM_STATE = 42
TEST_SIZE = 0.25

# X: feature matrix (FEATURE_COLS only), y: 0/1 target, wallet_ids: Series,
# pattern_type: Series (laundering typology, "none" for normal wallets).
Dataset = collections.namedtuple("Dataset", "X y wallet_ids pattern_type")


def _load_merged(features_path, gt_path):
    """Load + inner-merge one (features, ground_truth) pair on wallet_id.

    Returns the merged DataFrame with an added integer `y` column. Prints loud
    warnings (does not silently guess) if the schema or join looks off.
    """
    for path, kind in ((features_path, "features"), (gt_path, "ground truth")):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{kind} parquet not found: {path}\n"
                "  provide Person 4's data/processed/features.parquet (or the "
                "agreed mock stand-in with the same columns) before running the "
                "ML stage."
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


def _to_dataset(df):
    return Dataset(
        X=df[FEATURE_COLS].reset_index(drop=True),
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
