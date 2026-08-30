"""
Person C - evaluation & adversarial reporting.

For the regular held-out test split AND the fully separate adversarial set,
computes precision / recall / F1 / confusion matrix / ROC-AUC for BOTH the raw
XGBoost score and the fused final score, side by side. Also breaks recall down
by laundering typology (pattern_type) within the adversarial set - which
patterns the model still catches under evasion and which it loses.

Inputs : ml/artifacts/xgb_predictions.csv
         ml/artifacts/final_ranked_scores.csv
         ground-truth labels + pattern_type via ml/features.py
Outputs: ml/artifacts/eval_report.json  (full structured results)
         + a side-by-side console table
Run    : python -m ml.evaluate   (from the repo root)
"""

import datetime
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ml import features

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)
ARTIFACTS = os.path.join(BASE, "artifacts")
PRED_PATH = os.path.join(ARTIFACTS, "xgb_predictions.csv")
FUSED_PATH = os.path.join(ARTIFACTS, "final_ranked_scores.csv")
REPORT_PATH = os.path.join(ARTIFACTS, "eval_report.json")

# Exposed as a constant so the pitch deck can tune it without hunting a literal.
DECISION_THRESHOLD = 0.5

DATASETS = ["regular_test", "adversarial_test"]
# (column in the merged frame, short label for the console)
SCORES = [("xgb_score", "xgb"), ("final_score", "fused")]


def _fmt(v):
    return "n/a" if v is None else f"{v:.4f}"


def metrics_block(y_true, score, threshold):
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    y_pred = (score >= threshold).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else None
    except ValueError:
        auc = None

    return {
        "threshold": float(threshold),
        "n": int(y_true.size),
        "support_pos": int(y_true.sum()),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": None if auc is None else float(auc),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _labels_frame():
    """Ground truth aligned to exactly the wallets that were scored."""
    _, test = features.load_regular()
    adv = features.load_adversarial()

    def one(ds, tag):
        return pd.DataFrame(
            {
                "wallet_id": ds.wallet_ids.to_numpy(),
                "y": ds.y.to_numpy(),
                "pattern_type": ds.pattern_type.to_numpy(),
                "dataset": tag,
            }
        )

    return pd.concat(
        [one(test, "regular_test"), one(adv, "adversarial_test")],
        ignore_index=True,
    )


def _merged_frame():
    if not os.path.exists(PRED_PATH):
        raise SystemExit(f"  ERROR: {PRED_PATH} not found - run xgboost_model.py first")
    if not os.path.exists(FUSED_PATH):
        raise SystemExit(f"  ERROR: {FUSED_PATH} not found - run fuse_scores.py first")

    labels = _labels_frame()
    xgb = pd.read_csv(PRED_PATH)[["wallet_id", "dataset", "xgb_score"]]
    fused = pd.read_csv(FUSED_PATH)[["wallet_id", "dataset", "final_score"]]

    df = labels.merge(xgb, on=["wallet_id", "dataset"], how="left").merge(
        fused, on=["wallet_id", "dataset"], how="left"
    )

    for col in ("xgb_score", "final_score"):
        n_missing = int(df[col].isna().sum())
        if n_missing:
            print(f"  WARNING: {n_missing} labelled wallet(s) have no {col} - "
                  "excluded from that score's metrics")
    n_extra = len(xgb) - len(labels)
    if n_extra > 0:
        print(f"  WARNING: {n_extra} scored wallet(s) have no ground-truth label")

    return df


def _recall_by_pattern(adv_df, col, threshold):
    """Recall on adversarial criminals, grouped by pattern_type."""
    s = adv_df.dropna(subset=[col])
    crim = s[s["y"] == 1]
    out = {}
    for pat, g in crim.groupby("pattern_type"):
        hit = int((g[col] >= threshold).sum())
        out[pat] = {"recall": hit / len(g), "support": len(g)}
    hit = int((crim[col] >= threshold).sum())
    out["overall"] = {
        "recall": (hit / len(crim)) if len(crim) else None,
        "support": len(crim),
    }
    return out


def _print_table(report):
    cells = [
        report["regular_test"]["xgb_score"],
        report["regular_test"]["final_score"],
        report["adversarial_test"]["xgb_score"],
        report["adversarial_test"]["final_score"],
    ]
    head = ["regular/xgb", "regular/fused", "adv/xgb", "adv/fused"]

    def row(label, vals):
        return f"{label:<12}" + "".join(f"{v:>15}" for v in vals)

    print(f"\n  threshold = {DECISION_THRESHOLD}")
    print("  " + row("", head))
    print("  " + "-" * (12 + 15 * 4))
    for m in ("precision", "recall", "f1", "roc_auc"):
        print("  " + row(m, [_fmt(c[m]) for c in cells]))
    for k in ("tp", "fp", "fn", "tn"):
        print("  " + row(k, [str(c["confusion_matrix"][k]) for c in cells]))
    print("  " + row("n", [str(c["n"]) for c in cells]))


def _print_pattern_table(by_pat):
    x, f = by_pat["xgb_score"], by_pat["final_score"]
    pats = sorted(set(x) - {"overall"}) + ["overall"]
    print(f"\n  adversarial recall by pattern_type (criminals only, "
          f"threshold {DECISION_THRESHOLD}):")
    print(f"  {'pattern_type':<20}{'support':>9}{'recall/xgb':>13}{'recall/fused':>14}")
    print("  " + "-" * 56)
    for p in pats:
        sup = x.get(p, f.get(p, {})).get("support", 0)
        rx = _fmt(x[p]["recall"]) if p in x else "n/a"
        rf = _fmt(f[p]["recall"]) if p in f else "n/a"
        print(f"  {p:<20}{sup:>9}{rx:>13}{rf:>14}")


def main():
    print("--- loading scores + labels ---")
    df = _merged_frame()

    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "decision_threshold": DECISION_THRESHOLD,
    }

    for dstag in DATASETS:
        sub = df[df["dataset"] == dstag]
        report[dstag] = {}
        for col, _short in SCORES:
            s = sub.dropna(subset=[col])
            if len(s) == 0:
                report[dstag][col] = {"error": "no scored rows"}
                continue
            report[dstag][col] = metrics_block(s["y"], s[col], DECISION_THRESHOLD)

    adv_df = df[df["dataset"] == "adversarial_test"]
    report["adversarial_recall_by_pattern_type"] = {
        col: _recall_by_pattern(adv_df, col, DECISION_THRESHOLD)
        for col, _short in SCORES
    }

    os.makedirs(ARTIFACTS, exist_ok=True)
    with open(REPORT_PATH, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"  saved -> {os.path.relpath(REPORT_PATH, REPO)}")

    _print_table(report)
    _print_pattern_table(report["adversarial_recall_by_pattern_type"])
    print("\nDONE.")


if __name__ == "__main__":
    main()
