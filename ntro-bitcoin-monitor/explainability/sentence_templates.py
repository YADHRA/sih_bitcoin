"""
Converts top SHAP features + the entity's real feature-row values into a
plain-English evidence sentence, e.g.:
"Received funds from 9 wallets, forwarded 91% of incoming funds onward
within an hour, and used Tor-associated network infrastructure."

Only features that (a) are in the SHAP top-N for this entity and (b) have a
positive impact (pushed the score toward "criminal") get a clause - a
feature with near-zero or negative SHAP impact is not forced into the
sentence just because it happened to be in the row.
"""

from __future__ import annotations

import pandas as pd

# Each builder takes the raw feature row (a pd.Series, real values - not the
# SHAP value) and returns a clause string, or None if the value doesn't
# support a meaningful "this is suspicious" phrase (defensive: covers the
# edge case where SHAP flags a feature as high-impact but its concrete value
# doesn't actually tell the suspicious story, e.g. is_tor's impact is
# positive but the value is somehow False).


def _in_degree(row: pd.Series) -> str | None:
    n = int(row["in_degree"])
    if n <= 0:
        return None
    return f"received funds from {n} distinct wallet{'s' if n != 1 else ''}"


def _out_degree(row: pd.Series) -> str | None:
    n = int(row["out_degree"])
    if n <= 0:
        return None
    return f"forwarded funds to {n} distinct wallet{'s' if n != 1 else ''}"


def _velocity_score(row: pd.Series) -> str | None:
    v = float(row["velocity_score"])
    if v <= 0:
        return None
    return f"forwarded {v * 100:.0f}% of incoming funds onward within an hour of receipt"


def _is_tor(row: pd.Series) -> str | None:
    if not bool(row["is_tor"]):
        return None
    return "used Tor-associated network infrastructure"


def _is_vpn_hosting(row: pd.Series) -> str | None:
    if not bool(row["is_vpn_hosting"]):
        return None
    return "operated via VPN/hosting-provider IP ranges"


def _dist_to_flagged_node(row: pd.Series) -> str | None:
    d = int(row["dist_to_flagged_node"])
    if d < 0:
        return None
    if d == 0:
        return "is itself a previously flagged wallet"
    return f"is only {d} hop{'s' if d != 1 else ''} from a previously flagged wallet"


def _cluster_size(row: pd.Series) -> str | None:
    n = int(row["cluster_size"])
    if n <= 1:
        return None
    return f"is part of a {n}-wallet cluster"


def _avg_amount(row: pd.Series) -> str | None:
    return f"moved an average of {float(row['avg_amount']):.3f} BTC per transaction"


def _amount_variance(row: pd.Series) -> str | None:
    var = float(row["amount_variance"])
    if var <= 0:
        return None
    return f"showed highly variable transaction amounts (variance {var:.2f})"


def _avg_time_delta(row: pd.Series) -> str | None:
    secs = float(row["avg_time_delta"])
    if secs <= 0:
        return None
    if secs < 60:
        return f"transacted only {secs:.0f} seconds apart on average"
    return f"transacted every {secs / 60:.1f} minutes on average"


CLAUSE_BUILDERS = {
    "in_degree": _in_degree,
    "out_degree": _out_degree,
    "velocity_score": _velocity_score,
    "is_tor": _is_tor,
    "is_vpn_hosting": _is_vpn_hosting,
    "dist_to_flagged_node": _dist_to_flagged_node,
    "cluster_size": _cluster_size,
    "avg_amount": _avg_amount,
    "amount_variance": _amount_variance,
    "avg_time_delta": _avg_time_delta,
}

# Short human phrase per feature, for /alerts' top_reason (single highest
# -impact feature, not the full sentence).
SHORT_PHRASES = {
    "in_degree": "High fan-in from many wallets",
    "out_degree": "High fan-out to many wallets",
    "velocity_score": "Fast pass-through of received funds",
    "is_tor": "Tor-associated network activity",
    "is_vpn_hosting": "VPN/hosting-provider IP usage",
    "dist_to_flagged_node": "Close graph proximity to a flagged wallet",
    "cluster_size": "Large connected wallet cluster",
    "avg_amount": "Atypical transaction amounts",
    "amount_variance": "Highly variable transaction amounts",
    "avg_time_delta": "Unusually rapid transaction timing",
}

FALLBACK_PHRASE = "Elevated anomaly score relative to typical wallet behavior"


def generate_explanation(
    shap_top_features: list[dict],
    feature_row: pd.Series,
    max_clauses: int = 3,
) -> str:
    """shap_top_features: output of explainability.shap_explain.top_shap_features
    (already sorted by |impact| descending). feature_row: the entity's real
    feature values (a pd.Series indexed by ml.features.FEATURE_COLS)."""
    clauses = []
    for entry in shap_top_features:
        if entry["impact"] <= 0:
            continue
        builder = CLAUSE_BUILDERS.get(entry["feature"])
        if builder is None:
            continue
        clause = builder(feature_row)
        if clause is not None:
            clauses.append(clause)
        if len(clauses) >= max_clauses:
            break

    if not clauses:
        top_feature = shap_top_features[0]["feature"] if shap_top_features else None
        phrase = SHORT_PHRASES.get(top_feature, FALLBACK_PHRASE)
        return f"{phrase}."

    if len(clauses) == 1:
        body = clauses[0]
    elif len(clauses) == 2:
        body = f"{clauses[0]} and {clauses[1]}"
    else:
        body = f"{', '.join(clauses[:-1])}, and {clauses[-1]}"

    return body[0].upper() + body[1:] + "."


def top_reason(shap_top_features: list[dict]) -> str:
    """Short phrase for /alerts' top_reason field - the single
    highest-impact feature, translated, not the full explanation sentence."""
    if not shap_top_features:
        return FALLBACK_PHRASE
    top_feature = shap_top_features[0]["feature"]
    return SHORT_PHRASES.get(top_feature, FALLBACK_PHRASE)
