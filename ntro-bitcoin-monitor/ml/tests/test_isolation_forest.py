"""Unit tests for ml/isolation_forest.py: fit/score on a small synthetic
feature set, NaN/inf handling, and the sign convention (this is the easiest
place to silently invert every ranking - see the module docstring)."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from ml import isolation_forest as ifmod


def _synthetic_normal_population(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "avg_amount": rng.normal(1.0, 0.2, n),
        "amount_variance": rng.normal(0.05, 0.01, n),
        "avg_time_delta": rng.normal(3600, 300, n),
        "velocity_score": rng.uniform(0.0, 0.2, n),
        "in_degree": rng.integers(1, 5, n),
        "out_degree": rng.integers(1, 5, n),
        "cluster_size": rng.integers(1, 3, n),
        "is_tor": np.zeros(n, dtype=int),
        "is_vpn_hosting": np.zeros(n, dtype=int),
    })[ifmod.IF_FEATURE_COLS]


def _fit_artifact(train_df):
    from sklearn.ensemble import IsolationForest

    imputer = SimpleImputer(strategy="median")
    X_clean = ifmod._clean(train_df, imputer, fit=True)
    model = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
    model.fit(X_clean)
    raw = ifmod._raw_anomaly_scores(model, X_clean)
    lo, hi = np.percentile(raw, [5, 95])
    return {
        "model": model,
        "imputer": imputer,
        "feature_cols": ifmod.IF_FEATURE_COLS,
        "score_lo": float(lo),
        "score_hi": float(hi),
    }


def test_fit_and_score_smoke():
    train_df = _synthetic_normal_population()
    artifact = _fit_artifact(train_df)
    scores = ifmod.score_dataframe(train_df, artifact)
    assert scores.shape == (len(train_df),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_nan_inf_do_not_propagate():
    train_df = _synthetic_normal_population()
    artifact = _fit_artifact(train_df)

    dirty = train_df.iloc[:5].copy()
    dirty.loc[dirty.index[0], "avg_amount"] = np.nan
    dirty.loc[dirty.index[1], "velocity_score"] = np.inf
    dirty.loc[dirty.index[2], "amount_variance"] = -np.inf

    scores = ifmod.score_dataframe(dirty, artifact)
    assert not np.isnan(scores).any()
    assert np.all(np.isfinite(scores))


def test_sign_convention_anomalous_row_scores_high():
    """An obviously anomalous wallet (huge amounts, huge velocity, big
    fan-in/out, far outside the training distribution) must land close to
    1.0 after normalization, not close to 0.0. This is the exact bug this
    prompt warned about: sklearn's raw score is higher=normal, so getting
    the negation wrong here would silently invert every ranking downstream."""
    train_df = _synthetic_normal_population()
    artifact = _fit_artifact(train_df)

    anomalous = pd.DataFrame([{
        "avg_amount": 500.0,
        "amount_variance": 400.0,
        "avg_time_delta": 1.0,
        "velocity_score": 1.0,
        "in_degree": 500,
        "out_degree": 500,
        "cluster_size": 200,
        "is_tor": 1,
        "is_vpn_hosting": 1,
    }])[ifmod.IF_FEATURE_COLS]

    normal = pd.DataFrame([{
        "avg_amount": 1.0,
        "amount_variance": 0.05,
        "avg_time_delta": 3600,
        "velocity_score": 0.1,
        "in_degree": 2,
        "out_degree": 2,
        "cluster_size": 1,
        "is_tor": 0,
        "is_vpn_hosting": 0,
    }])[ifmod.IF_FEATURE_COLS]

    anomalous_score = ifmod.score_dataframe(anomalous, artifact)[0]
    normal_score = ifmod.score_dataframe(normal, artifact)[0]

    assert anomalous_score > 0.9, f"expected anomalous row near 1.0, got {anomalous_score}"
    assert anomalous_score > normal_score


def test_dist_to_flagged_node_excluded():
    """Locked decision: IsolationForest must never see dist_to_flagged_node
    since it's derived from ground-truth labels upstream (seed-set bootstrap
    in graph/graph_features.py) - folding it in would break the
    'fully unsupervised' claim."""
    assert "dist_to_flagged_node" not in ifmod.IF_FEATURE_COLS
