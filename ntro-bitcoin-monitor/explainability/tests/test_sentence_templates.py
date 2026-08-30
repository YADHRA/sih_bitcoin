"""Sentence generation must reflect the actual SHAP output + real feature
values passed in - no hallucinated/generic filler when real signal exists."""

import pandas as pd

from explainability import sentence_templates as st


def _row(**overrides):
    base = {
        "avg_amount": 0.0,
        "amount_variance": 0.0,
        "avg_time_delta": 0.0,
        "velocity_score": 0.0,
        "in_degree": 0,
        "out_degree": 0,
        "cluster_size": 1,
        "dist_to_flagged_node": -1,
        "is_tor": False,
        "is_vpn_hosting": False,
    }
    base.update(overrides)
    return pd.Series(base)


def test_sentence_contains_real_values_not_generic_filler():
    row = _row(in_degree=9, velocity_score=0.96, is_tor=True)
    shap_top = [
        {"feature": "velocity_score", "impact": 0.31},
        {"feature": "is_tor", "impact": 0.24},
        {"feature": "in_degree", "impact": 0.10},
    ]

    sentence = st.generate_explanation(shap_top, row)

    assert "96%" in sentence
    assert "Tor" in sentence
    assert "9 distinct wallet" in sentence
    assert sentence.endswith(".")


def test_negative_impact_features_excluded_from_sentence():
    row = _row(in_degree=9, is_tor=False, out_degree=50)
    shap_top = [
        {"feature": "out_degree", "impact": -0.5},  # pushed toward "normal" - excluded
        {"feature": "in_degree", "impact": 0.2},
    ]

    sentence = st.generate_explanation(shap_top, row)

    assert "50" not in sentence
    assert "9 distinct wallet" in sentence


def test_zero_valued_feature_not_forced_into_sentence():
    """is_tor has positive SHAP impact in this (contrived) case but the row's
    actual value is False - the builder must skip it rather than claim Tor
    usage that didn't happen."""
    row = _row(is_tor=False, in_degree=4)
    shap_top = [
        {"feature": "is_tor", "impact": 0.15},
        {"feature": "in_degree", "impact": 0.05},
    ]

    sentence = st.generate_explanation(shap_top, row)

    assert "Tor" not in sentence
    assert "4 distinct wallet" in sentence


def test_fallback_when_no_positive_clauses_survive():
    row = _row()
    shap_top = [{"feature": "out_degree", "impact": -0.9}]

    sentence = st.generate_explanation(shap_top, row)

    assert sentence  # never empty
    assert sentence.endswith(".")


def test_top_reason_uses_short_phrase():
    shap_top = [{"feature": "is_tor", "impact": 0.24}]
    assert st.top_reason(shap_top) == "Tor-associated network activity"


def test_top_reason_empty_falls_back():
    assert st.top_reason([]) == st.FALLBACK_PHRASE
