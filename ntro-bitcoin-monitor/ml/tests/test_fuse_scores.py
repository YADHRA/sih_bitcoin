"""Fusion arithmetic: assert the exact expected output, not just 'it runs'."""

import pandas as pd

from ml import fuse_scores


def test_fuse_exact_arithmetic():
    xgb_score = pd.Series([1.0, 0.0, 0.5, 0.8])
    iso_norm = pd.Series([0.0, 1.0, 0.5, 0.2])

    fused = fuse_scores.fuse(xgb_score, iso_norm)

    expected = pd.Series([
        0.6 * 1.0 + 0.4 * 0.0,
        0.6 * 0.0 + 0.4 * 1.0,
        0.6 * 0.5 + 0.4 * 0.5,
        0.6 * 0.8 + 0.4 * 0.2,
    ])
    pd.testing.assert_series_equal(fused, expected, check_exact=False)


def test_fuse_weights_sum_to_one():
    assert fuse_scores.XGB_WEIGHT + fuse_scores.ISO_WEIGHT == 1.0


def test_fuse_locked_weights():
    assert fuse_scores.XGB_WEIGHT == 0.6
    assert fuse_scores.ISO_WEIGHT == 0.4
