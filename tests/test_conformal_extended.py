"""Unit tests for weighted conformal quantiles and Expected Calibration Error."""

import numpy as np

from understory_flood.conformal import (
    expected_calibration_error,
    weighted_conformal_threshold,
)


def test_weighted_conformal_shifts_quantile_toward_upweighted_tail():
    probs = np.array([0.95, 0.92, 0.90, 0.60, 0.55])
    y = np.ones(5, dtype=int)
    w_uniform = np.ones(5)
    w_hard = np.array([0.1, 0.1, 0.1, 5.0, 5.0])
    q_u = weighted_conformal_threshold(probs, y, w_uniform, alpha=0.20)
    q_h = weighted_conformal_threshold(probs, y, w_hard, alpha=0.20)
    assert q_h > q_u


def test_ece_zero_for_calibrated_predictions():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(p, y) == 0.0
    assert expected_calibration_error(1.0 - p, y) == 1.0
