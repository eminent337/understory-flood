"""Unit tests for post-hoc temperature and prior-shift calibration."""

import numpy as np

from understory_flood.calibration import (
    apply_temperature,
    fit_apply_platt_shift,
    fit_temperature,
)


def test_temperature_scaling_preserves_ranking():
    p = np.array([0.05, 0.25, 0.60, 0.90, 0.98])
    y = np.array([0, 0, 1, 1, 1])
    t = fit_temperature(p, y)
    p_cal = apply_temperature(p, t)
    assert t > 0
    assert np.all(np.diff(p_cal) >= 0)
    assert p_cal[-1] > p_cal[0]


def test_prior_shift_moves_mean_toward_target_prior():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    p_adj = fit_apply_platt_shift(p, target_prior=0.70)
    assert float(np.mean(p_adj)) > float(np.mean(p))
    assert np.all(np.diff(p_adj) > 0)
