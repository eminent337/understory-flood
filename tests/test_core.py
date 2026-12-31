"""Unit tests for understory-flood terrain physics, feature hygiene, and conformal sets."""

import numpy as np

from understory_flood.conformal import (
    mondrian_thresholds,
    prediction_set_stats,
    split_conformal_threshold,
)
from understory_flood.features import (
    FEATURE_SETS,
    alos_dn_to_db,
    canopy_stratum_index,
    compute_terrain_indices,
    linear_to_db,
    normalized_diff,
)


def test_linear_and_alos_db_conversion():
    assert np.isclose(linear_to_db(np.array([0.1]))[0], -10.0)
    assert np.isnan(linear_to_db(np.array([0.0]))[0])
    # ALOS DN=10000 -> 10*log10(1e8) - 83 = 80 - 83 = -3 dB
    assert np.isclose(alos_dn_to_db(np.array([10000.0]))[0], -3.0)
    assert np.isnan(alos_dn_to_db(np.array([0.0]))[0])


def test_normalized_diff_bounds():
    a = np.array([1.0, 0.0, 5.0])
    b = np.array([0.0, 0.0, 5.0])
    nd = normalized_diff(a, b)
    assert np.isclose(nd[0], 1.0)
    assert np.isnan(nd[1])
    assert np.isclose(nd[2], 0.0)


def test_terrain_indices_shapes_and_monotonic_slope():
    x = np.linspace(0, 300, 30)
    dtm = np.tile(x, (30, 1)).astype(np.float32)
    out = compute_terrain_indices(dtm, pixel_size_m=30.0)
    assert set(out.keys()) == {
        "dtm_rel_local",
        "dtm_rel_basin",
        "dtm_rank_norm",
        "hand_proxy_m",
        "dtm_slope_deg",
        "dtm_curv",
        "twi_proxy",
    }
    for arr in out.values():
        assert arr.shape == dtm.shape
    assert np.nanmean(out["dtm_slope_deg"]) > 5.0


def test_canopy_stratum_index():
    hag = np.array([0.5, 4.0, 18.0, np.nan])
    idx = canopy_stratum_index(hag)
    assert list(idx) == [0, 1, 2, -1]


def test_feature_sets_subset_hierarchy():
    full = set(FEATURE_SETS["Full_Fusion"])
    for name, cols in FEATURE_SETS.items():
        assert len(cols) == len(set(cols)), f"Duplicate column in {name}"
        assert set(cols).issubset(full), f"{name} not subset of Full_Fusion"


def test_split_and_mondrian_conformal_coverage():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    probs = np.clip(0.8 * y + 0.1 + rng.normal(0, 0.12, size=500), 0.01, 0.99)
    q = split_conformal_threshold(probs[:250], y[:250], alpha=0.10)
    assert 0.0 <= q <= 1.0
    q0, q1 = mondrian_thresholds(probs[:250], y[:250], alpha=0.10)
    stats = prediction_set_stats(probs[250:], y[250:], q0, q1)
    assert stats["coverage_all"] >= 0.84
    assert stats["coverage_wet"] >= 0.80
    assert stats["coverage_dry"] >= 0.80
