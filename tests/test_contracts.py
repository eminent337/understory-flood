"""Unit tests for strict data-contract enforcement."""

import numpy as np

from understory_flood.data_contracts import REQUIRED_KEYS, validate_basin_npz


def _make_stack(path, dtm_valid=1.0, hag_max=30.0):
    rng = np.random.default_rng(0)
    shape = (20, 20)
    data = {}
    for k in REQUIRED_KEYS:
        if k == "dtm":
            a = rng.uniform(10, 50, size=shape).astype(np.float32)
            if dtm_valid < 1.0:
                a[:, : int(shape[1] * (1 - dtm_valid))] = np.nan
        elif k == "hag_m":
            a = rng.uniform(0, hag_max, size=shape).astype(np.float32)
        elif k.startswith("s1_"):
            a = rng.uniform(-22, 3, size=shape).astype(np.float32)
        elif k.startswith("alos_"):
            a = rng.uniform(-20, 2, size=shape).astype(np.float32)
        elif k.startswith("s2_"):
            a = rng.uniform(-0.8, 0.8, size=shape).astype(np.float32)
        else:
            a = rng.uniform(0, 90, size=shape).astype(np.float32)
        data[k] = a
    np.savez_compressed(path, **data)


def test_contract_passes_valid_stack(tmp_path):
    p = tmp_path / "good_30m.npz"
    _make_stack(p, dtm_valid=0.95, hag_max=35.0)
    rep = validate_basin_npz(p, "good")
    assert rep.passed, f"Unexpected violations: {rep.violations}"


def test_contract_fails_missing_lidar(tmp_path):
    p = tmp_path / "bad_lidar_30m.npz"
    _make_stack(p, dtm_valid=0.0)
    rep = validate_basin_npz(p, "bad_lidar")
    assert not rep.passed
    assert any("dtm valid frac" in v for v in rep.violations)


def test_contract_fails_impossible_canopy_height(tmp_path):
    p = tmp_path / "bad_hag_30m.npz"
    _make_stack(p, hag_max=120.0)
    rep = validate_basin_npz(p, "bad_hag")
    assert not rep.passed
    assert any("hag_m out of range" in v for v in rep.violations)
