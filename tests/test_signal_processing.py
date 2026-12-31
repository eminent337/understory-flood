"""Unit tests for SAR speckle filtering and Sentinel-2 SCL masking."""

import numpy as np

from understory_flood.signal_processing import apply_s2_scl_mask, lee_speckle_filter


def test_lee_speckle_filter_reduces_variance_and_preserves_nan():
    rng = np.random.default_rng(7)
    clean = np.full((60, 60), 0.15, dtype=np.float32)
    noisy = clean * rng.gamma(shape=4.4, scale=1.0 / 4.4, size=clean.shape).astype(np.float32)
    noisy[:5, :5] = np.nan

    filt = lee_speckle_filter(noisy, size=5, enl=4.4)
    assert np.isnan(filt[:5, :5]).all()
    assert np.nanstd(filt[10:50, 10:50]) < np.nanstd(noisy[10:50, 10:50]) * 0.6
    assert abs(float(np.nanmean(filt)) - 0.15) < 0.02


def test_s2_scl_mask_drops_clouds_and_shadows():
    band = np.ones((4, 4), dtype=np.float32)
    scl = np.array([
        [4, 5, 6, 7],   # all valid
        [3, 8, 9, 10],  # shadow, cloud med/high, cirrus -> masked
        [0, 1, 2, 11],  # nodata, defective, dark, snow -> masked
        [4, 6, 9, 4],   # mixed
    ], dtype=np.float32)
    masked = apply_s2_scl_mask(band, scl)
    assert np.isfinite(masked[0]).all()
    assert np.isnan(masked[1]).all()
    assert np.isnan(masked[2]).all()
    assert np.isnan(masked[3, 2]) and np.isfinite(masked[3, 0])
