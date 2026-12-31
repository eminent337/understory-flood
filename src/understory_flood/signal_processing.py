"""Radar speckle filtering and optical cloud/shadow masking utilities."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def lee_speckle_filter(img: np.ndarray, size: int = 5, enl: float = 4.4) -> np.ndarray:
    """Apply an adaptive Lee speckle filter in linear backscatter domain.

    Parameters
    ----------
    img : np.ndarray
        2D linear radar backscatter array (NaN for nodata).
    size : int
        Square filter window size (odd integer, default 5).
    enl : float
        Equivalent Number of Looks (Sentinel-1 IW GRDH ~ 4.4).
    """
    arr = np.asarray(img, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0)
    if not valid.any():
        return arr.copy()

    w = valid.astype(np.float32)
    x = np.where(valid, arr, 0.0)
    w_mean = uniform_filter(w, size=size, mode="nearest")
    safe_w = np.maximum(w_mean, 1e-6)
    mean = uniform_filter(x, size=size, mode="nearest") / safe_w
    mean_sq = uniform_filter(x * x, size=size, mode="nearest") / safe_w
    var = np.maximum(mean_sq - mean * mean, 0.0)

    # Noise variance factor for multiplicative speckle with ENL looks
    cu_sq = 1.0 / max(enl, 1.0)
    ci_sq = var / np.maximum(mean * mean, 1e-12)
    weight = np.clip((ci_sq - cu_sq) / np.maximum(ci_sq * (1.0 + cu_sq), 1e-12), 0.0, 1.0)
    filtered = mean + weight * (x - mean)
    return np.where(valid, np.maximum(filtered, 1e-6), np.nan).astype(np.float32)


# Sentinel-2 L2A Scene Classification Layer (SCL) valid clear-sky classes:
# 4=vegetation, 5=bare_soils, 6=water, 7=unclassified, 11=snow_ice
S2_VALID_SCL = (4, 5, 6, 7)


def apply_s2_scl_mask(band: np.ndarray, scl: np.ndarray) -> np.ndarray:
    """Mask clouds, cloud shadows, cirrus, and saturated pixels using Sentinel-2 SCL."""
    out = np.asarray(band, dtype=np.float32).copy()
    keep = np.isin(np.round(np.nan_to_num(scl, nan=-1)).astype(int), S2_VALID_SCL)
    out[~keep] = np.nan
    return out
