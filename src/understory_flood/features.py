"""Feature engineering, terrain hydrology indices, and sensor-suite definitions."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter

FEATURE_SETS: dict[str, list[str]] = {
    "Optical_Only": ["s2_ndvi", "s2_ndwi", "s2_mndwi"],
    "C_Band_SAR": [
        "s1_vv_wet_db",
        "s1_vh_wet_db",
        "s1_vv_dry_db",
        "s1_vh_dry_db",
        "s1_dvv_db",
        "s1_dvh_db",
        "s1_vv_vh_wet_db",
    ],
    "DualFreq_SAR": [
        "s1_vv_wet_db",
        "s1_vh_wet_db",
        "s1_vv_dry_db",
        "s1_vh_dry_db",
        "s1_dvv_db",
        "s1_dvh_db",
        "s1_vv_vh_wet_db",
        "alos_hh_db",
        "alos_hv_db",
        "alos_hh_hv_db",
    ],
    "LiDAR_Terrain_Only": [
        "dtm_rel_local",
        "dtm_rel_basin",
        "dtm_slope_deg",
        "dtm_curv",
        "twi_proxy",
    ],
    "SAR_LiDAR_Fusion": [
        "s1_vv_wet_db",
        "s1_vh_wet_db",
        "s1_vv_dry_db",
        "s1_vh_dry_db",
        "s1_dvv_db",
        "s1_dvh_db",
        "s1_vv_vh_wet_db",
        "alos_hh_db",
        "alos_hv_db",
        "alos_hh_hv_db",
        "dtm_rel_local",
        "dtm_rel_basin",
        "dtm_slope_deg",
        "dtm_curv",
        "twi_proxy",
        "hag_m",
    ],
    "Full_Fusion": [
        "s2_ndvi",
        "s2_ndwi",
        "s2_mndwi",
        "s1_vv_wet_db",
        "s1_vh_wet_db",
        "s1_vv_dry_db",
        "s1_vh_dry_db",
        "s1_dvv_db",
        "s1_dvh_db",
        "s1_vv_vh_wet_db",
        "alos_hh_db",
        "alos_hv_db",
        "alos_hh_hv_db",
        "dtm_rel_local",
        "dtm_rel_basin",
        "dtm_slope_deg",
        "dtm_curv",
        "twi_proxy",
        "hag_m",
    ],
}

CANOPY_STRATA: list[tuple[str, float, float]] = [
    ("Open (0-2 m)", 0.0, 2.0),
    ("Low/Shrub (2-8 m)", 2.0, 8.0),
    ("Tall Forest (>=8 m)", 8.0, 100.0),
]


def compute_terrain_indices(dtm: np.ndarray, pixel_size_m: float = 30.0) -> dict[str, np.ndarray]:
    """Compute LiDAR bare-earth terrain indices relevant to sub-canopy inundation."""
    z = np.asarray(dtm, dtype=np.float32)
    valid = np.isfinite(z)
    fill_val = float(np.nanmedian(z)) if valid.any() else 0.0
    z_clean = np.where(valid, z, fill_val)

    # Smooth gently to suppress 3DEP tile-edge micro-noise
    z_s = gaussian_filter(z_clean, sigma=1.0)
    gy, gx = np.gradient(z_s, pixel_size_m)
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    slope_deg = np.degrees(slope_rad)

    # Laplacian curvature proxy (negative = concave depressions/swales)
    gyy = np.gradient(gy, pixel_size_m, axis=0)
    gxx = np.gradient(gx, pixel_size_m, axis=1)
    curv = gxx + gyy

    # Local height above nearest low drainage point (~750 m window)
    win = max(11, int(round(750.0 / pixel_size_m)))
    local_min = minimum_filter(z_s, size=win, mode="nearest")
    rel_local = z_s - local_min

    # Basin-scale relative height above 5th-percentile low datum
    p5 = float(np.nanpercentile(z_clean[valid], 5)) if valid.any() else 0.0
    rel_basin = z_s - p5

    # Local Topographic Wetness Index proxy (low slope + concave/low elevation -> wetter)
    tan_b = np.maximum(np.tan(slope_rad), 0.005)
    local_contrib = np.maximum(1.0 + np.clip(-curv * 500.0, 0.0, 20.0), 0.1)
    twi_proxy = np.log(local_contrib * pixel_size_m / tan_b)

    return {
        "dtm_rel_local": np.where(valid, rel_local, np.nan).astype(np.float32),
        "dtm_rel_basin": np.where(valid, rel_basin, np.nan).astype(np.float32),
        "dtm_slope_deg": np.where(valid, slope_deg, np.nan).astype(np.float32),
        "dtm_curv": np.where(valid, curv, np.nan).astype(np.float32),
        "twi_proxy": np.where(valid, twi_proxy, np.nan).astype(np.float32),
    }


def linear_to_db(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert linear radar backscatter to decibels safely."""
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    mask = np.isfinite(arr) & (arr > 0)
    out[mask] = 10.0 * np.log10(np.maximum(arr[mask], eps))
    return out


def alos_dn_to_db(dn: np.ndarray) -> np.ndarray:
    """Convert JAXA ALOS PALSAR mosaic DN to gamma0 dB: 10*log10(DN^2) - 83.0."""
    out = np.full(dn.shape, np.nan, dtype=np.float32)
    mask = np.isfinite(dn) & (dn > 0)
    out[mask] = 10.0 * np.log10(dn[mask].astype(np.float64) ** 2) - 83.0
    return out


def normalized_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute (a - b) / (a + b) safely, returning NaN where denominator is zero."""
    out = np.full(a.shape, np.nan, dtype=np.float32)
    denom = a + b
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(denom) > 1e-6)
    out[mask] = np.clip((a[mask] - b[mask]) / denom[mask], -1.5, 1.5)
    return out


def canopy_stratum_index(hag: np.ndarray) -> np.ndarray:
    """Assign integer stratum id: 0=Open (0-2m), 1=Low/Shrub (2-8m), 2=Tall Forest (>=8m)."""
    idx = np.full(hag.shape, -1, dtype=np.int8)
    valid = np.isfinite(hag) & (hag >= 0)
    idx[valid & (hag < 2.0)] = 0
    idx[valid & (hag >= 2.0) & (hag < 8.0)] = 1
    idx[valid & (hag >= 8.0)] = 2
    return idx
