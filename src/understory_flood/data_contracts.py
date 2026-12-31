"""Strict data-contract validator for co-registered multi-sensor basin stacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ContractReport:
    basin: str
    passed: bool
    shape: tuple[int, int]
    layer_valid_frac: dict[str, float] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)


REQUIRED_KEYS = (
    "dtm",
    "hag_m",
    "s1_vv_wet_db",
    "s1_vh_wet_db",
    "s1_vv_dry_db",
    "s1_vh_dry_db",
    "alos_hh_db",
    "alos_hv_db",
    "s2_ndvi",
    "s2_mndwi",
    "jrc_occ",
    "jrc_seas",
    "worldcover",
)


def validate_basin_npz(
    npz_path: Path,
    basin_name: str,
    min_lidar_valid: float = 0.45,
    min_sar_valid: float = 0.85,
    min_optical_valid: float = 0.50,
    min_label_valid: float = 0.90,
) -> ContractReport:
    """Validate shapes, valid-pixel fractions, and physical ranges of a basin .npz."""
    violations: list[str] = []
    if not npz_path.exists():
        return ContractReport(basin_name, False, (0, 0), {}, [f"Missing file: {npz_path}"])

    d = np.load(npz_path)
    missing = [k for k in REQUIRED_KEYS if k not in d.files]
    if missing:
        return ContractReport(basin_name, False, (0, 0), {}, [f"Missing required keys: {missing}"])

    ref_shape = d["dtm"].shape
    valid_frac: dict[str, float] = {}
    for k in REQUIRED_KEYS:
        a = d[k]
        if a.shape != ref_shape:
            violations.append(f"Shape mismatch on {k}: {a.shape} != {ref_shape}")
            continue
        valid_frac[k] = float(np.isfinite(a).mean())

    for k in ("dtm", "hag_m"):
        if valid_frac.get(k, 0.0) < min_lidar_valid:
            violations.append(f"{k} valid frac {valid_frac.get(k, 0.0):.3f} < {min_lidar_valid:.2f}")

    for k in ("s1_vv_wet_db", "s1_vh_wet_db", "s1_vv_dry_db", "s1_vh_dry_db", "alos_hh_db", "alos_hv_db"):
        if valid_frac.get(k, 0.0) < min_sar_valid:
            violations.append(f"{k} valid frac {valid_frac.get(k, 0.0):.3f} < {min_sar_valid:.2f}")

    for k in ("s2_ndvi", "s2_mndwi"):
        if valid_frac.get(k, 0.0) < min_optical_valid:
            violations.append(f"{k} valid frac {valid_frac.get(k, 0.0):.3f} < {min_optical_valid:.2f}")

    for k in ("jrc_occ", "worldcover"):
        if valid_frac.get(k, 0.0) < min_label_valid:
            violations.append(f"{k} valid frac {valid_frac.get(k, 0.0):.3f} < {min_label_valid:.2f}")

    # Physical range checks
    for k, lo, hi in [
        ("s1_vv_wet_db", -45.0, 25.0),
        ("alos_hh_db", -45.0, 20.0),
        ("hag_m", 0.0, 75.0),
    ]:
        vals = d[k][np.isfinite(d[k])]
        if len(vals) > 0 and (float(vals.min()) < lo or float(vals.max()) > hi):
            violations.append(f"{k} out of range [{lo}, {hi}]: observed [{vals.min():.2f}, {vals.max():.2f}]")

    # Joint valid mask check
    joint = (
        np.isfinite(d["dtm"])
        & np.isfinite(d["hag_m"])
        & np.isfinite(d["s1_vv_wet_db"])
        & np.isfinite(d["alos_hh_db"])
    )
    if joint.mean() < min_lidar_valid * 0.8:
        violations.append(f"Joint valid mask {joint.mean():.3f} below threshold {min_lidar_valid * 0.8:.3f}")

    return ContractReport(
        basin=basin_name,
        passed=(len(violations) == 0),
        shape=ref_shape,
        layer_valid_frac=valid_frac,
        violations=violations,
    )
