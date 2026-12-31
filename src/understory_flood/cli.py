"""Unified command-line interface for the understory-flood benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from understory_flood.data_contracts import validate_basin_npz
from understory_flood.data_pipeline import fetch_basin_dataset
from understory_flood.sites import SITES


def cmd_validate(cache_dir: Path) -> int:
    passed = 0
    for name in SITES:
        p = cache_dir / f"{name}_30m_v2.npz"
        if not p.exists():
            print(f"[MISSING] {name}")
            continue
        rep = validate_basin_npz(p, name)
        status = "PASS" if rep.passed else "FAIL"
        if rep.passed:
            passed += 1
        print(f"[{status:4s}] {name:18s} {p.stat().st_size / 1e6:5.2f} MB | violations={rep.violations}")
    print(f"\nSummary: {passed}/{len(SITES)} basins pass hard data contracts.")
    return 0 if passed >= 2 else 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="understory-flood", description="Sub-canopy SAR+LiDAR flood mapping benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="Validate cached basin stacks against hard data contracts")
    p_fetch = sub.add_parser("fetch", help="Stream and contract-validate basin stacks")
    p_fetch.add_argument("--force", action="store_true", help="Re-download even if cached and valid")
    p_pred = sub.add_parser("predict", help="Run tiled GeoTIFF probability inference on a feature stack")
    p_pred.add_argument("--model", required=True, help="Path to joblib-serialized classifier")
    p_pred.add_argument("--input", required=True, help="Path to co-registered multi-band GeoTIFF")
    p_pred.add_argument("--output", required=True, help="Output probability GeoTIFF path")
    p_pred.add_argument("--tile-size", type=int, default=512, help="Window size in pixels (default 512)")
    args = parser.parse_args()

    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
    if args.cmd == "validate":
        raise SystemExit(cmd_validate(cache_dir))
    if args.cmd == "fetch":
        for site in SITES.values():
            fetch_basin_dataset(site, cache_dir=cache_dir, res=30.0, force=args.force)
        return
    if args.cmd == "predict":
        import joblib
        import numpy as np
        import rasterio
        from rasterio.windows import Window

        clf = joblib.load(args.model)
        with rasterio.open(args.input) as src:
            profile = src.profile.copy()
            profile.update(count=1, dtype="float32", nodata=np.nan, compress="lzw")
            with rasterio.open(args.output, "w", **profile) as dst:
                ts = args.tile_size
                for r0 in range(0, src.height, ts):
                    for c0 in range(0, src.width, ts):
                        h = min(ts, src.height - r0)
                        w = min(ts, src.width - c0)
                        win = Window(c0, r0, w, h)
                        block = src.read(window=win).astype(np.float32)  # (C, H, W)
                        c_cnt = block.shape[0]
                        flat = np.moveaxis(block, 0, -1).reshape(-1, c_cnt)
                        valid = np.all(np.isfinite(flat), axis=1)
                        out_flat = np.full(flat.shape[0], np.nan, dtype=np.float32)
                        if valid.any():
                            out_flat[valid] = clf.predict_proba(flat[valid])[:, 1].astype(np.float32)
                        dst.write(out_flat.reshape(h, w), 1, window=win)
        print(f"[DONE] Wrote tiled probability GeoTIFF to {args.output}")


if __name__ == "__main__":
    main()
