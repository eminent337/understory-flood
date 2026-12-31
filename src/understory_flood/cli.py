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
    args = parser.parse_args()

    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
    if args.cmd == "validate":
        raise SystemExit(cmd_validate(cache_dir))
    if args.cmd == "fetch":
        for site in SITES.values():
            fetch_basin_dataset(site, cache_dir=cache_dir, res=30.0, force=args.force)


if __name__ == "__main__":
    main()
