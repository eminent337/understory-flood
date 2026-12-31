"""Stream and cache co-registered 30 m multi-sensor stacks for all 3 basins."""

from pathlib import Path

from understory_flood.data_pipeline import fetch_basin_dataset
from understory_flood.sites import SITES


def main() -> None:
    cache_dir = Path("data/cache")
    for site in SITES.values():
        fetch_basin_dataset(site, cache_dir=cache_dir, res=30.0, max_s1_items=3, max_lidar_tiles=20)


if __name__ == "__main__":
    main()
