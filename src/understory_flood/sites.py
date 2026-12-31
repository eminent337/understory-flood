"""Study basin definitions loaded from configs/basins.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class BasinSite:
    name: str
    display_name: str
    state: str
    ecoregion: str
    epsg: int
    bbox_wgs84: tuple[float, float, float, float]
    wet_window: str
    dry_window: str
    event_note: str
    usgs_gauge_id: str = ""
    usgs_gauge_name: str = ""


def load_basins_from_yaml(config_path: Path | None = None) -> dict[str, BasinSite]:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "basins.yaml"
    raw = yaml.safe_load(config_path.read_text())
    out: dict[str, BasinSite] = {}
    for name, c in raw["basins"].items():
        out[name] = BasinSite(
            name=name,
            display_name=c["display_name"],
            state=c["state"],
            ecoregion=c["ecoregion"],
            epsg=int(c["epsg"]),
            bbox_wgs84=tuple(float(x) for x in c["bbox_wgs84"]),
            wet_window=c["wet_window"],
            dry_window=c["dry_window"],
            event_note=c.get("event_note", ""),
            usgs_gauge_id=str(c.get("usgs_gauge_id", "")),
            usgs_gauge_name=c.get("usgs_gauge_name", ""),
        )
    return out


SITES: dict[str, BasinSite] = load_basins_from_yaml()
