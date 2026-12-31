"""Independent USFWS National Wetlands Inventory (NWI) label rasterizer.

Queries the official USFWS Wetlands MapServer REST endpoint by exact basin bbox
(paginated GeoJSON, zero state-wide downloads, zero SAR/optical/LiDAR leakage):
    0 = Upland / Non-wetland
    1 = PFO (Palustrine Forested Wetland -- true sub-canopy wetland!)
    2 = PSS (Palustrine Scrub-Shrub Wetland)
    3 = PEM (Palustrine Emergent Marsh)
    4 = Open Water / Riverine / Lacustrine / Pond (R*, L*, PUB*, PAB*, PUS*)
    5 = Other wetland type
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from shapely.geometry import shape

NWI_REST_URL = "https://fwspublicservices.wim.usgs.gov/wetlandsmapservice/rest/services/Wetlands/MapServer/0/query"

NWI_CLASS_NAMES = {
    0: "Upland",
    1: "PFO_Forested_Wetland",
    2: "PSS_Scrub_Shrub",
    3: "PEM_Emergent",
    4: "Open_Water",
    5: "Other_Wetland",
}


def classify_nwi_attribute(attr: str | None) -> int:
    """Map a Cowardin NWI ATTRIBUTE code (e.g., 'PFO1C', 'R2UBH') to integer class."""
    if not isinstance(attr, str) or not attr.strip():
        return 0
    a = attr.strip().upper()
    if a.startswith("PFO"):
        return 1
    if a.startswith("PSS"):
        return 2
    if a.startswith("PEM"):
        return 3
    if a.startswith(("R", "L", "PUB", "PAB", "PUS")):
        return 4
    return 5


def fetch_nwi_features(
    bbox_wgs84: tuple[float, float, float, float],
    page_size: int = 250,
    max_pages: int = 60,
    timeout: int = 45,
    max_retries: int = 4,
) -> list[dict]:
    """Fetch paginated GeoJSON wetland polygons intersecting bbox_wgs84 from USFWS NWI."""
    x0, y0, x1, y1 = bbox_wgs84
    features: list[dict] = []
    for page in range(max_pages):
        offset = page * page_size
        params = urllib.parse.urlencode({
            "where": "1=1",
            "geometry": f"{x0},{y0},{x1},{y1}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "ATTRIBUTE,WETLAND_TYPE",
            "outSR": "4326",
            "resultOffset": str(offset),
            "resultRecordCount": str(page_size),
            "f": "geojson",
        })
        url = f"{NWI_REST_URL}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "understory-flood/0.1 (research)"})
        data = None
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read())
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_exc = exc
                time.sleep(2.0 * (2 ** attempt))
        if data is None:
            # Keep already-fetched polygons instead of crashing a full basin stream
            print(f"    [NWI retry exhausted at offset={offset}: {last_exc}]")
            break
        batch = data.get("features", [])
        if not batch:
            break
        features.extend(batch)
        if len(batch) < page_size:
            break
    return features


def rasterize_nwi_for_basin(
    bbox_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
    dst_transform,
    dst_crs: str,
) -> tuple[np.ndarray, int]:
    """Fetch and rasterize official USFWS NWI Cowardin classes onto the basin UTM grid.

    Returns (raster, n_polygons).
    """
    feats = fetch_nwi_features(bbox_wgs84)
    if not feats:
        return np.full((height, width), -1, dtype=np.int8), 0

    geoms = []
    classes = []
    for f in feats:
        geom = f.get("geometry")
        if not geom:
            continue
        cls_id = classify_nwi_attribute((f.get("properties") or {}).get("ATTRIBUTE"))
        if cls_id > 0:
            try:
                g = shape(geom)
                if not g.is_empty:
                    geoms.append(g)
                    classes.append(cls_id)
            except Exception:
                continue

    if not geoms:
        return np.zeros((height, width), dtype=np.int8), len(feats)

    gdf = gpd.GeoDataFrame({"cls": classes}, geometry=geoms, crs="EPSG:4326").to_crs(dst_crs)
    # Burn open water last so narrow channels remain crisp inside forested polygons
    order = np.argsort([0 if c == 1 else (1 if c in (2, 3, 5) else 2) for c in gdf["cls"]])
    shapes_to_burn = [(gdf.geometry.iloc[i], int(gdf["cls"].iloc[i])) for i in order]

    out = rasterize(
        shapes_to_burn,
        out_shape=(height, width),
        transform=dst_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    return out.astype(np.int8), len(geoms)
