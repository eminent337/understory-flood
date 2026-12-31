"""Stream real co-registered SAR, optical, LiDAR, JRC, and independent USFWS NWI layers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from understory_flood.data_contracts import validate_basin_npz
from understory_flood.features import (
    alos_dn_to_db,
    compute_terrain_indices,
    linear_to_db,
    normalized_diff,
)
from understory_flood.nwi_labels import rasterize_nwi_for_basin
from understory_flood.signal_processing import apply_s2_scl_mask, lee_speckle_filter
from understory_flood.sites import BasinSite


def _grid_spec(site: BasinSite, res: float = 30.0):
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{site.epsg}", always_xy=True)
    x0, y0 = tr.transform(site.bbox_wgs84[0], site.bbox_wgs84[1])
    x1, y1 = tr.transform(site.bbox_wgs84[2], site.bbox_wgs84[3])
    width = int(np.ceil((x1 - x0) / res))
    height = int(np.ceil((y1 - y0) / res))
    x1 = x0 + width * res
    y1 = y0 + height * res
    transform = from_bounds(x0, y0, x1, y1, width, height)
    return width, height, transform, f"EPSG:{site.epsg}"


def _mosaic_items(
    items: list,
    asset_key: str,
    width: int,
    height: int,
    dst_transform,
    dst_crs: str,
    resampling: Resampling = Resampling.bilinear,
    reducer: str = "mean",
) -> np.ndarray:
    """Reproject matching STAC asset tiles onto the common basin grid and composite safely."""
    stack = []
    for item in items:
        if asset_key not in item.assets:
            continue
        href = item.assets[asset_key].href
        dst = np.full((height, width), np.nan, dtype=np.float32)
        try:
            with rasterio.open(href) as src:
                # For compound NAD83 + NAVD88 CRS, pass horizontal CRS cleanly if needed
                src_crs = src.crs
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=np.nan,
                    resampling=resampling,
                )
            if np.isfinite(dst).any():
                stack.append(dst)
        except Exception as exc:
            print(f"    [skip {item.id[:28]} {asset_key}]: {exc}")
            continue
    if not stack:
        return np.full((height, width), np.nan, dtype=np.float32)
    arr = np.stack(stack, axis=0)
    # Suppress all-NaN slice warnings by masking strictly valid pixels
    any_valid = np.isfinite(arr).any(axis=0)
    out = np.full((height, width), np.nan, dtype=np.float32)
    if reducer == "median":
        out[any_valid] = np.nanmedian(arr[:, any_valid], axis=0)
    elif reducer == "max":
        out[any_valid] = np.nanmax(arr[:, any_valid], axis=0)
    else:
        out[any_valid] = np.nanmean(arr[:, any_valid], axis=0)
    return out


def fetch_basin_dataset(
    site: BasinSite,
    cache_dir: Path,
    res: float = 30.0,
    max_s1_items: int = 4,
    max_lidar_tiles: int = 24,
    force: bool = False,
) -> Path:
    """Fetch, filter, co-register, validate, and cache one basin stack as a compact .npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{site.name}_{int(res)}m_v2.npz"
    if out_path.exists() and not force:
        rep = validate_basin_npz(out_path, site.name)
        if rep.passed:
            print(f"  [cache PASS] {out_path}")
            return out_path

    print(f"\n=== Streaming v2: {site.display_name} ({site.state}) ===")
    width, height, transform, dst_crs = _grid_spec(site, res=res)
    print(f"  Grid: {height} x {width} px ({res:.0f} m, {dst_crs})")

    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    def _search(col: str, dt: str | None = None, limit: int = 10, query: dict | None = None):
        kw = {"collections": [col], "bbox": site.bbox_wgs84, "max_items": limit}
        if dt:
            kw["datetime"] = dt
        if query:
            kw["query"] = query
        return list(cat.search(**kw).items())

    # 1. USGS 3DEP Airborne LiDAR bare-earth DTM & Canopy Height Above Ground (HAG)
    dtm_items = _search("3dep-lidar-dtm", limit=max_lidar_tiles)
    hag_items = _search("3dep-lidar-hag", limit=max_lidar_tiles)
    print(f"  3DEP DTM tiles: {len(dtm_items)} | HAG tiles: {len(hag_items)}")
    dtm = _mosaic_items(dtm_items, "data", width, height, transform, dst_crs, Resampling.bilinear, "mean")
    hag = _mosaic_items(hag_items, "data", width, height, transform, dst_crs, Resampling.bilinear, "mean")
    hag = np.where((hag >= -1.0) & (hag <= 65.0), np.maximum(hag, 0.0), np.nan).astype(np.float32)

    # 2. Sentinel-1 RTC (C-band SAR) with adaptive Lee speckle filter in linear domain
    s1_wet_items = _search("sentinel-1-rtc", site.wet_window, limit=max_s1_items)
    s1_dry_items = _search("sentinel-1-rtc", site.dry_window, limit=max_s1_items)
    print(f"  S1-RTC wet: {len(s1_wet_items)} | dry: {len(s1_dry_items)}")
    vv_wet_lin = lee_speckle_filter(_mosaic_items(s1_wet_items, "vv", width, height, transform, dst_crs, Resampling.bilinear, "median"))
    vh_wet_lin = lee_speckle_filter(_mosaic_items(s1_wet_items, "vh", width, height, transform, dst_crs, Resampling.bilinear, "median"))
    vv_dry_lin = lee_speckle_filter(_mosaic_items(s1_dry_items, "vv", width, height, transform, dst_crs, Resampling.bilinear, "median"))
    vh_dry_lin = lee_speckle_filter(_mosaic_items(s1_dry_items, "vh", width, height, transform, dst_crs, Resampling.bilinear, "median"))

    s1_vv_wet = linear_to_db(vv_wet_lin)
    s1_vh_wet = linear_to_db(vh_wet_lin)
    s1_vv_dry = linear_to_db(vv_dry_lin)
    s1_vh_dry = linear_to_db(vh_dry_lin)

    # 3. ALOS PALSAR L-band Annual Mosaic (deep canopy penetration)
    alos_items = _search("alos-palsar-mosaic", "2019-01-01/2021-12-31", limit=4)
    print(f"  ALOS PALSAR L-band items: {len(alos_items)}")
    alos_hh = alos_dn_to_db(_mosaic_items(alos_items, "HH", width, height, transform, dst_crs, Resampling.bilinear, "median"))
    alos_hv = alos_dn_to_db(_mosaic_items(alos_items, "HV", width, height, transform, dst_crs, Resampling.bilinear, "median"))

    # 4. Sentinel-2 L2A Optical with proper SCL cloud/shadow masking
    s2_items = _search("sentinel-2-l2a", site.wet_window, limit=6, query={"eo:cloud_cover": {"lt": 35}})
    if not s2_items:
        s2_items = _search("sentinel-2-l2a", site.dry_window, limit=6, query={"eo:cloud_cover": {"lt": 35}})
    print(f"  Sentinel-2 L2A items: {len(s2_items)}")
    scl = _mosaic_items(s2_items, "SCL", width, height, transform, dst_crs, Resampling.nearest, "median")
    s2_b03 = apply_s2_scl_mask(_mosaic_items(s2_items, "B03", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_b04 = apply_s2_scl_mask(_mosaic_items(s2_items, "B04", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_b08 = apply_s2_scl_mask(_mosaic_items(s2_items, "B08", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_b11 = apply_s2_scl_mask(_mosaic_items(s2_items, "B11", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_ndvi = normalized_diff(s2_b08, s2_b04)
    s2_ndwi = normalized_diff(s2_b03, s2_b08)
    s2_mndwi = normalized_diff(s2_b03, s2_b11)

    # 5. Independent Reference Layers: JRC GSW + ESA WorldCover + USFWS NWI GeoJSON
    jrc_items = _search("jrc-gsw", limit=4)
    wc_items = _search("esa-worldcover", limit=4)
    jrc_occ = _mosaic_items(jrc_items, "occurrence", width, height, transform, dst_crs, Resampling.nearest, "max")
    jrc_seas = _mosaic_items(jrc_items, "seasonality", width, height, transform, dst_crs, Resampling.nearest, "max")
    wc = _mosaic_items(wc_items, "map", width, height, transform, dst_crs, Resampling.nearest, "max")

    nwi_cls, n_nwi = rasterize_nwi_for_basin(site.bbox_wgs84, width, height, transform, dst_crs)
    print(f"  USFWS NWI polygons burned: {n_nwi} | PFO_frac={(nwi_cls == 1).mean():.3f}")

    # Anchor HAND drainage proxy to independent open-water mask when present
    channel_mask = (nwi_cls == 4) | (wc == 80) | (jrc_occ >= 75)
    terrain = compute_terrain_indices(dtm, pixel_size_m=res, channel_mask=channel_mask)

    np.savez_compressed(
        out_path,
        dtm=dtm,
        hag_m=hag,
        s1_vv_wet_db=s1_vv_wet,
        s1_vh_wet_db=s1_vh_wet,
        s1_vv_dry_db=s1_vv_dry,
        s1_vh_dry_db=s1_vh_dry,
        s1_dvv_db=(s1_vv_wet - s1_vv_dry).astype(np.float32),
        s1_dvh_db=(s1_vh_wet - s1_vh_dry).astype(np.float32),
        s1_vv_vh_wet_db=(s1_vv_wet - s1_vh_wet).astype(np.float32),
        alos_hh_db=alos_hh,
        alos_hv_db=alos_hv,
        alos_hh_hv_db=(alos_hh - alos_hv).astype(np.float32),
        s2_ndvi=s2_ndvi,
        s2_ndwi=s2_ndwi,
        s2_mndwi=s2_mndwi,
        jrc_occ=jrc_occ,
        jrc_seas=jrc_seas,
        worldcover=wc,
        nwi_cls=nwi_cls,
        **terrain,
    )

    rep = validate_basin_npz(out_path, site.name)
    status = "PASS" if rep.passed else "FAIL"
    print(f"  [saved {status}] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | violations={rep.violations}")
    return out_path
