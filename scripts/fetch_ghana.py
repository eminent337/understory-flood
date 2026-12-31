"""Stream 4 co-registered Ghana flood & wetland basins from Planetary Computer STAC.

Layers per basin (30 m common UTM grid):
  - Copernicus GLO-30 DEM (cop-dem-glo-30) -> HAND proxy, basin-rank elevation, slope, curv, TWI
  - Sentinel-1 RTC (C-band SAR, wet 2023 Akosombo/peak vs dry baseline) + Lee speckle filter
  - ALOS PALSAR L-band annual mosaic (HH, HV, HH-HV)
  - Sentinel-2 L2A optical (B03, B04, B08, B11) with SCL cloud/shadow masking
    + explicit rainy-season cloud/missing-pixel fraction (%) for optical blind-spot audit
  - Independent reference layers: ESA WorldCover (90=wetland, 95=mangrove, 80=water) & JRC GSW
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import yaml
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from understory_flood.features import (
    alos_dn_to_db,
    compute_terrain_indices,
    linear_to_db,
    normalized_diff,
)
from understory_flood.signal_processing import apply_s2_scl_mask, lee_speckle_filter


def _grid_spec(bbox: tuple[float, float, float, float], epsg: int, res: float = 30.0):
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    x0, y0 = tr.transform(bbox[0], bbox[1])
    x1, y1 = tr.transform(bbox[2], bbox[3])
    width = int(np.ceil((x1 - x0) / res))
    height = int(np.ceil((y1 - y0) / res))
    x1 = x0 + width * res
    y1 = y0 + height * res
    return width, height, from_bounds(x0, y0, x1, y1, width, height), f"EPSG:{epsg}"


def _mosaic(
    items: list,
    asset_key: str,
    width: int,
    height: int,
    dst_transform,
    dst_crs: str,
    resampling: Resampling = Resampling.bilinear,
    reducer: str = "mean",
) -> np.ndarray:
    stack = []
    for item in items:
        if asset_key not in item.assets:
            continue
        href = item.assets[asset_key].href
        dst = np.full((height, width), np.nan, dtype=np.float32)
        try:
            with rasterio.open(href) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=np.nan,
                    resampling=resampling,
                )
            if np.isfinite(dst).any():
                stack.append(dst)
        except Exception as exc:
            print(f"    [skip {item.id[:26]} {asset_key}]: {exc}")
    if not stack:
        return np.full((height, width), np.nan, dtype=np.float32)
    arr = np.stack(stack, axis=0)
    any_valid = np.isfinite(arr).any(axis=0)
    out = np.full((height, width), np.nan, dtype=np.float32)
    if reducer == "median":
        out[any_valid] = np.nanmedian(arr[:, any_valid], axis=0)
    elif reducer == "max":
        out[any_valid] = np.nanmax(arr[:, any_valid], axis=0)
    else:
        out[any_valid] = np.nanmean(arr[:, any_valid], axis=0)
    return out


def fetch_ghana_basin(name: str, cfg: dict, cache_dir: Path, res: float = 30.0) -> Path:
    out_path = cache_dir / f"{name}_30m_gh.npz"
    if out_path.exists():
        print(f"  [cache HIT] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return out_path

    bbox = tuple(float(x) for x in cfg["bbox_wgs84"])
    epsg = int(cfg["epsg"])
    print(f"\n=== Streaming Ghana: {cfg['display_name']} ({cfg['region']}) ===")
    width, height, transform, dst_crs = _grid_spec(bbox, epsg, res=res)
    print(f"  Grid: {height} x {width} px ({res:.0f} m, {dst_crs})")

    cat = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    def _search(col: str, dt: str | None = None, limit: int = 8, query: dict | None = None):
        kw = {"collections": [col], "bbox": bbox, "max_items": limit}
        if dt:
            kw["datetime"] = dt
        if query:
            kw["query"] = query
        return list(cat.search(**kw).items())

    # 1. Copernicus GLO-30 DEM (global bare-surface elevation substitute for US 3DEP)
    dem_items = _search("cop-dem-glo-30", limit=6)
    print(f"  COP-DEM-30 items: {len(dem_items)}")
    dem = _mosaic(dem_items, "data", width, height, transform, dst_crs, Resampling.bilinear, "mean")

    # 2. Sentinel-1 RTC (C-band SAR, peak 2023 Akosombo/wet vs dry baseline) + Lee filter
    s1_wet = _search("sentinel-1-rtc", cfg["wet_window"], limit=5)
    s1_dry = _search("sentinel-1-rtc", cfg["dry_window"], limit=5)
    print(f"  S1-RTC wet: {len(s1_wet)} | dry: {len(s1_dry)}")
    s1_vv_wet = linear_to_db(lee_speckle_filter(_mosaic(s1_wet, "vv", width, height, transform, dst_crs, Resampling.bilinear, "median")))
    s1_vh_wet = linear_to_db(lee_speckle_filter(_mosaic(s1_wet, "vh", width, height, transform, dst_crs, Resampling.bilinear, "median")))
    s1_vv_dry = linear_to_db(lee_speckle_filter(_mosaic(s1_dry, "vv", width, height, transform, dst_crs, Resampling.bilinear, "median")))
    s1_vh_dry = linear_to_db(lee_speckle_filter(_mosaic(s1_dry, "vh", width, height, transform, dst_crs, Resampling.bilinear, "median")))

    # 3. ALOS PALSAR L-band mosaic (canopy-penetrating backscatter)
    alos_items = _search("alos-palsar-mosaic", "2019-01-01/2021-12-31", limit=4)
    print(f"  ALOS PALSAR L-band items: {len(alos_items)}")
    alos_hh = alos_dn_to_db(_mosaic(alos_items, "HH", width, height, transform, dst_crs, Resampling.bilinear, "median"))
    alos_hv = alos_dn_to_db(_mosaic(alos_items, "HV", width, height, transform, dst_crs, Resampling.bilinear, "median"))

    # 4. Sentinel-2 L2A (wet window — measure REAL Ghana cloud-mask gap explicitly!)
    s2_items = _search("sentinel-2-l2a", cfg["wet_window"], limit=6)
    s2_cloud_meta = [it.properties.get("eo:cloud_cover", np.nan) for it in s2_items]
    mean_cloud = float(np.nanmean(s2_cloud_meta)) if s2_cloud_meta else float("nan")
    print(f"  S2-L2A wet items: {len(s2_items)} | mean scene cloud cover: {mean_cloud:.1f}%")
    scl = _mosaic(s2_items, "SCL", width, height, transform, dst_crs, Resampling.nearest, "median")
    s2_b03 = apply_s2_scl_mask(_mosaic(s2_items, "B03", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_b04 = apply_s2_scl_mask(_mosaic(s2_items, "B04", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_b08 = apply_s2_scl_mask(_mosaic(s2_items, "B08", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_b11 = apply_s2_scl_mask(_mosaic(s2_items, "B11", width, height, transform, dst_crs, Resampling.bilinear, "median"), scl)
    s2_ndvi = normalized_diff(s2_b08, s2_b04)
    s2_ndwi = normalized_diff(s2_b03, s2_b08)
    s2_mndwi = normalized_diff(s2_b03, s2_b11)

    # 5. Independent reference layers: ESA WorldCover + JRC GSW
    wc_items = _search("esa-worldcover", limit=4)
    jrc_items = _search("jrc-gsw", limit=4)
    wc = _mosaic(wc_items, "map", width, height, transform, dst_crs, Resampling.nearest, "max")
    jrc_occ = _mosaic(jrc_items, "occurrence", width, height, transform, dst_crs, Resampling.nearest, "max")
    jrc_seas = _mosaic(jrc_items, "seasonality", width, height, transform, dst_crs, Resampling.nearest, "max")

    # Derive strictly label-free, scale-invariant terrain hydrology (pure DEM p10 drainage; zero WorldCover/JRC leakage!)
    terrain = compute_terrain_indices(dem, pixel_size_m=res, channel_mask=None)

    # Real proxy canopy/wetland indicator from ESA WorldCover
    wc_valid = np.isfinite(wc)
    wetland_frac = float(np.isin(wc[wc_valid], [80, 90, 95]).mean()) if wc_valid.any() else 0.0
    s2_gap_frac = float((~np.isfinite(s2_ndwi)).mean())
    print(f"  DEM valid={np.isfinite(dem).mean()*100:.1f}% | S1 valid={np.isfinite(s1_vv_wet).mean()*100:.1f}% | S2 cloud-gap={s2_gap_frac*100:.1f}% | WC water/wetland/mangrove={wetland_frac*100:.1f}%")

    np.savez_compressed(
        out_path,
        dtm=dem,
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
        s2_scene_cloud_mean=np.array([mean_cloud], dtype=np.float32),
        **terrain,
    )
    print(f"  [SAVED] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "basins_ghana.yaml").read_text())["basins"]
    cache_dir = root / "data" / "cache_ghana"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, c in cfg.items():
        fetch_ghana_basin(name, c, cache_dir=cache_dir, res=30.0)


if __name__ == "__main__":
    main()
