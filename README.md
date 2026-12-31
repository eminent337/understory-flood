# understory-flood

[![CI](https://github.com/eminent337/understory-flood/actions/workflows/ci.yml/badge.svg)](https://github.com/eminent337/understory-flood/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Physics-Guided Multi-Frequency SAR and Airborne LiDAR Terrain Fusion with Conformal Uncertainty for Sub-Canopy Flood Mapping**

Optical satellites (`Sentinel-2`) are physically blind to floodwater standing beneath dense forest canopies. This benchmark quantifies that blind spot and evaluates how fusing **C-band SAR (`Sentinel-1 RTC`)**, **L-band SAR (`ALOS PALSAR` annual mosaics)**, and **airborne LiDAR bare-earth terrain (`USGS 3DEP DTM` and `HAG`)** recovers sub-canopy inundation across **three independent US forested floodplain basins** using strict **Leave-One-Site-Out (LOSO)** transfer and **conformal prediction sets**.

## Study Basins (Zero Overlap with DigiSylva)

| Basin | State | Ecoregion | Flood Event Window | Baseline Dry Window |
| --- | --- | --- | --- | --- |
| Congaree National Park (`congaree_sc`) | SC | Bottomland hardwood floodplain | Feb 2020 | Jul-Aug 2020 |
| Roanoke River NWR (`roanoke_nc`) | NC | Cypress-tupelo forested wetland | Sep-Oct 2018 (Hurricane Florence) | Jul-Aug 2018 |
| Atchafalaya Basin (`atchafalaya_la`) | LA | Subtropical swamp forest | Jun-Jul 2019 (High water) | Oct-Nov 2019 |

## Independent Labels (Zero SAR/LiDAR Leakage)

Reference inundation targets are constructed solely from **JRC Global Surface Water** (`occurrence >= 5%` or `seasonality >= 1 month`) and **ESA WorldCover** (`permanent water = 80`, `herbaceous wetland = 90`), never from Sentinel-1, ALOS PALSAR, or 3DEP inputs. Performance is stratified strictly by airborne LiDAR Canopy Height Above Ground (`HAG`):

- `Open (0-2 m)`
- `Low/Shrub (2-8 m)`
- `Tall Forest (>=8 m)` (the optical blind spot)

## Pipeline & Architecture

- `src/understory_flood/sites.py` - study basin definitions, UTM EPSGs, wet/dry windows
- `src/understory_flood/data_pipeline.py` - windowed STAC streaming from Microsoft Planetary Computer (`3dep-lidar-dtm`, `3dep-lidar-hag`, `sentinel-1-rtc`, `alos-palsar-mosaic`, `sentinel-2-l2a`, `jrc-gsw`, `esa-worldcover`)
- `src/understory_flood/features.py` - LiDAR terrain hydrology indices (`dtm_rel_local`, `dtm_rel_basin`, slope, curvature, `twi_proxy`), SAR dB conversions, and 6 sensor-suite ablations
- `src/understory_flood/conformal.py` - split conformal prediction (SCP) and class-conditional Mondrian prediction sets
- `src/understory_flood/benchmark.py` - strict Leave-One-Site-Out cross-basin transfer and canopy-stratified metrics
- `src/understory_flood/figures.py` - 5 publication-grade 300 dpi figures (PNG + PDF)

## Reproducibility

```bash
pip install -e ".[dev]"
pytest -q
python scripts/fetch_data.py
python scripts/run_benchmark.py
```

Raw and cached raster tiles in `data/cache/` are `.gitignore`d and streamed directly from Microsoft Planetary Computer.

## Verified Prior-Work Context (CrossRef)

- IGARSS 2026: *Data-Driven Assessment of Wetland Inundation Capacity Using Sentinel-1 SAR and LiDAR Terrain Data* (`https://doi.org/10.1109/igarss60577.2026.11730873`)
- *Impact of Bare-Earth DEM Correction on Sentinel-1 Dual-Polarization Flood Inundation Masking* (`https://doi.org/10.36563/agz43g75`)
- *Hybrid SAR-Optical Remote Sensing for Flood Inundation Mapping* (`https://doi.org/10.19139/soic-2310-5070-4067`)
- *Connecting Wetland Flooding Patterns to Insect Abundance Using High-Resolution Inundation Frequency Data* (`https://doi.org/10.1007/s13157-023-01716-0`)

## License

MIT License - Copyright (c) 2026 Peter Aryee.
