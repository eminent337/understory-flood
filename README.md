# understory-flood

**Reproducible multi-frequency SAR (Sentinel-1 C-band + ALOS PALSAR L-band), airborne LiDAR (USGS 3DEP DTM/HAG), and conformal uncertainty benchmark for sub-canopy forested wetland and flood mapping.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Why This Benchmark Exists

Global optical water products severely under-detect standing water and forested wetlands beneath closed tree canopies. Using authoritative **USFWS National Wetlands Inventory (NWI)** Cowardin polygons as an independent reference (zero SAR or LiDAR leakage in label generation), we audit **143,976 tall-forest pixels (HAG >= 8 m)** across four contract-validated US forested wetland ecoregions:

| Basin | State | Tall-Forest px (HAG >= 8 m) | USFWS NWI `PFO` Wetland | Optical Landsat JRC GSW (>=5%) | Optical Miss Ratio |
|---|---|---:|---:|---:|---:|
| `congaree_sc` | SC | 58,595 | **71.2%** | 1.1% | **65.6x** |
| `atchafalaya_la` | LA | 29,597 | **87.4%** | 1.6% | **54.1x** |
| `great_dismal_va` | VA | 6,260 | **97.7%** | 0.03% | **3,057x** |
| `white_river_ar` | AR | 49,524 | **39.8%** | 5.4% | **7.3x** |

Two additional candidate crops (`upper_miss_wi`, `roanoke_v2_nc`) returned `0.000` valid 3DEP LiDAR coverage and were **automatically excluded** by `understory_flood.data_contracts`.

## Key Results (Leave-One-Basin-Out Cross-Ecoregion CV)

### 1. Sensor-Suite Ablation (Target: USFWS NWI Wetland)

| Sensor Suite | Features | AUC-ROC | PR-AUC | F1 | CSI | Brier |
|---|---:|---:|---:|---:|---:|---:|
| **SAR + LiDAR Fusion** | 18 | **0.674** | **0.683** | **0.595** | **0.423** | **0.313** |
| Full Fusion (Optical + SAR + LiDAR) | 21 | 0.663 | 0.663 | 0.479 | 0.315 | 0.351 |
| C-Band SAR (Sentinel-1 RTC) | 7 | 0.590 | 0.656 | 0.352 | 0.214 | 0.363 |
| Dual-Frequency SAR (C + L) | 10 | 0.582 | 0.615 | 0.295 | 0.173 | 0.385 |
| LiDAR Terrain Only (HAND / Rank / TWI) | 7 | 0.525 | 0.612 | 0.541 | 0.371 | 0.398 |
| Optical Only (Sentinel-2 L2A) | 3 | 0.274 | 0.478 | 0.245 | 0.140 | 0.534 |

Paired block-bootstrap delta AUC-ROC (1,000 resamples):
- `Full_Fusion - Optical_Only`: **+0.3890** (95% CI: `[+0.3819, +0.3964]`)
- `SAR_LiDAR_Fusion - C_Band_SAR`: **+0.0849** (95% CI: `[+0.0778, +0.0924]`)

### 2. Multi-Model Comparison (`Full_Fusion`, LOBO)

| Model | Pooled AUC-ROC | PR-AUC | F1 | CSI | Brier |
|---|---:|---:|---:|---:|---:|
| Random Forest | **0.681** | 0.665 | 0.459 | 0.298 | **0.280** |
| HistGradientBoosting | 0.663 | 0.663 | 0.479 | 0.315 | 0.351 |
| **FloodPatchCNN (9x9 spatial, PyTorch)** | 0.646 | **0.676** | **0.526** | **0.357** | 0.346 |
| XGBoost | 0.642 | 0.650 | 0.512 | 0.344 | 0.335 |
| Logistic Regression | 0.605 | 0.613 | 0.455 | 0.294 | 0.369 |

Per-basin held-out `FloodPatchCNN` AUC-ROC: `congaree_sc` **0.874**, `great_dismal_va` **0.827**, `atchafalaya_la` **0.735**, `white_river_ar` **0.707** (mean **0.786**). The gap between mean per-basin AUC (0.786) and pooled AUC (0.646) reflects cross-ecoregion probability calibration shift under zero-shot transfer.

### 3. Canopy-Height Stratification

- **Open (0 to 2 m, 9,130 px):** Dual-Freq SAR **0.812** > C-Band SAR 0.773 > Optical 0.519
- **Tall Forest (>= 8 m, 16,361 px):** SAR + LiDAR **0.588** > C-Band SAR 0.363 > Optical 0.225

## Repository Structure

```text
configs/basins.yaml                # 6 US forested wetland definitions + USGS gauges
src/understory_flood/
  sites.py                         # YAML-driven BasinSite loader
  data_contracts.py                # Hard LiDAR/SAR/label overlap contract validator
  data_pipeline.py                 # Planetary Computer STAC + Lee filter + S2 SCL + NWI
  nwi_labels.py                    # Paginated USFWS NWI GeoJSON rasterizer with backoff
  usgs_gauges.py                   # Live USGS NWIS daily discharge client
  signal_processing.py             # Adaptive Lee speckle filter & S2 SCL cloud masking
  features.py                      # HAND proxy, basin-rank elevation, curvature, TWI
  spatial_cnn.py                   # PyTorch 9x9 spatial patch CNN baseline
  conformal.py                     # Split, Mondrian, shift-weighted conformal & ECE
  cli.py                           # Unified `understory-flood` CLI
scripts/
  fetch_data.py                    # Stream and contract-validate basin stacks
  run_benchmark_v2.py              # Full Phase 3 and 4 LOBO benchmark
  make_figures_v2.py               # 5 publication-grade 300 dpi figures
tests/                             # 16 unit tests (contracts, NWI, signal, CNN, UQ)
outputs/tables/                    # Reproducible CSV/JSON benchmark tables
outputs/figures/                   # 300 dpi publication figures
Dockerfile                         # Containerized reproducible environment
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q

# Validate cached basin stacks against hard data contracts
understory-flood validate

# Re-run full data streaming, benchmark, and figures
python3 scripts/fetch_data.py
python3 scripts/run_benchmark_v2.py
python3 scripts/make_figures_v2.py
```

Raw cached rasters (`data/cache/*.npz`) are excluded from version control and never redistributed.

## Citation

If you use this benchmark, please cite the accompanying preprint (Zenodo draft in preparation) and this repository.

## Author

Peter Aryee (BSc Geomatic Engineering, UMaT; `paryee.geospatial@gmail.com`)

## License

MIT License. See [LICENSE](LICENSE).
