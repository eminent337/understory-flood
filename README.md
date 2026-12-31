# understory-flood

**Reproducible Ghana-first dual-frequency SAR (Sentinel-1 C-band + ALOS PALSAR L-band), Copernicus GLO-30 DEM hydrology, and shift-weighted conformal uncertainty benchmark for flood, mangrove, and vegetated wetland mapping.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25834191.svg)](https://doi.org/10.5281/zenodo.25834191)

## Citation

If you use this benchmark, code, or preprint, please cite:

> Aryee, P. (2026). *Dual-Frequency SAR and Terrain Hydrology Fusion with Shift-Weighted Conformal Uncertainty for Flood and Mangrove Mapping in Ghana.* Zenodo. https://doi.org/10.5281/zenodo.25834191

```bibtex
@misc{aryee2026understoryflood,
  author       = {Aryee, Peter},
  title        = {Dual-Frequency SAR and Terrain Hydrology Fusion with Shift-Weighted Conformal Uncertainty for Flood and Mangrove Mapping in Ghana},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25834191},
  url          = {https://doi.org/10.5281/zenodo.25834191}
}
```

> **Note:** The earlier US forested wetland benchmark (USGS 3DEP + USFWS NWI across 4 US basins) is preserved intact in git history under tag [`us-v1-archive`](../../releases/tag/us-v1-archive).

## Why Ghana Needs Multi-Frequency SAR

Persistent West African monsoon cloud cover and dense coastal mangroves blind optical water mapping precisely during extreme flood events such as the **2023 Akosombo Dam spillage**. Across four co-registered 30 m UTM Ghana wetland and floodplain ecoregions streamed from Microsoft Planetary Computer (`100.0%` valid COP-DEM-30 and Sentinel-1 RTC coverage in every basin):

| Basin | Region | S2 Mean Scene Cloud | S2 SCL Cloud-Masked Gap | S1 SAR Gap | Veg Wetland / Mangrove px | Missed by Optical JRC GSW |
|---|---|---:|---:|---:|---:|---:|
| **`lower_volta_gh`** *(Akosombo 2023)* | Volta / Greater Accra | 18.8% | **18.3%** | **0.0%** | 51,655 | **92.7%** |
| **`keta_lagoon_gh`** *(Ramsar)* | Volta Region | 38.2% | **42.2%** | **0.0%** | 48,359 | **66.2%** |
| **`songor_ramsar_gh`** *(Ramsar)* | Greater Accra | 18.8% | **5.5%** | **0.0%** | 71,333 | **12.2%** |
| **`ankobra_basin_gh`** *(Rainforest)* | Western Region | 51.9% | **68.2%** | **0.0%** | 9,687 | **97.8%** |

In the tropical Lower Ankobra basin, **68.2%** of rainy-season Sentinel-2 pixels are masked by clouds while Sentinel-1 SAR retains **100.0%** coverage. Optical Landsat JRC GSW (`>=5%` occurrence) misses **97.8%** of vegetated wetlands/mangroves in Lower Ankobra and **92.7%** in the Lower Volta floodplain.

## Zero-Leakage Data Hygiene

All terrain indices (`dtm_rel_local`, `dtm_rel_basin`, `dtm_rank_norm`, `hand_proxy_m`, `dtm_slope_deg`, `dtm_curv`, `twi_proxy`) are computed strictly from the bare COP-DEM-30 surface using pure elevation quantile drainage (`channel_mask=None`, lowest 10% basin elevation). **Zero ESA WorldCover and zero JRC GSW labels enter any input feature.**

## Key Results (4-Basin Leave-One-Basin-Out CV)

### 1. All Water, Wetland & Mangrove (`wc in {80, 90, 95}`, `n=32,000 px`, `35.9%` positive)

| Sensor Suite | Features | AUC-ROC | PR-AUC | F1 | CSI | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full Fusion (Optical + SAR + DEM)** | 20 | **0.988** | **0.980** | **0.931** | **0.871** | **0.040** | 0.019 |
| SAR + DEM Fusion | 17 | 0.987 | 0.979 | 0.930 | 0.870 | **0.040** | 0.016 |
| DEM Terrain Only | 7 | 0.985 | 0.975 | 0.906 | 0.828 | 0.050 | 0.029 |
| Dual-Freq SAR (C + L) | 10 | 0.946 | 0.933 | 0.898 | 0.814 | 0.062 | 0.029 |
| C-Band SAR (Sentinel-1 RTC) | 7 | 0.943 | 0.929 | 0.894 | 0.808 | 0.063 | **0.014** |
| Optical Only (Sentinel-2 L2A) | 3 | 0.797 | 0.760 | 0.551 | 0.380 | 0.205 | 0.237 |

1,000 paired bootstrap delta AUC-ROC:
- `Full_Fusion - Optical_Only`: **+0.1909** (95% CI: `[+0.1859, +0.1959]`)
- `SAR_DEM_Fusion - Optical_Only`: **+0.1903** (95% CI: `[+0.1853, +0.1954]`)
- `DualFreq_SAR - C_Band_SAR`: **+0.0024** (95% CI: `[+0.0009, +0.0038]`)

*Note on coastal geomorphology:* Keta Lagoon, Songor Lagoon, and Lower Volta sit on flat coastal plains near sea level, making pure DEM elevation rank strongly discriminative when open water (`wc == 80`) is included. The harder test below removes open water entirely.

### 2. Hard Sub-Canopy Benchmark: Vegetated Wetlands & Mangroves Only (Excl. Open Water, `n=23,453 px`, `12.6%` positive)

| Sensor Suite | Features | AUC-ROC | PR-AUC | F1 | CSI | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full Fusion** | 20 | **0.959** | **0.728** | **0.754** | **0.605** | **0.056** | **0.044** |
| SAR + DEM Fusion | 17 | **0.959** | 0.726 | **0.754** | **0.605** | **0.056** | 0.045 |
| DEM Terrain Only | 7 | 0.948 | 0.656 | 0.682 | 0.518 | 0.078 | 0.072 |
| **Dual-Freq SAR (C + L)** | 10 | **0.806** | **0.515** | **0.528** | **0.359** | **0.116** | **0.145** |
| C-Band SAR (Sentinel-1 RTC) | 7 | 0.761 | 0.499 | 0.504 | 0.337 | 0.119 | 0.151 |
| Optical Only (Sentinel-2 L2A) | 3 | 0.682 | 0.413 | 0.227 | 0.128 | 0.244 | 0.302 |

Removing open water exposes the canopy-penetration physics clearly: adding **ALOS PALSAR L-band** to Sentinel-1 C-band boosts AUC-ROC by **+0.045** (`0.806` vs `0.761`), and `SAR + DEM` beats `Optical_Only` by **+0.277 AUC-ROC** and **4.7x CSI** (`0.605` vs `0.128`).

### 3. Multi-Model LOBO Comparison (`Full_Fusion`)

| Model | AUC-ROC | PR-AUC | F1 | CSI | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.988** | **0.980** | 0.925 | 0.861 | 0.041 | 0.023 |
| HistGradientBoosting | **0.988** | **0.980** | **0.931** | **0.871** | **0.040** | **0.019** |
| Random Forest | 0.985 | 0.975 | 0.923 | 0.857 | 0.043 | 0.032 |
| Logistic Regression | 0.972 | 0.939 | 0.879 | 0.784 | 0.065 | 0.050 |
| **FloodPatchCNN (9x9, PyTorch)** | 0.970 | 0.942 | 0.868 | 0.767 | 0.068 | 0.044 |

Per-basin held-out `FloodPatchCNN` AUC-ROC: `songor_ramsar_gh` **0.976**, `keta_lagoon_gh` **0.972**, `ankobra_basin_gh` **0.964**, `lower_volta_gh` **0.952** (mean **0.966**).

### 4. Shift-Weighted Conformal Uncertainty (Target = 90% Coverage)

| Held-Out Ghana Basin | Split Conformal | Mondrian Conformal | **Shift-Weighted Conformal** | Weighted Ambiguity |
|---|---:|---:|---:|---:|
| `ankobra_basin_gh` | 93.7% | 91.2% | **96.9%** | 3.2% |
| `keta_lagoon_gh` | 86.5% | 94.0% | **96.9%** | 3.4% |
| `lower_volta_gh` | 90.5% | 90.5% | **91.7%** | 0.0% |
| `songor_ramsar_gh` | 88.2% | 87.0% | **90.3%** | 0.0% |

Only **Shift-Weighted Conformal** achieves at least 90% empirical coverage on every held-out Ghana ecoregion (`90.3%` to `96.9%`) with at most `3.4%` ambiguous pixels.

## Publication Figures (300 dpi)

- `outputs/figures_ghana/gh_fig1_cloud_gap_vs_sar.png`: Optical cloud-mask gap vs. all-weather Sentinel-1 SAR
- `outputs/figures_ghana/gh_fig2_sensor_ablation_lobo.png`: All water/wetland/mangrove LOBO sensor ablation
- `outputs/figures_ghana/gh_fig3_model_comparison_cnn.png`: GBDTs vs. PyTorch `FloodPatchCNN` (9x9)
- `outputs/figures_ghana/gh_fig4_conformal_shift_uq.png`: Split, Mondrian, and Shift-Weighted conformal coverage
- `outputs/figures_ghana/gh_fig5_veg_wetland_penetration.png`: Hard vegetated wetland & mangrove-only benchmark (L-band advantage)

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q

# Re-run Ghana data streaming, zero-leakage LOBO benchmark, and figures
python3 scripts/fetch_ghana.py
python3 scripts/run_benchmark_ghana.py
python3 scripts/make_figures_ghana.py
```

Raw cached rasters (`data/cache_ghana/*.npz`) are excluded from version control and never redistributed.

## Author

Peter Aryee (BSc Geomatic Engineering, UMaT; `paryee.geospatial@gmail.com`)

## License

MIT License. See [LICENSE](LICENSE).
