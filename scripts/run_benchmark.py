"""Run end-to-end understory-flood benchmark and generate figures/tables."""

from pathlib import Path

import pandas as pd

from understory_flood.benchmark import load_basin_dataframe, run_all_benchmarks
from understory_flood.figures import (
    plot_fig1_study_sites,
    plot_fig2_optical_blindspot,
    plot_fig3_loso_ablation,
    plot_fig4_double_bounce,
    plot_fig5_conformal_coverage,
)
from understory_flood.sites import SITES


def main() -> None:
    cache_dir = Path("data/cache")
    tab_dir = Path("outputs/tables")
    fig_dir = Path("outputs/figures")
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    for name in SITES:
        p = cache_dir / f"{name}_30m.npz"
        if p.exists():
            d = load_basin_dataframe(p, site_name=name, sample_max=8000, seed=42)
            print(f"Loaded {name:16s}: {len(d):6d} valid px | wet={d['y_flood'].mean():.3f} | tall_forest={(d['stratum']==2).mean():.3f}")
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    print(f"\nTOTAL BENCHMARK PIXELS: {len(df):,} across {df['site'].nunique()} independent basins")

    res = run_all_benchmarks(df, alpha=0.10)
    res["ablation"].to_csv(tab_dir / "loso_ablation.csv", index=False)
    res["canopy_strata"].to_csv(tab_dir / "canopy_stratified_metrics.csv", index=False)
    res["conformal"].to_csv(tab_dir / "conformal_loso_metrics.csv", index=False)

    print("\n=== POOLED LOSO ABLATION (XGBoost) ===")
    p_sub = res["ablation"][(res["ablation"]["scheme"] == "LOSO_POOLED") & (res["ablation"]["model"] == "XGBoost")]
    print(p_sub[["feature_set", "auc_roc", "pr_auc", "f1", "csi", "recall", "brier"]].to_string(index=False))

    print("\n=== TALL FOREST (>=8 m) SUB-CANOPY DETECTION (LOSO) ===")
    s_sub = res["canopy_strata"][res["canopy_strata"]["stratum"] == "Tall Forest (>=8 m)"]
    print(s_sub[["feature_set", "n", "pos_rate", "auc_roc", "f1", "recall"]].to_string(index=False))

    print("\n=== CONFORMAL COVERAGE (SAR_LiDAR_Fusion, target 90%) ===")
    c_sub = res["conformal"][res["conformal"]["feature_set"] == "SAR_LiDAR_Fusion"]
    print(c_sub[["holdout", "method", "coverage_all", "coverage_wet", "coverage_dry", "ambiguous_frac"]].to_string(index=False))

    plot_fig1_study_sites(cache_dir, fig_dir)
    plot_fig2_optical_blindspot(res["canopy_strata"], fig_dir)
    plot_fig3_loso_ablation(res["ablation"], fig_dir)
    plot_fig4_double_bounce(df, fig_dir)
    plot_fig5_conformal_coverage(res["conformal"], fig_dir)
    print(f"\nSaved all 5 figures (PNG + PDF) to {fig_dir}")


if __name__ == "__main__":
    main()
