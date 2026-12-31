"""Ghana-first Leave-One-Basin-Out (LOBO) sub-canopy flood & wetland benchmark.

Evaluates 4 Ghanaian wetland and floodplain ecoregions:
  - lower_volta_gh (2023 Akosombo Dam Spillage: Mepe-Sogakope)
  - keta_lagoon_gh (Keta Lagoon Complex Ramsar Site)
  - songor_ramsar_gh (Songor Lagoon Ramsar Site, Ada Foah)
  - ankobra_basin_gh (Lower Ankobra Tropical Rainforest Floodplain)

Reference target (zero SAR/optical-flood input):
  - ESA WorldCover Water/Wetland/Mangrove classes {80, 90, 95} vs non-water land.
  - Also audits Sentinel-2 rainy-season cloud-mask gap (%) and optical JRC GSW
    under-detection beneath mangroves & herbaceous wetlands (classes {90, 95}).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from understory_flood.conformal import (
    expected_calibration_error,
    mondrian_thresholds,
    prediction_set_stats,
    split_conformal_threshold,
    weighted_conformal_threshold,
)
from understory_flood.features import compute_terrain_indices
from understory_flood.spatial_cnn import extract_patches, train_predict_patch_cnn

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

GH_SUITES: dict[str, list[str]] = {
    "Optical_Only": ["s2_ndvi", "s2_ndwi", "s2_mndwi"],
    "DEM_Terrain_Only": ["dtm_rel_local", "dtm_rel_basin", "dtm_rank_norm", "hand_proxy_m", "dtm_slope_deg", "dtm_curv", "twi_proxy"],
    "C_Band_SAR": ["s1_vv_wet_db", "s1_vh_wet_db", "s1_vv_dry_db", "s1_vh_dry_db", "s1_dvv_db", "s1_dvh_db", "s1_vv_vh_wet_db"],
    "DualFreq_SAR": ["s1_vv_wet_db", "s1_vh_wet_db", "s1_vv_dry_db", "s1_vh_dry_db", "s1_dvv_db", "s1_dvh_db", "s1_vv_vh_wet_db", "alos_hh_db", "alos_hv_db", "alos_hh_hv_db"],
    "SAR_DEM_Fusion": [
        "s1_vv_wet_db", "s1_vh_wet_db", "s1_vv_dry_db", "s1_vh_dry_db",
        "s1_dvv_db", "s1_dvh_db", "s1_vv_vh_wet_db",
        "alos_hh_db", "alos_hv_db", "alos_hh_hv_db",
        "dtm_rel_local", "dtm_rel_basin", "dtm_rank_norm",
        "hand_proxy_m", "dtm_slope_deg", "dtm_curv", "twi_proxy",
    ],
    "Full_Fusion": [
        "s2_ndvi", "s2_ndwi", "s2_mndwi",
        "s1_vv_wet_db", "s1_vh_wet_db", "s1_vv_dry_db", "s1_vh_dry_db",
        "s1_dvv_db", "s1_dvh_db", "s1_vv_vh_wet_db",
        "alos_hh_db", "alos_hv_db", "alos_hh_hv_db",
        "dtm_rel_local", "dtm_rel_basin", "dtm_rank_norm",
        "hand_proxy_m", "dtm_slope_deg", "dtm_curv", "twi_proxy",
    ],
}


def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    ap = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    pred = (p >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {
        "auc_roc": auc,
        "pr_auc": ap,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "csi": float(tp / max(tp + fp + fn, 1)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(p, y),
    }


def paired_bootstrap_ci(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        diffs[b] = roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx]) if yb.min() != yb.max() else np.nan
    diffs = diffs[np.isfinite(diffs)]
    return float(np.mean(diffs)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs" / "basins_ghana.yaml").read_text())["basins"]
    cache_dir = root / "data" / "cache_ghana"
    out_tables = root / "outputs" / "tables_ghana"
    out_tables.mkdir(parents=True, exist_ok=True)

    basins: dict[str, dict[str, np.ndarray]] = {}
    for name in cfg:
        p = cache_dir / f"{name}_30m_gh.npz"
        if p.exists():
            with np.load(p) as z:
                d = {k: z[k] for k in z.files}
            # Strictly label-free terrain recomputation (channel_mask=None: pure DEM p10 drainage;
            # zero WorldCover and zero JRC leakage into HAND or terrain indices!)
            clean_terrain = compute_terrain_indices(d["dtm"], pixel_size_m=30.0, channel_mask=None)
            for k, v in clean_terrain.items():
                d[k] = v.astype(np.float32)
            basins[name] = d
            print(f"[LOAD zero-leak] {name} shape={d['dtm'].shape}")

    if len(basins) < 2:
        raise RuntimeError(f"Need >=2 Ghana basins cached, found {len(basins)}")

    # 1. Ghana Optical Cloud-Gap & Vegetated-Wetland Blind-Spot Audit
    audit_rows = []
    dfs = []
    rng = np.random.default_rng(42)
    for name, data in basins.items():
        wc = data["worldcover"]
        jrc = np.nan_to_num(data["jrc_occ"], nan=0.0)
        dtm = data["dtm"]
        s1 = data["s1_vv_wet_db"]
        s2_ndwi = data["s2_ndwi"]

        valid_all = np.isfinite(dtm) & np.isfinite(s1) & np.isfinite(wc)
        veg_wet = valid_all & np.isin(wc, [90, 95])  # Herbaceous wetland & Mangrove
        any_wet = valid_all & np.isin(wc, [80, 90, 95])
        s2_gap = float((~np.isfinite(s2_ndwi[valid_all])).mean()) if valid_all.any() else float("nan")
        s1_gap = float((~np.isfinite(s1[valid_all])).mean()) if valid_all.any() else 0.0
        jrc_veg_det = float((jrc[veg_wet] >= 5).mean()) if veg_wet.any() else float("nan")
        scene_cloud = float(data["s2_scene_cloud_mean"][0]) if "s2_scene_cloud_mean" in data else float("nan")

        audit_rows.append({
            "basin": name,
            "s2_scene_cloud_pct": scene_cloud,
            "s2_scl_masked_gap_pct": s2_gap * 100.0,
            "s1_sar_gap_pct": s1_gap * 100.0,
            "wc_wetland_mangrove_px": int(veg_wet.sum()),
            "wc_all_water_wet_frac": float(any_wet.mean()) if valid_all.any() else float("nan"),
            "jrc_detected_veg_wet_pct": jrc_veg_det * 100.0 if np.isfinite(jrc_veg_det) else float("nan"),
            "veg_wet_missed_by_jrc_pct": (1.0 - jrc_veg_det) * 100.0 if np.isfinite(jrc_veg_det) else float("nan"),
        })

        rs, cs = np.where(valid_all)
        if len(rs) > 8000:
            idx = rng.choice(len(rs), size=8000, replace=False)
            rs, cs = rs[idx], cs[idx]
        df = pd.DataFrame({"basin": name, "row": rs, "col": cs})
        for col in GH_SUITES["Full_Fusion"]:
            df[col] = data[col][rs, cs].astype(np.float32)
        df["y_wet"] = np.isin(wc[rs, cs], [80, 90, 95]).astype(int)
        df["wc_cls"] = wc[rs, cs].astype(int)
        dfs.append(df)

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out_tables / "ghana_cloud_and_blindspot_audit.csv", index=False)
    print("\n=== Ghana Optical Cloud-Gap & Vegetated-Wetland Blind-Spot Audit ===")
    print(audit_df.to_string(index=False))

    full_df = pd.concat(dfs, ignore_index=True)
    basin_names = sorted(basins.keys())
    y_all = full_df["y_wet"].to_numpy()
    print(f"\nTotal sampled Ghana px: {len(full_df):,} | positive (water/wetland/mangrove) rate: {y_all.mean()*100:.1f}%")

    # 2. Sensor-Suite Ablation (LOBO CV) - reuse if already computed cleanly
    ablation_path = out_tables / "ghana_sensor_ablation_lobo.csv"
    boot_path = out_tables / "ghana_bootstrap_cis.json"
    if ablation_path.exists() and boot_path.exists():
        print("[SKIP] Reusing existing zero-leakage ghana_sensor_ablation_lobo.csv and ghana_bootstrap_cis.json")
    else:
        ablation_rows = []
        oof_suite: dict[str, np.ndarray] = {}
        for suite, cols in GH_SUITES.items():
            oof = np.zeros(len(full_df), dtype=np.float64)
            for held in basin_names:
                tr = full_df["basin"] != held
                te = full_df["basin"] == held
                clf = HistGradientBoostingClassifier(
                    max_depth=6, learning_rate=0.06, max_iter=220,
                    class_weight="balanced", random_state=42,
                )
                clf.fit(full_df.loc[tr, cols], full_df.loc[tr, "y_wet"])
                oof[te] = clf.predict_proba(full_df.loc[te, cols])[:, 1]
            oof_suite[suite] = oof
            ablation_rows.append({"suite": suite, "n_features": len(cols), **compute_metrics(y_all, oof)})

        ablation_df = pd.DataFrame(ablation_rows).sort_values("auc_roc", ascending=False)
        ablation_df.to_csv(ablation_path, index=False)
        print("\n=== Ghana LOBO Sensor-Suite Ablation (ESA WorldCover Water/Wetland/Mangrove) ===")
        print(ablation_df.to_string(index=False))

        boot = {}
        for a, b in [("SAR_DEM_Fusion", "Optical_Only"), ("Full_Fusion", "Optical_Only"), ("DualFreq_SAR", "C_Band_SAR")]:
            md, lo, hi = paired_bootstrap_ci(y_all, oof_suite[a], oof_suite[b], n_boot=1000)
            boot[f"{a}_minus_{b}"] = {"delta_auc": md, "ci95_low": lo, "ci95_high": hi}
        boot_path.write_text(json.dumps(boot, indent=2))
        print("\n=== Ghana 1,000 Paired Bootstrap Delta AUC-ROC ===")
        for k, v in boot.items():
            print(f"  {k:32s}: {v['delta_auc']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}]")

    # 3. Multi-Model LOBO Comparison (Full_Fusion + PyTorch FloodPatchCNN 9x9!)
    feat_cols = GH_SUITES["Full_Fusion"]
    models: dict[str, object] = {
        "LogReg": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42))]),
        "HistGB": HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=220, class_weight="balanced", random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=42)

    model_rows = []
    best_oof = None
    best_auc = -1.0
    for mname, model in models.items():
        oof = np.zeros(len(full_df), dtype=np.float64)
        for held in basin_names:
            tr = full_df["basin"] != held
            te = full_df["basin"] == held
            model.fit(full_df.loc[tr, feat_cols], full_df.loc[tr, "y_wet"])
            oof[te] = model.predict_proba(full_df.loc[te, feat_cols])[:, 1]
        m = compute_metrics(y_all, oof)
        model_rows.append({"model": mname, **m})
        if m["auc_roc"] > best_auc:
            best_auc = m["auc_roc"]
            best_oof = oof

    print("\n=== Training PyTorch FloodPatchCNN (9x9 spatial context, Ghana LOBO) ===")
    patch_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in basin_names:
        data = basins[name]
        stack = np.stack([data[c].astype(np.float32) for c in feat_cols], axis=0)
        sub = full_df[full_df["basin"] == name]
        if len(sub) > 1000:
            sub = sub.sample(n=1000, random_state=42)
        patches = extract_patches(stack, sub["row"].to_numpy(), sub["col"].to_numpy(), patch_size=9)
        patch_dict[name] = (patches, sub["y_wet"].to_numpy())

    cnn_ys, cnn_ps = [], []
    cnn_per_basin = {}
    for held in basin_names:
        X_tr = np.concatenate([patch_dict[b][0] for b in basin_names if b != held], axis=0)
        y_tr = np.concatenate([patch_dict[b][1] for b in basin_names if b != held], axis=0)
        X_te, y_te = patch_dict[held]
        p_te = train_predict_patch_cnn(X_tr, y_tr, X_te, epochs=8, batch_size=128, seed=42)
        cnn_ys.append(y_te)
        cnn_ps.append(p_te)
        auc_b = float(roc_auc_score(y_te, p_te)) if len(np.unique(y_te)) > 1 else float("nan")
        cnn_per_basin[held] = auc_b
        print(f"  [CNN held={held:18s}] AUC={auc_b:.3f}")
    (out_tables / "ghana_cnn_per_basin.json").write_text(json.dumps(cnn_per_basin, indent=2))
    model_rows.append({"model": "FloodPatchCNN_9x9", **compute_metrics(np.concatenate(cnn_ys), np.concatenate(cnn_ps))})

    model_df = pd.DataFrame(model_rows).sort_values("auc_roc", ascending=False)
    model_df.to_csv(out_tables / "ghana_model_comparison_lobo.csv", index=False)
    print("\n=== Ghana Multi-Model LOBO Comparison (Full_Fusion) ===")
    print(model_df.to_string(index=False))

    # 4. Conformal UQ Coverage Across Ghana Ecoregions (Target = 90%)
    conf_rows = []
    assert best_oof is not None
    for held in basin_names:
        tr = (full_df["basin"] != held).to_numpy()
        te = (full_df["basin"] == held).to_numpy()
        p_cal, y_cal = best_oof[tr], y_all[tr]
        p_te, y_te = best_oof[te], y_all[te]

        q_scp = split_conformal_threshold(p_cal, y_cal, alpha=0.10)
        s_scp = prediction_set_stats(p_te, y_te, q_scp, q_scp)

        q0_m, q1_m = mondrian_thresholds(p_cal, y_cal, alpha=0.10)
        s_m = prediction_set_stats(p_te, y_te, q0_m, q1_m)

        X_cal = full_df.loc[tr, ["hand_proxy_m", "dtm_rank_norm", "twi_proxy"]].fillna(0.0).to_numpy()
        X_te_s = full_df.loc[te, ["hand_proxy_m", "dtm_rank_norm", "twi_proxy"]].fillna(0.0).to_numpy()
        dom_clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=300))])
        dom_clf.fit(np.vstack([X_cal, X_te_s]), np.concatenate([np.zeros(len(X_cal)), np.ones(len(X_te_s))]))
        p_dom = np.clip(dom_clf.predict_proba(X_cal)[:, 1], 0.05, 0.95)
        w_cal = (p_dom / (1.0 - p_dom)) * (len(X_cal) / max(len(X_te_s), 1))
        q_w = weighted_conformal_threshold(p_cal, y_cal, w_cal, alpha=0.10)
        s_w = prediction_set_stats(p_te, y_te, q_w, q_w)

        conf_rows.append({
            "basin": held,
            "scp_cov": s_scp["coverage_all"],
            "scp_ambig": s_scp["ambiguous_frac"],
            "mondrian_cov_all": s_m["coverage_all"],
            "mondrian_cov_wet": s_m["coverage_wet"],
            "mondrian_ambig": s_m["ambiguous_frac"],
            "weighted_cov": s_w["coverage_all"],
            "weighted_ambig": s_w["ambiguous_frac"],
        })
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(out_tables / "ghana_conformal_lobo.csv", index=False)
    print("\n=== Ghana Conformal UQ Coverage Under Cross-Ecoregion Shift (Target = 90%) ===")
    print(conf_df.to_string(index=False))

    # 5. Hard Sub-Canopy / Vegetated Wetland & Mangrove ONLY (exclude open water wc==80!)
    vw_df = full_df[full_df["wc_cls"] != 80].copy()
    vw_df["y_vw"] = vw_df["wc_cls"].isin([90, 95]).astype(int)
    y_vw = vw_df["y_vw"].to_numpy()
    vw_rows = []
    for suite, cols in GH_SUITES.items():
        oof_vw = np.zeros(len(vw_df), dtype=np.float64)
        for held in basin_names:
            tr = vw_df["basin"] != held
            te = vw_df["basin"] == held
            if te.sum() == 0 or vw_df.loc[tr, "y_vw"].nunique() < 2:
                continue
            clf = HistGradientBoostingClassifier(
                max_depth=6, learning_rate=0.06, max_iter=220,
                class_weight="balanced", random_state=42,
            )
            clf.fit(vw_df.loc[tr, cols], vw_df.loc[tr, "y_vw"])
            oof_vw[te] = clf.predict_proba(vw_df.loc[te, cols])[:, 1]
        vw_rows.append({"suite": suite, "n_features": len(cols), **compute_metrics(y_vw, oof_vw)})
    vw_res = pd.DataFrame(vw_rows).sort_values("auc_roc", ascending=False)
    vw_res.to_csv(out_tables / "ghana_veg_wetland_ablation_lobo.csv", index=False)
    print(f"\n=== Ghana Hard Vegetated Wetland / Mangrove ONLY (excl. open water, n={len(vw_df):,}, pos={y_vw.mean()*100:.1f}%) ===")
    print(vw_res.to_string(index=False))
    print("\n[DONE] All zero-leakage Ghana benchmark tables saved to outputs/tables_ghana/")


if __name__ == "__main__":
    main()
