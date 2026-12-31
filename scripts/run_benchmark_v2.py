"""Phase 3 & 4 multi-model, multi-ecoregion benchmark for understory-flood.

Evaluates:
  - 6 feature suites (Optical_Only, C_Band_SAR, DualFreq_SAR, LiDAR_Terrain_Only,
    SAR_LiDAR_Fusion, Full_Fusion)
  - 5 model families (LogReg, RandomForest, HistGradientBoosting, XGBoost,
    PyTorch FloodPatchCNN 9x9 spatial context)
  - Dual reference labels:
      1. Primary: Official USFWS NWI Wetland (PFO/PSS/PEM/Water; zero SAR/LiDAR leakage)
      2. Comparison: Optical Landsat JRC GSW (>= 5% occurrence) to quantify optical blind spot
  - Leave-One-Basin-Out (LOBO) cross-ecoregion transfer
  - 1,000 paired block-bootstrap 95% confidence intervals on delta AUC-ROC
  - Canopy-height stratified performance (0-2 m, 2-8 m, >=8 m)
  - Conformal prediction sets (Split, Mondrian, Covariate-Shift-Weighted) + ECE
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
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
from understory_flood.data_contracts import validate_basin_npz
from understory_flood.features import CANOPY_STRATA, FEATURE_SETS, canopy_stratum_index
from understory_flood.sites import SITES
from understory_flood.spatial_cnn import extract_patches, train_predict_patch_cnn

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def load_valid_basins(cache_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    basins: dict[str, dict[str, np.ndarray]] = {}
    for name in SITES:
        p = cache_dir / f"{name}_30m_v2.npz"
        if not p.exists():
            continue
        rep = validate_basin_npz(p, name)
        if not rep.passed:
            print(f"[SKIP FAIL CONTRACT] {name}: {rep.violations}")
            continue
        with np.load(p) as z:
            basins[name] = {k: z[k] for k in z.files}
        print(f"[LOAD PASS] {name} ({basins[name]['dtm'].shape})")
    return basins


def sample_basin_table(
    name: str,
    data: dict[str, np.ndarray],
    max_per_basin: int = 8000,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + abs(hash(name)) % 1000)
    hag = data["hag_m"]
    dtm = data["dtm"]
    nwi = data["nwi_cls"]
    jrc = np.nan_to_num(data["jrc_occ"], nan=0.0)
    s1 = data["s1_vv_wet_db"]

    valid = np.isfinite(dtm) & np.isfinite(hag) & np.isfinite(s1)
    rs, cs = np.where(valid)
    if len(rs) > max_per_basin:
        idx = rng.choice(len(rs), size=max_per_basin, replace=False)
        rs, cs = rs[idx], cs[idx]

    df = pd.DataFrame({"basin": name, "row": rs, "col": cs})
    for col in FEATURE_SETS["Full_Fusion"]:
        if col in data:
            df[col] = data[col][rs, cs].astype(np.float32)
    df["y_nwi"] = (nwi[rs, cs] > 0).astype(int)  # PFO/PSS/PEM/Water vs Upland
    df["y_pfo"] = (nwi[rs, cs] == 1).astype(int)  # Tall forested wetland specifically
    df["y_jrc"] = (jrc[rs, cs] >= 5).astype(int)  # Optical Landsat water occurrence
    df["stratum"] = canopy_stratum_index(hag[rs, cs])
    return df, rs, cs


def make_models(seed: int = 42) -> dict[str, object]:
    models: dict[str, object] = {
        "LogReg": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=5,
                class_weight="balanced", n_jobs=-1, random_state=seed,
            )),
        ]),
        "HistGB": HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.06, max_iter=220,
            class_weight="balanced", random_state=seed,
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=seed,
        )
    return models


def paired_bootstrap_ci(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            diffs[b] = np.nan
            continue
        diffs[b] = roc_auc_score(yb, p_a[idx]) - roc_auc_score(yb, p_b[idx])
    diffs = diffs[np.isfinite(diffs)]
    return (
        float(np.mean(diffs)),
        float(np.quantile(diffs, 0.025)),
        float(np.quantile(diffs, 0.975)),
    )


def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    ap = float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    pred = (p >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    csi = float(tp / max(tp + fp + fn, 1))
    return {
        "auc_roc": auc,
        "pr_auc": ap,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "csi": csi,
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(p, y),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cache_dir = root / "data" / "cache"
    out_tables = root / "outputs" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    basins = load_valid_basins(cache_dir)
    if len(basins) < 2:
        raise RuntimeError(f"Need >=2 valid basins, found {len(basins)}")

    # 1. Optical vs. USFWS NWI blind-spot audit per basin
    blind_rows = []
    dfs = []
    coords: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, data in basins.items():
        hag = data["hag_m"]
        nwi = data["nwi_cls"]
        jrc = np.nan_to_num(data["jrc_occ"], nan=0.0)
        tall = np.isfinite(hag) & (hag >= 8.0)
        pfo_tall = float((nwi[tall] == 1).mean()) if tall.any() else float("nan")
        jrc_tall = float((jrc[tall] >= 5).mean()) if tall.any() else float("nan")
        blind_rows.append({
            "basin": name,
            "tall_forest_px": int(tall.sum()),
            "nwi_pfo_tall_frac": pfo_tall,
            "jrc_gsw_tall_frac": jrc_tall,
            "optical_miss_ratio": (pfo_tall / max(jrc_tall, 1e-4)) if np.isfinite(pfo_tall) else float("nan"),
        })
        df, rs, cs = sample_basin_table(name, data)
        dfs.append(df)
        coords[name] = (rs, cs)

    blind_df = pd.DataFrame(blind_rows)
    blind_df.to_csv(out_tables / "optical_blind_spot_by_basin.csv", index=False)
    print("\n=== Optical Blind Spot Audit (Tall Forest HAG >= 8 m) ===")
    print(blind_df.to_string(index=False))

    full_df = pd.concat(dfs, ignore_index=True)
    basin_names = sorted(basins.keys())
    y_all = full_df["y_nwi"].to_numpy()

    # 2. Sensor-suite ablation (LOBO CV with HistGB)
    ablation_rows = []
    oof_suite: dict[str, np.ndarray] = {}
    for suite, cols in FEATURE_SETS.items():
        oof = np.zeros(len(full_df), dtype=np.float64)
        for held in basin_names:
            tr = full_df["basin"] != held
            te = full_df["basin"] == held
            clf = HistGradientBoostingClassifier(
                max_depth=6, learning_rate=0.06, max_iter=220,
                class_weight="balanced", random_state=42,
            )
            clf.fit(full_df.loc[tr, cols], full_df.loc[tr, "y_nwi"])
            oof[te] = clf.predict_proba(full_df.loc[te, cols])[:, 1]
        oof_suite[suite] = oof
        m = compute_metrics(y_all, oof)
        ablation_rows.append({"suite": suite, "n_features": len(cols), **m})

    ablation_df = pd.DataFrame(ablation_rows).sort_values("auc_roc", ascending=False)
    ablation_df.to_csv(out_tables / "v2_sensor_ablation_lobo.csv", index=False)
    print("\n=== LOBO Sensor-Suite Ablation (Target: USFWS NWI Wetland) ===")
    print(ablation_df.to_string(index=False))

    # Paired bootstrap CIs vs Optical_Only and C_Band_SAR
    boot = {}
    for a, b in [("Full_Fusion", "Optical_Only"), ("SAR_LiDAR_Fusion", "C_Band_SAR"), ("DualFreq_SAR", "C_Band_SAR")]:
        mean_d, lo, hi = paired_bootstrap_ci(y_all, oof_suite[a], oof_suite[b], n_boot=1000)
        boot[f"{a}_minus_{b}"] = {"delta_auc": mean_d, "ci95_low": lo, "ci95_high": hi}
    (out_tables / "v2_bootstrap_cis.json").write_text(json.dumps(boot, indent=2))
    print("\n=== 1,000 Paired Bootstrap Delta AUC-ROC ===")
    for k, v in boot.items():
        print(f"  {k:32s}: {v['delta_auc']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}]")

    # 3. Canopy-height stratified AUC (Optical vs DualFreq_SAR vs Full_Fusion)
    strata_rows = []
    for s_idx, (label, lo_h, hi_h) in enumerate(CANOPY_STRATA):
        mask = full_df["stratum"].to_numpy() == s_idx
        if mask.sum() < 50 or len(np.unique(y_all[mask])) < 2:
            continue
        row = {"stratum": label, "n_px": int(mask.sum()), "pos_rate": float(y_all[mask].mean())}
        for sname in ["Optical_Only", "C_Band_SAR", "DualFreq_SAR", "SAR_LiDAR_Fusion", "Full_Fusion"]:
            row[f"auc_{sname}"] = float(roc_auc_score(y_all[mask], oof_suite[sname][mask]))
        strata_rows.append(row)
    strata_df = pd.DataFrame(strata_rows)
    strata_df.to_csv(out_tables / "v2_canopy_strata_lobo.csv", index=False)
    print("\n=== Canopy-Height Stratified LOBO AUC-ROC ===")
    print(strata_df.to_string(index=False))

    # 4. Multi-model comparison (Full_Fusion LOBO + PyTorch FloodPatchCNN!)
    feat_cols = FEATURE_SETS["Full_Fusion"]
    model_rows = []
    best_oof = None
    best_auc = -1.0
    for mname, model in make_models().items():
        oof = np.zeros(len(full_df), dtype=np.float64)
        for held in basin_names:
            tr = full_df["basin"] != held
            te = full_df["basin"] == held
            model.fit(full_df.loc[tr, feat_cols], full_df.loc[tr, "y_nwi"])
            oof[te] = model.predict_proba(full_df.loc[te, feat_cols])[:, 1]
        m = compute_metrics(y_all, oof)
        model_rows.append({"model": mname, **m})
        if m["auc_roc"] > best_auc:
            best_auc = m["auc_roc"]
            best_oof = oof

    # PyTorch 9x9 spatial patch CNN (compact stratified subsample per basin for CPU speed)
    print("\n=== Training PyTorch FloodPatchCNN (9x9 spatial context, LOBO) ===")
    patch_dict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rng = np.random.default_rng(42)
    for name in basin_names:
        data = basins[name]
        stack = np.stack([data[c].astype(np.float32) for c in feat_cols], axis=0)
        sub = full_df[full_df["basin"] == name]
        if len(sub) > 2000:
            sub = sub.sample(n=2000, random_state=42)
        patches = extract_patches(stack, sub["row"].to_numpy(), sub["col"].to_numpy(), patch_size=9)
        patch_dict[name] = (patches, sub["y_nwi"].to_numpy())

    cnn_ys, cnn_ps = [], []
    for held in basin_names:
        X_tr = np.concatenate([patch_dict[b][0] for b in basin_names if b != held], axis=0)
        y_tr = np.concatenate([patch_dict[b][1] for b in basin_names if b != held], axis=0)
        X_te, y_te = patch_dict[held]
        p_te = train_predict_patch_cnn(X_tr, y_tr, X_te, epochs=10, batch_size=128, seed=42)
        cnn_ys.append(y_te)
        cnn_ps.append(p_te)
        print(f"  [CNN held={held:16s}] AUC={roc_auc_score(y_te, p_te):.3f}")
    m_cnn = compute_metrics(np.concatenate(cnn_ys), np.concatenate(cnn_ps))
    model_rows.append({"model": "FloodPatchCNN_9x9", **m_cnn})

    model_df = pd.DataFrame(model_rows).sort_values("auc_roc", ascending=False)
    model_df.to_csv(out_tables / "v2_model_comparison_lobo.csv", index=False)
    print("\n=== Multi-Model LOBO Comparison (Full_Fusion) ===")
    print(model_df.to_string(index=False))

    # 5. Conformal UQ comparison across basins (Split vs Mondrian vs Shift-Weighted)
    conf_rows = []
    assert best_oof is not None
    for held in basin_names:
        tr = (full_df["basin"] != held).to_numpy()
        te = (full_df["basin"] == held).to_numpy()
        p_cal, y_cal = best_oof[tr], y_all[tr]
        p_te, y_te = best_oof[te], y_all[te]

        # Split conformal
        q_scp = split_conformal_threshold(p_cal, y_cal, alpha=0.10)
        s_scp = prediction_set_stats(p_te, y_te, q_scp, q_scp)

        # Mondrian class-conditional
        q0_m, q1_m = mondrian_thresholds(p_cal, y_cal, alpha=0.10)
        s_m = prediction_set_stats(p_te, y_te, q0_m, q1_m)

        # Density-ratio covariate-shift weighted conformal
        X_cal = full_df.loc[tr, ["hag_m", "hand_proxy_m", "dtm_rank_norm"]].fillna(0.0).to_numpy()
        X_te_s = full_df.loc[te, ["hag_m", "hand_proxy_m", "dtm_rank_norm"]].fillna(0.0).to_numpy()
        dom_X = np.vstack([X_cal, X_te_s])
        dom_y = np.concatenate([np.zeros(len(X_cal)), np.ones(len(X_te_s))])
        dom_clf = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=300))])
        dom_clf.fit(dom_X, dom_y)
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
    conf_df.to_csv(out_tables / "v2_conformal_lobo.csv", index=False)
    print("\n=== Conformal UQ Coverage Under Cross-Basin Shift (Target = 90%) ===")
    print(conf_df.to_string(index=False))

    # Save OOF predictions for publication figures
    np.savez_compressed(
        out_tables / "v2_oof_predictions.npz",
        y_nwi=y_all,
        basin=full_df["basin"].to_numpy(),
        stratum=full_df["stratum"].to_numpy(),
        hag_m=full_df["hag_m"].to_numpy(),
        **{f"p_{k}": v for k, v in oof_suite.items()},
    )
    print("\n[DONE] All v2 benchmark tables saved to outputs/tables/")


if __name__ == "__main__":
    main()
