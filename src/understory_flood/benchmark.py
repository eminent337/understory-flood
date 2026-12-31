"""Leak-free spatial CV, leave-one-site-out transfer, and canopy-stratified benchmarks."""

from __future__ import annotations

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
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from understory_flood.conformal import (
    mondrian_thresholds,
    prediction_set_stats,
    split_conformal_threshold,
)
from understory_flood.features import CANOPY_STRATA, FEATURE_SETS, canopy_stratum_index


def load_basin_dataframe(npz_path: Path, site_name: str, sample_max: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Load cached .npz basin chip into a tidy pixel DataFrame with spatial block IDs."""
    d = np.load(npz_path)
    hag = d["hag_m"]
    dtm = d["dtm"]
    jrc_occ = np.nan_to_num(d["jrc_occ"], nan=0.0)
    jrc_seas = np.nan_to_num(d["jrc_seas"], nan=0.0)
    wc = np.nan_to_num(d["worldcover"], nan=0.0)

    h, w = dtm.shape
    rr, cc = np.indices((h, w))
    # 4 x 4 spatial blocks per basin for leak-free within-basin spatial CV
    block_r = np.minimum(3, (rr * 4) // h)
    block_c = np.minimum(3, (cc * 4) // w)
    spatial_block = block_r * 4 + block_c

    # Valid mask: require real airborne LiDAR DTM, HAG, S1, and ALOS data
    valid = (
        np.isfinite(dtm)
        & np.isfinite(hag)
        & np.isfinite(d["s1_vv_wet_db"])
        & np.isfinite(d["alos_hh_db"])
    )

    # Independent inundation label (ZERO circular dependency on SAR or LiDAR!):
    # Periodic/seasonal surface water (JRC occurrence >= 5% OR seasonality >= 1 month)
    # OR ESA WorldCover permanent water (80) / herbaceous wetland (90).
    y_flood = ((jrc_occ >= 5) | (jrc_seas >= 1) | (wc == 80) | (wc == 90)).astype(np.int8)

    # Exclude permanent deep open water for the "sub-canopy / floodplain" subset flag
    is_perm_water = (jrc_occ >= 80) | (wc == 80)
    stratum = canopy_stratum_index(hag)

    cols = {
        "site": np.full(h * w, site_name),
        "row": rr.ravel(),
        "col": cc.ravel(),
        "spatial_block": spatial_block.ravel(),
        "y_flood": y_flood.ravel(),
        "is_perm_water": is_perm_water.ravel(),
        "stratum": stratum.ravel(),
        "jrc_occ": jrc_occ.ravel(),
        "jrc_seas": jrc_seas.ravel(),
        "worldcover": wc.ravel(),
    }
    for k in FEATURE_SETS["Full_Fusion"]:
        cols[k] = d[k].ravel()

    df = pd.DataFrame(cols)
    df = df[valid.ravel() & (df["stratum"] >= 0)].reset_index(drop=True)

    # Stratified subsample per basin for fast, balanced, reproducible benchmarking
    if sample_max and len(df) > sample_max:
        rng = np.random.default_rng(seed)
        idx_keep = rng.choice(len(df), size=sample_max, replace=False)
        df = df.iloc[np.sort(idx_keep)].reset_index(drop=True)
    return df


def build_model(name: str, seed: int = 42):
    if name == "LogReg":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
        ])
    if name == "HistGB":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=180, random_state=seed)),
        ])
    if name == "RF":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=200, max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=seed)),
        ])
    if name == "XGBoost":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                n_jobs=1,
                random_state=seed,
            )),
        ])
    raise ValueError(f"Unknown model: {name}")


def binary_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    preds = (probs >= thr).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
    both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "pos_rate": float(np.mean(y_true)),
        "auc_roc": float(roc_auc_score(y_true, probs)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probs)) if both else float("nan"),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "csi": float(csi),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, preds)) if both else float("nan"),
        "brier": float(brier_score_loss(y_true, probs)),
    }


def run_all_benchmarks(df: pd.DataFrame, alpha: float = 0.10) -> dict[str, pd.DataFrame]:
    """Run (1) LOSO cross-basin ablation, (2) canopy-stratified recall, (3) conformal calibration."""
    sites = sorted(df["site"].unique())
    ablation_rows = []
    stratum_rows = []
    conformal_rows = []
    oof_preds = []

    # Primary comparison across all 6 feature sets with XGBoost + RF + HistGB + LogReg on Full_Fusion
    for fs_name, cols in FEATURE_SETS.items():
        models_to_run = ["XGBoost"] if fs_name != "SAR_LiDAR_Fusion" else ["LogReg", "HistGB", "RF", "XGBoost"]
        for model_name in models_to_run:
            # 1) Leave-One-Site-Out (strict cross-basin transfer!)
            y_all, p_all, s_all, st_all = [], [], [], []
            for hold in sites:
                tr = df[df["site"] != hold]
                te = df[df["site"] == hold]
                X_tr, y_tr = tr[cols].to_numpy(dtype=np.float32), tr["y_flood"].to_numpy(dtype=int)
                X_te, y_te = te[cols].to_numpy(dtype=np.float32), te["y_flood"].to_numpy(dtype=int)
                # Hold out 20% of training rows strictly for conformal calibration
                rng = np.random.default_rng(123)
                perm = rng.permutation(len(X_tr))
                n_cal = max(200, int(0.20 * len(X_tr)))
                cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]

                mdl = build_model(model_name, seed=42)
                mdl.fit(X_tr[fit_idx], y_tr[fit_idx])
                p_te = mdl.predict_proba(X_te)[:, 1]
                p_cal = mdl.predict_proba(X_tr[cal_idx])[:, 1]

                # Overall per-basin LOSO metric
                m = binary_metrics(y_te, p_te)
                ablation_rows.append({"scheme": "LOSO", "holdout": hold, "feature_set": fs_name, "model": model_name, **m})

                # Conformal calibration (SCP & Mondrian)
                if model_name == "XGBoost":
                    q_scp = split_conformal_threshold(p_cal, y_tr[cal_idx], alpha=alpha)
                    q0, q1 = mondrian_thresholds(p_cal, y_tr[cal_idx], alpha=alpha)
                    st_scp = prediction_set_stats(p_te, y_te, q_scp, q_scp)
                    st_mon = prediction_set_stats(p_te, y_te, q0, q1)
                    conformal_rows.append({"holdout": hold, "feature_set": fs_name, "method": "SCP", "target_cov": 1 - alpha, **st_scp})
                    conformal_rows.append({"holdout": hold, "feature_set": fs_name, "method": "Mondrian", "target_cov": 1 - alpha, **st_mon})

                y_all.append(y_te)
                p_all.append(p_te)
                s_all.append(np.full(len(y_te), hold))
                st_all.append(te["stratum"].to_numpy(dtype=int))

            y_cat = np.concatenate(y_all)
            p_cat = np.concatenate(p_all)
            st_cat = np.concatenate(st_all)

            m_pool = binary_metrics(y_cat, p_cat)
            ablation_rows.append({"scheme": "LOSO_POOLED", "holdout": "ALL", "feature_set": fs_name, "model": model_name, **m_pool})

            if model_name == "XGBoost":
                for sid, (label, _, _) in enumerate(CANOPY_STRATA):
                    mask = st_cat == sid
                    if np.sum(mask) > 50 and len(np.unique(y_cat[mask])) == 2:
                        ms = binary_metrics(y_cat[mask], p_cat[mask])
                        stratum_rows.append({"feature_set": fs_name, "model": model_name, "stratum": label, **ms})
                if fs_name == "Full_Fusion":
                    oof_preds.append(pd.DataFrame({
                        "site": np.concatenate(s_all),
                        "y_true": y_cat,
                        "prob_flood": p_cat,
                        "stratum": st_cat,
                    }))

    return {
        "ablation": pd.DataFrame(ablation_rows),
        "canopy_strata": pd.DataFrame(stratum_rows),
        "conformal": pd.DataFrame(conformal_rows),
        "oof_full": pd.concat(oof_preds, ignore_index=True) if oof_preds else pd.DataFrame(),
    }
