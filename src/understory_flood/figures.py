"""Publication-grade 300 dpi figures for understory-flood."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from understory_flood.sites import SITES

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

PALETTE = {
    "Optical_Only": "#E69F00",
    "C_Band_SAR": "#56B4E9",
    "DualFreq_SAR": "#0072B2",
    "LiDAR_Terrain_Only": "#009E73",
    "SAR_LiDAR_Fusion": "#D55E00",
    "Full_Fusion": "#1B2A4A",
}

LABELS = {
    "Optical_Only": "Optical Only (S2)",
    "C_Band_SAR": "C-Band SAR (S1)",
    "DualFreq_SAR": "C+L-Band SAR (S1+ALOS)",
    "LiDAR_Terrain_Only": "LiDAR Terrain (3DEP)",
    "SAR_LiDAR_Fusion": "SAR + LiDAR Fusion",
    "Full_Fusion": "Full Fusion (SAR+LiDAR+S2)",
}


def _save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_study_sites(cache_dir: Path, out_dir: Path) -> None:
    """3-basin overview: LiDAR DTM, canopy height (HAG), and independent JRC/WC inundation."""
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 9.2), constrained_layout=True)
    site_keys = ["congaree_sc", "roanoke_nc", "atchafalaya_la"]
    for row_i, key in enumerate(site_keys):
        d = np.load(cache_dir / f"{key}_30m.npz")
        dtm = d["dtm"]
        hag = d["hag_m"]
        jrc_occ = np.nan_to_num(d["jrc_occ"], nan=0.0)
        jrc_seas = np.nan_to_num(d["jrc_seas"], nan=0.0)
        wc = np.nan_to_num(d["worldcover"], nan=0.0)
        flood = ((jrc_occ >= 5) | (jrc_seas >= 1) | (wc == 80) | (wc == 90)).astype(float)
        flood[~np.isfinite(dtm)] = np.nan

        im0 = axes[row_i, 0].imshow(dtm, cmap="terrain")
        axes[row_i, 0].set_title(f"{SITES[key].display_name} ({SITES[key].state}): DTM (m)")
        fig.colorbar(im0, ax=axes[row_i, 0], fraction=0.046, pad=0.03)

        im1 = axes[row_i, 1].imshow(hag, cmap="YlGn", vmin=0, vmax=35)
        axes[row_i, 1].set_title("LiDAR Canopy Height HAG (m)")
        fig.colorbar(im1, ax=axes[row_i, 1], fraction=0.046, pad=0.03)

        im2 = axes[row_i, 2].imshow(flood, cmap="Blues", vmin=0, vmax=1)
        axes[row_i, 2].set_title("Reference Inundation / Wetland")
        fig.colorbar(im2, ax=axes[row_i, 2], fraction=0.046, pad=0.03, ticks=[0, 1])

        for ax in axes[row_i]:
            ax.set_xticks([])
            ax.set_yticks([])

    _save(fig, out_dir, "fig1_study_sites_overview")


def plot_fig2_optical_blindspot(stratum_df: pd.DataFrame, out_dir: Path) -> None:
    """Detection Recall & AUC-ROC stratified by airborne LiDAR canopy height."""
    strata = ["Open (0-2 m)", "Low/Shrub (2-8 m)", "Tall Forest (>=8 m)"]
    order = ["Optical_Only", "C_Band_SAR", "DualFreq_SAR", "LiDAR_Terrain_Only", "SAR_LiDAR_Fusion", "Full_Fusion"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)

    x = np.arange(len(strata))
    width = 0.13
    for i, fs in enumerate(order):
        sub = stratum_df[stratum_df["feature_set"] == fs].set_index("stratum")
        rec = [sub.loc[s, "recall"] if s in sub.index else np.nan for s in strata]
        auc = [sub.loc[s, "auc_roc"] if s in sub.index else np.nan for s in strata]
        offset = (i - (len(order) - 1) / 2.0) * width
        axes[0].bar(x + offset, rec, width=width, color=PALETTE[fs], label=LABELS[fs], edgecolor="white", linewidth=0.5)
        axes[1].bar(x + offset, auc, width=width, color=PALETTE[fs], label=LABELS[fs], edgecolor="white", linewidth=0.5)

    for ax, ylabel, title in [
        (axes[0], "Flood Detection Recall (LOSO)", "A. Recall Across Canopy Height Strata"),
        (axes[1], "AUC-ROC (LOSO)", "B. Discrimination Across Canopy Height Strata"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(strata, fontsize=9.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    _save(fig, out_dir, "fig2_optical_blindspot_physics")


def plot_fig3_loso_ablation(ablation_df: pd.DataFrame, out_dir: Path) -> None:
    """Pooled Leave-One-Site-Out (LOSO) sensor ablation comparison (XGBoost)."""
    order = ["Optical_Only", "C_Band_SAR", "DualFreq_SAR", "LiDAR_Terrain_Only", "SAR_LiDAR_Fusion", "Full_Fusion"]
    sub = ablation_df[(ablation_df["scheme"] == "LOSO_POOLED") & (ablation_df["model"] == "XGBoost")].set_index("feature_set")
    y_pos = np.arange(len(order))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), sharey=True, constrained_layout=True)
    for ax, col, title in [
        (axes[0], "auc_roc", "A. AUC-ROC (LOSO)"),
        (axes[1], "f1", "B. F1 Score (LOSO)"),
        (axes[2], "csi", "C. Critical Success Index (CSI)"),
    ]:
        vals = [sub.loc[k, col] if k in sub.index else np.nan for k in order]
        colors = [PALETTE[k] for k in order]
        bars = ax.barh(y_pos, vals, color=colors, edgecolor="white", height=0.62)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, 1.05)
        ax.set_title(title)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([LABELS[k] for k in order], fontsize=9.5)
    axes[0].invert_yaxis()
    _save(fig, out_dir, "fig3_sensor_ablation_loso")


def plot_fig4_double_bounce(df: pd.DataFrame, out_dir: Path) -> None:
    """Physical SAR backscatter signatures: dry upland forest vs. flooded understory vs. open water."""
    groups = [
        ("Open Water\n(HAG<2m, Wet)", (df["stratum"] == 0) & (df["y_flood"] == 1), "#0072B2"),
        ("Flooded Forest\n(HAG>=8m, Wet)", (df["stratum"] == 2) & (df["y_flood"] == 1), "#D55E00"),
        ("Dry Forest\n(HAG>=8m, Dry)", (df["stratum"] == 2) & (df["y_flood"] == 0), "#009E73"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), constrained_layout=True)
    for ax, col, title, xlabel in [
        (axes[0], "s1_dvv_db", "A. Sentinel-1 C-Band ΔVV (Wet - Dry)", "ΔVV Backscatter (dB)"),
        (axes[1], "alos_hh_db", "B. ALOS PALSAR L-Band HH", "HH Gamma0 (dB)"),
        (axes[2], "s2_mndwi", "C. Sentinel-2 Optical MNDWI", "MNDWI (Green - SWIR1) / (Green + SWIR1)"),
    ]:
        data = [df.loc[m, col].dropna().to_numpy() for _, m, _ in groups]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, tick_labels=[g[0] for g in groups], widths=0.55)
        for patch, (_, _, color) in zip(bp["boxes"], groups):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(title)
        ax.set_ylabel(xlabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=8.5)

    _save(fig, out_dir, "fig4_double_bounce_diagnostics")


def plot_fig5_conformal_coverage(conformal_df: pd.DataFrame, out_dir: Path) -> None:
    """Empirical conformal coverage and ambiguous-zone fraction across held-out basins."""
    sub = conformal_df[conformal_df["feature_set"] == "SAR_LiDAR_Fusion"].copy()
    sites = sorted(sub["holdout"].unique())
    x = np.arange(len(sites))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for i, (method, color) in enumerate([("SCP", "#0072B2"), ("Mondrian", "#D55E00")]):
        m = sub[sub["method"] == method].set_index("holdout")
        cov = [m.loc[s, "coverage_all"] if s in m.index else np.nan for s in sites]
        amb = [m.loc[s, "ambiguous_frac"] if s in m.index else np.nan for s in sites]
        off = (i - 0.5) * w
        axes[0].bar(x + off, cov, width=w, color=color, label=method)
        axes[1].bar(x + off, amb, width=w, color=color, label=method)

    axes[0].axhline(0.90, color="#222222", linestyle="--", linewidth=1.2, label="Nominal 90%")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SITES[s].display_name.split()[0] for s in sites])
    axes[0].set_ylabel("Empirical Coverage (LOSO)")
    axes[0].set_title("A. Conformal Coverage Under Basin Shift")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SITES[s].display_name.split()[0] for s in sites])
    axes[1].set_ylabel("Ambiguous Set Fraction ({Dry, Wet})")
    axes[1].set_title("B. Uncertain Flood-Boundary Fraction")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    _save(fig, out_dir, "fig5_conformal_uncertainty")
