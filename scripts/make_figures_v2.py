"""Generate 5 publication-grade 300 dpi figures from real v2 benchmark tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

PALETTE = {
    "nwi": "#0B5D6B",
    "jrc": "#D95F02",
    "blue": "#1F5A8A",
    "teal": "#1B9E77",
    "amber": "#E69F00",
    "purple": "#6A51A3",
    "red": "#B2182B",
    "gray": "#59636E",
}


def fig1_optical_blind_spot(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "optical_blind_spot_by_basin.csv")
    labels = [b.replace("_", " ").title() for b in df["basin"]]
    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    b1 = ax.bar(x - w / 2, df["nwi_pfo_tall_frac"] * 100, w, label="USFWS NWI PFO Forested Wetland", color=PALETTE["nwi"])
    b2 = ax.bar(x + w / 2, df["jrc_gsw_tall_frac"] * 100, w, label="Optical Landsat JRC GSW (>=5%)", color=PALETTE["jrc"])

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of Tall-Forest Pixels (HAG >= 8 m) [%]")
    ax.set_ylim(0, max(df["nwi_pfo_tall_frac"].max() * 116, 20))
    ax.set_title("Optical Under-Detection Under Tall Forest Canopy Across 4 US Ecoregions", pad=24)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig1_optical_blind_spot.png", dpi=300)
    plt.close(fig)


def fig2_sensor_ablation(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "v2_sensor_ablation_lobo.csv").sort_values("auc_roc", ascending=True)
    y = np.arange(len(df))
    colors = [
        PALETTE["teal"] if "Full" in s else PALETTE["blue"] if "SAR_LiDAR" in s else PALETTE["purple"] if "Dual" in s else PALETTE["gray"]
        for s in df["suite"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    axes[0].barh(y, df["auc_roc"], color=colors, height=0.62)
    for i, v in enumerate(df["auc_roc"]):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([s.replace("_", " ") for s in df["suite"]])
    axes[0].set_xlim(min(0.45, df["auc_roc"].min() - 0.05), min(1.0, df["auc_roc"].max() + 0.07))
    axes[0].set_xlabel("Leave-One-Basin-Out AUC-ROC")
    axes[0].set_title("Discrimination (AUC-ROC)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, df["pr_auc"], color=colors, height=0.62)
    for i, v in enumerate(df["pr_auc"]):
        axes[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(min(0.35, df["pr_auc"].min() - 0.05), min(1.0, df["pr_auc"].max() + 0.08))
    axes[1].set_xlabel("Leave-One-Basin-Out PR-AUC")
    axes[1].set_title("Precision-Recall (PR-AUC)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Cross-Ecoregion Sensor Ablation (Target: USFWS NWI Wetland)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "fig2_sensor_ablation_lobo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_canopy_strata(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "v2_canopy_strata_lobo.csv")
    x = np.arange(len(df))
    suites = [
        ("auc_Optical_Only", "Optical Only", PALETTE["jrc"]),
        ("auc_C_Band_SAR", "C-Band SAR", PALETTE["gray"]),
        ("auc_DualFreq_SAR", "Dual-Freq SAR (C+L)", PALETTE["purple"]),
        ("auc_SAR_LiDAR_Fusion", "SAR + LiDAR", PALETTE["blue"]),
        ("auc_Full_Fusion", "Full Fusion", PALETTE["teal"]),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for col, lbl, clr in suites:
        if col in df.columns:
            ax.plot(x, df[col], marker="o", linewidth=2.2, markersize=7, label=lbl, color=clr)
    ax.set_xticks(x)
    ax.set_xticklabels(df["stratum"])
    ax.set_ylabel("Leave-One-Basin-Out AUC-ROC")
    ax.set_title("Sensor Performance Stratified by LiDAR Canopy Height (HAG)")
    ax.legend(frameon=False, ncol=2, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig3_canopy_strata_auc.png", dpi=300)
    plt.close(fig)


def fig4_model_comparison(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "v2_model_comparison_lobo.csv").sort_values("auc_roc", ascending=True)
    y = np.arange(len(df))
    colors = [PALETTE["red"] if "CNN" in m else PALETTE["teal"] if "XGB" in m else PALETTE["blue"] for m in df["model"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(y, df["auc_roc"], color=colors, height=0.6)
    for i, (auc, brier) in enumerate(zip(df["auc_roc"], df["brier"])):
        ax.text(auc + 0.005, i, f"AUC {auc:.3f} | Brier {brier:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"])
    ax.set_xlim(min(0.45, df["auc_roc"].min() - 0.05), min(1.08, df["auc_roc"].max() + 0.14))
    ax.set_xlabel("Leave-One-Basin-Out AUC-ROC (Full Fusion)")
    ax.set_title("Tabular GBDTs vs. PyTorch Spatial Patch CNN (9x9 Context)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig4_model_comparison_cnn.png", dpi=300)
    plt.close(fig)


def fig5_conformal_uq(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "v2_conformal_lobo.csv")
    labels = [b.replace("_", " ").title() for b in df["basin"]]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.bar(x - w, df["scp_cov"] * 100, w, label="Split Conformal (SCP)", color=PALETTE["gray"])
    ax.bar(x, df["mondrian_cov_all"] * 100, w, label="Mondrian Conformal", color=PALETTE["blue"])
    ax.bar(x + w, df["weighted_cov"] * 100, w, label="Shift-Weighted Conformal", color=PALETTE["teal"])
    ax.axhline(90.0, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="Target Coverage (90%)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Empirical Coverage on Held-Out Basin [%]")
    ax.set_ylim(0, 108)
    ax.set_title("Conformal Prediction Coverage Under Cross-Ecoregion Domain Shift")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig5_conformal_shift_uq.png", dpi=300)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tables = root / "outputs" / "tables"
    out = root / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig1_optical_blind_spot(tables, out)
    fig2_sensor_ablation(tables, out)
    fig3_canopy_strata(tables, out)
    fig4_model_comparison(tables, out)
    fig5_conformal_uq(tables, out)
    print(f"[DONE] Saved 5 publication-grade 300 dpi figures to {out}")


if __name__ == "__main__":
    main()
