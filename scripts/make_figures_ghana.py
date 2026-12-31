"""Generate 4 publication-grade 300 dpi figures for the Ghana-first understory-flood benchmark."""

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
    "sar": "#0B5D6B",
    "opt": "#D95F02",
    "blue": "#1F5A8A",
    "teal": "#1B9E77",
    "purple": "#6A51A3",
    "red": "#B2182B",
    "gray": "#59636E",
}

NAME_MAP = {
    "lower_volta_gh": "Lower Volta\n(Akosombo 2023)",
    "keta_lagoon_gh": "Keta Lagoon\nRamsar",
    "songor_ramsar_gh": "Songor Lagoon\nRamsar",
    "ankobra_basin_gh": "Lower Ankobra\nRainforest",
}


def fig1_cloud_and_sar_gap(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "ghana_cloud_and_blindspot_audit.csv")
    labels = [NAME_MAP.get(b, b) for b in df["basin"]]
    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    b1 = ax.bar(x - w / 2, df["s2_scl_masked_gap_pct"], w, label="Sentinel-2 Optical Cloud/SCL Gap (%)", color=PALETTE["opt"])
    b2 = ax.bar(x + w / 2, df["s1_sar_gap_pct"], w, label="Sentinel-1 C-Band SAR Gap (%)", color=PALETTE["sar"])

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Missing / Cloud-Masked Pixels [%]")
    ax.set_ylim(0, max(df["s2_scl_masked_gap_pct"].max() * 1.25, 25))
    ax.set_title("Optical Cloud-Cover Failure vs. All-Weather SAR Across Ghana (Sep-Nov 2023)", pad=32)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "gh_fig1_cloud_gap_vs_sar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_sensor_ablation(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "ghana_sensor_ablation_lobo.csv").sort_values("auc_roc", ascending=True)
    y = np.arange(len(df))
    colors = [
        PALETTE["teal"] if "Full" in s else PALETTE["blue"] if "SAR_DEM" in s else PALETTE["purple"] if "Dual" in s else PALETTE["gray"]
        for s in df["suite"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    axes[0].barh(y, df["auc_roc"], color=colors, height=0.62)
    for i, v in enumerate(df["auc_roc"]):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([s.replace("_", " ") for s in df["suite"]])
    axes[0].set_xlim(min(0.45, df["auc_roc"].min() - 0.05), min(1.03, df["auc_roc"].max() + 0.08))
    axes[0].set_xlabel("Leave-One-Basin-Out AUC-ROC")
    axes[0].set_title("Discrimination (AUC-ROC)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, df["pr_auc"], color=colors, height=0.62)
    for i, v in enumerate(df["pr_auc"]):
        axes[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(min(0.35, df["pr_auc"].min() - 0.05), min(1.03, df["pr_auc"].max() + 0.09))
    axes[1].set_xlabel("Leave-One-Basin-Out PR-AUC")
    axes[1].set_title("Precision-Recall (PR-AUC)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Ghana Cross-Ecoregion Sensor Ablation (Target: ESA WorldCover Water/Wetland/Mangrove)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "gh_fig2_sensor_ablation_lobo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_model_comparison(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "ghana_model_comparison_lobo.csv").sort_values("auc_roc", ascending=True)
    y = np.arange(len(df))
    colors = [PALETTE["red"] if "CNN" in m else PALETTE["teal"] if "XGB" in m else PALETTE["blue"] for m in df["model"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.barh(y, df["auc_roc"], color=colors, height=0.6)
    for i, (auc, brier) in enumerate(zip(df["auc_roc"], df["brier"])):
        ax.text(auc + 0.005, i, f"AUC {auc:.3f} | Brier {brier:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"])
    ax.set_xlim(min(0.45, df["auc_roc"].min() - 0.05), min(1.12, df["auc_roc"].max() + 0.16))
    ax.set_xlabel("Leave-One-Basin-Out AUC-ROC (Full Fusion)")
    ax.set_title("Ghana LOBO Models: GBDTs vs. PyTorch Patch CNN (9x9)", pad=12)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "gh_fig3_model_comparison_cnn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_conformal_uq(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "ghana_conformal_lobo.csv")
    labels = [NAME_MAP.get(b, b) for b in df["basin"]]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.bar(x - w, df["scp_cov"] * 100, w, label="Split Conformal (SCP)", color=PALETTE["gray"])
    ax.bar(x, df["mondrian_cov_all"] * 100, w, label="Mondrian Conformal", color=PALETTE["blue"])
    ax.bar(x + w, df["weighted_cov"] * 100, w, label="Shift-Weighted Conformal", color=PALETTE["teal"])
    ax.axhline(90.0, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="Target Coverage (90%)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Empirical Coverage on Held-Out Basin [%]")
    ax.set_ylim(0, 110)
    ax.set_title("Conformal Prediction Coverage Across Ghana Ecoregions (Target = 90%)", pad=42)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "gh_fig4_conformal_shift_uq.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_veg_wetland_penetration(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "ghana_veg_wetland_ablation_lobo.csv").sort_values("auc_roc", ascending=True)
    y = np.arange(len(df))
    colors = [
        PALETTE["teal"] if "Full" in s else PALETTE["blue"] if "SAR_DEM" in s else PALETTE["purple"] if "Dual" in s else PALETTE["opt"] if "Optical" in s else PALETTE["gray"]
        for s in df["suite"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), sharey=True)
    axes[0].barh(y, df["auc_roc"], color=colors, height=0.62)
    for i, v in enumerate(df["auc_roc"]):
        axes[0].text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([s.replace("_", " ") for s in df["suite"]])
    axes[0].set_xlim(0.55, 1.04)
    axes[0].set_xlabel("Leave-One-Basin-Out AUC-ROC")
    axes[0].set_title("Discrimination (AUC-ROC)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, df["csi"], color=colors, height=0.62)
    for i, v in enumerate(df["csi"]):
        axes[1].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(0.0, 0.72)
    axes[1].set_xlabel("Critical Success Index (CSI)")
    axes[1].set_title("Sub-Canopy Detection (CSI)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Hard Sub-Canopy Benchmark: Vegetated Wetlands & Mangroves Only (Excl. Open Water)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "gh_fig5_veg_wetland_penetration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tables = root / "outputs" / "tables_ghana"
    out = root / "outputs" / "figures_ghana"
    out.mkdir(parents=True, exist_ok=True)
    fig1_cloud_and_sar_gap(tables, out)
    fig2_sensor_ablation(tables, out)
    fig3_model_comparison(tables, out)
    fig4_conformal_uq(tables, out)
    fig5_veg_wetland_penetration(tables, out)
    print(f"[DONE] Saved 5 Ghana 300 dpi figures to {out}")


if __name__ == "__main__":
    main()
