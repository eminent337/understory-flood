"""Conformal prediction sets and calibration diagnostics for sub-canopy flood mapping."""

from __future__ import annotations

import numpy as np


def split_conformal_threshold(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.10) -> float:
    """Compute finite-sample split conformal nonconformity quantile q_hat."""
    y_idx = np.asarray(y_cal, dtype=int)
    p_true = np.where(y_idx == 1, probs_cal, 1.0 - probs_cal)
    scores = 1.0 - p_true
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def mondrian_thresholds(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    alpha: float = 0.10,
) -> tuple[float, float]:
    """Class-conditional conformal thresholds (q0 for dry, q1 for wet/forested wetland)."""
    y_idx = np.asarray(y_cal, dtype=int)
    p0 = 1.0 - probs_cal[y_idx == 0]
    p1 = probs_cal[y_idx == 1]

    def _q(p_true: np.ndarray) -> float:
        scores = 1.0 - p_true
        n = len(scores)
        if n == 0:
            return 1.0
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    return _q(p0), _q(p1)


def weighted_conformal_threshold(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    weights_cal: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute covariate-shift-weighted conformal quantile (Tibshirani et al., 2019).

    Up-weights calibration samples whose feature/density ratio resembles the target basin.
    """
    y_idx = np.asarray(y_cal, dtype=int)
    p_true = np.where(y_idx == 1, probs_cal, 1.0 - probs_cal)
    scores = 1.0 - p_true
    w = np.clip(np.asarray(weights_cal, dtype=np.float64), 1e-6, None)
    w = w / np.sum(w)

    order = np.argsort(scores)
    scores_sorted = scores[order]
    cdf = np.cumsum(w[order])
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    idx = min(idx, len(scores_sorted) - 1)
    return float(scores_sorted[idx])


def prediction_set_stats(
    probs: np.ndarray,
    y_true: np.ndarray,
    q0: float,
    q1: float,
) -> dict[str, float]:
    """Evaluate empirical coverage, ambiguous-zone fraction, and empty-set fraction."""
    in0 = (1.0 - probs) >= (1.0 - q0)
    in1 = probs >= (1.0 - q1)
    y_idx = np.asarray(y_true, dtype=int)

    covered = np.where(y_idx == 1, in1, in0)
    set_size = in0.astype(int) + in1.astype(int)
    cov_pos = float(np.mean(in1[y_idx == 1])) if np.any(y_idx == 1) else float("nan")
    cov_neg = float(np.mean(in0[y_idx == 0])) if np.any(y_idx == 0) else float("nan")

    return {
        "coverage_all": float(np.mean(covered)),
        "coverage_wet": cov_pos,
        "coverage_dry": cov_neg,
        "ambiguous_frac": float(np.mean(set_size == 2)),
        "empty_frac": float(np.mean(set_size == 0)),
        "mean_set_size": float(np.mean(set_size)),
    }


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (ECE) on [0, 1]."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)
