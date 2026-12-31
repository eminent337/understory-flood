"""Conformal prediction sets for calibrated flood-mapping uncertainty."""

from __future__ import annotations

import numpy as np


def split_conformal_threshold(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.10) -> float:
    """Compute finite-sample split conformal nonconformity quantile q_hat.

    Nonconformity score: s_i = 1 - P(y_i | x_i).
    A label c in {0, 1} is included in the prediction set iff P(c | x) >= 1 - q_hat.
    """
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
    """Class-conditional conformal thresholds (q0 for dry, q1 for inundated)."""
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
