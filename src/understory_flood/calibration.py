"""Post-hoc probability calibration (Platt and temperature scaling) for cross-basin transfer."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing binary cross-entropy on logits."""
    z = _safe_logit(probs)
    y = np.asarray(y_true, dtype=np.float64)

    def nll(log_t: float) -> float:
        t = float(np.exp(log_t))
        p = np.clip(expit(z / t), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply learned scalar temperature scaling to probabilities."""
    z = _safe_logit(probs)
    return expit(z / max(float(temperature), 1e-3)).astype(np.float32)


def fit_apply_platt_shift(
    probs_ref: np.ndarray,
    target_prior: float,
    eps: float = 1e-5,
) -> np.ndarray:
    """Prior-shift logit adjustment aligning source predictions to a target basin prior.

    Useful when a CNN ranks pixels accurately within an unseen basin (high per-basin AUC)
    but exhibits a constant logit offset relative to the training ecoregions.
    """
    p = np.clip(np.asarray(probs_ref, dtype=np.float64), eps, 1.0 - eps)
    src_prior = float(np.clip(np.mean(p), eps, 1.0 - eps))
    tgt_prior = float(np.clip(target_prior, eps, 1.0 - eps))
    delta = logit(tgt_prior) - logit(src_prior)
    return expit(logit(p) + delta).astype(np.float32)
