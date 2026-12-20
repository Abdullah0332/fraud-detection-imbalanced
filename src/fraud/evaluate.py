"""Ranking metrics, confusion counts and bootstrap confidence intervals."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .calibration import expected_calibration_error


def ranking_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
    }


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Metrics that judge the probabilities themselves and not only the ranking."""
    return {
        "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def confusion(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    flagged = np.asarray(flagged, dtype=bool)
    tp = int(((y == 1) & flagged).sum())
    fp = int(((y == 0) & flagged).sum())
    fn = int(((y == 1) & ~flagged).sum())
    tn = int(((y == 0) & ~flagged).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        # Precision of "flag nothing" is undefined; report None instead of a made-up 0 or 1.
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def bootstrap_ci(
    statistic: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for statistic(*arrays) over rows; the first array is the labels."""
    rng = np.random.default_rng(seed)
    y = arrays[0]
    n = len(y)
    values = []
    while len(values) < n_boot:
        rows = rng.integers(0, n, size=n)
        if y[rows].sum() == 0:
            continue  # ranking metrics are undefined without a fraud row
        values.append(statistic(*(a[rows] for a in arrays)))
    alpha = (1 - level) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    return float(low), float(high)
