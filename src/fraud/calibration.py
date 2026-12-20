"""Probability calibration for scores inflated by class weighting or undersampling."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

METHODS = ("none", "sigmoid", "isotonic")
EPS = 1e-12

# Almost all scores sit near zero, so equal-width bins would put nearly every row in the first bin.
RELIABILITY_EDGES = (0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.0)


class Calibrator(Protocol):
    def predict(self, scores: np.ndarray) -> np.ndarray: ...


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class _Identity:
    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores, dtype=float)


class _Sigmoid:
    """Platt scaling: a one-feature logistic regression on the log-odds of the score."""

    def __init__(self, scores: np.ndarray, y: np.ndarray):
        # The default L2 penalty stays on: with one feature and thousands of rows it is negligible.
        self._lr = LogisticRegression(max_iter=1000).fit(logit(scores).reshape(-1, 1), y)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(logit(scores).reshape(-1, 1))[:, 1]


class _Isotonic:
    """A non-decreasing step function from score to observed fraud rate."""

    def __init__(self, scores: np.ndarray, y: np.ndarray):
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return self._iso.predict(np.asarray(scores, dtype=float))


def fit_calibrator(method: str, scores: np.ndarray, y: np.ndarray) -> Calibrator:
    if method == "none":
        return _Identity()
    if method == "sigmoid":
        return _Sigmoid(scores, y)
    if method == "isotonic":
        return _Isotonic(scores, y)
    raise ValueError(f"unknown calibration method: {method!r}; choose from {METHODS}")


def out_of_fold(
    method: str, scores: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0
) -> np.ndarray:
    """Calibrated probabilities where each row's calibrator never saw that row."""
    scores = np.asarray(scores, dtype=float)
    out = np.empty_like(scores)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_rows, held_rows in folds.split(scores.reshape(-1, 1), y):
        calibrator = fit_calibrator(method, scores[fit_rows], y[fit_rows])
        out[held_rows] = calibrator.predict(scores[held_rows])
    return out


def reliability_table(y: np.ndarray, p: np.ndarray, edges=RELIABILITY_EDGES) -> pd.DataFrame:
    """Per bin: row count, mean predicted probability and observed fraud rate."""
    bins = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = bins == b
        if mask.any():
            rows.append(
                {
                    "bin_low": edges[b],
                    "bin_high": edges[b + 1],
                    "n": int(mask.sum()),
                    "mean_predicted": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, edges=RELIABILITY_EDGES) -> float:
    """Row-weighted mean gap between predicted and observed rate over the bins."""
    table = reliability_table(y, p, edges)
    gap = (table["mean_predicted"] - table["observed_rate"]).abs()
    return float((gap * table["n"]).sum() / table["n"].sum())
