"""Candidate models. Each one handles the class imbalance in a different way."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: BaseEstimator
    negatives_per_positive: int | None = None


def candidates(seed: int = 0) -> list[Candidate]:
    def logreg(class_weight):
        return make_pipeline(
            StandardScaler(), LogisticRegression(class_weight=class_weight, max_iter=2000)
        )

    def boosting(class_weight):
        # Early stopping is off: its random validation split would hold very few fraud rows.
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            class_weight=class_weight,
            random_state=seed,
        )

    return [
        Candidate("logreg", logreg(None)),
        Candidate("logreg_balanced", logreg("balanced")),
        Candidate("boosting", boosting(None)),
        Candidate("boosting_balanced", boosting("balanced")),
        Candidate("boosting_undersampled", boosting(None), negatives_per_positive=20),
    ]


def undersample(y: np.ndarray, negatives_per_positive: int, seed: int = 0) -> np.ndarray:
    """Return sorted row positions: every positive plus a random subset of negatives."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    keep = min(len(neg), negatives_per_positive * len(pos))
    return np.sort(np.concatenate([pos, rng.choice(neg, size=keep, replace=False)]))


def fit(candidate: Candidate, X: pd.DataFrame, y: np.ndarray, seed: int = 0) -> BaseEstimator:
    model = clone(candidate.estimator)
    if candidate.negatives_per_positive is not None:
        rows = undersample(y, candidate.negatives_per_positive, seed)
        X, y = X.iloc[rows], y[rows]
    return model.fit(X, y)


def fraud_score(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """The model's raw (uncalibrated) fraud probability for each row."""
    return model.predict_proba(X)[:, 1]


def fraud_log_odds(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """The raw score in log-odds."""
    # Not log(p / (1 - p)): for confident predictions p rounds to exactly 1.0.
    return model.decision_function(X)
