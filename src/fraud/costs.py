"""Cost model and decision rules: a flagged row costs review_cost, a missed fraud its amount."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    review_cost: float

    def total(self, y: np.ndarray, flagged: np.ndarray, amount: np.ndarray) -> float:
        flagged = np.asarray(flagged, dtype=bool)
        missed_fraud = (y == 1) & ~flagged
        return float(self.review_cost * flagged.sum() + amount[missed_fraud].sum())


# A threshold no probability can reach, meaning "flag nothing".
FLAG_NOTHING = float(np.nextafter(1.0, 2.0))


def cost_curve(
    y: np.ndarray, p: np.ndarray, amount: np.ndarray, cost: CostModel
) -> tuple[np.ndarray, np.ndarray]:
    """Return (thresholds, costs) of `flag if p >= t` for every distinct t, highest t first."""
    order = np.argsort(-p, kind="stable")
    p_sorted = p[order]
    caught = np.cumsum(amount[order] * (y[order] == 1))
    k = np.arange(1, len(p) + 1)
    costs = cost.review_cost * k + (amount[y == 1].sum() - caught)
    # With tied scores only the last row of each tie group is a reachable cut.
    last_of_tie = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    thresholds = np.r_[FLAG_NOTHING, p_sorted[last_of_tie]]
    costs = np.r_[amount[y == 1].sum(), costs[last_of_tie]]
    return thresholds, costs


def cost_optimal_threshold(
    y: np.ndarray, p: np.ndarray, amount: np.ndarray, cost: CostModel
) -> float:
    """The single threshold with the lowest total cost on the given data."""
    thresholds, costs = cost_curve(y, p, amount, cost)
    return float(thresholds[np.argmin(costs)])


def f1_optimal_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The threshold with the highest F1."""
    order = np.argsort(-p, kind="stable")
    p_sorted = p[order]
    tp = np.cumsum(y[order] == 1)
    k = np.arange(1, len(p) + 1)
    f1 = 2 * tp / (k + (y == 1).sum())
    last_of_tie = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    return float(p_sorted[last_of_tie][np.argmax(f1[last_of_tie])])


def amount_aware_flags(p: np.ndarray, amount: np.ndarray, cost: CostModel) -> np.ndarray:
    """Flag when the expected loss p * amount exceeds the review cost; p must be calibrated."""
    return p * amount > cost.review_cost
