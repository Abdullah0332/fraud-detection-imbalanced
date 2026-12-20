import numpy as np
import pytest

from fraud.evaluate import bootstrap_ci, confusion, probability_metrics, ranking_metrics


def test_confusion_counts():
    y = np.array([1, 1, 0, 0, 0])
    flagged = np.array([True, False, True, False, False])
    assert confusion(y, flagged) == {
        "tp": 1, "fp": 1, "fn": 1, "tn": 2, "precision": 0.5, "recall": 0.5,
    }


def test_precision_is_none_when_nothing_is_flagged():
    result = confusion(np.array([1, 0]), np.array([False, False]))
    assert result["precision"] is None and result["recall"] == 0.0


def test_perfect_ranking_scores_one():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert ranking_metrics(y, p) == {"average_precision": 1.0, "roc_auc": 1.0}


def test_probability_metrics_survive_exact_zero_and_one():
    y = np.array([0, 1, 1])
    metrics = probability_metrics(y, np.array([0.0, 1.0, 0.0]))
    assert np.isfinite(metrics["log_loss"]) and metrics["brier"] == pytest.approx(1 / 3)


def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    p = np.clip(0.5 * y + rng.normal(0.2, 0.15, 2000), 0, 1)
    ap = lambda y, p: ranking_metrics(y, p)["average_precision"]
    low, high = bootstrap_ci(ap, y, p, n_boot=200, seed=0)
    assert (low, high) == bootstrap_ci(ap, y, p, n_boot=200, seed=0)
    assert low < ap(y, p) < high


def test_bootstrap_redraws_resamples_without_fraud():
    y = np.r_[1, np.zeros(30, dtype=int)]  # a resample misses the single fraud ~37% of the time
    p = np.linspace(1, 0, 31)
    low, high = bootstrap_ci(lambda y, p: ranking_metrics(y, p)["roc_auc"], y, p, n_boot=50)
    assert low == pytest.approx(1.0) and high == pytest.approx(1.0)
