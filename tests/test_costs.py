import numpy as np
import pytest

from fraud.costs import (
    FLAG_NOTHING, CostModel, amount_aware_flags, cost_curve,
    cost_optimal_threshold, f1_optimal_threshold,
)


def random_case(seed, n=300, ties=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(0.6 * y + rng.normal(0.2, 0.2, n), 0, 1)
    if ties:
        p = np.round(p, 1)  # many rows share a score, as after isotonic calibration
    amount = rng.lognormal(3, 1, n)
    return y, p, amount


def test_total_cost_by_hand():
    y = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 40.0, 10.0, 10.0])
    flagged = np.array([True, False, True, False])
    # two reviews at 5 each, plus the missed fraud of 40
    assert CostModel(5.0).total(y, flagged, amount) == 50.0


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_cost_curve_matches_brute_force(seed, ties):
    y, p, amount = random_case(seed, ties=ties)
    cost = CostModel(5.0)
    thresholds, totals = cost_curve(y, p, amount, cost)
    assert len(thresholds) == len(np.unique(p)) + 1
    for t, total in zip(thresholds, totals):
        assert total == pytest.approx(cost.total(y, p >= t, amount))


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_cost_optimal_threshold_is_the_cheapest_cut(seed, ties):
    y, p, amount = random_case(seed, ties=ties)
    cost = CostModel(5.0)
    best = cost.total(y, p >= cost_optimal_threshold(y, p, amount, cost), amount)
    every_cut = [cost.total(y, p >= t, amount) for t in [*np.unique(p), FLAG_NOTHING]]
    assert best == pytest.approx(min(every_cut))


def test_expensive_reviews_mean_flag_nothing():
    y, p, amount = random_case(0)
    t = cost_optimal_threshold(y, p, amount, CostModel(1e9))
    assert t == FLAG_NOTHING
    assert not (p >= t).any()


def test_free_reviews_mean_catch_every_fraud():
    y, p, amount = random_case(0)
    t = cost_optimal_threshold(y, p, amount, CostModel(0.0))
    assert (p >= t)[y == 1].all()


@pytest.mark.parametrize("seed", range(5))
def test_f1_threshold_matches_brute_force(seed):
    y, p, _ = random_case(seed, ties=True)

    def f1(t):
        flagged = p >= t
        tp = (flagged & (y == 1)).sum()
        return 2 * tp / (flagged.sum() + y.sum())

    assert f1(f1_optimal_threshold(y, p)) == pytest.approx(max(f1(t) for t in np.unique(p)))


def test_amount_aware_rule_compares_expected_loss_with_review_cost():
    p = np.array([0.10, 0.10, 0.90, 0.01])
    amount = np.array([100.0, 40.0, 2.0, 1000.0])
    # expected losses: 10, 4, 1.8, 10
    np.testing.assert_array_equal(
        amount_aware_flags(p, amount, CostModel(5.0)), [True, False, False, True]
    )
