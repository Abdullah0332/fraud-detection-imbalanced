import numpy as np

from fraud.data import build_features
from fraud.models import candidates, fit, fraud_score, undersample


def test_undersample_keeps_every_fraud_and_the_requested_ratio():
    y = np.r_[np.ones(10, dtype=int), np.zeros(1000, dtype=int)]
    rows = undersample(y, negatives_per_positive=5, seed=0)
    assert y[rows].sum() == 10 and len(rows) == 60
    assert len(set(rows)) == len(rows)
    np.testing.assert_array_equal(rows, undersample(y, 5, seed=0))


def test_undersample_cannot_take_more_negatives_than_exist():
    y = np.r_[np.ones(10, dtype=int), np.zeros(20, dtype=int)]
    assert len(undersample(y, negatives_per_positive=5)) == 30


def test_candidate_names_are_unique():
    names = [c.name for c in candidates()]
    assert len(names) == len(set(names))


def test_fit_does_not_touch_the_candidate_template(synthetic):
    X, y, _ = build_features(synthetic)
    candidate = candidates()[0]
    fit(candidate, X, y)
    assert not hasattr(candidate.estimator[-1], "coef_")


def test_class_weighting_inflates_the_scores(synthetic):
    """The reason calibration is needed: balanced weights raise every score."""
    X, y, _ = build_features(synthetic)
    by_name = {c.name: c for c in candidates()}
    plain = fraud_score(fit(by_name["logreg"], X, y), X)
    balanced = fraud_score(fit(by_name["logreg_balanced"], X, y), X)
    assert plain.mean() < 2 * y.mean()
    assert balanced.mean() > 2 * y.mean()
