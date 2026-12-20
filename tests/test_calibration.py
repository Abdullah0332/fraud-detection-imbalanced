import numpy as np
import pytest

from fraud.calibration import (
    METHODS, expected_calibration_error, fit_calibrator, logit, out_of_fold, reliability_table,
)


@pytest.fixture(scope="module")
def distorted():
    """True probabilities, labels drawn from them, and scores shifted upwards in log-odds."""
    rng = np.random.default_rng(0)
    true_p = 1 / (1 + np.exp(-rng.normal(-4, 1.5, 40_000)))
    y = (rng.random(len(true_p)) < true_p).astype(int)
    scores = 1 / (1 + np.exp(-(logit(true_p) + 3.0)))
    return true_p, y, scores


def test_scores_start_out_miscalibrated(distorted):
    _, y, scores = distorted
    assert scores.mean() > 5 * y.mean()


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_brings_the_mean_back_to_the_fraud_rate(distorted, method):
    _, y, scores = distorted
    p = fit_calibrator(method, scores, y).predict(scores)
    assert p.mean() == pytest.approx(y.mean(), rel=0.02)
    assert expected_calibration_error(y, p) < expected_calibration_error(y, scores) / 10


def test_sigmoid_recovers_a_log_odds_shift(distorted):
    true_p, y, scores = distorted
    p = fit_calibrator("sigmoid", scores, y).predict(scores)
    assert np.abs(logit(p) - logit(true_p)).mean() < 0.3


def test_isotonic_is_monotone_and_bounded(distorted):
    _, y, scores = distorted
    grid = np.linspace(-0.5, 1.5, 200)  # includes values outside the fitted range
    p = fit_calibrator("isotonic", scores, y).predict(grid)
    assert (np.diff(p) >= 0).all() and p.min() >= 0 and p.max() <= 1


def test_none_returns_the_scores_unchanged(distorted):
    _, y, scores = distorted
    np.testing.assert_array_equal(fit_calibrator("none", scores, y).predict(scores), scores)


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="unknown calibration method"):
        fit_calibrator("beta", np.array([0.1, 0.9]), np.array([0, 1]))


@pytest.mark.parametrize("method", METHODS)
def test_out_of_fold_is_deterministic_and_complete(distorted, method):
    _, y, scores = distorted
    a = out_of_fold(method, scores, y, seed=0)
    b = out_of_fold(method, scores, y, seed=0)
    np.testing.assert_array_equal(a, b)
    assert a.shape == scores.shape and np.isfinite(a).all()


def test_out_of_fold_differs_from_in_sample_fit(distorted):
    _, y, scores = distorted
    in_sample = fit_calibrator("isotonic", scores, y).predict(scores)
    assert not np.array_equal(out_of_fold("isotonic", scores, y), in_sample)


def test_reliability_table_counts_every_row_once():
    p = np.array([0.0, 1e-4, 5e-4, 0.05, 0.5, 0.95, 1.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    table = reliability_table(y, p)
    assert table["n"].sum() == len(p)
    # 0.0 and 1e-4 share the first bin; 0.95 and 1.0 share the last one
    assert table["n"].iloc[0] == 2 and table["n"].iloc[-1] == 2


def test_ece_is_zero_when_predictions_equal_the_bin_rates():
    y = np.array([0, 1, 0, 1])
    assert expected_calibration_error(y, np.full(4, 0.5)) == 0.0
