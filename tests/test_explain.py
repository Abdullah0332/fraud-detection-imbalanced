import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from fraud.data import build_features
from fraud.explain import global_importance, local_contributions
from fraud.models import candidates, fit, fraud_log_odds, fraud_score


def test_local_contributions_are_exact_for_a_linear_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    y = (X["a"] - 2 * X["b"] + rng.normal(size=500) > 1).astype(int)
    model = LogisticRegression().fit(X, y)
    background, row = X.iloc[:50], X.iloc[100]

    table = local_contributions(model.decision_function, row, background)

    expected = model.coef_[0] * (row.to_numpy() - background.mean().to_numpy())
    got = table.set_index("feature").loc[list("abcd"), "log_odds_contribution"]
    np.testing.assert_allclose(got, expected, atol=1e-8)
    assert table["log_odds_contribution"].abs().is_monotonic_decreasing


def test_local_contributions_point_at_the_shifted_features(synthetic):
    X, y, _ = build_features(synthetic)
    model = fit(next(c for c in candidates() if c.name == "boosting"), X, y)
    scores = fraud_score(model, X)
    row = X.iloc[int(np.argmax(scores))]
    table = local_contributions(lambda X: fraud_log_odds(model, X), row, X[y == 0].iloc[:100])
    # make_synthetic shifts only V1, V2 and V3 for fraud rows
    assert set(table["feature"].head(3)) == {"V1", "V2", "V3"}
    assert (table["log_odds_contribution"].head(3) > 0).all()


def test_global_importance_ranks_the_shifted_features_first(synthetic):
    X, y, _ = build_features(synthetic)
    model = fit(next(c for c in candidates() if c.name == "logreg"), X, y)
    table = global_importance(model, X, y, n_repeats=3, seed=0)
    assert set(table["feature"].head(3)) == {"V1", "V2", "V3"}
    assert list(table.columns) == ["feature", "ap_drop_mean", "ap_drop_std"]


def test_saturated_scores_still_get_exact_contributions():
    """A score that rounds to 1.0 must not hide the contributions."""
    X = pd.DataFrame({"a": [0.0, 1.0, 0.0, 1.0], "b": [0.0, 0.0, 1.0, 1.0]})
    model = LogisticRegression().fit(X, [0, 0, 1, 1])
    model.coef_ = np.array([[30.0, 50.0]])
    row = pd.Series({"a": 2.0, "b": 3.0})
    assert model.predict_proba(row.to_frame().T)[0, 1] == 1.0

    table = local_contributions(model.decision_function, row, X).set_index("feature")
    assert table.loc["a", "log_odds_contribution"] == pytest.approx(30.0 * (2.0 - 0.5))
    assert table.loc["b", "log_odds_contribution"] == pytest.approx(50.0 * (3.0 - 0.5))


@pytest.mark.parametrize("name", [c.name for c in candidates()])
def test_log_odds_agree_with_the_probabilities(synthetic, name):
    X, y, _ = build_features(synthetic)
    model = fit(next(c for c in candidates() if c.name == name), X, y)
    p = fraud_score(model, X)
    np.testing.assert_allclose(1 / (1 + np.exp(-fraud_log_odds(model, X))), p, atol=1e-9)
