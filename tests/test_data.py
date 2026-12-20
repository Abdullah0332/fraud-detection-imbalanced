import numpy as np
import pandas as pd
import pytest

from fraud.data import (
    AMOUNT, LOG_AMOUNT, TARGET, TIME,
    build_features, load_transactions, make_synthetic, pca_columns, temporal_split, validate,
)


def test_synthetic_is_deterministic_and_has_the_schema():
    a, b = make_synthetic(n_rows=500, seed=3), make_synthetic(n_rows=500, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == [TIME, *[f"V{i}" for i in range(1, 9)], AMOUNT, TARGET]


def test_pca_columns_are_sorted_numerically():
    df = pd.DataFrame(columns=["V10", "V2", "Volume", "V1", TIME])
    assert pca_columns(df) == ["V1", "V2", "V10"]


def test_validate_accepts_string_labels_and_sorts_by_time():
    df = make_synthetic(n_rows=300, fraud_rate=0.1, seed=0).sample(frac=1, random_state=0)
    df[TARGET] = df[TARGET].astype(str).astype("category")  # how OpenML stores it
    out = validate(df)
    assert out[TARGET].dtype.kind == "i"
    assert out[TIME].is_monotonic_increasing


@pytest.mark.parametrize(
    "break_it, message",
    [
        (lambda df: df.drop(columns=[AMOUNT]), "missing required columns"),
        (lambda df: df.drop(columns=pca_columns(df)), "no V<number>"),
        (lambda df: df.assign(**{TARGET: 2}), "only 0 and 1"),
        (lambda df: df.assign(**{TARGET: 0}), "no fraud rows"),
        (lambda df: df.assign(V1=np.nan), "missing values"),
        (lambda df: df.assign(**{AMOUNT: -1.0}), "negative amounts"),
    ],
)
def test_validate_rejects_bad_tables(break_it, message):
    df = make_synthetic(n_rows=300, fraud_rate=0.1, seed=0)
    with pytest.raises(ValueError, match=message):
        validate(break_it(df))


def test_temporal_split_keeps_time_order_and_all_rows(synthetic):
    split = temporal_split(synthetic, 0.6, 0.2)
    assert len(split.train) + len(split.valid) + len(split.test) == len(synthetic)
    assert split.train[TIME].max() < split.valid[TIME].min()
    assert split.valid[TIME].max() < split.test[TIME].min()
    assert len(split.train) == pytest.approx(0.6 * len(synthetic), rel=0.02)


def test_temporal_split_never_separates_equal_timestamps():
    df = make_synthetic(n_rows=1000, fraud_rate=0.2, seed=0)
    df[TIME] = np.repeat(np.arange(10), 100)
    split = temporal_split(validate(df), 0.55, 0.2)
    parts = [set(p[TIME]) for p in (split.train, split.valid, split.test)]
    assert not (parts[0] & parts[1]) and not (parts[1] & parts[2])


def test_temporal_split_fails_when_a_part_has_no_fraud():
    df = make_synthetic(n_rows=1000, fraud_rate=0.2, seed=0)
    df.loc[df[TIME] > df[TIME].quantile(0.7), TARGET] = 0
    with pytest.raises(ValueError, match="no fraud rows"):
        temporal_split(validate(df))


def test_build_features_drops_time_and_logs_the_amount(synthetic):
    X, y, amount = build_features(synthetic)
    assert TIME not in X.columns and AMOUNT not in X.columns and TARGET not in X.columns
    np.testing.assert_allclose(X[LOG_AMOUNT], np.log1p(amount))
    assert y.sum() == synthetic[TARGET].sum()


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_load_transactions_round_trip(tmp_path, suffix):
    df = make_synthetic(n_rows=200, fraud_rate=0.1, seed=0)
    path = tmp_path / f"sample{suffix}"
    df.to_parquet(path) if suffix == ".parquet" else df.to_csv(path, index=False)
    assert len(load_transactions(path)) == 200


def test_load_transactions_rejects_other_file_types(tmp_path):
    with pytest.raises(ValueError, match="unsupported file type"):
        load_transactions(tmp_path / "data.xlsx")
