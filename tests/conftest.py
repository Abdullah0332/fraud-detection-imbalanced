import pytest

from fraud.data import make_synthetic, validate


@pytest.fixture(scope="session")
def synthetic():
    """A small SYNTHETIC table. Enough fraud rows for every split part."""
    return validate(make_synthetic(n_rows=6000, fraud_rate=0.03, seed=1))
