"""Loading, validating and splitting the transaction table (Time, V1..Vk, Amount, Class)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TIME, AMOUNT, TARGET = "Time", "Amount", "Class"
LOG_AMOUNT = "log_amount"


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def pca_columns(df: pd.DataFrame) -> list[str]:
    """Return the V<number> columns in numeric order (V1, V2, ..., V10, ...)."""
    cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    return sorted(cols, key=lambda c: int(c[1:]))


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check the schema and return a cleaned copy sorted by time."""
    missing = [c for c in (TIME, AMOUNT, TARGET) if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if not pca_columns(df):
        raise ValueError("no V<number> feature columns found")

    out = df.copy()
    # OpenML stores Class as a categorical of the strings "0" and "1".
    out[TARGET] = out[TARGET].astype(str).astype(int)
    if not set(out[TARGET].unique()) <= {0, 1}:
        raise ValueError("Class must contain only 0 and 1")
    if out[TARGET].sum() == 0:
        raise ValueError("no fraud rows (Class == 1) in the data")
    if out[[TIME, AMOUNT, *pca_columns(out)]].isna().any().any():
        raise ValueError("missing values found; the pipeline does not impute")
    if (out[AMOUNT] < 0).any():
        raise ValueError("negative amounts found")

    return out.sort_values(TIME, kind="stable").reset_index(drop=True)


def load_transactions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"unsupported file type: {path.suffix}")
    return validate(df)


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, valid_frac: float = 0.2) -> Split:
    """Split by time: oldest rows train, the next block validates, the newest block tests."""
    if not (0 < train_frac < 1 and 0 < valid_frac < 1 and train_frac + valid_frac < 1):
        raise ValueError("fractions must be in (0, 1) and leave room for a test part")
    # Cut points are time values, so rows sharing a timestamp land in the same part.
    times = np.sort(df[TIME].to_numpy())
    t_train = times[int(len(times) * train_frac)]
    t_valid = times[int(len(times) * (train_frac + valid_frac))]
    split = Split(
        train=df[df[TIME] < t_train].reset_index(drop=True),
        valid=df[(df[TIME] >= t_train) & (df[TIME] < t_valid)].reset_index(drop=True),
        test=df[df[TIME] >= t_valid].reset_index(drop=True),
    )
    for name in ("train", "valid", "test"):
        part = getattr(split, name)
        if part[TARGET].sum() == 0:
            raise ValueError(f"the {name} part has no fraud rows; use more data or other fractions")
    return split


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (X, y, amount), where X is the PCA components plus log1p(Amount)."""
    # Time is left out: with two days of data and a temporal split a model would extrapolate.
    X = df[pca_columns(df)].copy()
    X[LOG_AMOUNT] = np.log1p(df[AMOUNT].to_numpy())
    return X, df[TARGET].to_numpy(), df[AMOUNT].to_numpy(dtype=float)


def make_synthetic(
    n_rows: int = 20_000, fraud_rate: float = 0.01, n_components: int = 8, seed: int = 0
) -> pd.DataFrame:
    """Generate a SYNTHETIC table with the same schema; fraud shifts only the first three components."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n_rows) < fraud_rate).astype(int)
    V = rng.normal(size=(n_rows, n_components))
    shift = np.zeros(n_components)
    shift[:3] = [2.5, -2.0, 1.5]
    V += np.outer(y, shift)
    df = pd.DataFrame(V, columns=[f"V{i + 1}" for i in range(n_components)])
    df.insert(0, TIME, np.sort(rng.uniform(0, 2 * 86_400, n_rows)).round())
    df[AMOUNT] = rng.lognormal(mean=3.0, sigma=1.3, size=n_rows).round(2)
    df[TARGET] = y
    return df
