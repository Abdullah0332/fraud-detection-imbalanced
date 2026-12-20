"""Explanations without SHAP: permutation importance and single-feature ablation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance

LogOddsFn = Callable[[pd.DataFrame], np.ndarray]


def global_importance(
    model: BaseEstimator, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 10, seed: int = 0
) -> pd.DataFrame:
    """Mean and standard deviation of the drop in average precision per feature."""
    result = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=seed
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "ap_drop_mean": result.importances_mean,
            "ap_drop_std": result.importances_std,
        }
    )
    return table.sort_values("ap_drop_mean", ascending=False).reset_index(drop=True)


def local_contributions(
    log_odds_fn: LogOddsFn, row: pd.Series, background: pd.DataFrame
) -> pd.DataFrame:
    """Per feature: log_odds(row) minus the mean log_odds with that feature taken from `background`."""
    features = list(background.columns)
    n_bg = len(background)
    base = float(log_odds_fn(row[features].to_frame().T.astype(float))[0])

    # One block of n_bg copies of the row per feature, so every ablation is scored in one call.
    tiled = np.tile(row[features].to_numpy(dtype=float), (n_bg * len(features), 1))
    for j, feature in enumerate(features):
        tiled[j * n_bg : (j + 1) * n_bg, j] = background[feature].to_numpy()
    ablated = np.asarray(log_odds_fn(pd.DataFrame(tiled, columns=features)))
    ablated_mean = ablated.reshape(len(features), n_bg).mean(axis=1)

    table = pd.DataFrame(
        {
            "feature": features,
            "value": row[features].to_numpy(dtype=float),
            "background_mean": background.mean().to_numpy(),
            "log_odds_contribution": base - ablated_mean,
        }
    )
    order = table["log_odds_contribution"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)
