"""End-to-end run: train fits the models, valid makes every choice, test is only reported."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, costs, evaluate, explain, models, plots
from .data import AMOUNT, TARGET, TIME, build_features, temporal_split


@dataclass(frozen=True)
class Config:
    review_cost: float = 5.0  # assumed cost of one manual review, in the currency of Amount
    review_cost_sweep: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 25.0)
    train_frac: float = 0.6
    valid_frac: float = 0.2
    n_boot: int = 1000
    n_permutation_repeats: int = 10
    background_size: int = 200
    seed: int = 0


def _part_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "frauds": int(df[TARGET].sum()),
        "fraud_rate": float(df[TARGET].mean()),
        "time_from": float(df[TIME].min()),
        "time_to": float(df[TIME].max()),
        "fraud_amount": float(df.loc[df[TARGET] == 1, AMOUNT].sum()),
    }


def _policy_flags(
    raw: np.ndarray, p: np.ndarray, y: np.ndarray, amount: np.ndarray,
    cost: costs.CostModel, thresholds: dict[str, float],
) -> dict[str, np.ndarray]:
    """Boolean flags per decision rule. `raw` is the model score, `p` the calibrated one."""
    return {
        "flag_nothing": np.zeros(len(y), dtype=bool),
        "raw_score_0.5": raw >= 0.5,
        "f1_threshold": p >= thresholds["f1"],
        "cost_threshold": p >= thresholds["cost"],
        "amount_aware": costs.amount_aware_flags(p, amount, cost),
        # Lower bound: needs the labels, so it is not a usable rule.
        "oracle": (y == 1) & (amount > cost.review_cost),
    }


def run(df: pd.DataFrame, config: Config, out_dir: str | Path, data_label: str) -> dict:
    """Run everything on a validated transaction table and write the report to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cost = costs.CostModel(config.review_cost)

    split = temporal_split(df, config.train_frac, config.valid_frac)
    X_train, y_train, _ = build_features(split.train)
    X_valid, y_valid, amount_valid = build_features(split.valid)
    X_test, y_test, amount_test = build_features(split.test)

    fitted, valid_scores, test_scores, model_rows = {}, {}, {}, []
    for candidate in models.candidates(config.seed):
        model = models.fit(candidate, X_train, y_train, config.seed)
        fitted[candidate.name] = model
        valid_scores[candidate.name] = models.fraud_score(model, X_valid)
        test_scores[candidate.name] = models.fraud_score(model, X_test)
        valid_rank = evaluate.ranking_metrics(y_valid, valid_scores[candidate.name])
        test_rank = evaluate.ranking_metrics(y_test, test_scores[candidate.name])
        test_prob = evaluate.probability_metrics(y_test, test_scores[candidate.name])
        model_rows.append(
            {
                "model": candidate.name,
                "valid_average_precision": valid_rank["average_precision"],
                "test_average_precision": test_rank["average_precision"],
                "test_roc_auc": test_rank["roc_auc"],
                "test_raw_log_loss": test_prob["log_loss"],
                "test_raw_brier": test_prob["brier"],
                "test_mean_raw_score": float(test_scores[candidate.name].mean()),
            }
        )

    selected = max(model_rows, key=lambda r: r["valid_average_precision"])["model"]
    raw_valid, raw_test = valid_scores[selected], test_scores[selected]
    ap_ci = evaluate.bootstrap_ci(
        lambda y, p: evaluate.ranking_metrics(y, p)["average_precision"],
        y_test, raw_test, n_boot=config.n_boot, seed=config.seed,
    )

    oof_valid, calibrated_test, calibration_rows = {}, {}, []
    for method in calibration.METHODS:
        oof_valid[method] = calibration.out_of_fold(method, raw_valid, y_valid, seed=config.seed)
        calibrated_test[method] = calibration.fit_calibrator(method, raw_valid, y_valid).predict(raw_test)
        calibration_rows.append(
            {
                "method": method,
                "valid_oof_log_loss": evaluate.probability_metrics(y_valid, oof_valid[method])["log_loss"],
                **{f"test_{k}": v for k, v in evaluate.probability_metrics(y_test, calibrated_test[method]).items()},
            }
        )
    method = min(calibration_rows, key=lambda r: r["valid_oof_log_loss"])["method"]
    p_valid, p_test = oof_valid[method], calibrated_test[method]

    thresholds = {
        "f1": costs.f1_optimal_threshold(y_valid, p_valid),
        "cost": costs.cost_optimal_threshold(y_valid, p_valid, amount_valid, cost),
    }
    flags = _policy_flags(raw_test, p_test, y_test, amount_test, cost, thresholds)

    def saving(y, amount, flagged, reference):
        """Cost of the reference rule minus cost of this rule, on the same rows."""
        return cost.total(y, reference, amount) - cost.total(y, flagged, amount)

    def saving_with_ci(flagged, reference) -> dict:
        low, high = evaluate.bootstrap_ci(
            saving, y_test, amount_test, flagged, reference, n_boot=config.n_boot, seed=config.seed
        )
        return {
            "saving": saving(y_test, amount_test, flagged, reference),
            "saving_ci_low": low,
            "saving_ci_high": high,
        }

    policy_rows = [
        {
            "policy": name,
            **evaluate.confusion(y_test, flagged),
            "flagged": int(flagged.sum()),
            "test_cost": cost.total(y_test, flagged, amount_test),
            # Paired with "flag nothing": both rules are costed on the same resampled rows.
            **{f"{k}_vs_flag_nothing": v for k, v in saving_with_ci(flagged, flags["flag_nothing"]).items()},
        }
        for name, flagged in flags.items()
    ]
    amount_aware_vs_cost_threshold = saving_with_ci(flags["amount_aware"], flags["cost_threshold"])

    sweep_rows = []
    for review_cost in config.review_cost_sweep:
        c = costs.CostModel(review_cost)
        t = costs.cost_optimal_threshold(y_valid, p_valid, amount_valid, c)
        sweep_rows.append(
            {
                "review_cost": review_cost,
                "cost_threshold": t,
                "test_cost_flag_nothing": c.total(y_test, np.zeros(len(y_test), dtype=bool), amount_test),
                "test_cost_cost_threshold": c.total(y_test, p_test >= t, amount_test),
                "test_cost_amount_aware": c.total(
                    y_test, costs.amount_aware_flags(p_test, amount_test, c), amount_test
                ),
            }
        )

    model = fitted[selected]
    importance = explain.global_importance(
        model, X_test, y_test, config.n_permutation_repeats, config.seed
    )
    rng = np.random.default_rng(config.seed)
    legit_train = X_train[y_train == 0]
    background = legit_train.iloc[
        rng.choice(len(legit_train), size=min(config.background_size, len(legit_train)), replace=False)
    ]
    cases = {
        "highest_scored_transaction": int(np.argmax(raw_test)),
        "highest_scored_legitimate": int(np.argmax(np.where(y_test == 0, raw_test, -np.inf))),
        "lowest_scored_fraud": int(np.argmin(np.where(y_test == 1, raw_test, np.inf))),
    }
    explained = []
    for case, row in cases.items():
        table = explain.local_contributions(
            lambda X: models.fraud_log_odds(model, X), X_test.iloc[row], background
        )
        explained.append(
            {
                "case": case,
                "test_row": row,
                "is_fraud": int(y_test[row]),
                "amount": float(amount_test[row]),
                "raw_score": float(raw_test[row]),
                "calibrated_probability": float(p_test[row]),
                "top_features": table.head(5).to_dict(orient="records"),
            }
        )

    report = {
        "data": data_label,
        "config": asdict(config),
        "features": list(X_train.columns),
        "split": {name: _part_summary(getattr(split, name)) for name in ("train", "valid", "test")},
        "models": model_rows,
        "selected_model": selected,
        "selected_model_test_average_precision_ci95": list(ap_ci),
        "calibration": calibration_rows,
        "selected_calibration": method,
        "reliability_test": {
            m: calibration.reliability_table(y_test, calibrated_test[m]).to_dict(orient="records")
            for m in calibration.METHODS
        },
        "thresholds": thresholds,
        "policies": policy_rows,
        "amount_aware_vs_cost_threshold": amount_aware_vs_cost_threshold,
        "review_cost_sweep": sweep_rows,
        "permutation_importance": importance.to_dict(orient="records"),
        "explained_transactions": explained,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    plots.precision_recall(y_test, test_scores, selected, out_dir / "pr_curve.png", data_label)
    plots.reliability(y_test, calibrated_test, out_dir / "reliability.png", data_label)
    plots.cost_vs_threshold(
        y_test, p_test, amount_test, cost, thresholds["cost"], out_dir / "cost_curve.png", data_label
    )
    plots.importance(importance, out_dir / "permutation_importance.png", data_label)
    return report
