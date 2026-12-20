import json

import pytest

from fraud.cli import main
from fraud.models import candidates
from fraud.pipeline import Config, run

FIGURES = ["pr_curve.png", "reliability.png", "cost_curve.png", "permutation_importance.png"]


@pytest.fixture(scope="module")
def report_dir(synthetic, tmp_path_factory):
    out = tmp_path_factory.mktemp("report")
    run(synthetic, Config(n_boot=30, n_permutation_repeats=2), out, "SYNTHETIC (test fixture)")
    return out


@pytest.fixture(scope="module")
def report(report_dir):
    return json.loads((report_dir / "report.json").read_text())


def test_report_and_figures_are_written(report_dir):
    for name in ["report.json", *FIGURES]:
        assert (report_dir / name).stat().st_size > 0


def test_report_says_where_the_data_came_from(report):
    assert report["data"].startswith("SYNTHETIC")


def test_selected_model_has_the_best_validation_score(report):
    best = max(report["models"], key=lambda r: r["valid_average_precision"])
    assert report["selected_model"] == best["model"]
    assert {r["model"] for r in report["models"]} == {c.name for c in candidates()}


def test_selected_calibration_has_the_lowest_out_of_fold_loss(report):
    best = min(report["calibration"], key=lambda r: r["valid_oof_log_loss"])
    assert report["selected_calibration"] == best["method"]


def test_policy_costs_are_consistent(report):
    policies = {r["policy"]: r for r in report["policies"]}
    assert policies["flag_nothing"]["test_cost"] == pytest.approx(report["split"]["test"]["fraud_amount"])
    assert all(r["test_cost"] >= policies["oracle"]["test_cost"] - 1e-9 for r in report["policies"])
    for r in report["policies"]:
        assert r["tp"] + r["fp"] == r["flagged"]
        assert r["tp"] + r["fn"] == report["split"]["test"]["frauds"]
        assert r["saving_vs_flag_nothing"] == pytest.approx(
            policies["flag_nothing"]["test_cost"] - r["test_cost"]
        )


def test_three_transactions_are_explained(report):
    cases = {e["case"]: e for e in report["explained_transactions"]}
    assert set(cases) == {"highest_scored_transaction", "highest_scored_legitimate", "lowest_scored_fraud"}
    assert cases["highest_scored_legitimate"]["is_fraud"] == 0
    assert cases["lowest_scored_fraud"]["is_fraud"] == 1
    assert all(len(e["top_features"]) == 5 for e in cases.values())


def test_review_cost_sweep_covers_the_configured_costs(report):
    assert [r["review_cost"] for r in report["review_cost_sweep"]] == list(Config().review_cost_sweep)


def test_cli_synthetic_run(tmp_path, capsys):
    assert main(["--synthetic", "--out", str(tmp_path), "--n-boot", "20"]) == 0
    assert "SYNTHETIC" in capsys.readouterr().out
    assert json.loads((tmp_path / "report.json").read_text())["data"].startswith("SYNTHETIC")


def test_cli_needs_a_data_source():
    with pytest.raises(SystemExit):
        main([])
