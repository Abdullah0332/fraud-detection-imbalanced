"""Static figures for the report. Each one states the data it was drawn from."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from . import calibration, costs

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def _axes(title: str, data_label: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.set_title(f"{title}\n", loc="left", fontsize=12, color=INK)
    ax.text(0, 1.03, f"Data: {data_label}", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    return fig, ax


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def precision_recall(y, scores_by_model: dict[str, np.ndarray], selected: str, path: Path, data_label: str):
    fig, ax = _axes("Precision-recall on the test part", data_label, "Recall", "Precision")
    for color, (name, scores) in zip(SERIES, scores_by_model.items()):
        precision, recall, _ = precision_recall_curve(y, scores)
        label = f"{name} (selected)" if name == selected else name
        ax.plot(recall, precision, color=color, linewidth=2.4 if name == selected else 1.4,
                drawstyle="steps-post", label=label)
    ax.axhline(np.mean(y), color=MUTED, linewidth=1, linestyle=":", label="no skill (fraud rate)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, path)


def reliability(y, probabilities_by_method: dict[str, np.ndarray], path: Path, data_label: str):
    fig, ax = _axes(
        "Reliability on the test part", data_label,
        "Mean predicted probability in bin", "Observed fraud rate in bin",
    )
    # Symmetric-log axes: a bin's observed rate can be exactly zero.
    for axis in (ax.set_xscale, ax.set_yscale):
        axis("symlog", linthresh=1e-5)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="perfect calibration")
    for color, (method, p) in zip(SERIES, probabilities_by_method.items()):
        table = calibration.reliability_table(y, p)
        ax.plot(
            table["mean_predicted"], table["observed_rate"],
            color=color, linewidth=2, marker="o", markersize=6, label=method,
        )
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, path)


def cost_vs_threshold(y, p, amount, cost: costs.CostModel, chosen: float, path: Path, data_label: str):
    fig, ax = _axes(
        f"Test cost by threshold (review cost {cost.review_cost:g})", data_label,
        "Threshold on calibrated probability", "Total cost",
    )
    thresholds, totals = costs.cost_curve(y, p, amount, cost)
    # Low thresholds cost far more than flagging nothing and would squash the rest of the curve.
    keep = (thresholds > 0) & (totals <= 2 * totals[0])
    ax.step(thresholds[keep], totals[keep], where="post", color=SERIES[0], linewidth=2,
            label="fixed threshold")
    ax.axhline(totals[0], color=MUTED, linewidth=1, linestyle=":", label="flag nothing")
    ax.axhline(
        cost.total(y, costs.amount_aware_flags(p, amount, cost), amount),
        color=SERIES[1], linewidth=1.6, linestyle="--", label="amount-aware rule",
    )
    if chosen <= 1:
        ax.axvline(chosen, color=INK, linewidth=1, label="threshold chosen on validation")
    ax.set_xscale("log")
    ax.set_ylim(0, 2 * totals[0])
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def importance(table: pd.DataFrame, path: Path, data_label: str, top: int = 10):
    fig, ax = _axes(
        "Permutation importance on the test part", data_label,
        "Drop in average precision when the feature is shuffled", "",
    )
    top_rows = table.head(top).iloc[::-1]
    ax.barh(
        top_rows["feature"], top_rows["ap_drop_mean"], xerr=top_rows["ap_drop_std"],
        color=SERIES[0], height=0.6, error_kw={"ecolor": INK, "elinewidth": 1},
    )
    ax.grid(axis="y", visible=False)
    _save(fig, path)
