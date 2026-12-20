"""Command line entry point: `python -m fraud.cli --help`."""

from __future__ import annotations

import argparse
import sys

from .data import load_transactions, make_synthetic, validate
from .pipeline import Config, run


def _print_summary(report: dict) -> None:
    print(f"data: {report['data']}")
    for name, part in report["split"].items():
        print(f"  {name:<5} rows={part['rows']:>7} frauds={part['frauds']:>4}")
    print("\nmodel                    valid AP   test AP")
    for row in report["models"]:
        mark = "  <- selected" if row["model"] == report["selected_model"] else ""
        print(f"  {row['model']:<22} {row['valid_average_precision']:.4f}    {row['test_average_precision']:.4f}{mark}")
    print(f"\ncalibration: {report['selected_calibration']}")
    print("\npolicy            flagged    tp    fp    fn   test cost   saving vs flag nothing (95% CI)")
    for row in report["policies"]:
        print(
            f"  {row['policy']:<15} {row['flagged']:>7} {row['tp']:>5} {row['fp']:>5} {row['fn']:>5}"
            f" {row['test_cost']:>11.2f}   {row['saving_vs_flag_nothing']:>9.2f}"
            f" ({row['saving_ci_low_vs_flag_nothing']:.0f} to {row['saving_ci_high_vs_flag_nothing']:.0f})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train, calibrate and evaluate the fraud models.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="path to a .parquet or .csv file with Time, V*, Amount, Class")
    source.add_argument("--synthetic", action="store_true", help="use generated data (smoke run only)")
    parser.add_argument("--out", help="output directory (default: reports or reports-synthetic)")
    parser.add_argument("--review-cost", type=float, default=Config.review_cost,
                        help="cost of one manual review, in the currency of Amount")
    parser.add_argument("--n-boot", type=int, default=Config.n_boot, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args(argv)

    if args.synthetic:
        df = validate(make_synthetic(seed=args.seed))
        label = f"SYNTHETIC (make_synthetic, seed {args.seed})"
        out = args.out or "reports-synthetic"
    else:
        df = load_transactions(args.data)
        label = f"{args.data} ({len(df)} rows, {len(df.columns) - 3} PCA components)"
        out = args.out or "reports"

    config = Config(review_cost=args.review_cost, n_boot=args.n_boot, seed=args.seed)
    report = run(df, config, out, label)
    _print_summary(report)
    print(f"\nwrote {out}/report.json and four figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
