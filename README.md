# fraud-detection-imbalanced

Trains credit-card fraud models on a dataset where 0.17% of the rows are fraud (492 of 284,807), calibrates their scores and chooses what to flag by cost.

With so few positives, accuracy is useless (flagging nothing is 99.8% accurate) and a default 0.5 threshold has no meaning, so the project treats the problem as a decision about money: a review costs a fixed amount, a missed fraud costs the transaction amount.

The data is the ULB credit-card fraud dataset ([OpenML id 1597](https://www.openml.org/d/1597)): two days of card transactions from September 2013, with 28 anonymised PCA components (`V1` to `V28`), `Time`, `Amount` and the label `Class`. It was published with Dal Pozzolo et al., "Calibrating Probability with Undersampling for Unbalanced Classification" (IEEE SSCI 2015). See the OpenML page for the licence.

## How it works

```
scripts/download_data.py        OpenML Parquet file -> data/raw/creditcard.parquet
        |
        v
data.py       validate schema, sort by Time, split by time
        |
        |   train (oldest 60%)       valid (next 20%)             test (newest 20%)
        v            |                     |                            |
models.py     fit 5 candidates       pick the model (best AP)           |
calibration.py                       pick none / sigmoid / isotonic     |
costs.py                             pick the thresholds                |
        |                                                               v
evaluate.py, explain.py, plots.py                    report numbers, explanations, figures
        |
        v
reports/report.json + four PNG files
```

Design decisions, with the file each one lives in:

- Split by time (`data.py`). The oldest 60% of transactions train the models, the next 20% are used for every choice (model, calibration method, thresholds) and the newest 20% are only used for reporting. Cut points are timestamps, so rows with the same timestamp stay together. `Time` is not a feature: with two days of data and a time split, the model would be extrapolating.
- Five candidates (`models.py`). Logistic regression and gradient boosting (`HistGradientBoostingClassifier`), each with and without `class_weight="balanced"`, plus boosting trained on all frauds and 20 random legitimate rows per fraud. Features are the PCA components and `log1p(Amount)`. The candidates are compared on average precision (AP), the area under the precision-recall curve.
- Calibration (`calibration.py`). Class weights and undersampling both inflate the scores. Sigmoid (Platt scaling on the log-odds) and isotonic regression are fitted on the validation part. The method is chosen by out-of-fold log loss inside the validation part, so a calibrator is never scored on the rows it was fitted on.
- Cost model (`costs.py`). Flagging a transaction costs `review_cost` (default 5, an assumption, in the same unit as `Amount`). A flagged fraud is stopped. A fraud that is not flagged loses its amount. Two rules come out of this:
  - *cost threshold*: the single threshold with the lowest total cost on validation, found exactly with one sort and a cumulative sum.
  - *amount-aware rule*: flag when `p * amount > review_cost`. Each transaction gets its own threshold and nothing is tuned, but `p` has to be calibrated.
- Explanations (`explain.py`), without a SHAP dependency. Globally, permutation importance measured as the drop in average precision. Per prediction, each feature is replaced in turn by its values from 200 legitimate training rows and the mean change in log-odds is recorded. For a linear model this equals `coefficient * (value - background mean)` exactly (there is a test for it). For other models it ignores interactions, so the contributions need not add up to the score.
- Uncertainty (`evaluate.py`). Percentile bootstrap over test rows, 1,000 resamples. Savings are bootstrapped in pairs: both rules are costed on the same resampled rows.

## How to run

Python 3.12 or newer. The results below were produced with Python 3.13 and the versions pinned in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps

# Full dataset, about 73 MB:
python scripts/download_data.py
# Or only Time, V1..V18, Amount and Class, about 48 MB (this is what the results below use):
python scripts/download_data.py --pca-components 18

python -m fraud.cli --data data/raw/creditcard.parquet
```

The run takes one to two minutes on a laptop and writes `reports/report.json` plus four figures. Options: `--review-cost`, `--n-boot`, `--seed`, `--out`.

To check the pipeline without downloading anything:

```bash
python -m fraud.cli --synthetic
```

This uses generated data and writes to `reports-synthetic/`, which is git-ignored. The report and every figure are labelled SYNTHETIC. Numbers from that run say nothing about real fraud.

No API keys or accounts are needed anywhere.

## Tests

```bash
python -m pytest
```

91 tests; local runs took between 5 and 15 seconds. They use synthetic data only and never touch the network (the download script is tested against an in-memory fake server). Among other things they check the cost curve and both threshold searches against brute force, including tied scores; that calibration undoes a known log-odds shift; that the local explanation is exact for a linear model, also when the score rounds to 1.0; and that the time split never puts one timestamp into two parts.

`.github/workflows/tests.yml` is set up to run the suite on push and pull request. It has not run yet (see "Not run yet").

## Results

Everything in this section comes from one run in December 2026:

```bash
python scripts/download_data.py --pca-components 18
python -m fraud.cli --data data/raw/creditcard.parquet
```

It uses all 284,807 rows but only 18 of the 28 PCA components. The subset was chosen to keep the download under 50 MB (it is 48 MB, the full file is 73 MB). The run with all 28 components is listed under "Not run yet". The numbers are in `reports/report.json`.

Split:

| Part  | Rows    | Frauds | Fraud rate |
|-------|---------|--------|------------|
| train | 170,882 | 360    | 0.211%     |
| valid | 56,963  | 57     | 0.100%     |
| test  | 56,962  | 75     | 0.132%     |

### Models

| Model                 | Valid AP | Test AP | Test ROC AUC | Mean raw score on test |
|-----------------------|----------|---------|--------------|------------------------|
| logreg                | 0.645    | 0.664   | 0.980        | 0.0014                 |
| logreg_balanced       | 0.775    | 0.796   | 0.984        | 0.0779                 |
| boosting              | 0.746    | 0.785   | 0.982        | 0.0012                 |
| boosting_balanced     | 0.763    | 0.796   | 0.978        | 0.0057                 |
| boosting_undersampled | 0.762    | 0.785   | 0.982        | 0.0046                 |

`logreg_balanced` had the best validation AP and was selected. Its test AP is 0.796 with a 95% bootstrap interval of 0.713 to 0.878. That interval is wider than the gap between the four best models, so this run does not show that any of them is better than the others. Plain logistic regression is lower on both validation and test.

ROC AUC is between 0.978 and 0.984 for every model, including the one that is clearly worse on AP. That is the reason it is not the selection metric.

The last column shows the calibration problem. The test fraud rate is 0.0013, and the balanced logistic regression has a mean score of 0.078, about 60 times too high.

![Precision-recall curves](reports/pr_curve.png)

### Calibration (selected model, test part)

| Method   | Out-of-fold log loss on valid | Test log loss | Test Brier |
|----------|-------------------------------|---------------|------------|
| none     | 0.1141                        | 0.1031        | 0.02285    |
| sigmoid  | 0.0022                        | 0.0026        | 0.00044    |
| isotonic | 0.0029                        | 0.0031        | 0.00043    |

Sigmoid was selected. Isotonic has a slightly lower Brier score on test but a higher log loss: it assigned a probability of exactly 0 to 44,491 test rows, and 2 of them were fraud.

![Reliability diagram](reports/reliability.png)

### Decision rules (test part, review cost 5)

| Rule                              | Flagged | Frauds caught | False alarms | Frauds missed | Cost     | Saving vs flag nothing (95% CI) |
|-----------------------------------|---------|---------------|--------------|---------------|----------|---------------------------------|
| flag nothing                      | 0       | 0             | 0            | 75            | 7,729.26 | 0                               |
| raw score >= 0.5                  | 1,464   | 67            | 1,397        | 8             | 9,662.30 | -1,933 (-5,120 to 2,115)        |
| F1-optimal threshold (0.632)      | 46      | 46            | 0            | 29            | 4,452.90 | 3,276 (875 to 7,011)            |
| cost-optimal threshold (0.392)    | 55      | 52            | 3            | 23            | 3,280.68 | 4,449 (1,328 to 8,231)          |
| amount-aware rule                 | 40      | 22            | 18           | 53            | 2,889.84 | 4,839 (1,757 to 8,768)          |
| oracle (knows the labels)         | 35      | 35            | 0            | 40            | 227.11   | 7,502 (3,173 to 12,220)         |

Thresholds were chosen on the validation part and apply to the calibrated probability. What the table shows:

- Thresholding the raw class-weighted score at 0.5 has the best recall (67 of 75) and costs more than doing nothing, because 1,397 reviews at 5 each outweigh the fraud they stop.
- The amount-aware rule catches the fewest frauds (22) and has the lowest cost. It skips frauds whose amount is below what a review costs and it flags large transactions at low probabilities. In this test window 40 of the 75 frauds have an amount of 5 or less, which is why the oracle also leaves 40 unflagged.
- The amount-aware rule was 390.84 cheaper than the cost-optimal threshold, with a paired 95% bootstrap interval of 41 to 977. That is one test window of about 7.6 hours with 75 frauds, so treat the size of the gap as uncertain.
- One missed fraud of 1,096.99 received a calibrated probability of 0.0001 and makes up more than a third of the amount-aware rule's remaining cost.

![Cost by threshold](reports/cost_curve.png)

With other review costs (thresholds re-chosen on validation each time):

| Review cost | Flag nothing | Cost-optimal threshold | Amount-aware rule |
|-------------|--------------|------------------------|-------------------|
| 1           | 7,729.26     | 2,647.28               | 2,566.37          |
| 2           | 7,729.26     | 2,927.28               | 2,572.83          |
| 5           | 7,729.26     | 3,280.68               | 2,889.84          |
| 10          | 7,729.26     | 4,682.90               | 3,026.48          |
| 25          | 7,729.26     | 5,372.90               | 3,647.93          |

### Explanations

Permutation importance on the test part (drop in AP when the feature is shuffled, mean of 10 repeats, standard deviation in brackets): `V14` 0.154 (0.012), `V4` 0.057 (0.011), `V12` 0.040 (0.006), `V8` 0.034 (0.004), `V17` 0.031 (0.001). The components are anonymised, so there is no business meaning to read into the names.

![Permutation importance](reports/permutation_importance.png)

Three test transactions, with the features that move the log-odds most:

| Case | Label | Amount | Calibrated p | Largest contributions (log-odds) |
|------|-------|--------|--------------|----------------------------------|
| highest score overall | fraud | 1.00 | 1.0000 | `V14` +13.09, `V12` +7.58, `V4` +5.36 |
| highest-scored legitimate row | legitimate | 0.77 | 0.5815 | `V14` +7.36, `V4` +4.60, `V17` -1.77 |
| lowest-scored fraud | fraud | 1,096.99 | 0.0001 | `V12` -1.00, `V14` -0.78, `V13` +0.64 |

The false alarm has the same `V14` and `V4` pattern as the real frauds. The missed fraud has ordinary values in both, so this model has nothing to catch it with.

## Not run yet

- All 28 PCA components. Needs the 73 MB download (`python scripts/download_data.py`, no login) and then the same `fraud.cli` command. The code reads whatever `V` columns the file has. Numbers will change, and the selected model may change too.
- The full-file path of the download script against the real server. Only `--pca-components 18` was run against OpenML. The default uses the same code with more columns.
- The GitHub Actions workflow. It is written but has never executed, since nothing has been pushed.
- Python 3.12 and other dependency versions. Only Python 3.13 on macOS with the pinned versions was run.
- Repeats over seeds or over several time splits. One seed, one split.

## Limitations

- 57 frauds in validation and 75 in test. Every choice made on validation (model, calibration method, thresholds) is noisy, and the confidence intervals above are wide.
- The validation part does three jobs. Out-of-fold fitting keeps the calibrator honest, but a separate calibration set would be cleaner if there were more data.
- Two days of data. Nothing here measures how the model ages over weeks.
- The cost model is simple. A review is assumed to always stop the fraud, the review cost of 5 is an assumption, and there is no cost for annoying a customer or for chargeback fees.
- The bootstrap resamples rows as if they were independent. Frauds often come in bursts on one card, and the dataset has no card identifier, so the intervals are probably too narrow.
- The local explanation changes one feature at a time. For the boosting models it misses interactions, and replacing one PCA component with a background value can produce a combination that never occurs in real data.
- Hyperparameters were set by hand and not tuned.

## Next steps

- Rerun with all 28 components and update the results section.
- Rolling-origin evaluation (several train/validation/test windows) to get a spread over time and not only over resampled rows.
- Analytic prior correction for the undersampled model, compared with fitted calibration.
- Tune the boosting model with time-ordered cross-validation.
- A richer cost model: review capacity per hour, and a cost for false alarms that grows with the amount.

## License

MIT, see `LICENSE`. The dataset is not part of this repository and has its own terms.
