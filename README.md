# LeakGuard

A dataset audit to run before trusting a model's test score. It looks for the problems
that make offline metrics look better than what the model will deliver in production, and
for each one gives the evidence (columns, row ids, numbers) and a fix.

| Check | What it catches |
|---|---|
| Target leakage | a single column that predicts the label almost perfectly on its own, usually a field recorded *after* the outcome |
| Train/test overlap | identical rows on both sides of the split, so the test set partly measures memory |
| Duplicates | re-ingested records, including duplicates with conflicting labels |
| Label noise | rows whose out-of-fold prediction confidently disagrees with their label (confident-learning style), for review |
| Missing values | per-column rates, with the advice to impute inside the training pipeline |
| Class imbalance | when to stop reporting accuracy alone |

```bash
python -m leakguard.cli data.csv --target label --out report.md
```

Example: [`docs/example_report.md`](docs/example_report.md) for
[`docs/example_dirty.csv`](docs/example_dirty.csv).

## Does it matter? The experiment

`scripts/run_experiment.py` takes two datasets (scikit-learn's breast-cancer data and a
6,000-row churn-like synthetic set) and holds back 25% as clean **production** data. It
then injects known problems into the rest: 12% duplicate rows, 5% flipped labels, 8%
missing values in three columns, and a post-outcome column that matches the label 97% of
the time. Two models are trained on the dirty data:

- **naive**: random split, all columns, no checks
- **audited**: the audit's findings applied: dedupe before splitting, drop the leaking
  column, drop flagged noisy rows from training only, let the model handle missing values

Both are scored on their own test split (what a notebook would report) and on the clean
production set (what they actually deliver). Mean of 5 seeds, ROC-AUC:

| Dataset | Naive: reported | Naive: production | Audited: reported | Audited: production |
|---|---|---|---|---|
| Synthetic churn (6,000 rows) | **0.991** | 0.880 | 0.891 | **0.976** |
| Breast cancer (569 rows) | **0.998** | 0.976 | 0.942 | **0.989** |

The naive model overstates itself, by 11 AUC points on the churn data, because it leans on
the leaking column and on test rows it has already seen. The audited model is better where
it counts (0.880 → 0.976 in production). Its reported score is now *lower* than production,
because its test split still carries the flipped labels: a conservative estimate rather
than an optimistic one.

How well the audit finds what was injected (10 runs):

| | Result |
|---|---|
| Leaking column found | 10/10, no clean column wrongly flagged |
| Train/test overlap found | 10/10 |
| Columns with missing values found | 10/10 |
| Label-noise rows: precision / recall | 0.87 / 0.68 (breast cancer), 0.78 / 0.65 (churn) |

Label-noise flags are meant for review, not automatic deletion. About 1 in 5 flags on the
harder dataset is a correctly labelled but unusual row.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 8 tests
python scripts/run_experiment.py    # the tables above (~2 minutes)
```

## Layout

```
leakguard/audit.py        the checks
leakguard/corrupt.py      controlled corruption with ground truth, clean production hold-out
leakguard/experiment.py   naive vs audited training and scoring
leakguard/cli.py          audit a CSV, write a Markdown + JSON report
scripts/run_experiment.py 2 datasets x 5 seeds
```

## License

MIT
