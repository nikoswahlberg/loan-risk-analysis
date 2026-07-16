# Loan Risk Analysis

Predicts loan default (`Status`) on the Kaggle [loan-risk-analysis-dataset](https://www.kaggle.com/datasets/lalit7881/loan-risk-analysis-dataset), with exploratory plots and two baseline classifiers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires a [Kaggle API token](https://github.com/Kagglehub/kagglehub#authenticate) configured for `kagglehub` to download the dataset on first run.

## Usage

```bash
python3 main.py
```

This downloads the dataset (cached locally after the first run), prints data quality diagnostics, writes EDA plots to `outputs/`, and trains/evaluates two models.

Run tests with:

```bash
pytest tests/
```

## Data leakage: excluded columns

`rate_of_interest`, `Interest_rate_spread`, and `Upfront_charges` are missing for ~99.5% of
defaulted loans and ~0% of non-defaulted loans. That is not something a lender would
observe at application time — it reflects how this dataset was assembled (these fields
are only populated once a loan is funded/closed) — so a model trained on them would
achieve near-perfect but meaningless scores. They are dropped in `config.LEAKY_COLS`
rather than imputed. `property_value`, `LTV`, and `dtir1` show a smaller version of the
same pattern (missing more often for defaults); they are kept since the effect is less
extreme, but this is worth re-checking if you extend the model.

## Modeling approach

- Stratified train/test split (80/20) and 5-fold stratified cross-validation, since
  the target is imbalanced (~75% non-default / 25% default) — accuracy alone would be
  misleading.
- Two baselines are compared: `LogisticRegression` and `HistGradientBoostingClassifier`,
  both with `class_weight="balanced"`.
- Metrics reported: ROC-AUC and average precision (better suited to imbalanced
  classification than accuracy), plus a full classification report and confusion matrix
  on the held-out test set.
- A fixed random seed (`config.RANDOM_SEED`) is used throughout for reproducibility.

Current results (held-out test set): HistGradientBoostingClassifier ~0.90 ROC-AUC /
~0.85 average precision; LogisticRegression ~0.84 ROC-AUC / ~0.77 average precision.

## Project structure

- `config.py` — shared constants (dataset version, seed, column lists).
- `data.py` — loading and cleaning.
- `model.py` — preprocessing pipeline, training, and evaluation.
- `visualize.py` — EDA plots, saved to `outputs/`.
- `main.py` — orchestrates the full pipeline.
- `dataset_download.py` — standalone script to (re-)download the pinned dataset version.
- `tests/` — smoke tests on synthetic data covering cleaning and the modeling pipeline.

## Known limitations / possible next steps

- No hyperparameter tuning — both models use library defaults plus class balancing.
- No model calibration check (important if predicted probabilities are used downstream
  for decisioning rather than just ranking).
- `property_value`/`LTV`/`dtir1` missingness pattern noted above hasn't been fully
  investigated as a potential leakage source.
- Dataset version is pinned to version 1; re-run `dataset_download.py` with a bumped
  `DATASET_VERSION` to check for newer releases.
