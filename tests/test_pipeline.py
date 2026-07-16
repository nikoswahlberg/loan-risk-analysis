import numpy as np
import pandas as pd
import pytest

from config import LEAKY_COLS, TARGET_COL
from data import clean_data
from model import evaluate_models


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "ID": range(n),
            "year": 2019,
            "loan_amount": rng.integers(50_000, 500_000, n),
            "income": rng.integers(20_000, 200_000, n).astype(float),
            "Credit_Score": rng.integers(500, 850, n),
            "LTV": rng.uniform(10, 120, n),
            "loan_type": rng.choice(["type1", "type2", "type3"], n),
            "age": rng.choice(["25-34", "35-44", "45-54"], n),
            "rate_of_interest": rng.uniform(2, 8, n),
            "Interest_rate_spread": rng.uniform(-2, 2, n),
            "Upfront_charges": rng.uniform(0, 5000, n),
            TARGET_COL: rng.integers(0, 2, n),
        }
    )


def test_clean_data_drops_leaky_and_constant_columns(synthetic_df):
    cleaned = clean_data(synthetic_df)
    for col in LEAKY_COLS + ["ID", "year"]:
        assert col not in cleaned.columns


def test_clean_data_drops_rows_with_missing_target(synthetic_df):
    df = synthetic_df.copy()
    df.loc[0, TARGET_COL] = np.nan
    cleaned = clean_data(df)
    assert cleaned[TARGET_COL].isnull().sum() == 0
    assert len(cleaned) == len(df) - 1


def test_evaluate_models_runs_end_to_end_and_scores_reasonably(synthetic_df):
    cleaned = clean_data(synthetic_df)
    results = evaluate_models(cleaned)

    assert {r.name for r in results} == {"logistic_regression", "hist_gradient_boosting"}
    for result in results:
        assert 0.0 <= result.test_roc_auc <= 1.0
        assert 0.0 <= result.test_avg_precision <= 1.0
        assert result.confusion_matrix.shape == (2, 2)
