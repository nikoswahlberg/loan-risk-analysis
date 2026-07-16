"""Loading and cleaning for the Kaggle loan-risk-analysis dataset."""

import kagglehub
import pandas as pd

from config import DATA_FILE, DATASET_HANDLE, DATASET_VERSION, DROP_COLS, LEAKY_COLS, TARGET_COL


def load_data() -> pd.DataFrame:
    """Download (or reuse the cached copy of) the pinned dataset version and load it."""
    path = kagglehub.dataset_download(f"{DATASET_HANDLE}/versions/{DATASET_VERSION}")
    return pd.read_csv(f"{path}/{DATA_FILE}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-predictive, constant, and leaky columns.

    Row-level filtering (e.g. LTV or income outliers) is intentionally left to
    individual plots/models rather than applied globally, so different consumers
    of this frame can make their own tradeoffs on what to filter.
    """
    df = df.drop(columns=[c for c in DROP_COLS + LEAKY_COLS if c in df.columns])
    df = df.dropna(subset=[TARGET_COL])
    return df
