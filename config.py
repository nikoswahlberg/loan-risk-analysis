"""Project-wide constants. Centralized so notebooks/scripts/tests share one source of truth."""

DATASET_HANDLE = "lalit7881/loan-risk-analysis-dataset"
# Pin to a specific Kaggle dataset version so results are reproducible even if the
# upstream dataset is later updated. Re-run dataset_download.py to check for new
# versions and bump this deliberately if you want to retrain against fresh data.
DATASET_VERSION = 1
DATA_FILE = "Loan_Default.csv"

TARGET_COL = "Status"
RANDOM_SEED = 42
TEST_SIZE = 0.2

# Columns that are constant or near-constant identifiers and carry no predictive signal.
DROP_COLS = ["ID", "year"]

# rate_of_interest, Interest_rate_spread and Upfront_charges are missing for ~99.5% of
# defaulted loans (Status=1) and ~0% of non-defaulted loans (Status=0). That is not a
# real-world signal available at application time — it reflects how this dataset was
# assembled (these fields are only populated once a loan is funded/closed). Including
# them would leak the target directly through missingness, so they are excluded from
# the feature set entirely rather than imputed.
LEAKY_COLS = ["rate_of_interest", "Interest_rate_spread", "Upfront_charges"]

OUTPUT_DIR = "outputs"
