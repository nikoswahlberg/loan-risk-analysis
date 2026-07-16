"""Model training and evaluation for loan default prediction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_SEED, TARGET_COL, TEST_SIZE


@dataclass
class EvalResult:
    name: str
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    cv_avg_precision_mean: float
    cv_avg_precision_std: float
    test_roc_auc: float
    test_avg_precision: float
    classification_report: str
    confusion_matrix: np.ndarray


def _feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    features = df.drop(columns=[TARGET_COL])
    numeric_cols = features.select_dtypes(include="number").columns.tolist()
    categorical_cols = features.select_dtypes(exclude="number").columns.tolist()
    return numeric_cols, categorical_cols


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_cols, categorical_cols = _feature_columns(df)
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )


def _candidate_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_SEED
        ),
    }


def evaluate_models(df: pd.DataFrame) -> list[EvalResult]:
    """Train/evaluate baseline models with a held-out test set and cross-validation.

    Uses stratified splitting and class-balanced models throughout since the target
    is imbalanced (~75/25 non-default/default) - plain accuracy would be misleading,
    so ROC-AUC and average precision are reported instead.
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    preprocessor_df = X_train.join(y_train.rename(TARGET_COL))
    results = []

    for name, estimator in _candidate_models().items():
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor(preprocessor_df)),
                ("model", estimator),
            ]
        )

        cv_roc_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_avg_precision = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="average_precision"
        )

        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        preds = pipeline.predict(X_test)

        results.append(
            EvalResult(
                name=name,
                cv_roc_auc_mean=cv_roc_auc.mean(),
                cv_roc_auc_std=cv_roc_auc.std(),
                cv_avg_precision_mean=cv_avg_precision.mean(),
                cv_avg_precision_std=cv_avg_precision.std(),
                test_roc_auc=roc_auc_score(y_test, proba),
                test_avg_precision=average_precision_score(y_test, proba),
                classification_report=classification_report(y_test, preds),
                confusion_matrix=confusion_matrix(y_test, preds),
            )
        )

    return results
