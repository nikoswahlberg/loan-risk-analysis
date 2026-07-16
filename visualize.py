"""EDA plots. Saved to disk rather than shown interactively so the pipeline runs
headlessly (CI, servers) and outputs are reviewable without re-running anything."""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import OUTPUT_DIR, TARGET_COL


def make_eda_plots(df: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    plt.figure(figsize=(10, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Loan Risk Factors")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_heatmap.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.countplot(x="age", hue=TARGET_COL, data=df)
    plt.title("Loan Status Count by Age Group")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/age_vs_status.png")
    plt.close()

    plt.figure(figsize=(8, 6))
    income_cap = df["income"].quantile(0.95)
    sns.boxplot(x=TARGET_COL, y="income", data=df[df["income"] < income_cap])
    plt.title("Income Distribution by Loan Status (95th Percentile Cap)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/income_vs_status.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(x=TARGET_COL, y="Credit_Score", data=df)
    plt.title("Credit Score Distribution by Loan Status")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/credit_score_vs_status.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.countplot(x="loan_type", hue=TARGET_COL, data=df)
    plt.title("Loan Type Frequency by Risk Status")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/loan_type_vs_status.png")
    plt.close()
