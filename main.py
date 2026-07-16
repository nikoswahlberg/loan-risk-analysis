from data import clean_data, load_data
from model import evaluate_models
from visualize import make_eda_plots


def main() -> None:
    df = load_data()
    print(df.info())
    print(df.isnull().sum())

    df_clean = clean_data(df)

    make_eda_plots(df_clean)

    for result in evaluate_models(df_clean):
        print(f"\n=== {result.name} ===")
        print(
            f"CV ROC-AUC: {result.cv_roc_auc_mean:.3f} +/- {result.cv_roc_auc_std:.3f}"
        )
        print(
            f"CV Average Precision: {result.cv_avg_precision_mean:.3f} "
            f"+/- {result.cv_avg_precision_std:.3f}"
        )
        print(f"Test ROC-AUC: {result.test_roc_auc:.3f}")
        print(f"Test Average Precision: {result.test_avg_precision:.3f}")
        print(result.classification_report)
        print("Confusion matrix:")
        print(result.confusion_matrix)


if __name__ == "__main__":
    main()
