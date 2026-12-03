
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay
)

from data_pipeline import (
    load_data,
    clean_data,
    prepare_features_target,
    split_data
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "churn_model.pkl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def evaluate_final_model():
    """Evaluate the saved churn model on the test dataset."""

    # Load and prepare the dataset
    df = load_data()
    df = clean_data(df)

    X, y = prepare_features_target(df)

    _, X_test, _, y_test = split_data(X, y)

    # Load the selected model and threshold
    saved_artifact = joblib.load(MODEL_PATH)

    model = saved_artifact["model"]
    threshold = saved_artifact["threshold"]

    # Generate predictions
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = [
        "Yes" if probability >= threshold else "No"
        for probability in probabilities
    ]

    # Calculate evaluation metrics
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, pos_label="Yes"
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label="Yes"
        ),
        "F1 Score": f1_score(
            y_test, predictions, pos_label="Yes"
        ),
        "PR-AUC": average_precision_score(
            y_test, probabilities, pos_label="Yes"
        ),
        "Threshold": threshold
    }

    metrics_df = pd.DataFrame([metrics])

    print("\n--- Final Model Evaluation ---")
    print(metrics_df.to_string(index=False))

    print("\n--- Classification Report ---")
    print(classification_report(y_test, predictions))

    # Save metrics
    metrics_df.to_csv(
        ARTIFACTS_DIR / "final_evaluation.csv",
        index=False
    )

    # Save confusion matrix
    cm = confusion_matrix(
        y_test, predictions, labels=["No", "Yes"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    display.plot()
    plt.title("Customer Churn - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        ARTIFACTS_DIR / "confusion_matrix.png"
    )
    plt.close()

    # Save precision-recall curve
    pr_display = PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        pos_label="Yes"
    )

    pr_display.ax_.set_title(
        "Customer Churn - Precision Recall Curve"
    )

    plt.tight_layout()
    plt.savefig(
        ARTIFACTS_DIR / "precision_recall_curve.png"
    )
    plt.close()

    print("\nEvaluation results and plots saved.")


if __name__ == "__main__":
    evaluate_final_model()
