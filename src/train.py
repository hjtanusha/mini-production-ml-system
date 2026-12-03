import pandas as pd
from pathlib import Path
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)
from data_pipeline import (
    load_data,
    clean_data,
    prepare_features_target,
    split_data,
    create_preprocessor
)

def prepare_training_data():
    """Load, clean, and split the dataset into training and testing data."""

    data = load_data()
    data = clean_data(data)

    X, y = prepare_features_target(data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = create_preprocessor(X_train)

    return X_train, X_test, y_train, y_test, preprocessor
def create_baseline_model(preprocessor):
    """Create a baseline Logistic Regression model."""

    model = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    return model

def create_random_forest_model(preprocessor):
    """Create a Random Forest classification model."""

    model = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    return model

def train_model(model, X_train, y_train):
    """Train the model using the training data."""

    print("\n--- Training Model ---")

    model.fit(X_train, y_train)

    print("Model training completed successfully!")

    return model
def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model on unseen test data."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n--- Classification Report ---")
    print(classification_report(y_test, predictions))

    return predictions
def analyze_thresholds(model, X_test, y_test):
    """Evaluate churn predictions at different probability thresholds."""

    thresholds = [0.30, 0.40, 0.50, 0.60]

    probabilities = model.predict_proba(X_test)[:, 1]

    results = []

    for threshold in thresholds:
        predictions = [
            "Yes" if probability >= threshold else "No"
            for probability in probabilities
        ]

        results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                y_test, predictions, pos_label="Yes"
            ),
            "Recall": recall_score(
                y_test, predictions, pos_label="Yes"
            ),
            "F1 Score": f1_score(
                y_test, predictions, pos_label="Yes"
            )
        })

    results_df = pd.DataFrame(results)

    print("\n--- Threshold Analysis ---")
    print(results_df.to_string(index=False))

    results_df.to_csv(
        "artifacts/threshold_analysis.csv",
        index=False
    )

    return results_df
def compare_models(baseline_model, random_forest_model, X_test, y_test):
    """Compare the performance of both trained models."""

    models = {
        "Logistic Regression": baseline_model,
        "Random Forest": random_forest_model
    }

    results = []

    for model_name, model in models.items():
        predictions = model.predict(X_test)

        results.append({
            "Model": model_name,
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
            "Macro F1": f1_score(
                y_test, predictions, average="macro"
            ),
            "PR-AUC": average_precision_score(
                (y_test == "Yes").astype(int),
                model.predict_proba(X_test)[:, 1]
            )
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
    "artifacts/model_comparison.csv",
    index=False
)

    print("\n--- Model Comparison ---")
    print(results_df.to_string(index=False))

    return results_df
if __name__ == "__main__":

    # Prepare the dataset
    X_train, X_test, y_train, y_test, preprocessor = prepare_training_data()

    # -------------------------------
    # Baseline Model: Logistic Regression
    # -------------------------------
    baseline_model = create_baseline_model(preprocessor)

    baseline_model = train_model(
        baseline_model,
        X_train,
        y_train
    )

    evaluate_model(
        baseline_model,
        X_test,
        y_test
    )

    # Save baseline model
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    baseline_path = PROJECT_ROOT / "artifacts" / "baseline_model.pkl"

    joblib.dump(baseline_model, baseline_path)

    print(f"\nBaseline model saved: {baseline_path}")

    # -------------------------------
    # Random Forest Model
    # -------------------------------
    random_forest_model = create_random_forest_model(preprocessor)

    random_forest_model = train_model(
        random_forest_model,
        X_train,
        y_train
    )

    evaluate_model(
        random_forest_model,
        X_test,
        y_test
    )
    compare_models(
        baseline_model,
        random_forest_model,
        X_test,
        y_test
    )
    analyze_thresholds(
    baseline_model,
    X_test,
    y_test
)
# Save the selected model and prediction threshold
final_model = {
    "model": baseline_model,
    "threshold": 0.30
}

joblib.dump(
    final_model,
    "artifacts/churn_model.pkl"
)

print("\nFinal churn model saved successfully.")

# Save Random Forest model
random_forest_path = PROJECT_ROOT / "artifacts" / "random_forest_model.pkl"

joblib.dump(random_forest_model, random_forest_path)

print(f"\nRandom Forest model saved: {random_forest_path}")