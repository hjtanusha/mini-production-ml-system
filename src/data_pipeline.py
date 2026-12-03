# src/data_pipeline.py

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data():
    """Load the customer churn dataset."""

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    return df

def clean_data(df):
    """Clean the dataset and correct data types."""

    df = df.copy()

    # Convert blank TotalCharges values to 0
    df["TotalCharges"] = df["TotalCharges"].astype(str).str.strip()
    df["TotalCharges"] = df["TotalCharges"].replace("", "0")

    # Convert TotalCharges from text to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])

    print("\nData cleaning completed!")
    print("TotalCharges datatype:", df["TotalCharges"].dtype)
    print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

    return df

def prepare_features_target(df):
    """Separate input features from the target variable."""

    # Remove customerID because it is only an identifier
    df = df.drop(columns=["customerID"])

    # Target variable: what we want to predict
    y = df["Churn"]

    # Features: information used to make predictions
    X = df.drop(columns=["Churn"])

    print("\n--- Feature and Target Separation ---")
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X.columns)}")

    return X, y

from sklearn.model_selection import train_test_split

def split_data(X, y):
    """Split data into training and testing sets."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\n--- Train-Test Split ---")
    print(f"Training features: {X_train.shape}")
    print(f"Testing features: {X_test.shape}")
    print(f"Training target: {y_train.shape}")
    print(f"Testing target: {y_test.shape}")

    print("\nTraining churn distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting churn distribution:")
    print(y_test.value_counts(normalize=True))

    return X_train, X_test, y_train, y_test

def create_preprocessor(X_train):
    """Create preprocessing transformations for numerical and categorical features."""

    numerical_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    categorical_features = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", StandardScaler(), numerical_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    print("\n--- Preprocessing Configuration ---")
    print(f"Numerical features: {numerical_features}")
    print(f"Categorical features: {categorical_features}")

    return preprocessor

def inspect_data(df):
    """Display basic information about the dataset."""

    print("\n--- First 5 Rows ---")
    print(df.head())

    print("\n--- Dataset Information ---")
    print(df.info())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Target Variable Distribution ---")
    print(df["Churn"].value_counts())

    print("\n--- Duplicate Rows ---")
    print(f"Duplicates: {df.duplicated().sum()}")

    print("\n--- TotalCharges Data Type ---")
    print(df["TotalCharges"].dtype)
    print(pd.to_numeric(df["TotalCharges"], errors="coerce").isnull().sum())

    print("\n--- Blank TotalCharges ---")
    print((df["TotalCharges"].astype(str).str.strip() == "").sum())
    print("\n--- Rows with Blank TotalCharges ---")
    blank_rows = df[df["TotalCharges"].astype(str).str.strip() == ""]
    print(blank_rows[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]])

    print("\n--- Unique Values in Churn ---")
    print(df["Churn"].unique())


if __name__ == "__main__":
    data = load_data()
    data = clean_data(data)
    inspect_data(data)

    X, y = prepare_features_target(data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = create_preprocessor(X_train)

    # Fit preprocessing only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data using the training-fitted preprocessor
    X_test_processed = preprocessor.transform(X_test)

    print("\n--- Preprocessed Data ---")
    print(f"Training data after preprocessing: {X_train_processed.shape}")
    print(f"Testing data after preprocessing: {X_test_processed.shape}")