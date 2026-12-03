
from pathlib import Path
import joblib
import pandas as pd
import argparse
import sys
import logging

from fastapi import FastAPI, HTTPException
from serving.schemas import CustomerData, PredictionResponse


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "churn_model.pkl"


# Load the trained model
saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
threshold = saved_artifact["threshold"]


# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using a trained ML model.",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    """Check whether the API and model are available."""

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerData):
    """Predict whether a customer is likely to churn."""

    try:
        # Convert validated input into a DataFrame
        customer_data = pd.DataFrame(
            [customer.model_dump()]
        )

        # Predict churn probability
        probability = model.predict_proba(
            customer_data
        )[0][1]

        # Apply the selected threshold
        prediction = (
            "Yes" if probability >= threshold else "No"
        )

        return {
            "churn_prediction": prediction,
            "churn_probability": round(
                float(probability), 4
            ),
            "threshold_used": threshold
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Model prediction failed."
        ) from error



def run_batch_scoring(input_path: str, output_path: str):
    """Score an unseen CSV file and save predictions with record IDs."""

    try:
        if model is None:
            raise RuntimeError("Model is not loaded.")

        input_file = Path(input_path)
        output_file = Path(output_path)

        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        batch_df = pd.read_csv(input_file)

        if batch_df.empty:
            raise ValueError("Input CSV contains no records.")

        # Preserve customer IDs; generate IDs if the column is absent.
        if "customerID" in batch_df.columns:
            record_ids = batch_df["customerID"].astype(str)
        else:
            record_ids = pd.Series(
                [f"record_{i + 1}" for i in range(len(batch_df))]
            )

        # Remove the ID and target columns before model inference.
        feature_df = batch_df.drop(
            columns=["customerID", "Churn"],
            errors="ignore"
        )

        # Use the fitted pipeline for vectorized inference.
        probabilities = model.predict_proba(feature_df)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        output_df = pd.DataFrame({
            "record_id": record_ids,
            "churn_prediction": [
                "Yes" if value == 1 else "No"
                for value in predictions
            ],
            "churn_probability": probabilities,
            "threshold_used": threshold
        })

        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(output_file, index=False)

        logging.info(
            "Batch scoring successful | records=%d | output=%s",
            len(output_df),
            output_file
        )

        print(f"Batch scoring successful: {len(output_df)} records")
        print(f"Output saved to: {output_file}")

    except Exception:
        logging.exception("Batch scoring failed")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Churn model batch scoring")
    parser.add_argument("--batch-input", help="Path to input CSV")
    parser.add_argument("--batch-output", help="Path to output CSV")

    args = parser.parse_args()

    if args.batch_input and args.batch_output:
        run_batch_scoring(args.batch_input, args.batch_output)
    elif args.batch_input or args.batch_output:
        parser.error("Provide both --batch-input and --batch-output")
    else:
        import uvicorn
        uvicorn.run("serving.app:app", host="127.0.0.1", port=8000)

