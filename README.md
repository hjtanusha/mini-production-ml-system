# Customer Churn Prediction Mini Production ML System

## Project Overview

This project implements a machine learning system to predict customer churn using the IBM Telco Customer Churn dataset.

The system includes data preprocessing, model training, evaluation, REST API inference, batch scoring, input validation, and basic operational benchmarking.

## Project Structure

```text
mini-production-ml-system/
├── README.md
├── requirements.txt
├── data/
├── artifacts/
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
├── serving/
│   ├── app.py
│   ├── schemas.py
│   └── benchmark.py
└── tests/
    └── test_inference.py
```

## Setup

Clone the repository and navigate to the project directory.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the Telco Customer Churn dataset in the `data/` directory.

## Train the Model

```powershell
python src/train.py
```

The trained model and supporting artifacts are saved in the `artifacts/` directory.

## Evaluate the Model

```powershell
python src/evaluate.py
```

Evaluation metrics and visualizations are generated in the artifacts directory.

## Run the API

```powershell
python -m uvicorn serving.app:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

Health endpoint:

`http://127.0.0.1:8000/health`

Prediction endpoint:

`POST http://127.0.0.1:8000/predict`

The prediction endpoint accepts customer features as JSON and returns a churn prediction, churn probability, and decision threshold.

## Batch Scoring

Prepare an input CSV containing customer features. A `customerID` column may be included to preserve record identifiers.

Run:

```powershell
python -m serving.app --batch-input data/batch_input.csv --batch-output artifacts/batch_predictions.csv
```

The output CSV contains record IDs, churn predictions, probabilities, and the threshold used.

## Benchmark

With the API running in a separate terminal:

```powershell
python serving/benchmark.py
```

The benchmark measures API response latency and successful request count.

## Tests

Run the inference and validation tests:

```powershell
python -m pytest tests -v
```

## Model and Reliability

The system uses a fitted preprocessing and classification pipeline. Input validation is handled using Pydantic schemas. The API provides health checks and logs prediction errors. Batch scoring logs execution status and writes predictions to a CSV output file.