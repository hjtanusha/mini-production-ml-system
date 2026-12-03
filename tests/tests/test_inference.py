
import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app, model, threshold


def valid_customer_payload():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
    }


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_valid_customer():
    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
    }

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    result = response.json()
    assert result["churn_prediction"] in ["Yes", "No"]
    assert 0 <= result["churn_probability"] <= 1
    assert result["threshold_used"] == threshold


def test_predict_rejects_invalid_senior_citizen():
    customer = {
        "gender": "Female",
        "SeniorCitizen": 5,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
    }

    response = client.post("/predict", json=customer)
    assert response.status_code == 422

def test_predict_with_unseen_categories():
    customer = valid_customer_payload()
    customer["InternetService"] = "Satellite"
    customer["Contract"] = "Flexible"

    response = client.post("/predict", json=customer)

    # OneHotEncoder(handle_unknown="ignore") should handle unseen categories.
    assert response.status_code == 200


def test_predict_rejects_missing_required_field():
    customer = valid_customer_payload()
    customer.pop("tenure")

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_predict_with_extreme_numeric_values():
    customer = valid_customer_payload()
    customer["tenure"] = 500
    customer["MonthlyCharges"] = 100000
    customer["TotalCharges"] = 10000000

    response = client.post("/predict", json=customer)

    # These values are unusual but valid according to the current schema.
    assert response.status_code == 200


def test_predict_rejects_malformed_numeric_value():
    customer = valid_customer_payload()
    customer["MonthlyCharges"] = "not-a-number"

    response = client.post("/predict", json=customer)

    assert response.status_code == 422

def test_predict_with_unseen_categories():
    customer = valid_customer_payload()
    customer["InternetService"] = "Satellite"
    customer["Contract"] = "Flexible"

    response = client.post("/predict", json=customer)

    # OneHotEncoder(handle_unknown="ignore") should handle unseen categories.
    assert response.status_code == 200


def test_predict_rejects_missing_required_field():
    customer = valid_customer_payload()
    customer.pop("tenure")

    response = client.post("/predict", json=customer)

    assert response.status_code == 422


def test_predict_with_extreme_numeric_values():
    customer = valid_customer_payload()
    customer["tenure"] = 500
    customer["MonthlyCharges"] = 100000
    customer["TotalCharges"] = 10000000

    response = client.post("/predict", json=customer)

    # These values are unusual but valid according to the current schema.
    assert response.status_code == 200


def test_predict_rejects_malformed_numeric_value():
    customer = valid_customer_payload()
    customer["MonthlyCharges"] = "not-a-number"

    response = client.post("/predict", json=customer)

    assert response.status_code == 422
