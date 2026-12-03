
from pydantic import BaseModel, Field, ConfigDict


class CustomerData(BaseModel):
    """Validate customer details received by the API."""

    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictionResponse(BaseModel):
    """Validate the prediction returned by the API."""

    churn_prediction: str = Field(pattern="^(Yes|No)$")
    churn_probability: float = Field(ge=0, le=1)
    threshold_used: float = Field(ge=0, le=1)

