"""FastAPI service that scores customers with the FROZEN churn model.

Run (from the project root):   python run.py serve        # or: uvicorn app.main:app
Interactive documentation:     http://127.0.0.1:8000/docs

Endpoints
  GET  /               service description and links
  GET  /health         is the model loaded? model name, version, threshold
  POST /predict        score one customer -> churn risk, flag, explanation
  POST /predict/batch  score up to 1,000 customers -> ranked list (risk or priority)

Design
* The saved pipeline (models/churn_model.joblib) is loaded ONCE, when the application starts,
  by `ChurnPredictionService`. Requests never train or refit anything.
* Two validation layers: pydantic checks types and the presence of every field (HTTP 422),
  then `validate_and_clean`, the same function used in training, checks category levels,
  ranges and service consistency (HTTP 422 with every problem listed). Rules therefore
  cannot drift between training and serving.
* Customer records are never logged; error messages name the field, not the record.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.data import InputValidationError
from src.inference import ChurnModel, select_for_outreach

MAX_BATCH = 1_000


# ---- request / response schemas -------------------------------------------------------------
class CustomerRecord(BaseModel):
    """One customer, with the same fields and spellings as the source CSV (Churn not needed)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "customerID": "DEMO-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
        "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 171.0}})

    customerID: str = Field(min_length=1, max_length=64)
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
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
    MonthlyCharges: float
    TotalCharges: float | None = Field(
        default=None, description="May be null only for a new customer (tenure 0).")


class BatchRequest(BaseModel):
    customers: list[CustomerRecord] = Field(min_length=1, max_length=MAX_BATCH)
    rank_by: Literal["risk", "priority"] = "risk"
    capacity: int | None = Field(default=None, ge=1,
                                 description="Return only this many top-ranked customers.")


class Contribution(BaseModel):
    group: str
    direction: Literal["raises risk", "lowers risk"]
    log_odds_contribution: float


class Prediction(BaseModel):
    customerID: str
    churn_risk: float = Field(description="Model probability of churn, 0-1.")
    flagged: bool = Field(description="True if churn_risk >= the model threshold.")
    priority_indicator: float = Field(
        description="churn_risk x MonthlyCharges: a ranking aid, not expected revenue.")


class PredictResponse(Prediction):
    threshold: float
    model_version: str
    explanation: list[Contribution] = Field(
        description="Grouped contributions to the score relative to the average training "
                    "customer (associations in the model, not causes).")


class BatchResponse(BaseModel):
    model_version: str
    threshold: float
    rank_by: Literal["risk", "priority"]
    n_scored: int
    n_flagged: int
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_name: str
    model_version: str
    threshold: float


# ---- service: composition around the frozen model ----------------------------------------
class ChurnPredictionService:
    """Owns the loaded ChurnModel and turns validated API records into responses.

    The model is a private attribute: callers can ask for predictions and health information
    but cannot replace or retrain the model through this object.
    """

    def __init__(self, model: ChurnModel):
        self._model = model

    @classmethod
    def from_saved_model(cls) -> "ChurnPredictionService":
        return cls(ChurnModel.load())

    @property
    def model_version(self) -> str:
        return self._model.model_version

    def health(self) -> HealthResponse:
        return HealthResponse(status="ok", model_loaded=True, model_name=self._model.model_name,
                              model_version=self._model.model_version,
                              threshold=self._model.threshold)

    @staticmethod
    def _frame(records: list[CustomerRecord]) -> pd.DataFrame:
        rows = [r.model_dump() for r in records]
        for row in rows:  # the cleaning rules expect a blank TotalCharges, as in the source CSV
            if row["TotalCharges"] is None:
                row["TotalCharges"] = ""
        return pd.DataFrame(rows)

    def predict_one(self, record: CustomerRecord) -> PredictResponse:
        frame = self._frame([record])
        row = self._model.score(frame).iloc[0]
        explanation = self._model.explain(frame)[0]["contributions"]
        return PredictResponse(
            customerID=row["customerID"], churn_risk=round(float(row["churn_risk"]), 6),
            flagged=bool(row["flagged"]),
            priority_indicator=round(float(row["priority_indicator"]), 4),
            threshold=self._model.threshold, model_version=self._model.model_version,
            explanation=[Contribution(**{k: c[k] for k in Contribution.model_fields})
                         for c in explanation])

    def predict_batch(self, request: BatchRequest) -> BatchResponse:
        scored = self._model.score(self._frame(request.customers))
        n_flagged = int(scored["flagged"].sum())
        capacity = request.capacity or len(scored)
        ranked = select_for_outreach(scored, capacity=capacity, rank_by=request.rank_by)
        return BatchResponse(
            model_version=self._model.model_version, threshold=self._model.threshold,
            rank_by=request.rank_by, n_scored=len(scored), n_flagged=n_flagged,
            predictions=[Prediction(customerID=r.customerID,
                                    churn_risk=round(float(r.churn_risk), 6),
                                    flagged=bool(r.flagged),
                                    priority_indicator=round(float(r.priority_indicator), 4))
                         for r in ranked.itertuples()])


# ---- application ----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = ChurnPredictionService.from_saved_model()  # loaded once, at startup
    yield


app = FastAPI(title="Customer churn prioritisation API", version="1.2.0", lifespan=lifespan,
              description="Scores telco customers with the frozen L1 logistic-regression model.")


def _service(request: Request) -> ChurnPredictionService:
    return request.app.state.service


def _invalid(err: InputValidationError) -> HTTPException:
    issues = [i.replace("row 0: ", "") for i in err.issues]
    return HTTPException(status_code=422, detail={"error": "invalid input", "issues": issues})


@app.get("/")
def root(request: Request) -> dict:
    return {
        "service": "Customer churn prioritisation API",
        "model_version": _service(request).model_version,
        "endpoints": {"GET /health": "service and model status",
                      "POST /predict": "score one customer",
                      "POST /predict/batch": f"score and rank up to {MAX_BATCH:,} customers",
                      "GET /docs": "interactive documentation"},
        "note": "Scores rank customers for retention review; they do not show that outreach "
                "prevents churn.",
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return _service(request).health()


@app.post("/predict", response_model=PredictResponse)
def predict(record: CustomerRecord, request: Request) -> PredictResponse:
    try:
        return _service(request).predict_one(record)
    except InputValidationError as err:
        raise _invalid(err) from None


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest, request: Request) -> BatchResponse:
    try:
        return _service(request).predict_batch(body)
    except InputValidationError as err:
        raise HTTPException(status_code=422,
                            detail={"error": "invalid input", "issues": err.issues}) from None
