
"""EnergySpike LK production prediction API."""

import hashlib
import json

from contextlib import asynccontextmanager
from pathlib import Path

from catboost import CatBoostClassifier

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from pydantic import BaseModel, ConfigDict, Field

from app.inference import (
    FEATURE_NAMES,
    build_inference_features,
    calculate_surge_threshold,
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "model.cbm"

METADATA_PATH = (
    ROOT / "models" / "model_metadata.json"
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    if model_hash != metadata["model_sha256"]:
        raise RuntimeError("Model fingerprint mismatch.")

    if metadata["features"] != FEATURE_NAMES:
        raise RuntimeError("Feature contract mismatch.")

    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))

    if list(model.feature_names_) != FEATURE_NAMES:
        raise RuntimeError("Model feature order mismatch.")

    app.state.model = model
    app.state.metadata = metadata

    yield


app = FastAPI(
    title="EnergySpike LK",
    description=(
        "Sri Lankan household monthly electricity "
        "consumption surge prediction API."
    ),
    version="1.0.0",
    lifespan=lifespan,
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False,
        "auto_configure": False,
    },
)


class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    lag_1: float = Field(
        ge=0,
        le=100000,
        description="Most recent completed month's kWh",
    )

    lag_2: float = Field(
        ge=0,
        le=100000,
        description="Consumption two months earlier",
    )

    lag_3: float = Field(
        ge=0,
        le=100000,
        description="Consumption three months earlier",
    )

    target_month: int = Field(
        ge=1,
        le=12,
        description="Target calendar month, January=1",
    )


class PredictionResponse(BaseModel):

    surge_score: float
    surge_warning: bool
    decision_threshold: float
    historical_average_kwh: float
    surge_threshold_kwh: float
    recent_change_kwh: float
    model_version: str
    advisory: str


@app.get("/", include_in_schema=False)
def home():

    return FileResponse(
        ROOT / "app" / "index.html"
    )


@app.get("/health")
def health(request: Request):

    metadata = request.app.state.metadata

    return {
        "status": "healthy",
        "model_version": metadata["model_version"],
        "model_sha256": metadata["model_sha256"],
    }


@app.get("/version")
def version(request: Request):

    metadata = request.app.state.metadata

    return {
        "model": metadata["model"],
        "version": metadata["model_version"],
        "decision_threshold": (
            metadata["decision_threshold"]
        ),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    inputs: PredictionRequest,
    request: Request,
):

    model = request.app.state.model
    metadata = request.app.state.metadata

    X = build_inference_features(
        lag_1=inputs.lag_1,
        lag_2=inputs.lag_2,
        lag_3=inputs.lag_3,
        target_month=inputs.target_month,
    )

    score = float(
        model.predict_proba(X)[0, 1]
    )

    decision_threshold = float(
        metadata["decision_threshold"]
    )

    warning = score >= decision_threshold

    average = float(
        X["rolling_mean_3"].iloc[0]
    )

    target = metadata["target"]

    surge_threshold = calculate_surge_threshold(
        historical_average=average,
        relative_increase=target["relative_increase"],
        absolute_increase=target["absolute_increase_kwh"],
    )

    if max(
        inputs.lag_1,
        inputs.lag_2,
        inputs.lag_3,
    ) > 3025:

        advisory = (
            "Inputs exceed the observed source dataset "
            "consumption range. Prediction reliability "
            "is uncertain."
        )

    elif warning:

        advisory = (
            "Consider reviewing recent appliance usage "
            "and monitoring electricity consumption "
            "during the target month."
        )

    else:

        advisory = (
            "The model did not issue a surge warning. "
            "A surge remains possible, so continue "
            "monitoring consumption."
        )

    return PredictionResponse(
        surge_score=score,
        surge_warning=warning,
        decision_threshold=decision_threshold,
        historical_average_kwh=average,
        surge_threshold_kwh=surge_threshold,
        recent_change_kwh=float(
            X["recent_change"].iloc[0]
        ),
        model_version=metadata["model_version"],
        advisory=advisory,
    )
