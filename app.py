"""FastAPI application for FX direction prediction."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_model, predict_from_bundle

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
model_bundle: dict | None = None


class PredictRequest(BaseModel):
    """Input features for a single prediction."""

    close: float = Field(..., description="Current close price")
    volume: float = Field(..., description="Current volume")
    sma20: float = Field(..., description="20-period simple moving average")
    rsi: float = Field(..., description="14-period RSI")


class PredictResponse(BaseModel):
    """Prediction result."""

    prediction: int = Field(..., description="0 = down, 1 = up")
    probability: float = Field(..., description="Probability of upward move")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once at application startup."""
    global model_bundle
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run: python src/train.py"
        )
    model_bundle = load_model(str(MODEL_PATH))
    yield


app = FastAPI(title="FX Direction Predictor", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "message": "FX Direction Predictor API"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Predict whether the next FX close will move up or down.

    Args:
        request: Feature values for inference.

    Returns:
        Predicted direction and confidence.
    """
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = {
        "Close": request.close,
        "Volume": request.volume,
        "SMA20": request.sma20,
        "RSI": request.rsi,
    }

    try:
        result = predict_from_bundle(model_bundle, features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictResponse(
        prediction=result["prediction"],
        probability=result["probability"],
    )
