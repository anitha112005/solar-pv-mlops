"""FastAPI endpoints for health checks and solar AC power predictions."""

from fastapi import FastAPI
import pandas as pd

from src.inference.predictor import load_model_bundle, predict_rows
from src.inference.validation import SolarPVInput


app = FastAPI(title="Solar PV Power Prediction API", version="1.0.0", docs_url=None, redoc_url=None)
_model_bundle = None


def _get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        _model_bundle = load_model_bundle()
    return _model_bundle


@app.get("/health")
def health():
    model, metadata = _get_model_bundle()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
    }


@app.post("/predict")
def predict(payload: SolarPVInput):
    model, metadata = _get_model_bundle()
    inputs = payload.model_dump()
    prediction = predict_rows(model, metadata, pd.DataFrame([inputs]))[0]
    return {
        "record_id": "api-request",
        "solar_output_kw": round(prediction, 3),
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
    }