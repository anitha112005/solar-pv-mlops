"""Load the registered model and apply the shared feature pipeline."""

from __future__ import annotations

import json
import os

import mlflow
import pandas as pd

from src.data_generation.generate_datasets import ROOT
from src.feature_engineering.features import engineer_features, select_feature_set
from src.mlflow_config import DEFAULT_TRACKING_URI


def load_model_bundle():
    manifest_path = ROOT / "models" / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("No trained model manifest; run python -m src.training.train first.")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    model = mlflow.pyfunc.load_model(metadata["model_uri"])
    return model, metadata


def predict_rows(model, metadata: dict, validated_inputs: pd.DataFrame):
    engineered = engineer_features(validated_inputs)
    selected = select_feature_set(engineered, metadata["feature_set"])
    predictions = model.predict(selected)
    return [max(0.0, float(value)) for value in predictions]