"""Shared local MLflow tracking and registry configuration."""

from __future__ import annotations

import os

import mlflow

from src.data_generation.generate_datasets import ROOT


EXPERIMENT_NAME = "solar-pv-mlops"
REGISTERED_MODEL_NAME = "SolarPVBestModel"
DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def configure_mlflow() -> str:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    artifact_location = (ROOT / "mlartifacts").as_uri()
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_location)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return tracking_uri